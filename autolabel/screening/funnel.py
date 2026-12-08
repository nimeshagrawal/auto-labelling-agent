"""Screening funnel: decide which discovered videos are worth downloading before any video byte moves.

  discovered -> info.json + subtitles (~0.5 MB) -> LLM text screen -> storyboard (~0.3 MB) for text survivors
             -> SigLIP storyboard screen -> screened_in (ranked by screen_score) | screened_out

Thresholds are calibrated on this concept's GT videos that have local metadata (a GT video is positive when it
has >= 16 s of the positive label): text = min(0.5, P10 of the LLM p of positive GT videos), so the trials' rule
(p >= 0.5 rejected 13% of videos and lost no positive) can only get more lenient; storyboard = P10 of the positive
GT videos' storyboard scores. Without usable GT (< 3 scored positives) text uses 0.5 and storyboards only rank.

Fail-safe rules: with the LLM down, keywords reject only below a GT-calibrated threshold (keywords alone: AUC
0.59); a video that no screen could judge stays 'discovered' (deferred) instead of being downloaded unscreened;
a failed metadata fetch is retried by later runs and dropped as 'unavailable' after 3 attempts; videos not
fetched because the budget cap or STOP hit stay 'discovered', and so do videos without local metadata when
fetch=False (screen --no-fetch).
"""
from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from autolabel.netbudget import BudgetExceeded
from autolabel.resources import Stopped
from autolabel.screening.storyboard import screen_storyboards
from autolabel.screening.text_screen import screen_text
from autolabel.sourcing.youtube import YouTube, find_mhtml, info_json

MIN_POSITIVE_S = 16.0     # GT video with at least this much positive-label GT = positive video
MIN_GT_POS = 3            # scored positive GT videos needed to calibrate a threshold
TEXT_THR = 0.5            # default (and maximum) LLM threshold
MAX_ATTEMPTS = 3          # failed metadata fetches before a video is dropped as unavailable
SB_MODEL = "siglip-so400m"
STATUS = {"accept": "screened_in", "text_reject": "screened_out", "sb_reject": "screened_out",
          "unavailable": "screened_out", "deferred": "discovered"}


def positive_seconds(ctx, video_id: str) -> float:
    """Seconds of positive-label GT (overlapping segments merged)."""
    iv = sorted((float(s["t0"]), float(s["t1"])) for s in ctx.store.gt_segments(ctx.concept, video_id, sources=("gt",))
                if s["label"] == ctx.spec.positive_label)
    total, end = 0.0, float("-inf")
    for a, b in iv:
        a = max(a, end)
        if b > a:
            total += b - a
        end = max(end, b)
    return total


def _parallel(fn, ids: list[str], workers: int) -> tuple[dict[str, str | None], list[str], str | None]:
    """fn(vid) on <= workers threads -> ({vid: None | error}, ids not attempted, halt reason).
    The run's budget cap or the STOP file halts the remaining calls (STOP also kills the running yt-dlp)."""
    halts: list[str] = []

    def one(vid):
        if halts:
            return vid, None, True
        try:
            fn(vid)
            return vid, None, False
        except BudgetExceeded as e:
            halts.append(f"budget: {e}")
        except Stopped:
            halts.append("stopped")
        except Exception as e:   # one bad video never stops the batch
            return vid, f"{type(e).__name__}: {e}"[:300], False
        return vid, None, True

    errors, skipped = {}, []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for vid, err, skip in pool.map(one, ids):
            if skip:
                skipped.append(vid)
            else:
                errors[vid] = err
    return errors, skipped, ("stopped" if "stopped" in halts else (halts[0] if halts else None))


def _text_verdict(t: dict, thr: dict) -> bool | None:
    if t.get("llm") is not None:
        return t["llm"] >= thr["text"]
    if thr["kw"] is not None:
        return t["kw"] >= thr["kw"]
    return None   # nothing could judge the text


def _decide(t: dict, s: dict | None, thr: dict) -> str:
    verdict = _text_verdict(t, thr)
    if verdict is False:
        return "text_reject"
    score = (s or {}).get("score")
    if thr["sb"] is not None and score is not None and score < thr["sb"]:
        return "sb_reject"
    if verdict is None and (thr["sb"] is None or score is None):
        return "deferred"
    return "accept"


def _auc(scores: dict[str, float | None], labels: dict[str, bool]) -> float | None:
    pos = [s for v, s in scores.items() if s is not None and labels.get(v) is True]
    neg = [s for v, s in scores.items() if s is not None and labels.get(v) is False]
    if not pos or not neg:
        return None
    p, n = np.asarray(pos, dtype=float)[:, None], np.asarray(neg, dtype=float)[None, :]
    return round(float(((p > n) + 0.5 * (p == n)).mean()), 4)


def _p10(xs: list[float]) -> float | None:
    return float(np.percentile(xs, 10)) if len(xs) >= MIN_GT_POS else None


def run_screen(ctx, video_ids: list[str] | None = None, fetch: bool = True, sb_model: str = SB_MODEL) -> dict:
    """Screen concept videos (default: status 'discovered'); returns {"run_id", "thresholds", "decisions",
    "counts", "report", "warnings"}. Statuses: accept -> screened_in, rejects/unavailable -> screened_out,
    deferred -> stays discovered. The models (ctx.llm_model, sb_model) must be up; if not, the run degrades as
    described in the module docstring and says so in "warnings"."""
    store, concept = ctx.store, ctx.concept
    rows = {r["video_id"]: r for r in store.concept_videos(concept)}
    gt_all = set(store.gt_videos(concept))
    if video_ids is None:
        video_ids = [v for v, r in rows.items() if r["status"] == "discovered"]
    ids = [v for v in dict.fromkeys(video_ids) if v not in gt_all]   # GT videos are never screened
    for v in ids:
        if v not in rows:   # explicitly passed YouTube ids get a concept row, so their decision is stored
            store.add_concept_video(concept, v, origin="sourced", status="discovered")
    run_id = store.new_run(concept, "screen", params={"n": len(ids), "fetch": fetch, "sb_model": sb_model})
    try:
        out = _screen(ctx, run_id, ids, rows, gt_all, fetch, sb_model)
    except BaseException as ex:
        store.finish_run(run_id, "stopped" if isinstance(ex, Stopped) else "failed", {"error": str(ex)[:500]})
        raise
    store.finish_run(run_id, "done", {"counts": out["counts"], "thresholds": out["thresholds"]})
    return out


def _screen(ctx, run_id, ids, rows, gt_all, fetch, sb_model) -> dict:
    store, concept = ctx.store, ctx.concept
    warnings: list[str] = []
    deferred: dict[str, dict] = {}      # vid -> info for videos that stay 'discovered'
    unavailable: dict[str, dict] = {}
    yt = YouTube(ctx, run_id) if fetch else None

    # 1) metadata (+ subtitles), small and budgeted
    if fetch and ids:
        errs, skipped, halt = _parallel(yt.fetch_metadata, ids, yt.workers)
        if halt == "stopped":
            raise Stopped("screening stopped during the metadata fetch")
        if halt:
            warnings.append(f"metadata fetch halted ({halt}); {len(skipped)} videos deferred")
        for v in skipped:
            deferred[v] = {"reason": "not fetched"}
        for v, err in errs.items():
            if err:
                n = int((rows.get(v) or {}).get("info", {}).get("screen_attempts", 0)) + 1
                (unavailable if n >= MAX_ATTEMPTS else deferred)[v] = {"screen_attempts": n, "screen_error": err}
    elif not fetch:   # no network: the search title alone never decides a video, a later fetching run does
        missing = [v for v in ids if not info_json(ctx, v).exists()]
        for v in missing:
            deferred[v] = {"reason": "no local metadata"}
        if missing:
            warnings.append(f"{len(missing)} videos have no local metadata: deferred (screen without --no-fetch)")
    cand = [v for v in ids if v not in deferred and v not in unavailable]

    # 2) text screen: candidates + GT videos with local metadata (for calibration)
    gt_pos = {v: positive_seconds(ctx, v) >= MIN_POSITIVE_S for v in sorted(gt_all) if info_json(ctx, v).exists()}
    pos = [v for v, y in gt_pos.items() if y]
    text = screen_text(ctx, cand + list(gt_pos)) if (cand or gt_pos) else {}
    thr = {"text": TEXT_THR, "kw": None, "sb": None, "gt_videos": len(gt_pos), "gt_positive": len(pos)}
    p10 = _p10([text[v]["llm"] for v in pos if text[v]["llm"] is not None])
    if p10 is not None:
        thr["text"] = round(min(TEXT_THR, p10), 4)
    thr["kw"] = _p10([text[v]["kw"] for v in pos])
    if cand and all(text[v]["llm"] is None for v in cand):
        warnings.append(f"LLM {ctx.llm_model} gave no answers: text screen fell back to keywords"
                        + ("" if thr["kw"] is not None else " (no GT to calibrate them: nothing rejected on text)"))

    # 3) storyboards for text survivors (and videos the text could not judge)
    sb_cand = [v for v in cand if _text_verdict(text[v], thr) is not False]
    sb_err: dict[str, str | None] = {}
    if fetch and sb_cand:
        sb_err, skipped, halt = _parallel(yt.fetch_storyboard, sb_cand, yt.workers)
        if halt == "stopped":
            raise Stopped("screening stopped during the storyboard fetch")
        if halt:
            warnings.append(f"storyboard fetch halted ({halt}); {len(skipped)} videos deferred")
        for v in skipped:
            deferred[v] = {"reason": "storyboard not fetched"}
    sb_ids = [v for v in sb_cand if v not in deferred]
    gt_sb = [v for v in gt_pos if find_mhtml(ctx, v)]
    sb = screen_storyboards(ctx, sb_ids + gt_sb, sb_model) if sb_ids else {}
    tiled = [v for v in sb_ids if sb[v]["n_tiles"]]
    if tiled and all(sb[v].get("error") for v in tiled):
        warnings.append(f"storyboard model {sb_model} failed: storyboards neither rejected nor ranked")
    s10 = _p10([sb[v]["score"] for v in pos if v in sb and sb[v]["score"] is not None])
    thr["sb"] = None if s10 is None else round(s10, 4)

    # 4) decisions; screen_score = mean(text p (or keyword score), storyboard score rank-normalised in this run)
    allsb = np.array([x["score"] for x in sb.values() if x.get("score") is not None], dtype=float)

    def sb_norm(s):
        if s is None or not len(allsb):
            return None
        if len(allsb) == 1:
            return 0.5
        return float(((allsb < s).sum() + 0.5 * ((allsb == s).sum() - 1)) / (len(allsb) - 1))

    decisions: dict[str, dict] = {}
    for v in ids:
        if v in unavailable or v in deferred:
            info = {**(unavailable.get(v) or deferred[v]), "decision": "unavailable" if v in unavailable else "deferred",
                    "screen_run": run_id}
        else:
            t, s = text[v], sb.get(v) or {}
            comp = [t["llm"] if t["llm"] is not None else t["kw"]]
            if sb_norm(s.get("score")) is not None:
                comp.append(sb_norm(s.get("score")))
            info = {"text": t["llm"], "kw": t["kw"], "sb": s.get("score"), "sb_tiles": s.get("n_tiles", 0),
                    "decision": _decide(t, s, thr), "screen_score": round(float(np.mean(comp)), 4), "screen_run": run_id}
            if sb_err.get(v) or s.get("error"):
                info["sb_error"] = sb_err.get(v) or s.get("error")
        decisions[v] = info
        store.set_concept_video(concept, v, STATUS[info["decision"]], info=info)

    counts = dict(Counter(d["decision"] for d in decisions.values()))
    gt_labels = dict(gt_pos)
    report = {"run_id": run_id, "concept": concept, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "thresholds": thr,
              "counts": counts, "warnings": warnings, "bytes": store.net_bytes(run_id=run_id),
              "gt": {"videos": len(gt_pos), "positive": len(pos),
                     "text_auc": _auc({v: text[v]["llm"] for v in gt_pos}, gt_labels),
                     "kw_auc": _auc({v: text[v]["kw"] for v in gt_pos}, gt_labels),
                     "sb_auc": _auc({v: sb[v]["score"] for v in gt_pos if v in sb}, gt_labels)},
              "decisions": decisions}
    path = ctx.paths.reports / f"screen-{time.strftime('%Y%m%d-%H%M%S')}.json"
    if path.exists():
        path = path.with_name(f"{path.stem}-{run_id[-4:]}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, sort_keys=True))
    store.log(concept, "screen", {"run_id": run_id, "counts": counts, "thresholds": thr, "report": str(path)})
    return {"run_id": run_id, "thresholds": thr, "decisions": decisions, "counts": counts, "report": str(path),
            "warnings": warnings}
