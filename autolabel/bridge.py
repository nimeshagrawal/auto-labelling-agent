"""Bridge: the engine operations the agents drive, as plain functions (autolabel.service serves them over HTTP).

Why a module of its own: the agents (agents/, LangGraph) run in a container without torch or numpy and reach the
engine only over HTTP (docs/ENGINE_API.md). The work lives here, free of HTTP, so every endpoint is testable with a
tmp data dir and fakes, and autolabel.service stays a thin layer (routing, auth, the job queue, the GPU lock).

The flow the labeling agent follows:
  estimate(videos)            NetBudget size of what an ingest would download (writes nothing)
  ingest_rows(rows)           register the scraper's approved CSV rows, download that batch (NetBudget), splits
  label(video_ids)            run_loop on that batch: label -> QC routing -> review files (waits for humans)
  review_window_list / submit_review   show the doubtful windows, import verdicts, resume the loop
  run_labels(run_id)          the final per-video labels (review verdicts over QC decisions)
  infer_url(url)              one video with the current pipeline, no QC

Errors: ValueError = bad input (400), NotFound (404), Conflict (409: e.g. a round waits for review of another
run), Busy (503: the GPU is held by a job or a CLI loop).
"""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import re
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from autolabel.config import CONCEPTS_DIR
from autolabel.resources import Stopped
from autolabel.schema import BACKGROUND, UNSURE

log = logging.getLogger(__name__)

APPROVED = "approved"          # scraper review_status that may be downloaded (a missing status counts as approved)
ESTIMATE_RUN = "(estimate)"    # NetBudget run id that owns no ledger rows: estimates never write the store
INFER_KIND = "infer"           # run kind of /infer: not a "label" run, so QC, review and datasets never see it
VIA = "yt_scraper"
NAME = re.compile(r"[a-z][a-z0-9_]*")
YT_ID = re.compile(r"[A-Za-z0-9_-]{11}")
YT_URL = re.compile(r"(?:[?&]v=|youtu\.be/|/shorts/|/embed/|/live/|/v/)([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])")
REVIEW_FIELDS = ["task_id", "video_id", "t0", "t1", "verdict", "reviewer"]
LEAK_REASON = "its channel has test GT videos: labelling it would leak the test split into training"


class NotFound(LookupError):
    """Unknown concept, run or job (HTTP 404)."""


class Conflict(RuntimeError):
    """The request clashes with the loop's state, e.g. a round waits for review of another run (HTTP 409)."""


class Busy(RuntimeError):
    """GPU1 is held by a job or another loop (HTTP 503)."""


# ---- concepts ---------------------------------------------------------------------------------------------------
def load_ctx(concept: str):
    """Ctx for a concept of configs/concepts/ (NotFound if there is no such spec)."""
    from autolabel.context import Ctx

    if not isinstance(concept, str) or not NAME.fullmatch(concept):
        raise ValueError(f"concept must be a snake_case name, got {concept!r}")
    if not (CONCEPTS_DIR / f"{concept}.yaml").is_file():
        raise NotFound(f"unknown concept {concept!r}: no configs/concepts/{concept}.yaml")
    return Ctx.load(concept)


def concept_info(name: str, spec) -> dict:
    return {"name": name, "label_type": spec.label_type, "positive_label": spec.positive_label,
            "labels": list(spec.labels), "definition": spec.description, "question": spec.question,
            "window_s": spec.window_s, "fps": spec.fps}


def list_concepts() -> list[dict]:
    """Every valid spec in configs/concepts/ (an invalid one is logged and left out)."""
    from autolabel.spec import load_spec

    out = []
    for p in sorted(CONCEPTS_DIR.glob("*.yaml")):
        try:
            out.append(concept_info(p.stem, load_spec(str(p))))
        except Exception as e:  # noqa: BLE001 - one broken spec must not hide the others
            log.warning("concept spec %s is invalid: %s", p, e)
    return out


def is_box(ctx) -> bool:
    return ctx.spec.label_type in ("bbox_track", "mask")


def current_pipeline_info(ctx) -> dict | None:
    from autolabel.orchestrator.bakeoff import current_pipeline

    p = current_pipeline(ctx)
    return None if p is None else {"id": p.id, "models": p.models(), "label_type": p.label_type}


def _pipeline_id(ctx) -> str | None:
    p = current_pipeline_info(ctx)
    return p["id"] if p else None


def concept_status(ctx) -> dict:
    """Current pipeline, selection mode (zero_shot / few_shot, None before the first selection), loop round, latest
    re-rank, feedback memory and split sizes (read-only)."""
    from autolabel.memory.store import memory_path
    from autolabel.orchestrator import agent

    loop = agent.loop_state(ctx) or {}
    run_id = loop.get("label_run")
    pending = review_summary(ctx, run_id)["pending"] if run_id and ctx.store.run(run_id) else None
    memory = None
    if memory_path(ctx).exists():   # never create the memory file just to report on it
        try:
            from autolabel.memory.fewshot import memory_stats

            memory = memory_stats(ctx)
        except Exception as e:  # noqa: BLE001 - status is informational
            memory = {"error": f"{type(e).__name__}: {e}"}
    from autolabel.orchestrator.selection import selection_mode

    return {"pipeline": current_pipeline_info(ctx),
            "selection": ctx.store.get_state(ctx.concept, "selection"),
            "selection_mode": selection_mode(ctx), "spec_selection_mode": ctx.spec.selection.mode,
            "loop": {"round": loop.get("round"), "status": loop.get("status"), "label_run": run_id,
                     "pending": pending, "videos": loop.get("videos")} if loop else None,
            "ranking": latest_ranking(ctx), "memory": memory,
            "videos": dict(Counter(ctx.store.splits(ctx.concept).values()))}


def concept_progress(ctx, max_runs: int = 20) -> dict:
    """Counts for a progress view (read-only, one query per table): videos per sourcing status / origin / split,
    and per label run (newest first) the windows labelled, positives, QC routing and review answers."""
    st, c, pos = ctx.store, ctx.concept, ctx.spec.positive_label
    group = lambda sql: {k if k is not None else "none": n for k, n in
                         ((r["k"], r["n"]) for r in st.q(sql, (c,)))}
    videos = {"total": sum(group("SELECT status k, COUNT(*) n FROM concept_videos WHERE concept=? GROUP BY status").values()),
              "by_status": group("SELECT status k, COUNT(*) n FROM concept_videos WHERE concept=? GROUP BY status"),
              "by_origin": group("SELECT origin k, COUNT(*) n FROM concept_videos WHERE concept=? GROUP BY origin"),
              "by_split": group("SELECT split k, COUNT(*) n FROM splits WHERE concept=? GROUP BY split")}
    agg = {r["run_id"]: r for r in st.q(
        "SELECT run_id, COUNT(*) windows, COUNT(DISTINCT video_id) videos, SUM(label=?) positive, "
        "SUM(qc_status='review') review, SUM(qc_status='reviewed') reviewed FROM predictions "
        "WHERE concept=? GROUP BY run_id", (pos, c))}
    by_qc: dict[str, dict] = {}
    for r in st.q("SELECT run_id, qc_status k, COUNT(*) n FROM predictions WHERE concept=? GROUP BY run_id, qc_status", (c,)):
        by_qc.setdefault(r["run_id"], {})[r["k"] or "none"] = r["n"]
    answered = {r["run_id"]: r["n"] for r in st.q(
        "SELECT r.run_id, COUNT(DISTINCT r.prediction_id) n FROM reviews r JOIN predictions p ON p.id = r.prediction_id "
        "WHERE p.concept=? GROUP BY r.run_id", (c,))}
    runs = st.q("SELECT run_id, status, started_at, finished_at FROM runs WHERE concept=? AND kind='label' "
                "ORDER BY started_at DESC, rowid DESC", (c,))
    out_runs = []
    for r in runs[:max_runs]:
        a = agg.get(r["run_id"]) or {}
        out_runs.append({**r, "videos": a.get("videos", 0), "windows": a.get("windows", 0),
                         "positive_windows": a.get("positive") or 0, "review_pending": a.get("review") or 0,
                         "review_answered": answered.get(r["run_id"], 0), "by_qc": by_qc.get(r["run_id"], {})})
    labelled = st.q("SELECT COUNT(DISTINCT p.video_id) n FROM predictions p JOIN runs r ON r.run_id = p.run_id "
                    "WHERE p.concept=? AND r.kind='label'", (c,))[0]["n"]
    return {"concept": c, "positive_label": pos, "label_type": ctx.spec.label_type, "videos": videos,
            "labelled_videos": labelled, "label_runs_total": len(runs), "label_runs": out_runs}


def latest_ranking(ctx) -> dict | None:
    from autolabel.orchestrator.ranker import ranking_history

    hist = ranking_history(ctx)
    if not hist:
        return None
    h = hist[-1]
    return {**{k: h.get(k) for k in ("run_id", "created_at", "metric", "current_before", "current_after",
                                     "switched")},
            "reasons": (h.get("decision") or {}).get("reasons"),
            "top": [{k: r.get(k) for k in ("id", "value", "support")} for r in (h.get("ranking") or [])[:5]]}


# ---- media + rows -------------------------------------------------------------------------------------------------
def youtube_id(text: str) -> str | None:
    """The 11-character YouTube id of a watch / youtu.be / shorts / embed URL, or a bare id; None otherwise."""
    s = str(text or "").strip()
    if YT_ID.fullmatch(s):
        return s
    m = YT_URL.search(s)
    return m.group(1) if m else None


def local_file(ctx, vid: str) -> Path | None:
    """The video's local mp4 (the store's path, else data/media/<id>/<id>.mp4), or None."""
    from autolabel.sourcing.youtube import video_file

    p = (ctx.store.get_video(vid) or {}).get("path")
    for c in (p, video_file(ctx, vid)):
        if c and str(c).endswith(".mp4") and Path(c).is_file() and Path(c).stat().st_size > 0:
            return Path(c)
    return None


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None   # NaN -> None


def _row_id(row: dict) -> str | None:
    return youtube_id(row.get("video_id") or "") or youtube_id(row.get("url") or "")


def _ids(video_ids) -> list[str] | None:
    if video_ids is None:
        return None
    if isinstance(video_ids, str):
        video_ids = video_ids.split(",")
    out = [str(v).strip() for v in video_ids if str(v).strip()]
    if not out:
        raise ValueError("video_ids is empty: give at least one id, or null for the whole pool")
    return list(dict.fromkeys(out))


# ---- estimate + ingest --------------------------------------------------------------------------------------------
def _approved(row: dict) -> bool:
    """A scraper row may be downloaded: review_status 'approved' (any case, spaces stripped), blank or missing."""
    return (str(row.get("review_status") or "").strip().lower() or APPROVED) == APPROVED


def estimate(ctx, videos: list[dict], approve_gb: float | None = None) -> dict:
    """What an ingest of `videos` ([{video_id, duration_s}] or scraper rows) would download, against the run cap
    (`approve_gb` or network.max_gb_per_run) and the fixed daily cap (an approval never lifts it on the service).
    Durations come from netbudget.known_duration, the lookup the download budgets with. A video with no duration
    anywhere needs a download all the same: it counts in `to_download` and is listed in `unknown_duration`, but
    is not in `est_gb` (ingest cannot budget it and leaves it out). Rows whose review_status is not approved are
    listed in `skipped`, as ingest skips them."""
    from autolabel.netbudget import NetBudget, known_duration

    seen, have, unknown, durs, skipped = [], [], [], [], []
    for v in videos:
        row = v if isinstance(v, dict) else {}
        vid = _row_id(row) if isinstance(v, dict) else youtube_id(v)
        if not vid:
            raise ValueError(f"no YouTube video id in {v!r}")
        if vid in seen or vid in skipped:
            continue
        if not _approved(row):
            skipped.append(vid)
            continue
        seen.append(vid)
        if local_file(ctx, vid):
            have.append(vid)
            continue
        d = known_duration(ctx, vid, row.get("duration_s"))
        if d:
            durs.append(d)
        else:
            unknown.append(vid)
    nb = NetBudget(ctx.store, ESTIMATE_RUN, ctx.cfg, approve_gb, lift_day_cap=False)
    plan = nb.plan(durs)
    est = sum(nb.estimate_video(d) for d in durs)
    day_used = ctx.store.net_bytes(since_hours=24)
    run_fits, day_fits = est <= nb.cap, day_used + est <= nb.day_cap
    gb = lambda b: round(b / 2**30, 4)   # noqa: E731
    return {"videos": len(seen), "to_download": len(durs) + len(unknown), "already_downloaded": len(have),
            "minutes": round(plan["minutes"], 2), "est_gb": gb(est), "cap_gb": gb(nb.cap),
            "day_used_gb": gb(day_used), "day_cap_gb": gb(nb.day_cap), "day_left_gb": gb(max(0, nb.day_cap - day_used)),
            "run_fits": run_fits, "day_fits": day_fits, "fits": run_fits and day_fits,
            "blocked_by": [k for k, ok in (("run_cap", run_fits), ("day_cap", day_fits)) if not ok],
            "unknown_duration": unknown, "skipped": skipped}


def _register_row(ctx, vid: str, row: dict, gt: set[str]) -> None:
    """Video row + concept membership for one approved scraper row. Never overwrites a known channel or path, and
    never moves a downloaded, labelled or GT video back to 'screened_in'."""
    from autolabel.sourcing.local import PRE_DOWNLOAD
    from autolabel.sourcing.youtube import watch_url

    store, concept = ctx.store, ctx.concept
    cur = store.get_video(vid) or {}
    conf = _num(row.get("confidence"))
    meta = {"channel": row.get("channel"), "query": row.get("query"), "scraper_confidence": conf,
            "reason": row.get("reason"), "view_count": _num(row.get("view_count")), "via": VIA}
    fields: dict = {"meta": {k: v for k, v in meta.items() if v not in (None, "")}}
    for key, val in (("source", "youtube"), ("uri", row.get("url") or watch_url(vid)), ("title", row.get("title")),
                     ("channel_id", (row.get("channel_id") or "").strip()), ("duration", _num(row.get("duration_s")))):
        if val and not cur.get(key):
            fields[key] = val
    store.upsert_video(vid, **fields)
    if vid in gt:
        return
    info = {"screen_score": conf, "via": VIA}
    cv = store.q("SELECT origin, status FROM concept_videos WHERE concept=? AND video_id=?", (concept, vid))
    if not cv:
        store.add_concept_video(concept, vid, origin="sourced", status="screened_in", info=info)
    elif cv[0]["origin"] != "gt" and cv[0]["status"] in PRE_DOWNLOAD:
        store.set_concept_video(concept, vid, "screened_in", info=info)


def ingest_rows(ctx, rows: list[dict], approve_gb: float | None = None) -> dict:
    """Register the approved rows of a yt_scraper CSV, download that batch whole at 360p (fetch_accepted: NetBudget,
    network.max_workers, STOP aware), then assign splits. `video_ids` = the batch's videos now on disk in the pool
    split, i.e. what /jobs/label takes next; batch videos that are seed/test GT are listed under `gt`, pool videos
    whose channel has test GT under `leaked` (never labelled: test leakage). `approve_gb` raises the run cap only;
    the daily cap stays network.max_gb_per_day. Busy when another download run (CLI fetch, /infer) holds the
    network lock: the rows are registered, nothing is downloaded."""
    from autolabel.datasets.splits import assign_splits, leaked_videos
    from autolabel.netbudget import NetBusy
    from autolabel.sourcing.youtube import fetch_accepted

    store, concept = ctx.store, ctx.concept
    gt = set(store.gt_videos(concept)) | {r["video_id"] for r in store.concept_videos(concept, origin="gt")}
    batch, skipped, failed = [], [], []
    for row in rows:
        ctx.check_stop()
        if not isinstance(row, dict):
            raise ValueError(f"every row must be an object (a scraper CSV row), got {type(row).__name__}")
        vid = _row_id(row)
        if not vid:
            failed.append({"video_id": str(row.get("video_id") or row.get("url") or ""),
                           "error": "no YouTube video id in video_id or url"})
            continue
        if not _approved(row):
            skipped.append(vid)
            continue
        if vid not in batch:
            _register_row(ctx, vid, row, gt)
            batch.append(vid)
    if approve_gb is not None:   # raising the cap is an explicit decision: keep it in the audit log
        store.log(concept, "net_approval", {"approve_gb": approve_gb, "for": "ingest", "videos": len(batch)})
    before = {v for v in batch if local_file(ctx, v)}
    halt, reason, fetch = None, None, {}
    if batch:
        try:
            fetch = fetch_accepted(ctx, approve_gb=approve_gb, video_ids=batch, lift_day_cap=False)
            halt, reason = fetch.get("halt"), fetch.get("reason") or None
        except Stopped as e:
            halt, reason = "stopped", str(e)
        except NetBusy as e:
            raise Busy(f"{e}. The {len(batch)} approved row(s) are registered; submit the ingest again then") from None
    failed += [f for f in fetch.get("failed") or [] if f.get("video_id") in batch]
    on_disk = [v for v in batch if local_file(ctx, v)]
    bad = {f["video_id"] for f in failed}
    no_dur = [v for v in fetch.get("no_duration") or [] if v in batch and v not in on_disk]
    skipped += [v for v in batch if v not in on_disk and v not in bad and v not in no_dur]
    splits = assign_splits(ctx)
    split = store.splits(concept)
    leaked = leaked_videos(ctx, split)
    out = {"registered": len(batch), "downloaded": [v for v in on_disk if v not in before],
           "already": [v for v in on_disk if v in before], "failed": failed, "skipped": skipped,
           "no_duration": no_dur, "halt": halt, "reason": reason, "splits": splits,
           "video_ids": [v for v in on_disk if split.get(v) == "pool" and v not in leaked],
           "gt": [v for v in on_disk if split.get(v) in ("seed", "test")],
           "leaked": [{"video_id": v, "channel": leaked[v], "reason": LEAK_REASON} for v in on_disk if v in leaked],
           "fetch_run": fetch.get("run_id"), "gb": fetch.get("gb")}
    store.log(concept, "ingest", {k: (len(v) if isinstance(v, list) else v) for k, v in out.items() if k != "splits"})
    return out


# ---- label + review ----------------------------------------------------------------------------------------------
def label_problems(ctx, vids: list[str]) -> dict[str, str]:
    """Why each of `vids` cannot be labelled ({} = all fine). A video is labelled only when it is in the pool split
    (or is a downloaded sourced video without a split yet, which the loop's splits step puts in the pool), its
    channel has no test GT (assign_splits' leaked_channels) and its file is on disk. Read-only."""
    from autolabel.datasets.splits import leaked_videos, sourced_videos

    store, concept = ctx.store, ctx.concept
    split = dict(store.splits(concept))
    gt = set(store.gt_videos(concept, "gt"))
    for v in set(sourced_videos(ctx)) - gt:
        split.setdefault(v, "pool")   # what assign_splits will do with it
    leaked = leaked_videos(ctx, split)
    cv = {r["video_id"]: r for r in store.concept_videos(concept)}
    out = {}
    for v in vids:
        sp, status = split.get(v), (cv.get(v) or {}).get("status")
        if v not in cv and sp is None:
            out[v] = "not a video of this concept"
        elif sp != "pool":
            out[v] = f"split {sp or 'none'}, status {status}" + (" (frozen GT)" if sp in ("seed", "test") else "")
        elif v in leaked:
            out[v] = f"pool, but its channel {leaked[v]} has test GT videos (test leakage)"
        elif not local_file(ctx, v):
            out[v] = f"pool, status {status}, but no video file on disk"
    return out


def check_label(ctx, video_ids=None) -> list[str] | None:
    """The batch to label (None = the whole pool). ValueError (nothing is saved in the round) unless every id is a
    pool video with its file on disk and no test-channel leak; Conflict if the open round already labelled other
    videos (e.g. it waits for review of another batch)."""
    from autolabel.orchestrator import agent

    vids = _ids(video_ids)
    if vids is not None:
        bad = label_problems(ctx, vids)
        if bad:
            raise ValueError(f"{len(bad)} of {len(vids)} video(s) cannot be labelled, nothing was started: "
                             + "; ".join(f"{v}: {why}" for v, why in list(bad.items())[:30])
                             + ". Only pool videos with their file on disk are labelled: ingest them first "
                               "(POST /jobs/ingest) and label the ingest result's video_ids")
        try:
            agent.check_batch(agent.loop_state(ctx), vids)
        except agent.RoundConflict as e:
            raise Conflict(str(e)) from None
    return vids


def label(ctx, video_ids=None, simulate_review: bool = False) -> dict:
    """run_loop on a batch (None = the whole pool; label-only unless runtime.yaml says otherwise). Usually returns
    status waiting_for_review with the review files; adds the review summary and the current pipeline id."""
    from autolabel.orchestrator import agent

    vids = check_label(ctx, video_ids)
    try:
        res = agent.run_loop(ctx, simulate_review=simulate_review, videos=vids)
    except agent.RoundConflict as e:   # the round changed between the check and the lock
        raise Conflict(str(e)) from None
    except RuntimeError as e:
        if "already running" in str(e):
            raise Busy(str(e)) from None
        raise
    run_id = res.get("label_run")
    res["review"] = review_summary(ctx, run_id) if run_id and ctx.store.run(run_id) else None
    res["pipeline"] = _pipeline_id(ctx)
    res["selection"] = ctx.store.get_state(ctx.concept, "selection")
    return res


def label_run(ctx, run_id: str) -> dict:
    """A label run of this concept (NotFound otherwise)."""
    run = ctx.store.run(run_id)
    if run is None or run["concept"] != ctx.concept or run["kind"] != "label":
        raise NotFound(f"no label run {run_id!r} for concept {ctx.concept}")
    return run


def review_summary(ctx, run_id: str) -> dict:
    """Windows still waiting for a verdict, windows answered, and the QC reasons of the routed windows."""
    from autolabel.qc.router import REVIEW, REVIEWED

    if is_box(ctx):
        from autolabel.boxes.review import review_status

        rs = review_status(ctx, run_id)
        return {"pending": rs.get("pending"), "answered": rs.get("answered"), "by_reason": {}, "boxes": True}
    preds = ctx.store.predictions(run_id)
    answered = {r["id"] for r in ctx.store.reviews(run_id)}
    return {"pending": sum(p["qc_status"] == REVIEW and p["id"] not in answered for p in preds),
            "answered": len(answered),
            "by_reason": dict(Counter(p["qc_reason"] or "none" for p in preds if p["qc_status"] in (REVIEW, REVIEWED))),
            "by_status": dict(Counter(p["qc_status"] for p in preds))}


def _window_concept(ctx, what: str) -> None:
    if is_box(ctx):
        raise ValueError(f"{what} supports window concepts (label_type temporal_segment); {ctx.concept} is "
                         f"{ctx.spec.label_type}: use the box review files (`autolabel boxes review-export`)")


def review_window_list(ctx, run_id: str, limit: int = 50) -> dict:
    """The windows routed to review (unanswered first) with the consolidated verdict of the answered ones."""
    from autolabel.feedback.loop import consolidated_windows
    from autolabel.orchestrator.agent import review_paths
    from autolabel.qc.router import REVIEW, REVIEWED

    label_run(ctx, run_id)
    if is_box(ctx):
        return review_box_list(ctx, run_id, limit)
    verdict = {w["id"]: w["verdict"] for w in consolidated_windows(ctx, run_id)}
    answered = {r["id"] for r in ctx.store.reviews(run_id)}
    paths = {}  # video_id -> the video file on the engine host (an annotation tool can upload it from there)
    wins = [{"task_id": p["id"], "video_id": p["video_id"], "t0": p["t0"], "t1": p["t1"],
             "score": None if p["score"] is None else round(p["score"], 4), "model_label": p["label"],
             "reason": p["qc_reason"], "verdict": verdict.get(p["id"]), "answered": p["id"] in answered,
             "video_path": paths.setdefault(p["video_id"], (ctx.store.get_video(p["video_id"]) or {}).get("path"))}
            for p in ctx.store.predictions(run_id) if p["qc_status"] in (REVIEW, REVIEWED)]
    wins.sort(key=lambda w: w["answered"])   # stable: pending first, each part in (video, t0) order
    paths = review_paths(ctx, run_id)
    return {"run_id": run_id, "pending": sum(not w["answered"] for w in wins), "answered": len(answered),
            "csv": str(paths["csv"]) if paths["csv"].exists() else None,
            "labelstudio": str(paths["labelstudio"]) if paths["labelstudio"].exists() else None,
            "total": len(wins), "windows": wins[:max(0, int(limit))]}


def _box_lines(ctx, run_id: str) -> list[dict]:
    """The run's exported box review lines (boxes.review.export_run; exported now when the file is missing)."""
    from autolabel.boxes.review import export_key, export_run
    from autolabel.orchestrator.agent import review_paths

    path = (ctx.store.get_state(ctx.concept, export_key(run_id)) or {}).get("path")
    if not path or not Path(path).exists():
        path = export_run(ctx, run_id, review_paths(ctx, run_id)["boxes"])["path"]
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def _box_key(video_id, frame, box) -> tuple:
    return str(video_id), int(frame), tuple(round(float(v), 1) for v in box or ())


def review_box_list(ctx, run_id: str, limit: int = 50) -> dict:
    """Box / mask concepts: the windows routed to review and, per video, the keyframes with the boxes to check
    ({frame, t, W, H, boxes: [{label, box, score}]}, unanswered boxes only), for a review tool that shows and edits
    them. A box is answered once a verdict for it (same video, frame and pred_box) was imported."""
    from autolabel.boxes.gt import box_reviews
    from autolabel.boxes.spec import box_spec
    from autolabel.qc.router import REVIEW, REVIEWED

    lines = _box_lines(ctx, run_id)
    done = {_box_key(r["video_id"], r["frame"], r["pred_box"]) for r in box_reviews(ctx, run_id=run_id)
            if r["verdict"] != "missed"}
    keyframes: dict[str, dict[int, dict]] = {}
    left: Counter = Counter()
    for d in lines:
        if _box_key(d["video_id"], d["frame"], d["pred_box"]) in done:
            continue
        k = keyframes.setdefault(d["video_id"], {}).setdefault(int(d["frame"]), {
            "frame": int(d["frame"]), "t": d["t"], "W": d.get("W"), "H": d.get("H"), "boxes": []})
        k["boxes"].append({"label": d["label"], "box": d["pred_box"], "score": d.get("score")})
        left[d["video_id"]] += 1
    paths = {}
    wins = []
    for p in ctx.store.predictions(run_id):
        if p["qc_status"] not in (REVIEW, REVIEWED):
            continue
        n = sum(len(k["boxes"]) for f, k in keyframes.get(p["video_id"], {}).items() if p["t0"] <= k["t"] < p["t1"])
        wins.append({"task_id": p["id"], "video_id": p["video_id"], "t0": p["t0"], "t1": p["t1"],
                     "score": None if p["score"] is None else round(p["score"], 4), "model_label": "",
                     "reason": p["qc_reason"], "boxes_pending": n, "answered": n == 0,
                     "video_path": paths.setdefault(p["video_id"], (ctx.store.get_video(p["video_id"]) or {}).get("path"))})
    wins.sort(key=lambda w: w["answered"])
    pending = sum(left.values())
    return {"run_id": run_id, "boxes": True, "classes": list(box_spec(ctx).classes), "pending": pending,
            "answered": len(lines) - pending,
            "total": len(wins), "windows": wins[:max(0, int(limit))],
            "keyframes": {v: sorted(fr.values(), key=lambda k: k["frame"]) for v, fr in keyframes.items()}}


def review_csv_text(ctx, run_id: str) -> str:
    """The run's unanswered review windows as a qc.reviewfile CSV (what export_csv writes), built without writing."""
    from autolabel.media.video import clip_path
    from autolabel.qc.reviewfile import COLUMNS
    from autolabel.qc.router import REVIEW

    label_run(ctx, run_id)
    _window_concept(ctx, "the review CSV")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS)
    w.writeheader()
    allowed = "|".join(ctx.spec.labels)
    for p in ctx.store.predictions(run_id, qc_status=REVIEW):
        wid = int(round(p["t0"] / ctx.window_s))
        w.writerow({"task_id": p["id"], "video_id": p["video_id"], "t0": p["t0"], "t1": p["t1"],
                    "score": "" if p["score"] is None else round(p["score"], 4), "model_label": p["label"] or "",
                    "reason": p["qc_reason"] or "", "clip": str(clip_path(ctx.clips_dir(p["video_id"]), wid)),
                    "allowed_labels": allowed, "verdict": "", "reviewer": ""})
    return buf.getvalue()


def _csv_rows(text: str) -> list[tuple[int, dict]]:
    from autolabel.qc.reviewfile import read_rows

    with tempfile.TemporaryDirectory() as d:   # read_rows takes a path (and handles BOM / ';' / tab exports)
        p = Path(d) / "review.csv"
        p.write_text(text, encoding="utf-8")
        fields, rows = read_rows(p)
    missing = sorted({"task_id", "verdict"} - set(fields))
    if missing:
        raise ValueError(f"csv_text: missing column(s) {', '.join(missing)}")
    return rows


def _task_id(tid) -> int | None:
    """A window id from a verdict key / CSV cell: an integer ("12", also "12.0" from spreadsheets); None for
    anything else ("1.5", "inf", "nan", "x")."""
    try:
        f = float(str(tid).strip())
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(f) or not f.is_integer():
        return None
    return int(f)


def check_review(ctx, run_id: str, verdicts: dict | None = None, csv_text: str | None = None,
                 reviewer: str = "agent", accept_partial: bool = False, box_lines: list | None = None) -> list[dict]:
    """Validated review rows for import (nothing is written). ValueError lists every bad task id or verdict;
    Conflict when `run_id` is not the label run of the concept's open round. With `accept_partial`, no new verdict
    at all (verdicts / csv_text empty or both null) is fine once the run has an imported verdict: [] = continue
    with the answers so far. Verdicts follow qc.reviewfile.parse_verdict: `other:<name>` is background with the
    named look-alike kept in the row's `lookalike` (None otherwise)."""
    from autolabel.orchestrator import agent
    from autolabel.qc.reviewfile import parse_verdict

    label_run(ctx, run_id)
    if is_box(ctx):
        return _check_box_review(ctx, run_id, box_lines, reviewer, accept_partial)
    if box_lines is not None:
        raise ValueError(f"box_lines are for box / mask concepts; {ctx.concept} is {ctx.spec.label_type}: send "
                         "verdicts or csv_text")
    if verdicts is not None and csv_text is not None or (verdicts is None and csv_text is None
                                                          and not accept_partial):
        raise ValueError("give exactly one of verdicts ({task_id: label}) or csv_text (with accept_partial: true, "
                         "neither continues with the verdicts imported so far)")
    loop = agent.loop_state(ctx) or {}
    if loop.get("label_run") != run_id:
        raise Conflict(f"run {run_id} is not the label run of {ctx.concept}'s current round "
                       f"({loop.get('label_run') or 'none'}, round {loop.get('round')}): its verdicts would not "
                       "be fed back")
    reviewer = str(reviewer or "agent").strip() or "agent"
    preds = {p["id"]: p for p in ctx.store.predictions(run_id)}
    raw = ([(f"task_id {k}", str(k), v, reviewer) for k, v in verdicts.items()] if verdicts is not None else
           [(f"line {n}", r.get("task_id", ""), r.get("verdict", ""), r.get("reviewer") or reviewer)
            for n, r in _csv_rows(csv_text) if r.get("verdict")] if csv_text is not None else [])
    rows, bad = [], []
    for where, tid, v, who in raw:
        pid = _task_id(tid)
        if pid is None:
            bad.append(f"{where}: task_id {tid!r} is not an integer window id")
            continue
        parsed = parse_verdict(ctx.spec, v)
        if pid not in preds:
            bad.append(f"{where}: task_id {pid} is not a window of run {run_id}")
        elif parsed is None:
            bad.append(f"{where}: verdict {v!r} is not an allowed label")
        else:
            p = preds[pid]
            rows.append({"task_id": pid, "video_id": p["video_id"], "t0": p["t0"], "t1": p["t1"], "verdict": parsed[0],
                         "lookalike": parsed[1], "reviewer": who})
    if bad:
        raise ValueError(f"{len(bad)} invalid verdict(s), nothing imported. Allowed: {', '.join(ctx.spec.labels)} "
                         "(or yes/no, or other:<look_alike> for background that is a named look-alike)\n  "
                         + "\n  ".join(bad[:50]))
    if not rows:
        if accept_partial and ctx.store.reviews(run_id):
            return []   # continue with the verdicts imported so far
        raise ValueError("no verdicts to import (every verdict is empty)" + (
            "; accept_partial without new verdicts needs at least one verdict imported for this run before"
            if accept_partial else ""))
    return rows


def _check_box_review(ctx, run_id: str, lines: list | None, reviewer: str, accept_partial: bool) -> list[dict]:
    """Box verdict lines (boxes.review format: accept / reject / correct + box / missed + box) validated for
    import; lines without a verdict are skipped. Same round and accept_partial rules as window verdicts."""
    from autolabel.boxes.gt import BoxGTError, parse_records
    from autolabel.boxes.review import review_status
    from autolabel.boxes.spec import box_spec
    from autolabel.orchestrator import agent

    loop = agent.loop_state(ctx) or {}
    if loop.get("label_run") != run_id:
        raise Conflict(f"run {run_id} is not the label run of {ctx.concept}'s current round "
                       f"({loop.get('label_run') or 'none'}, round {loop.get('round')}): its verdicts would not "
                       "be fed back")
    reviewer = str(reviewer or "agent").strip() or "agent"
    rows, bad = [], []
    for i, d in enumerate(lines or [], 1):
        if not isinstance(d, dict):
            bad.append(f"line {i}: not an object")
        elif d.get("verdict"):
            if d.get("run_id") and str(d["run_id"]) != run_id:
                bad.append(f"line {i}: for run {d['run_id']!r}, not {run_id!r}")
            rows.append({**d, "kind": "review", "run_id": run_id, "reviewer": d.get("reviewer") or reviewer})
    if not bad and rows:
        try:
            parse_records(list(enumerate(rows, 1)), list(box_spec(ctx).classes), ctx.fps, where="box_lines")
        except BoxGTError as e:
            bad.append(str(e))
    if bad:
        raise ValueError(f"{len(bad)} invalid box verdict line(s), nothing imported:\n  " + "\n  ".join(bad[:50]))
    if not rows:
        if accept_partial and review_status(ctx, run_id)["answered"]:
            return []
        raise ValueError("no box verdicts to import (send box_lines with verdict accept / reject / correct / missed)"
                         + ("; accept_partial without new verdicts needs at least one imported before"
                            if accept_partial else ""))
    return rows


def submit_review(ctx, run_id: str, verdicts: dict | None = None, csv_text: str | None = None,
                  reviewer: str = "agent", accept_partial: bool = False, box_lines: list | None = None) -> dict:
    """Import verdicts (dict or CSV text; box_lines for box / mask concepts) through qc.reviewfile.import_csv /
    boxes.review.import_review, then resume the loop: review -> feedback -> rerank -> report. A round that is
    already done only stores the verdicts (no new round starts)."""
    from autolabel.orchestrator import agent
    from autolabel.qc.reviewfile import import_csv, verdict_text, write_rows

    rows = check_review(ctx, run_id, verdicts, csv_text, reviewer, accept_partial, box_lines)
    n, path = 0, None
    if rows:   # none: accept_partial continues with the verdicts imported before
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(reviewer or "agent"))[:40] or "agent"
        stamp = time.strftime('%Y%m%d-%H%M%S')
        if is_box(ctx):
            from autolabel.boxes.review import import_review

            path = ctx.paths.qc / f"{run_id}-boxes-review-{safe}-{stamp}.jsonl"   # the audit trail
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            n = import_review(ctx, path, run_id=run_id, reviewer=reviewer)["reviews"]
        else:
            path = ctx.paths.qc / f"{run_id}-review-{safe}-{stamp}.csv"   # the audit trail
            write_rows(path, REVIEW_FIELDS, [{**r, "verdict": verdict_text(r["verdict"], r["lookalike"])}
                                             for r in rows])
            n = import_csv(ctx, run_id, path, reviewer=reviewer)
    loop = agent.loop_state(ctx) or {}
    extra = {"imported": n, "review_file": None if path is None else str(path)}
    if loop.get("status") == "done":
        res = {"status": "done", "round": loop.get("round"), "round_status": "done", "label_run": run_id,
               "steps": loop.get("steps"), "report": loop.get("report"), "resumed": False,
               "message": "the round was already done: the verdicts are stored and count in the next rerank"}
    else:
        try:
            res = {**agent.run_loop(ctx, accept_partial=accept_partial), "resumed": True}
        except RuntimeError as e:
            if "already running" in str(e):
                raise Busy(f"{n} verdict(s) imported, but the loop could not resume: {e}") from None
            raise
    rr = ((res.get("steps") or {}).get("rerank") or {})
    rerank = rr.get("result") if rr.get("status") == "done" else None
    res.update(extra, review=review_summary(ctx, run_id), pipeline=_pipeline_id(ctx),
               selection=ctx.store.get_state(ctx.concept, "selection"),
               rerank={k: (rerank or {}).get(k) for k in ("current_before", "current_after", "switched", "reasons")}
               if rerank else None)
    return res


# ---- final labels ------------------------------------------------------------------------------------------------
def _window_decisions(ctx, run_id: str) -> dict[str, list[dict]]:
    """Per video, its windows in time order with the final decision: label None = still waiting for a human."""
    from autolabel.feedback.loop import consolidated_windows
    from autolabel.qc.router import AUTO_NEG, AUTO_POS, KNOWN

    store, pos, w = ctx.store, ctx.spec.positive_label, ctx.window_s
    verdict = {x["id"]: x["verdict"] for x in consolidated_windows(ctx, run_id)}
    answered = {r["id"] for r in store.reviews(run_id)}
    by_vid: dict[str, list[dict]] = {}
    for p in store.predictions(run_id):
        by_vid.setdefault(p["video_id"], []).append(p)
    out: dict[str, list[dict]] = {}
    for vid, ps in by_vid.items():
        prior = None
        if any(p["qc_status"] == KNOWN for p in ps):   # judged in an earlier round: the review GT holds the verdict
            n = int(round(max(p["t1"] for p in ps) / w))
            prior = store.gt_window_labels(ctx.concept, vid, n, w, sources=("review",))
        wins = []
        for p in ps:
            s, lab, conf, src = p["score"], None, None, "auto"
            if p["id"] in verdict:
                lab, conf, src = verdict[p["id"]], 1.0, "review"
            elif p["id"] in answered:   # reviewed, but a tie or only 'unsure': no decision yet
                pass
            elif p["qc_status"] == KNOWN and prior is not None:
                i = int(round(p["t0"] / w))
                g = prior[i] if i < len(prior) else None
                if g not in (None, UNSURE):
                    lab, conf, src = g, 1.0, "review"
            elif p["qc_status"] == AUTO_POS and s is not None:
                lab, conf = pos, float(s)
            elif p["qc_status"] == AUTO_NEG and s is not None:
                lab, conf = BACKGROUND, 1.0 - float(s)
            wins.append({"t0": float(p["t0"]), "t1": float(p["t1"]), "label": lab, "confidence": conf,
                         "source": src, "p_pos": None if lab is None else
                         (float(s) if src == "auto" and s is not None else float(lab == pos))})
        out[vid] = wins
    return out


def merge_windows(wins: list[dict]) -> list[dict]:
    """Adjacent decided windows with the same label -> one segment. confidence = mean of its windows; `reviewed` =
    windows a human answered; source "review" only when every window was answered, else "auto"."""
    segs: list[dict] = []
    for x in wins:
        if x["label"] is None:
            continue
        last = segs[-1] if segs else None
        if last and last["label"] == x["label"] and abs(last["t1"] - x["t0"]) < 1e-6:
            last["t1"] = x["t1"]
            last["_w"].append(x)
        else:
            segs.append({"t0": x["t0"], "t1": x["t1"], "label": x["label"], "_w": [x]})
    for s in segs:
        ws = s.pop("_w")
        n_rev = sum(w["source"] == "review" for w in ws)
        s.update(confidence=round(sum(w["confidence"] for w in ws) / len(ws), 4),
                 source="review" if n_rev == len(ws) else "auto", reviewed=n_rev)
    return segs


def review_boxes(ctx, run_id: str, task_ids: list | None = None) -> dict:
    """Boxes on the keyframes of a run's review windows (POST /jobs/review-boxes), for a review tool that shows and
    edits them: {"run_id", "n_boxes", "videos": {video_id: [{"t", "W", "H", "boxes": [{label, box, score}]}]}}."""
    from autolabel.boxes.labels import review_boxes as compute
    from autolabel.orchestrator import agent

    label_run(ctx, run_id)   # 404 for an unknown run
    with ExitStack() as stack:
        try:   # the loop's data-dir lock: never beside a loop, a CLI GPU command or a service job
            stack.enter_context(agent.loop_lock(ctx))
        except RuntimeError as e:
            raise Busy(str(e)) from None
        before = agent.running_services(ctx)
        try:
            doc = compute(ctx, run_id, task_ids)
        finally:
            agent.release_models(ctx, before)
    videos = {vid: [f for _, f in sorted(fr.items(), key=lambda x: int(x[0])) if f["boxes"]]
              for vid, fr in doc["videos"].items()}
    return {"run_id": run_id, "n_boxes": doc["n_boxes"], "min_score": doc["min_score"], "videos": videos}


def run_labels(ctx, run_id: str) -> dict:
    """Final per-video labels of a label run: the consolidated review verdict where a human answered, else the QC
    decision (auto_pos -> positive, auto_neg -> background); windows still waiting for review are counted and left
    out. Box / mask runs: the boxes per keyframe (autolabel.boxes.labels.box_run_labels). Action concepts with
    computed action boxes (`autolabel boxes action-boxes`): each video also lists its keyframes with boxes."""
    run = label_run(ctx, run_id)
    if is_box(ctx):
        from autolabel.boxes.labels import box_run_labels

        return box_run_labels(ctx, run_id)
    pos = ctx.spec.positive_label
    videos = []
    for vid, wins in sorted(_window_decisions(ctx, run_id).items()):
        v = ctx.store.get_video(vid) or {}
        segs = merge_windows(wins)
        decided = [x["p_pos"] for x in wins if x["p_pos"] is not None]
        videos.append({"video_id": vid, "url": v.get("uri"), "title": v.get("title"),
                       "positive": any(s["label"] == pos for s in segs),
                       "max_confidence": round(max(decided), 4) if decided else None,
                       "positive_seconds": round(sum(s["t1"] - s["t0"] for s in segs if s["label"] == pos), 3),
                       "pending_review": sum(x["label"] is None for x in wins), "windows": len(wins),
                       "segments": segs})
    from autolabel.boxes.labels import merge_action_boxes

    return merge_action_boxes(ctx, {"run_id": run_id, "pipeline": (run.get("pipeline") or {}).get("id"),
                                    "positive_label": pos, "label_type": ctx.spec.label_type,
                                    "window_s": ctx.window_s, "videos": videos})


# ---- one-video inference (/infer) ---------------------------------------------------------------------------------
def _download_one(ctx, vid: str, duration_s: float | None, approve_gb: float | None) -> Path:
    """One whole 360p video under its own NetBudget run (info.json first when the duration is unknown), holding the
    data dir's network lock (Busy when another download run holds it). The daily cap is never lifted."""
    from autolabel.netbudget import NetBudget, NetBusy, known_duration, net_lock
    from autolabel.sourcing.youtube import YouTube

    store = ctx.store
    with ExitStack() as stack:
        try:
            stack.enter_context(net_lock(ctx.paths.data))
        except NetBusy as e:
            raise Busy(str(e)) from None
        if local_file(ctx, vid):   # another run fetched it while this one waited
            return local_file(ctx, vid)
        run_id = store.new_run(ctx.concept, "fetch",
                               params={"via": INFER_KIND, "video_ids": [vid], "approve_gb": approve_gb})
        try:
            yt = YouTube(ctx, run_id)
            budget = NetBudget(store, run_id, ctx.cfg, approve_gb, lift_day_cap=False)
            dur = known_duration(ctx, vid, duration_s)
            if not dur:
                dur = _num(json.loads(yt.fetch_metadata(vid, subs=False).read_text()).get("duration"))
            if not dur:
                raise ValueError(f"{vid}: unknown duration, so the download cannot be budgeted")
            path = yt.download_360p(vid, float(dur), budget)
        except BaseException as e:
            store.finish_run(run_id, "stopped" if isinstance(e, Stopped) else "failed", {"error": str(e)[:300]})
            raise
        store.finish_run(run_id, "done", {"video_id": vid, "bytes": store.net_bytes(run_id=run_id)})
        return path


def positive_segments(rows: list[dict], window_s: float, label: str, thr: float = 0.5) -> list[dict]:
    """Windows with calibrated score >= thr merged into segments; confidence = the best window score."""
    segs: list[dict] = []
    for r in sorted(rows, key=lambda r: r["t0"]):
        s = r.get("score")
        if s is None or s < thr:
            continue
        if segs and abs(segs[-1]["t1"] - float(r["t0"])) < 1e-6:
            segs[-1]["t1"] = float(r["t1"])
            segs[-1]["confidence"] = max(segs[-1]["confidence"], round(float(s), 4))
        else:
            segs.append({"t0": float(r["t0"]), "t1": float(r["t1"]), "label": label, "confidence": round(float(s), 4)})
    return segs


def infer_url(ctx, video_url: str, task: str | None = None, window_s: float | None = None, fps: int | None = None,
              duration_s: float | None = None, approve_gb: float | None = None) -> dict:
    """Label one YouTube video with the current pipeline, no QC or review.

    The video is downloaded once (NetBudget) and registered as a sourced video, so a later label round may pick it
    up from the pool. The run is of kind "infer": routing, review and dataset builds only read "label" runs."""
    from autolabel.orchestrator import agent
    from autolabel.orchestrator.executor import Executor
    from autolabel.sourcing.local import register_file
    from autolabel.sourcing.youtube import watch_url

    vid = youtube_id(video_url)
    if not vid:
        raise ValueError(f"no YouTube video id in video_url {video_url!r} (watch?v=, youtu.be/ or shorts/ URLs)")
    sp = ctx.store.splits(ctx.concept).get(vid)
    if sp in ("seed", "test") or (sp is None and vid in set(ctx.store.gt_videos(ctx.concept))):
        raise ValueError(f"{vid} is a frozen GT video of {ctx.concept} (split {sp or 'not assigned yet'}): /infer "
                         "never labels seed/test GT, so no predictions are stored for it")
    spec = ctx.spec
    if task and task != spec.label_type:
        raise ValueError(f"task {task!r} does not match concept {ctx.concept} (label_type {spec.label_type})")
    _window_concept(ctx, "/infer")
    if window_s is not None and abs(float(window_s) - float(ctx.window_s)) > 1e-6:
        raise ValueError(f"window_s {window_s} differs from concept {ctx.concept}'s {ctx.window_s:g}: the pipeline "
                         "and its calibration are fitted on that window size")
    if fps is not None and int(fps) != int(ctx.fps):
        raise ValueError(f"fps {fps} differs from concept {ctx.concept}'s {ctx.fps}: frames are extracted at that "
                         "rate (and never below 4 fps)")
    from autolabel.orchestrator.bakeoff import current_pipeline, run_bakeoff
    with ExitStack() as stack:
        try:   # the loop's data-dir lock: never beside a loop, a CLI GPU command or a service job
            stack.enter_context(agent.loop_lock(ctx))
        except RuntimeError as e:
            raise Busy(str(e)) from None
        path = local_file(ctx, vid) or _download_one(ctx, vid, _num(duration_s), approve_gb)
        vid, _ = register_file(ctx, path, origin="youtube", uri=watch_url(vid))
        before = agent.running_services(ctx)   # stop only the model containers this call starts
        try:
            pipe = current_pipeline(ctx)
            if pipe is None:
                run_bakeoff(ctx)
                pipe = current_pipeline(ctx)
            out = Executor(ctx).run(pipe, [vid], kind=INFER_KIND)
        finally:
            agent.release_models(ctx, before)
    rows = out.get("rows") or []
    return {"labels": positive_segments(rows, ctx.window_s, spec.positive_label), "video_id": vid,
            "selection": ctx.store.get_state(ctx.concept, "selection"),
            "pipeline": pipe.id, "run_id": out.get("run_id"), "windows": len(rows)}
