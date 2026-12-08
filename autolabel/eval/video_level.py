"""Video-level labels: model selection from a reviewer sheet's yes / no per video.

Why: the cheapest labels a team produces are per video ("does this upload show mopping?"), not time segments. On the
floor-cleaning sheet (1,925 home kitchen-floor videos, 2026-11-02) those labels were enough to compare every pipeline: Qwen2.5-VL
won mopping (F1 0.77), Qwen3-VL vacuuming (0.73), and a mix of the zero-shot VLM with a model trained on the sheet beat
both on all three classes (our benchmark log 11.3). The window-level bake-off (orchestrator.bakeoff) needs segment GT and
cannot use them.

  import_video_labels   a CSV (video id, label column) -> concept_state "video_labels" {video_id: 0 | 1}
  rank_label_runs       every finished label run of the concept, scored per pipeline on the labelled videos (no GPU)
  video_bakeoff         run each candidate pipeline on the labelled videos (write=False), rank, set the winner as the
                        current pipeline (selection mode "video_level")
  video_promote         promotion gate for a student trained on video labels (datasets.build): scored on labelled
                        videos it never trained on against the current pipeline, alone and mixed 50/50 with it;
                        registered when it is within `keep_within` of it or the mix beats it (a useful fusion
                        partner), champion when it alone beats it

A video's score is the mean of its top-k window scores (k=3: one stray window does not make a video positive, a short
action of 3 windows still does). Metrics: AP and the best-threshold F1 / precision / recall over the labelled videos.
A pair "vote" (mean of two pipelines' rank-normalised video scores) is reported for the best pairs: on the floor-cleaning set such a mix
beat each member, but it is a reporting row, not a runnable pipeline.
"""
from __future__ import annotations

import csv
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

STATE_KEY = "video_labels"
POSITIVE = ("yes", "y", "1", "true", "t", "x", "positive")
TOP_K = 3


def import_video_labels(ctx, path: str | Path, label_column: str, video_column: str = "video_id",
                        positive: tuple[str, ...] = POSITIVE, blank_negative: bool = True) -> dict:
    """Read a CSV of per-video labels into concept_state. A cell in `positive` (case-insensitive) is 1; anything else
    is 0, or skipped when blank and blank_negative is False (a row nobody has filled in yet)."""
    labels: dict[str, int] = {}
    skipped = 0
    with open(path, newline="") as f:
        rows = csv.DictReader(f)
        if label_column not in (rows.fieldnames or []) or video_column not in (rows.fieldnames or []):
            raise ValueError(f"{path}: needs columns {video_column!r} and {label_column!r}; has {rows.fieldnames}")
        for r in rows:
            v = (r.get(video_column) or "").strip()
            cell = (r.get(label_column) or "").strip().lower()
            if not v:
                continue
            if not cell and not blank_negative:
                skipped += 1
                continue
            labels[v] = int(cell in positive)
    known = {v for v in labels if ctx.store.get_video(v)}
    ctx.store.set_state(ctx.concept, STATE_KEY, labels)
    return {"videos": len(labels), "positive": sum(labels.values()), "registered": len(known),
            "not_registered": len(labels) - len(known), "skipped_blank": skipped}


def video_labels(ctx) -> dict[str, int]:
    return {k: int(v) for k, v in (ctx.store.get_state(ctx.concept, STATE_KEY) or {}).items()}


def video_score(scores: list[float], k: int = TOP_K) -> float:
    s = sorted(float(x or 0.0) for x in scores)
    return float(np.mean(s[-k:])) if s else 0.0


def metrics(scores: list[float], y: list[int]) -> dict:
    """AP and the best-threshold F1 (with its precision, recall and threshold) of video scores against labels."""
    s, yy = np.asarray(scores, float), np.asarray(y, int)
    n_pos = int(yy.sum())
    out = {"n": int(len(yy)), "n_pos": n_pos, "ap": None, "f1": 0.0, "precision": 0.0, "recall": 0.0, "thr": None}
    if not len(yy) or not n_pos:
        return out
    o = np.argsort(-s, kind="stable")
    tp = np.cumsum(yy[o])
    out["ap"] = float(((tp / np.arange(1, len(yy) + 1)) * yy[o]).sum() / n_pos)
    for t in np.unique(s):
        p = s >= t
        tpn, fpn = int((p & (yy == 1)).sum()), int((p & (yy == 0)).sum())
        prec, rec = tpn / max(tpn + fpn, 1), tpn / n_pos
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 > out["f1"]:
            out.update(f1=f1, precision=prec, recall=rec, thr=float(t))
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    return (np.argsort(np.argsort(x, kind="stable"), kind="stable") + 0.5) / max(len(x), 1)


def _score_table(per_video: dict[str, dict[str, float]], labels: dict[str, int]) -> tuple[list[dict], list[str]]:
    """Rows sorted by AP (then F1) for pipelines covering every labelled video they are compared on, plus pair votes."""
    vids = sorted(v for v in labels if all(v in d for d in per_video.values())) if per_video else []
    y = [labels[v] for v in vids]
    rows = []
    for pid, d in per_video.items():
        rows.append({"id": pid, "kind": "pipeline", **metrics([d[v] for v in vids], y)})
    rows.sort(key=lambda r: (-(r["ap"] or 0.0), -r["f1"]))
    top = [r["id"] for r in rows[:4]]
    for a, b in itertools.combinations(top, 2):
        s = (_rank(np.array([per_video[a][v] for v in vids])) + _rank(np.array([per_video[b][v] for v in vids]))) / 2
        rows.append({"id": f"vote:{a}+{b}", "kind": "vote", **metrics(list(s), y)})
    rows.sort(key=lambda r: (-(r["ap"] or 0.0), -r["f1"]))
    return rows, vids


def rank_label_runs(ctx, k: int = TOP_K) -> dict:
    """Score every finished label run of the concept on the labelled videos, per pipeline id (the latest run of a video
    wins). No GPU: uses stored predictions only."""
    labels = video_labels(ctx)
    if not labels:
        raise ValueError(f"no video labels for {ctx.concept}: `autolabel gt import-video-labels <csv>` first")
    per: dict[str, dict[str, list[float]]] = defaultdict(dict)
    for run in ctx.store.runs(ctx.concept, kind="label"):
        if (run or {}).get("status") != "done":
            continue
        pid = (run.get("pipeline") or {}).get("id") or run["run_id"]
        by_vid: dict[str, list[float]] = defaultdict(list)
        for r in ctx.store.predictions(run["run_id"]):
            if r["video_id"] in labels:
                by_vid[r["video_id"]].append(r["score"])
        per[pid].update(by_vid)
    per_video = {pid: {v: video_score(s, k) for v, s in d.items()} for pid, d in per.items() if d}
    # compare on the videos every pipeline covers; a pipeline that covers too few is reported separately
    full = {pid: d for pid, d in per_video.items() if len(d) >= 0.9 * max(len(x) for x in per_video.values())}
    rows, vids = _score_table(full, labels)
    partial = sorted(set(per_video) - set(full))
    return {"concept": ctx.concept, "k": k, "n_videos": len(vids), "n_pos": int(sum(labels[v] for v in vids)),
            "rows": rows, "partial_coverage": partial}


def _fit_mix_weight(rows: list[dict], labels: dict[str, int], k: int, cal: dict) -> tuple[dict, dict]:
    """A two-score pipeline without fitted weights: the classifier weight in {0.25, 0.5, 0.75} whose mix ranks the
    labelled videos best (video AP), like the window bake-off fits its fusion on seed GT (in-sample)."""
    best = None
    for w in (0.25, 0.5, 0.75):
        by_vid: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            st = r.get("stage_scores") or {}
            a, b = st.get("classifier"), st.get("prefilter")
            if a is not None and b is not None:
                by_vid[r["video_id"]].append(w * float(a) + (1 - w) * float(b))
        vids = [v for v in by_vid if v in labels]
        ap = metrics([video_score(by_vid[v], k) for v in vids], [labels[v] for v in vids])["ap"] or 0.0
        if best is None or ap > best[0] + 1e-9:
            best = (ap, w, by_vid)
    return {**cal, "w": best[1]}, best[2]


def video_bakeoff(ctx, candidates, executor, k: int = TOP_K, tie_eps: float = 0.01, set_current: bool = True) -> dict:
    """Run each candidate on the labelled (registered, non-test) videos without writing, rank by video-level AP, and
    make the best one (the cheapest within tie_eps of it) the current pipeline. Candidates that fail are dropped with
    the reason."""
    labels = video_labels(ctx)
    splits = ctx.store.splits(ctx.concept)
    vids = sorted(v for v in labels if ctx.store.get_video(v) and splits.get(v) != "test")
    if not vids or not any(labels[v] for v in vids):
        raise ValueError("video_level selection needs registered, labelled videos with at least one positive "
                         "(`autolabel import-local` / `gt import-video-labels`; the test split is never used)")
    per_video, cost, dropped, pipes = {}, {}, {}, {}
    t0 = time.time()
    for p in candidates:
        if isinstance(p.calibration, dict) and p.calibration.get("x") == "fuse" and "a" not in p.calibration:
            p.calibration = {**p.calibration, "default": "mean"}   # no window GT to fit fusion weights on
        try:
            res = executor.run(p, vids, kind="bakeoff", write=False)
        except Exception as e:   # one broken model must not sink the selection
            dropped[p.id] = f"{type(e).__name__}: {e}"
            continue
        by_vid: dict[str, list[float]] = defaultdict(list)
        for r in res["rows"]:
            by_vid[r["video_id"]].append(r["score"])
        if isinstance(p.calibration, dict) and p.calibration.get("default") == "mean" and "a" not in p.calibration:
            p.calibration, by_vid = _fit_mix_weight(res["rows"], labels, k, p.calibration)
        per_video[p.id] = {v: video_score(s, k) for v, s in by_vid.items()}
        cost[p.id] = float((res.get("cost") or {}).get("gpu_sec_per_video_min") or 0.0)
        pipes[p.id] = p
    if not per_video:
        raise RuntimeError(f"every candidate failed: {dropped}")
    rows, used = _score_table(per_video, labels)
    for r in rows:
        r["gpu_sec_per_video_min"] = cost.get(r["id"])
    runnable = [r for r in rows if r["kind"] == "pipeline"]
    best = runnable[0]
    near = [r for r in runnable if (r["ap"] or 0.0) >= (best["ap"] or 0.0) - tie_eps]
    chosen = min(near, key=lambda r: (r["gpu_sec_per_video_min"] or 0.0, -(r["ap"] or 0.0)))
    reports = ctx.paths.reports
    reports.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report = {"kind": "video_level_bakeoff", "concept": ctx.concept, "k": k, "videos": used, "n_videos": len(used),
              "n_pos": int(sum(labels[v] for v in used)), "rows": rows, "dropped": dropped, "chosen": chosen["id"],
              "chosen_metrics": {x: chosen[x] for x in ("ap", "f1", "precision", "recall", "thr")},
              "elapsed_s": round(time.time() - t0, 1)}
    path = reports / f"video-bakeoff-{ctx.concept}-{stamp}.json"
    path.write_text(json.dumps(report, indent=1, default=str))
    path.with_suffix(".md").write_text(markdown(report))
    report["paths"] = {"json": str(path), "md": str(path.with_suffix(".md"))}
    if set_current:
        ctx.store.set_state(ctx.concept, "current_pipeline", pipes[chosen["id"]].to_dict())
        sel = {"mode": "video_level", "requested_mode": "video_level", "pipeline": chosen["id"], "calibrated": False,
               "reason": f"best video-level AP on {len(used)} labelled videos ({report['n_pos']} positive)"}
        ctx.store.set_state(ctx.concept, "selection", sel)
        ctx.store.set_state(ctx.concept, "selection_mode", "video_level")
        ctx.store.set_state(ctx.concept, "bakeoff_report", str(path))
    return report


def markdown(rep: dict) -> str:
    lines = [f"# Video-level ranking: {rep['concept']}", "",
             f"{rep['n_videos']} labelled videos ({rep['n_pos']} positive); a video's score = mean of its top-"
             f"{rep['k']} window scores; F1 / precision / recall at the best threshold.", "",
             "| pipeline | AP | F1 | precision | recall | GPU s / video min |", "|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        f = lambda x: "-" if x is None else f"{x:.3f}"
        mark = " (chosen)" if r["id"] == rep.get("chosen") else (" (vote, report only)" if r["kind"] == "vote" else "")
        lines.append(f"| {r['id']}{mark} | {f(r['ap'])} | {f(r['f1'])} | {f(r['precision'])} | {f(r['recall'])} | "
                     f"{f(r.get('gpu_sec_per_video_min'))} |")
    for cid, why in (rep.get("dropped") or {}).items():
        lines += ["", f"Dropped {cid}: {why}."]
    if rep.get("partial_coverage"):
        lines += ["", "Not compared (cover under 90% of the labelled videos): " + ", ".join(rep["partial_coverage"])]
    return "\n".join(lines) + "\n"


def _training_videos(ctx, entry) -> set[str]:
    """Videos whose windows are in the student's training split (from its frozen dataset manifest)."""
    did = str(entry.version or "")
    ver = did.rsplit("-v", 1)[-1] if "-v" in did else ""
    path = ctx.paths.datasets / ctx.concept / f"v{ver}" / "manifest.json"
    if not ver or not path.is_file():
        raise ValueError(f"training manifest of {entry.id} not found ({path})")
    m = json.loads(path.read_text())
    return {it["video_id"] for it in m["items"]["train"]}


def video_promote(ctx, model_id: str, executor, k: int = TOP_K, keep_within: float = 0.05, margin: float = 0.0,
                  min_videos: int = 10) -> dict:
    """Register a student trained on per-video labels when, on labelled videos it never trained on, its video-level
    AP is within keep_within of the current pipeline's (it is then a candidate for fuse:<student>+<vlm>); make it
    the champion when it beats the current pipeline by margin. Logged as a "promotion" event."""
    from autolabel.eval.benchmark import entry_from_yaml, find_student_yaml
    from autolabel.orchestrator.bakeoff import current_pipeline
    from autolabel.orchestrator.pipeline import Pipeline, Stage

    found = find_student_yaml(ctx, model_id)
    if found is None:
        raise ValueError(f"model.yaml for {model_id} not found under {ctx.paths.models / ctx.concept}")
    d, path = found
    entry = entry_from_yaml(d, model_id)
    train = _training_videos(ctx, entry)
    labels = video_labels(ctx)
    splits = ctx.store.splits(ctx.concept)
    held = sorted(v for v in labels if v not in train and ctx.store.get_video(v) and splits.get(v) != "test")
    decision = {"model_id": model_id, "gate": "video_level", "n_heldout": len(held),
                "n_heldout_pos": int(sum(labels[v] for v in held))}
    if len(held) < min_videos or not decision["n_heldout_pos"] or decision["n_heldout_pos"] == len(held):
        decision.update(promoted=False, reason=f"needs >= {min_videos} held-out labelled videos with both answers")
        ctx.store.log(ctx.concept, "promotion", decision)
        return decision
    cur = current_pipeline(ctx)
    if cur is None:
        raise ValueError("no current pipeline to compare against; run `autolabel bakeoff` first")
    temporary = model_id not in ctx.registry
    if temporary:   # resolvable for this evaluation only; persisted (overlay) only when promoted
        ctx.registry.entries[model_id] = entry
    stu = Pipeline(f"student:{model_id}", ctx.spec.label_type, [Stage(model_id, "classify_windows", "classifier")])
    pipes = [cur, stu]
    mix = None
    if len(cur.stages) == 1:   # the student as a partner of the current pipeline: fixed 50/50, nothing fitted on these
        mix = Pipeline(f"fuse:{model_id}+{cur.main_stage.model}", ctx.spec.label_type,
                       [Stage(model_id, "classify_windows", "prefilter"), cur.main_stage],
                       calibration={"x": "fuse", "default": "mean", "w": 0.5})
        pipes.append(mix)
    per = {}
    for p in pipes:
        res = executor.run(p, held, kind="benchmark", write=False)
        by_vid: dict[str, list[float]] = defaultdict(list)
        for r in res["rows"]:
            by_vid[r["video_id"]].append(r["score"])
        per[p.id] = {v: video_score(sc, k) for v, sc in by_vid.items()}
    rows, used = _score_table(per, labels)
    m = {r["id"]: r for r in rows}
    s_ap, c_ap = m[stu.id]["ap"] or 0.0, m[cur.id]["ap"] or 0.0
    x_ap = (m[mix.id]["ap"] or 0.0) if mix is not None else None
    decision.update(student_ap=s_ap, current=cur.id, current_ap=c_ap, mix_ap=x_ap, rows=rows)
    helps = x_ap is not None and x_ap > c_ap + margin   # weaker alone can still add to the current pipeline
    if s_ap < c_ap - keep_within and not helps:
        decision.update(promoted=False, reason=f"video AP {s_ap:.3f} < current {cur.id} {c_ap:.3f} - {keep_within:g}")
        if temporary:
            ctx.registry.entries.pop(model_id, None)
    else:
        ctx.registry.add_overlay(entry)   # persisted: a candidate for every later bake-off
        students = list(ctx.store.get_state(ctx.concept, "students", []) or [])
        students.append({"id": model_id, "metric": s_ap, "metric_name": "video_ap",
                         "eval_set": {"split": "video_level", "n_videos": len(used)}, "ts": time.strftime("%F %T")})
        ctx.store.set_state(ctx.concept, "students", students)
        decision.update(promoted=True, model_yaml=str(path),
                        reason=f"video AP {s_ap:.3f} vs current {cur.id} {c_ap:.3f} on {len(used)} held-out videos"
                               + (f"; mixed with it {x_ap:.3f}" if x_ap is not None else ""))
        if s_ap >= c_ap + margin and s_ap > c_ap:
            ctx.store.set_state(ctx.concept, "champion", stu.to_dict())
            decision["new_champion"] = stu.id
    ctx.store.log(ctx.concept, "promotion", decision)
    return decision
