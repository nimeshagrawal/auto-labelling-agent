"""Final box labels: what a box / mask run delivers, and the boxes of an action concept's positive windows.

Without this the engine's labels were frame tags: a box run's boxes lived only in its prediction rows and review
files (the labels endpoint refused box runs), and an action concept delivered time segments with no box.

  box_run_labels(ctx, run_id)   box / mask label run -> per video and keyframe the boxes at the pipeline's score
                                threshold (DEFAULT_MIN_SCORE when it has none yet), with reviewer verdicts applied:
                                accept keeps a box (also below the threshold), reject drops it, correct replaces it,
                                missed adds one. Every box says where it came from (auto / review).
  action_boxes(ctx, run_id)     action (temporal) concept with a `boxes:` block saying who / where the action is
                                (e.g. classes {<positive label>: [a person]}, verifiers [qwen3vl-8b], verify_prompt
                                asking whether THIS person does the action): runs it on the keyframes (boxes.det_fps)
                                of every window the run decided positive (auto or reviewed) and keeps boxes
                                >= the threshold; written to qc/<run>-action-boxes.json and merged into the labels.
"""
from __future__ import annotations

import json
import logging

from autolabel.boxes.geometry import iou

log = logging.getLogger(__name__)

DEFAULT_MIN_SCORE = 0.3   # a box run without a fitted threshold (zero-shot, no reviews yet), and action boxes
ACTION_PAD = 1.0          # the action check sees the box plus its size around it: a hand alone does not show the
                          # button or bottle it acts on (RS: the action GT box is the hand-at-object region)
MATCH_IOU = 0.9           # a review line's pred_box is this box


def _thr(rows: list[dict]) -> float:
    for r in rows:
        t = (r.get("attributes") or {}).get("score_thr")
        if t is not None:
            return float(t)
    return DEFAULT_MIN_SCORE


def box_run_labels(ctx, run_id: str) -> dict:
    from autolabel.boxes import gt as boxgt

    run = ctx.store.run(run_id) or {}
    rows = ctx.store.predictions(run_id)
    thr = _thr(rows)
    frames: dict[str, dict[int, dict]] = {}
    for r in rows:
        for f in (r.get("attributes") or {}).get("frames") or []:
            frames.setdefault(r["video_id"], {})[int(f["frame"])] = {
                "frame": int(f["frame"]), "t": f.get("t"), "W": f.get("W"), "H": f.get("H"),
                "all": [dict(b) for b in f.get("boxes") or []]}
    for f in (f for fr in frames.values() for f in fr.values()):
        f["boxes"] = [{**_out(b), "source": "auto"} for b in f["all"] if float(b.get("score") or 0) >= thr]
    for rv in boxgt.box_reviews(ctx, run_id=run_id):
        f = frames.get(rv["video_id"], {}).get(int(rv["frame"]))
        if f is None:
            continue
        v, pred = rv["verdict"], rv.get("pred_box")
        hit = next((b for b in f["boxes"] if pred and b["label"] == rv["label"] and iou(b["box"], pred) >= MATCH_IOU),
                   None)
        if v == "reject" and hit:
            f["boxes"].remove(hit)
        elif v == "accept":
            src = hit or next((_out(b) for b in f["all"] if pred and b["label"] == rv["label"]
                               and iou(b["box"], pred) >= MATCH_IOU), None)
            if src is None:
                src = {"label": rv["label"], "box": pred, "score": rv.get("score")}
            if hit is None:
                f["boxes"].append(src)
            src["source"] = "review"
        elif v in ("correct", "missed") and rv.get("box"):
            if hit:
                f["boxes"].remove(hit)
            f["boxes"].append({"label": rv["label"], "box": rv["box"], "score": 1.0, "source": "review"})
    videos = []
    for vid, fr in sorted(frames.items()):
        v = ctx.store.get_video(vid) or {}
        kept = [{k: f[k] for k in ("frame", "t", "W", "H", "boxes")} for _, f in sorted(fr.items()) if f["boxes"]]
        scores = [b["score"] for f in kept for b in f["boxes"] if b.get("score") is not None]
        videos.append({"video_id": vid, "url": v.get("uri"), "title": v.get("title"), "positive": bool(kept),
                       "max_confidence": round(max(scores), 4) if scores else None,
                       "positive_seconds": round(len(kept) / max(1e-9, _det_fps(ctx)), 3), "pending_review": 0,
                       "keyframes": len(fr), "n_boxes": sum(len(f["boxes"]) for f in kept),
                       "segments": _segments(ctx, kept), "frames": kept})
    return {"run_id": run_id, "pipeline": (run.get("pipeline") or {}).get("id"), "label_type": ctx.spec.label_type,
            "score_thr": thr, "videos": videos}


def _out(b: dict) -> dict:
    o = {"label": b["label"], "box": [round(float(x), 2) for x in b["box"]], "score": round(float(b["score"]), 4)}
    if b.get("mask"):
        o["mask"] = b["mask"]
    return o


def _det_fps(ctx) -> float:
    from autolabel.boxes.spec import box_spec

    return float(box_spec(ctx).det_fps)


def _segments(ctx, kept: list[dict]) -> list[dict]:
    """Windows that hold a box, merged (the window view of a box run, for the labels CSV)."""
    w = ctx.window_s
    wins = sorted({int(float(f["t"] or 0) // w) for f in kept})
    segs: list[dict] = []
    for i in wins:
        if segs and abs(segs[-1]["t1"] - i * w) < 1e-6:
            segs[-1]["t1"] = (i + 1) * w
        else:
            segs.append({"t0": i * w, "t1": (i + 1) * w, "label": ctx.spec.positive_label})
    return segs


def action_box_pipeline(ctx, pad: float = ACTION_PAD):
    """The concept's who / where pipeline: its first detector, then its first verifier if any (crop + pad context)."""
    from autolabel.boxes.pipelines import detector_params
    from autolabel.boxes.spec import box_spec
    from autolabel.orchestrator.pipeline import Pipeline, Stage

    bs = box_spec(ctx)
    det = (bs.detectors or ["owlv2-base"])[0]
    stages = [Stage(det, "detect_boxes", "detector", detector_params(bs))]
    pid = f"box:{det}"
    if bs.verifiers:
        stages.append(Stage(bs.verifiers[0], "classify_windows", "verifier",
                            {"min_score": float(bs.verify_min_score), "combine": "geo_mean", "pad": float(pad)}))
        pid += f"+verify:{bs.verifiers[0]}"
    return Pipeline(pid, "bbox_track", stages, notes="action boxes: who / where the action is")


def action_boxes_path(ctx, run_id: str):
    return ctx.paths.qc / f"{run_id}-action-boxes.json"


def action_boxes(ctx, run_id: str, executor=None, min_score: float | None = None, pad: float = ACTION_PAD) -> dict:
    """Boxes (who / where the action is) on the keyframes of the run's positive windows -> qc/<run>-action-boxes.json."""
    from autolabel.bridge import _window_decisions
    from autolabel.models.adapters.detection import keyframe_step

    bs = _action_box_spec(ctx)
    pos, fps = ctx.spec.positive_label, ctx.fps
    step = keyframe_step(fps, bs.det_fps)
    frames: dict[str, list[int]] = {}
    for vid, wins in _window_decisions(ctx, run_id).items():
        ks = sorted({k for w in wins if w["label"] == pos
                     for k in range(int(round(w["t0"] * fps)), int(round(w["t1"] * fps)), step)})
        if ks:
            frames[vid] = ks
    return _boxes_on_keyframes(ctx, run_id, frames, action_boxes_path(ctx, run_id), executor, min_score, pad)


def review_boxes_path(ctx, run_id: str):
    return ctx.paths.qc / f"{run_id}-review-boxes.json"


def review_boxes(ctx, run_id: str, task_ids: list | None = None, det_fps: float = 2.0, executor=None,
                 min_score: float | None = None, pad: float = ACTION_PAD) -> dict:
    """Boxes on the keyframes of the windows sent to review (task ids = prediction ids; default: every window routed
    to review), at `det_fps` (2 = two frames per second of a review window), for a review tool that shows
    and edits boxes. Same detector + checks as action_boxes -> qc/<run>-review-boxes.json."""
    from autolabel.models.adapters.detection import keyframe_step

    _action_box_spec(ctx)
    fps = ctx.fps
    step = keyframe_step(fps, det_fps)
    want = {str(t) for t in task_ids} if task_ids is not None else None
    frames: dict[str, set[int]] = {}
    for p in ctx.store.predictions(run_id):
        if (want is None and p["qc_status"] not in ("review", "reviewed")) or (want is not None and str(p["id"]) not in want):
            continue
        frames.setdefault(p["video_id"], set()).update(
            range(int(round(p["t0"] * fps)), int(round(p["t1"] * fps)), step))
    return _boxes_on_keyframes(ctx, run_id, {v: sorted(k) for v, k in frames.items()}, review_boxes_path(ctx, run_id),
                               executor, min_score, pad)


def _action_box_spec(ctx):
    from autolabel.boxes.spec import box_spec

    if ctx.spec.label_type != "temporal_segment":
        raise ValueError("action boxes are for action (temporal_segment) concepts; box concepts deliver boxes already")
    if ctx.spec.boxes is None:
        raise ValueError(f"{ctx.concept} has no `boxes:` block saying who / where the action is "
                         "(e.g. classes {<positive label>: [a person]}, verifiers [qwen3vl-8b])")
    return box_spec(ctx)


def _boxes_on_keyframes(ctx, run_id: str, frames: dict[str, list[int]], path, executor, min_score, pad) -> dict:
    from autolabel.boxes.executor import BoxExecutor

    bs = _action_box_spec(ctx)
    thr = float(min_score if min_score is not None else
                (bs.segment_min_score if bs.segment_min_score is not None else DEFAULT_MIN_SCORE))
    ex = executor or BoxExecutor(ctx)
    p = action_box_pipeline(ctx, pad)
    res = ex.run(p, sorted(frames), frames) if frames else {"frames": {}, "cost": {}, "n_frames": 0}
    out = {vid: {str(k): {"t": f.get("t"), "W": f.get("W"), "H": f.get("H"),
                          "boxes": [{**_out(b), "source": "auto"} for b in f["boxes"] if b["score"] >= thr]}
                 for k, f in fr.items()} for vid, fr in res["frames"].items()}
    doc = {"run_id": run_id, "pipeline": p.id, "min_score": thr, "n_keyframes": res["n_frames"],
           "n_boxes": sum(len(f["boxes"]) for fr in out.values() for f in fr.values()),
           "gpu_s": round(sum(res["cost"].values()), 3), "videos": out}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    log.info("boxes for %s: %d boxes on %d keyframes -> %s", run_id, doc["n_boxes"], doc["n_keyframes"], path)
    return doc


def merge_action_boxes(ctx, labels: dict) -> dict:
    """Add the run's action boxes (if computed) to run_labels output: video["frames"] = keyframes with boxes."""
    path = action_boxes_path(ctx, labels["run_id"])
    if not path.exists():
        return labels
    doc = json.loads(path.read_text())
    labels["action_boxes"] = {"pipeline": doc["pipeline"], "min_score": doc["min_score"]}
    for v in labels["videos"]:
        fr = doc["videos"].get(v["video_id"]) or {}
        v["frames"] = [{"frame": int(k), **f} for k, f in sorted(fr.items(), key=lambda x: int(x[0])) if f["boxes"]]
        v["n_boxes"] = sum(len(f["boxes"]) for f in v["frames"])
    return labels
