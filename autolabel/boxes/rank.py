"""Measure and rank box / mask candidates: on box GT (bake-off) or on reviewer verdicts (feedback), no training.

  evaluate_candidates(ctx, candidates=None, video_ids=None)   -> rows sorted by the primary metric (AP50 or
                                                                 mask AP50), each pipeline's calibration set to
                                                                 its best-F1 score threshold on that GT
  rank_on_reviews(ctx, candidates=None, run_id=None)           -> rows sorted by AP50 on reviewed boxes
Row = {"pipeline": Pipeline, "id", "primary", "metrics", "cost_s", "s_per_frame", "n_frames"}.
"""
from __future__ import annotations

import logging

from autolabel.boxes import gt as boxgt
from autolabel.boxes.executor import BoxExecutor, frame_preds
from autolabel.boxes.metrics import evaluate, primary
from autolabel.boxes.pipelines import box_candidates
from autolabel.boxes.review import reviewed_frames, verdict_scores

log = logging.getLogger(__name__)


def _row(p, metrics: dict, prim, res: dict) -> dict:
    cost = sum(res["cost"].values())
    return {"pipeline": p, "id": p.id, "primary": prim, "metrics": metrics, "cost_s": cost,
            "s_per_frame": cost / res["n_frames"] if res["n_frames"] else None, "n_frames": res["n_frames"]}


def _sort(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: (r["primary"] is None, -(r["primary"] or 0.0), r["s_per_frame"] or 0.0))


def mask_gt(gt: dict) -> dict:
    """The GT frames usable for mask metrics: frames whose every GT box has a mask (negative frames included).
    A frame with a box-only GT object is dropped, not emptied: emptying it would count every correct mask
    there as a false positive."""
    return {k: v for k, v in gt.items() if all(g.get("mask") for g in v)}


def evaluate_candidates(ctx, candidates=None, video_ids=None, executor: BoxExecutor | None = None,
                        sources=("gt", "review"), include=None) -> list[dict]:
    gt = boxgt.gt_frames(ctx, video_ids, sources)
    if not gt:
        raise ValueError(f"no box GT for {ctx.concept}: import some with autolabel.boxes.gt.import_box_jsonl")
    frames: dict[str, list[int]] = {}
    for vid, k in gt:
        frames.setdefault(vid, []).append(k)
    ex = executor or BoxExecutor(ctx)
    cands = candidates if candidates is not None else box_candidates(ctx, include)
    iou_thr = ex.bs.iou
    rows = []
    for p in cands:
        ctx.check_stop()
        try:
            res = ex.run(p, sorted(frames), frames)
        except Exception as e:   # one broken library model must not sink the bake-off
            log.warning("box candidate %s failed: %s", p.id, e)
            rows.append({"pipeline": p, "id": p.id, "primary": None, "metrics": {"error": str(e)}, "cost_s": None,
                         "s_per_frame": None, "n_frames": 0})
            continue
        preds = frame_preds(res)
        m = evaluate(preds, gt, iou_thr)
        if p.label_type == "mask":   # a box without a mask is not a mask label: mask metrics use masked boxes
            masked = {k: [b for b in v if b.get("mask")] for k, v in preds.items()}
            m.update(evaluate(masked, mask_gt(gt), iou_thr, use_masks=True))
        p.calibration = {"score_thr": m.get("score_thr"), "fitted_on": "box_gt", "n_gt": m["n_gt"]}
        rows.append(_row(p, m, primary(m, p.label_type), res))
    return _sort(rows)


def rank_on_reviews(ctx, candidates=None, run_id: str | None = None, executor: BoxExecutor | None = None,
                    include=None) -> list[dict]:
    reviews = boxgt.box_reviews(ctx, run_id=run_id)
    if not reviews:
        raise ValueError(f"no box reviews for {ctx.concept}" + (f" run {run_id}" if run_id else ""))
    frames = reviewed_frames(reviews)
    ex = executor or BoxExecutor(ctx)
    cands = candidates if candidates is not None else box_candidates(ctx, include)
    rows = []
    for p in cands:
        ctx.check_stop()
        try:
            res = ex.run(p, sorted(frames), frames)
        except Exception as e:
            log.warning("box candidate %s failed: %s", p.id, e)
            rows.append({"pipeline": p, "id": p.id, "primary": None, "metrics": {"error": str(e)}, "cost_s": None,
                         "s_per_frame": None, "n_frames": 0})
            continue
        m = verdict_scores(frame_preds(res), reviews, ex.bs.iou)
        rows.append(_row(p, m, m["ap50_reviewed"], res))
    return _sort(rows)
