"""Reviewer loop for boxes: export auto-labelled boxes for review, import verdicts, score pipelines on verdicts.

Review file = the `review` lines of the box JSONL format (autolabel.boxes.gt) with "verdict": null; the reviewer
(or a tool converting Label Studio rectangles) fills in per box:
  accept                 the box is right
  reject                 there is no such object there
  correct + "box"        the object is there; `box` is the corrected box
and may add `missed` lines ({"kind": "review", "verdict": "missed", "box": [...], ...}) for objects without a box,
plus "frame_complete": true when nothing else is missing on that frame. Unanswered lines are skipped on import.

Why verdicts are enough to rank pipelines without full GT: a confirmed box (accept / correct / missed) is GT for
its frame and a rejected box marks a known false positive. Any candidate pipeline, shadow-run on the reviewed
frames, is scored on what is known: a prediction matching a confirmed box is a TP, one matching a rejected box (or
anywhere on a frame_complete frame) is an FP, anything else is unknown and left out. So the ranker can compare
detectors on the reviewers' work without asking them to label the same frames again.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from autolabel.boxes.geometry import iou, nms
from autolabel.boxes.gt import BoxGTError, parse_records, read_jsonl, store_parsed
from autolabel.boxes.metrics import average_precision


def select_for_review(result: dict, budget: int, score_thr: float, audit_frac: float = 0.1,
                      seed: int = 0) -> list[tuple[str, int, int]]:
    """(video, frame, box index) of the boxes a human should check: the ones nearest the operating threshold
    first (most uncertain), plus a random audit share of the confident ones (measures silver precision)."""
    items = [(vid, int(k), j, float(b["score"])) for vid, fr in result["frames"].items() for k, f in fr.items()
             for j, b in enumerate(f["boxes"])]
    n_audit = int(round(budget * audit_frac))
    near = sorted(items, key=lambda x: abs(x[3] - score_thr))[:max(0, budget - n_audit)]
    chosen = {(v, k, j) for v, k, j, _ in near}
    rest = [x for x in items if (x[0], x[1], x[2]) not in chosen and x[3] >= score_thr]
    random.Random(seed).shuffle(rest)
    chosen |= {(v, k, j) for v, k, j, _ in rest[:n_audit]}
    return sorted(chosen)


def cap_boxes(result: dict, max_per_class: int, merge_iou: float) -> dict:
    """A copy of a BoxExecutor.run result with at most `max_per_class` boxes per class and keyframe (best score
    first), after an NMS at merge_iou within each class across queries. max_per_class 0 = no cap (NMS only).

    Why: a zero-shot run put 1,040 boxes in 30 review windows (about 9 per keyframe, mostly near-duplicates of the
    same object from several queries or overlapping proposals); a reviewer needs the best few per class."""
    frames: dict[str, dict] = {}
    for vid, fr in result["frames"].items():
        out = frames.setdefault(vid, {})
        for k, f in fr.items():
            bl = list(f.get("boxes") or [])
            keep = nms([b["box"] for b in bl], [float(b["score"]) for b in bl], float(merge_iou),
                       [b["label"] for b in bl])   # best score first
            n: dict[str, int] = {}
            kept = []
            for i in keep:
                c = bl[i]["label"]
                if not max_per_class or n.get(c, 0) < max_per_class:
                    n[c] = n.get(c, 0) + 1
                    kept.append(bl[i])
            out[k] = {**f, "boxes": kept}
    return {**result, "frames": frames}


def n_boxes(result: dict) -> int:
    return sum(len(f.get("boxes") or []) for fr in result["frames"].values() for f in fr.values())


def export_review(ctx, result: dict, path: str | Path, run_id: str | None = None, budget: int | None = None,
                  score_thr: float = 0.3, audit_frac: float = 0.1, max_per_class: int | None = None) -> int:
    """Write review lines (verdict null) for the selected boxes of a BoxExecutor.run result; returns lines.

    Boxes are capped first (cap_boxes: boxes.review_max_per_class per class and keyframe unless max_per_class is
    given, after an NMS at boxes.merge_iou); the budget then selects among the kept boxes."""
    from autolabel.boxes.spec import box_spec

    bs = box_spec(ctx)
    result = cap_boxes(result, bs.review_max_per_class if max_per_class is None else int(max_per_class),
                       bs.merge_iou)
    pid = result.get("pipeline")
    sel = (select_for_review(result, budget, score_thr, audit_frac) if budget is not None else
           [(v, int(k), j) for v, fr in result["frames"].items() for k, f in fr.items() for j in range(len(f["boxes"]))])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    listing: dict[str, list] = {}
    with open(path, "w") as f:
        for vid, k, j in sel:
            fr = result["frames"][vid][k]
            b = fr["boxes"][j]
            files = listing.setdefault(vid, sorted(Path(ctx.frames_dir(vid)).glob("*.jpg")))
            frame_file = str(files[k]) if k < len(files) else None
            f.write(json.dumps({"kind": "review", "video_id": vid, "frame": k, "t": fr["t"], "label": b["label"],
                                "pred_box": [round(v, 1) for v in b["box"]], "score": round(b["score"], 4),
                                "verdict": None, "box": None, "frame_complete": False, "run_id": run_id,
                                "pipeline_id": pid, "image": frame_file, "W": fr.get("W"), "H": fr.get("H")}) + "\n")
            n += 1
    return n


def import_review(ctx, path: str | Path, run_id: str | None = None, reviewer: str | None = None) -> dict:
    """Import answered review lines (unanswered ones are skipped) into box_reviews + review GT. Re-importing a
    file is idempotent (verdicts are upserted on boxes.gt.review_key). With run_id, lines without a run_id are
    filed under it and a line naming another run is refused (nothing is imported)."""
    from autolabel.boxes.spec import box_spec

    recs = []
    skipped = 0
    wrong = []
    for i, d in read_jsonl(path):
        if isinstance(d, dict) and d.get("kind") == "review" and d.get("verdict") is None:
            skipped += 1
            continue
        if isinstance(d, dict) and d.get("kind") != "review":
            raise BoxGTError(f"{path}:{i}: a review file holds only review lines")
        if reviewer and isinstance(d, dict) and not d.get("reviewer"):
            d = {**d, "reviewer": reviewer}
        if run_id and isinstance(d, dict):
            if not d.get("run_id"):
                d = {**d, "run_id": run_id}
            elif str(d["run_id"]) != str(run_id):
                wrong.append(f"{path}:{i}: line is for run {d['run_id']!r}, not {run_id!r}")
        recs.append((i, d))
    if wrong:
        more = f"\n... and {len(wrong) - 20} more" if len(wrong) > 20 else ""
        raise BoxGTError(f"{len(wrong)} line(s) of another run in the review file:\n" + "\n".join(wrong[:20]) + more)
    parsed = parse_records(recs, list(box_spec(ctx).classes), ctx.fps, where=str(path))
    out = store_parsed(ctx, parsed, replace=False)
    out["skipped_unanswered"] = skipped
    return out


def reviewed_frames(reviews: list[dict]) -> dict[str, list[int]]:
    """{video: [frames]} that have verdicts (to shadow-run candidates on exactly those frames)."""
    out: dict[str, set] = {}
    for r in reviews:
        out.setdefault(r["video_id"], set()).add(int(r["frame"]))
    return {v: sorted(s) for v, s in out.items()}


def verdict_scores(preds: dict, reviews: list[dict], iou_thr: float = 0.5, score_thr: float | None = None,
                   complete_only: bool = False) -> dict:
    """Score a pipeline's predictions {(video, frame): [box]} on reviewer verdicts (see the module docstring).

    n_known = predictions with a known outcome (match a confirmed or rejected box, or lie on a frame_complete
    frame); n_unknown = the rest (left out of AP / precision); unknown_share = n_unknown / (n_known + n_unknown).
    Two candidates are comparable only when their unknown shares are similar: one that puts its false positives
    where nobody looked is not penalised for them. complete_only=True scores on frame_complete frames only, where
    every prediction is known (unknown_share 0), so every candidate is judged on equal footing."""
    frames: dict[tuple[str, int], dict] = {}
    for r in reviews:
        f = frames.setdefault((r["video_id"], int(r["frame"])), {"conf": [], "rej": [], "complete": False})
        if r["verdict"] == "accept":
            f["conf"].append((r["label"], r["pred_box"]))
        elif r["verdict"] in ("correct", "missed"):
            f["conf"].append((r["label"], r["box"]))
        elif r["verdict"] == "reject":
            f["rej"].append((r["label"], r["pred_box"]))
        f["complete"] |= bool(r.get("frame_complete"))
    if complete_only:
        frames = {k: f for k, f in frames.items() if f["complete"]}
    scores, tp, ious = [], [], []
    n_conf = n_unknown = 0
    for key, f in frames.items():
        ps = sorted(preds.get(key) or [], key=lambda b: -float(b.get("score") or 0.0))
        if score_thr is not None:
            ps = [b for b in ps if float(b.get("score") or 0.0) >= score_thr]
        n_conf += len(f["conf"])
        used: set[int] = set()
        for b in ps:
            same = [(j, iou(b["box"], c[1])) for j, c in enumerate(f["conf"])
                    if j not in used and (not b.get("label") or b["label"] == c[0])]
            j, v = max(same, key=lambda x: x[1], default=(None, 0.0))
            if j is not None and v >= iou_thr:
                used.add(j)
                scores.append(float(b.get("score") or 0.0))
                tp.append(True)
                ious.append(v)
            elif f["complete"] or any(iou(b["box"], rb) >= iou_thr for _, rb in f["rej"]):
                scores.append(float(b.get("score") or 0.0))
                tp.append(False)
            else:
                n_unknown += 1
    n_tp = sum(tp)
    n_known = len(tp)
    return {"ap50_reviewed": average_precision(scores, tp, n_conf) if n_conf else None,
            "precision_known": n_tp / len(tp) if tp else None,
            "recall_reviewed": n_tp / n_conf if n_conf else None,
            "mean_iou": float(np.mean(ious)) if ious else None,
            "n_confirmed": n_conf, "n_known_preds": len(tp), "n_unknown_preds": n_unknown,
            "n_known": n_known, "n_unknown": n_unknown,
            "unknown_share": n_unknown / (n_known + n_unknown) if n_known + n_unknown else None,
            "n_frames": len(frames), "n_frames_complete": sum(1 for f in frames.values() if f["complete"]),
            "complete_only": bool(complete_only)}


def verdict_summary(reviews: list[dict]) -> dict:
    """The reviewed pipeline's own numbers: accept / correct / reject / missed rates and the IoU of corrections."""
    n = len([r for r in reviews if r["verdict"] != "missed"])
    c = {v: sum(r["verdict"] == v for r in reviews) for v in ("accept", "reject", "correct", "missed")}
    corr = [iou(r["pred_box"], r["box"]) for r in reviews if r["verdict"] == "correct"]
    return {"n_boxes": n, **c,
            "precision": (c["accept"] + c["correct"]) / n if n else None,   # the object was there
            "exact_rate": c["accept"] / n if n else None,                    # usable without an edit
            "mean_iou_corrected": float(np.mean(corr)) if corr else None}


# ---- label runs (the agent loop and `autolabel boxes review-export / review-import`) -----------------------------
def export_key(run_id: str) -> str:
    return f"box_review_export:{run_id}"


def export_run(ctx, run_id: str, path: str | Path, budget: int | None = None, score_thr: float | None = None) -> dict:
    """Write the review file of a box label run: the boxes of the windows QC routed to review (every box of the
    run when it was never routed), at most boxes.review_max_per_class per class and keyframe. The operating
    threshold defaults to the pipeline's fitted score_thr (0.3 when none). Records {path, exported, boxes,
    capped} in state box_review_export:<run> so the review step knows what is pending: `exported` = lines written
    (what review_status counts as pending), `boxes` = boxes in those windows before the cap."""
    from autolabel.boxes.executor import result_from_predictions
    from autolabel.qc.router import REVIEW

    run = ctx.store.run(run_id)
    if not run:
        raise ValueError(f"unknown run {run_id!r}")
    pipe = run.get("pipeline") or {}
    rows = ctx.store.predictions(run_id)
    routed = any(r.get("qc_status") not in (None, "unrouted") for r in rows)
    if routed:
        rows = [r for r in rows if r.get("qc_status") == REVIEW]
    thr = score_thr if score_thr is not None else ((pipe.get("calibration") or {}).get("score_thr") or 0.3)
    from autolabel.boxes.spec import box_spec

    bs = box_spec(ctx)
    res = result_from_predictions(rows, pipe.get("id"))
    n = export_review(ctx, res, path, run_id=run_id, budget=budget, score_thr=float(thr))
    total, kept = n_boxes(res), n_boxes(cap_boxes(res, bs.review_max_per_class, bs.merge_iou))
    info = {"path": str(path), "exported": n, "windows": len(rows), "routed": routed, "score_thr": float(thr),
            "boxes": total, "max_per_class": bs.review_max_per_class, "capped": total - kept}
    ctx.store.set_state(ctx.concept, export_key(run_id), info)
    return info


def review_status(ctx, run_id: str) -> dict:
    """Exported boxes of a label run vs. verdicts imported for it (missed-object lines are extra, not answers)."""
    from autolabel.boxes.gt import box_reviews

    exp = ctx.store.get_state(ctx.concept, export_key(run_id)) or {}
    revs = box_reviews(ctx, run_id=run_id)
    answered = len({(r["video_id"], int(r["frame"]), tuple(r["pred_box"] or ())) for r in revs
                    if r["verdict"] != "missed"})
    exported = int(exp.get("exported") or 0)
    return {"exported": exported, "answered": answered, "pending": max(0, exported - answered),
            "missed": sum(r["verdict"] == "missed" for r in revs), "path": exp.get("path"), "reviews": len(revs)}


def feedback(ctx, run_id: str) -> dict:
    """The feedback step for box concepts: the reviewed pipeline's verdict summary (precision, exact rate, IoU of
    corrections). Verdicts already became review GT on import; the ranker re-ranks the library on them."""
    import json as _json
    from collections import Counter

    from autolabel.boxes.gt import box_reviews
    from autolabel.store import now

    revs = box_reviews(ctx, run_id=run_id)
    run = ctx.store.run(run_id) or {}
    report = {"run_id": run_id, "concept": ctx.concept, "label_type": ctx.spec.label_type,
              "pipeline_id": (run.get("pipeline") or {}).get("id"), "created_at": now(),
              "reviews": {"rows": len(revs), "frames": len({(r["video_id"], r["frame"]) for r in revs}),
                          "reviewers": dict(Counter(str(r["reviewer"]) for r in revs))},
              "verdicts": {v: sum(r["verdict"] == v for r in revs) for v in ("accept", "reject", "correct", "missed")},
              "summary": verdict_summary(revs) if revs else None}
    path = ctx.paths.reports / f"feedback-{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json.dumps(report, indent=1, default=str))
    report["report_path"] = str(path)
    ctx.store.log(ctx.concept, "feedback", {"run_id": run_id, "label_type": ctx.spec.label_type,
                                            "reviews": len(revs), "summary": report["summary"], "report": str(path)})
    return report
