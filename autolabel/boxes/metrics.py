"""Box / mask metrics against GT boxes, and the single number the ranker sorts box pipelines by.

Inputs are frame-keyed: preds {(video, frame): [{"box", "score", "label", "mask"?, "W"?, "H"?}]} and
gt {(video, frame): [{"box", "label", "mask"?, "W"?, "H"?}]} (boxes.gt.gt_frames). Only GT frames count: they are
the exhaustively annotated ones, so a prediction there that matches nothing is a false positive. A GT frame the
pipeline produced no entry for counts all its GT boxes as missed (reported as `missing_frames`).

Matching is greedy by score at an IoU threshold, one GT per prediction, class-aware (a prediction without a label
matches any class). AP is the all-point interpolated area under precision/recall (VOC 2010+), averaged over the
classes that have GT.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from autolabel.boxes.geometry import iou, mask_iou

PRIMARY = "ap50"   # what the ranker maximises for bbox_track (mask_ap50 for mask)


def _scaled(g: dict, p_wh: tuple | None) -> list[float]:
    b = g["box"]
    if p_wh and g.get("W") and g.get("H") and (g["W"], g["H"]) != p_wh:
        sx, sy = p_wh[0] / g["W"], p_wh[1] / g["H"]
        return [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
    return list(b)


def _pair_iou(p: dict, g: dict, use_masks: bool, p_wh) -> float:
    if use_masks:
        if not p.get("mask") or not g.get("mask"):
            return 0.0
        return mask_iou(p["mask"], g["mask"], resize=True)   # GT drawn on another resolution: resized (nearest)
    return iou(p["box"], _scaled(g, p_wh))


def match_frame(preds: list[dict], gts: list[dict], thr: float = 0.5, use_masks: bool = False,
                class_aware: bool = True) -> list[tuple[int, int | None, float]]:
    """[(pred index, matched gt index or None, iou)] in descending score order."""
    order = sorted(range(len(preds)), key=lambda i: -float(preds[i].get("score") or 0.0))
    used: set[int] = set()
    out = []
    for i in order:
        p = preds[i]
        p_wh = (p["W"], p["H"]) if p.get("W") and p.get("H") else None
        best, best_j = 0.0, None
        for j, g in enumerate(gts):
            if j in used or (class_aware and p.get("label") and g.get("label") and p["label"] != g["label"]):
                continue
            v = _pair_iou(p, g, use_masks, p_wh)
            if v > best:
                best, best_j = v, j
        if best_j is not None and best >= thr:
            used.add(best_j)
            out.append((i, best_j, best))
        else:
            out.append((i, None, best))
    return out


def average_precision(scores: list[float], tp: list[bool], n_gt: int) -> float | None:
    if n_gt <= 0:
        return None
    if not scores:
        return 0.0
    o = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    t = np.asarray(tp, dtype=float)[o]
    ctp, cfp = np.cumsum(t), np.cumsum(1 - t)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _collect(preds: dict, gt: dict, thr: float, use_masks: bool, class_aware: bool):
    """Per class: (scores, tp flags, n_gt, matched ious); plus missing frames."""
    per: dict[str, dict] = {}
    missing = 0

    def cls(x) -> str:
        return (x or "_") if class_aware else "_"

    for key, gts in gt.items():
        ps = preds.get(key)
        if ps is None:
            missing += 1
            ps = []
        for g in gts:
            per.setdefault(cls(g.get("label")), {"s": [], "tp": [], "n": 0, "ious": []})["n"] += 1
        for i, j, v in match_frame(ps, gts, thr, use_masks, class_aware):
            lab = cls(gts[j].get("label") if j is not None else ps[i].get("label"))
            d = per.setdefault(lab, {"s": [], "tp": [], "n": 0, "ious": []})
            d["s"].append(float(ps[i].get("score") or 0.0))
            d["tp"].append(j is not None)
            if j is not None:
                d["ious"].append(v)
    return per, missing


def best_f1_threshold(scores: list[float], tp: list[bool], n_gt: int) -> tuple[float | None, float]:
    """Score threshold with the best F1 (keep score >= thr); (None, 0.0) without predictions or GT."""
    if not scores or n_gt <= 0:
        return None, 0.0
    o = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    s = np.asarray(scores, dtype=float)[o]
    t = np.asarray(tp, dtype=float)[o]
    ctp = np.cumsum(t)
    k = np.arange(1, len(s) + 1)
    f1 = 2 * ctp / (k + n_gt)
    # only cut between distinct scores
    valid = np.r_[s[1:] < s[:-1], True]
    f1 = np.where(valid, f1, -1)
    b = int(np.argmax(f1))
    return float(s[b]), float(f1[b])


def evaluate(preds: dict, gt: dict, iou_thr: float = 0.5, score_thr: float | None = None, use_masks: bool = False,
             class_aware: bool = True) -> dict:
    """Box (or mask, use_masks=True) metrics on the GT frames. score_thr None = the best-F1 threshold (reported)."""
    per, missing = _collect(preds, gt, iou_thr, use_masks, class_aware)
    n_gt = sum(d["n"] for d in per.values())
    aps = {c: average_precision(d["s"], d["tp"], d["n"]) for c, d in per.items()}
    aps = {c: a for c, a in aps.items() if a is not None}
    scores = [s for d in per.values() for s in d["s"]]
    tps = [t for d in per.values() for t in d["tp"]]
    fitted, _ = best_f1_threshold(scores, tps, n_gt)
    thr = fitted if score_thr is None else float(score_thr)
    keep = [t for s, t in zip(scores, tps) if thr is not None and s >= thr]
    tp = sum(keep)
    fp = len(keep) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / n_gt if n_gt else 0.0
    ious = [v for d in per.values() for v in d["ious"]]
    # AP over IoU 0.5:0.95 (COCO style) on boxes only (cheap enough on frame-level sets)
    ap5095 = None
    if not use_masks and n_gt:
        vals = []
        for t in np.arange(0.5, 0.96, 0.05):
            p2, _ = _collect(preds, gt, float(t), False, class_aware)
            a = [average_precision(d["s"], d["tp"], d["n"]) for d in p2.values()]
            a = [x for x in a if x is not None]
            vals.append(float(np.mean(a)) if a else 0.0)
        ap5095 = float(np.mean(vals))
    # frame-level presence: does the pipeline say "there is an object" on frames that have one?
    fs, fy = [], []
    for key, gts in gt.items():
        ps = preds.get(key) or []
        fs.append(max((float(p.get("score") or 0.0) for p in ps), default=0.0))
        fy.append(bool(gts))
    frame_ap = average_precision(fs, fy, sum(fy)) if any(fy) else None
    # frame identification per class (tagging): does the frame show the class, by its best box score, wherever
    # the box is; compare with the box AP of the same class to see how much is lost to localisation
    fr_cls: dict[str, float] = {}
    for c in sorted({g.get("label") for gts in gt.values() for g in gts if g.get("label")}):
        cs, cy = [], []
        for key, gts in gt.items():
            ps = preds.get(key) or []
            cs.append(max((float(p.get("score") or 0.0) for p in ps if not class_aware or p.get("label") == c),
                          default=0.0))
            cy.append(any(g.get("label") == c for g in gts))
        a = average_precision(cs, cy, sum(cy)) if any(cy) else None
        if a is not None:
            fr_cls[c] = a
    best_ious = []   # localisation quality independent of the threshold: best IoU of any prediction per GT box
    for key, gts in gt.items():
        ps = preds.get(key) or []
        for g in gts:
            best_ious.append(max((_pair_iou(p, g, use_masks, (p.get("W"), p.get("H")) if p.get("W") else None)
                                  for p in ps if not (class_aware and p.get("label") and g.get("label")
                                                      and p["label"] != g["label"])), default=0.0))
    pre = "mask_" if use_masks else ""
    return {
        f"{pre}ap50" if iou_thr == 0.5 else f"{pre}ap@{iou_thr:g}": float(np.mean(list(aps.values()))) if aps else None,
        f"{pre}ap50_95": ap5095,
        f"{pre}per_class_ap": aps,
        f"{pre}precision": prec, f"{pre}recall": rec,
        f"{pre}f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        f"{pre}score_thr": thr,
        f"{pre}mean_iou": float(np.mean(ious)) if ious else None,          # matched pairs (IoU >= iou_thr)
        f"{pre}mean_best_iou": float(np.mean(best_ious)) if best_ious else None,
        f"{pre}recall_any": float(np.mean([v >= iou_thr for v in best_ious])) if best_ious else None,
        "frame_ap": frame_ap,
        "frame_per_class_ap": fr_cls,   # tagging accuracy per class
        "frame_map": float(np.mean(list(fr_cls.values()))) if fr_cls else None,
        "n_gt": n_gt, "n_pred": len(scores), "n_frames": len(gt), "missing_frames": missing,
    }


def primary(metrics: dict, label_type: str = "bbox_track") -> float | None:
    """The ranking number of a box pipeline: AP50 (bbox_track) or mask AP50 (mask, falls back to box AP50)."""
    if label_type == "mask" and metrics.get("mask_ap50") is not None:
        return metrics["mask_ap50"]
    return metrics.get("ap50")


def review_effort(preds: dict, gt: dict, fit_keys, apply_keys, iou_thr: float = 0.5, use_masks: bool = False,
                  precision: float = 0.95, max_loss: float = 0.05, click_s: float = 2.0, draw_s: float = 7.0,
                  mode: str = "safe") -> dict:
    """What a reviewer still does when the engine pre-labels, against labelling from scratch, with known GT.

    Thresholds are fitted per class on `fit_keys` (the labelled seed frames; classes with < 10 correct boxes there use
    the all-class thresholds): auto-accept at score >= the lowest score whose boxes above it are >= `precision`
    correct, auto-reject below the score that loses <= `max_loss` of the correct boxes. On `apply_keys` (frames whose GT
    the engine never saw): accepted boxes are kept unseen (their wrong ones stay as errors), rejected boxes are dropped
    unseen, the rest is one click each (keep / delete), and every GT box no kept box matches is drawn by hand.
    Seconds are an estimate (`click_s` per review click, `draw_s` per drawn box); the counts are exact.
    mode "min_effort": per class, the (accept, reject) pair that costs the reviewer least on the seed frames (clicks +
    drawn boxes) while the auto-accepted boxes stay >= `precision` correct there."""
    def scored(keys):
        out = []   # (class, score, matched gt?, frame key, gt index)
        for key in keys:
            gts, ps = gt.get(key) or [], preds.get(key) or []
            for i, j, _ in match_frame(ps, gts, iou_thr, use_masks):
                out.append((ps[i].get("label") or "_", float(ps[i].get("score") or 0.0), j is not None, key, j))
        return out

    def thresholds(rows):
        if not rows:
            return 1.01, 0.0
        s = np.asarray([r[1] for r in rows])
        tp = np.asarray([r[2] for r in rows], bool)
        o = np.argsort(-s, kind="stable")
        prec = np.cumsum(tp[o]) / np.arange(1, len(o) + 1)
        ok = np.flatnonzero(prec >= precision)
        hi = float(s[o][ok[-1]]) if len(ok) else 1.01
        pos = np.sort(s[tp])
        lo = float(pos[int(np.floor(max_loss * len(pos)))]) if len(pos) else 0.0
        return hi, min(lo, hi)

    def cheapest(rows, n_gt_fit):
        s = np.asarray([r[1] for r in rows])
        tp = np.asarray([r[2] for r in rows], bool)
        cands = np.unique(np.concatenate([np.quantile(s, np.linspace(0, 1, 21)), [1.01, 0.0], thresholds(rows)]))
        best = (float("inf"), 1.01, 0.0)
        for hi in cands:
            a = s >= hi
            if a.any() and tp[a].mean() < precision:
                continue
            for lo in cands[cands <= hi]:
                kept = a | ((s >= lo) & ~a)
                cost = ((s >= lo) & ~a).sum() * click_s + (n_gt_fit - (tp & kept).sum()) * draw_s
                if cost < best[0]:
                    best = (cost, float(hi), float(lo))
        return best[1], best[2]

    fit = scored(fit_keys)
    fit_gt = Counter(g.get("label") or "_" for k in fit_keys for g in (gt.get(k) or []))
    if mode == "min_effort":
        default = cheapest(fit, sum(fit_gt.values())) if fit else (1.01, 0.0)
    else:
        default = thresholds(fit)
    by_cls = {}
    for c in {r[0] for r in fit}:
        rows = [r for r in fit if r[0] == c]
        if sum(r[2] for r in rows) < 10:
            by_cls[c] = default
        else:
            by_cls[c] = cheapest(rows, fit_gt[c]) if mode == "min_effort" else thresholds(rows)
    test = scored(apply_keys)
    n_gt = sum(len(gt.get(k) or []) for k in apply_keys)
    acc = rej = rev = acc_wrong = rej_lost = 0
    found = set()
    for c, s, tp, key, j in test:
        hi, lo = by_cls.get(c, default)
        if s >= hi:
            acc += 1
            acc_wrong += not tp
            if tp:
                found.add((key, j))
        elif s < lo:
            rej += 1
            rej_lost += tp
        else:
            rev += 1
            if tp:
                found.add((key, j))   # the reviewer keeps it
    draws = n_gt - len(found)
    effort = rev * click_s + draws * draw_s
    scratch = n_gt * draw_s
    return {"n_gt": n_gt, "n_pred": len(test), "auto_accept": acc, "auto_reject": rej, "review": rev,
            "accepted_wrong": acc_wrong, "accepted_precision": (acc - acc_wrong) / acc if acc else None,
            "rejected_correct": rej_lost, "gt_found_by_model": len(found), "gt_to_draw": draws,
            "draw_share": draws / n_gt if n_gt else None, "review_clicks": rev,
            "effort_s": effort, "from_scratch_s": scratch, "time_saved": 1 - effort / scratch if scratch else None,
            "mode": mode, "thresholds": {"default": default, "classes": len(by_cls)}}
