"""Window- and segment-level metrics. UNSURE windows are always excluded from scoring."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from autolabel.schema import UNSURE, scores_to_segments, window_labels_to_segments


def window_metrics(labels: list[str | None], scores: list[float], positive: str, thr: float = 0.5,
                   exclude: tuple = (UNSURE, None), weights: list[float] | None = None) -> dict:
    """labels: per-window GT label (None/unsure skipped); scores: per-window probability-like score."""
    keep = [i for i, lab in enumerate(labels) if lab not in exclude and scores[i] is not None]
    lab = np.array([labels[i] for i in keep], dtype=object)
    s = np.array([float(scores[i]) for i in keep], dtype=np.float64)
    w = None if weights is None else np.array([weights[i] for i in keep], dtype=np.float64)
    y = lab == positive
    out = {"n": int(len(y)), "pos": int(y.sum())}
    if len(y) == 0:
        return out
    pred = s >= thr
    wv = np.ones(len(y)) if w is None else w   # weights reach every metric, not only AUC/AP
    tp, fp, fn = float(wv[pred & y].sum()), float(wv[pred & ~y].sum()), float(wv[~pred & y].sum())
    P = tp / (tp + fp) if tp + fp > 0 else 0.0
    R = tp / (tp + fn) if tp + fn > 0 else 0.0
    out.update(precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-9), thr=thr)
    if 0 < y.sum() < len(y):
        out["auc"] = float(roc_auc_score(y, s, sample_weight=w))
        out["ap"] = float(average_precision_score(y, s, sample_weight=w))
        p, r, t = precision_recall_curve(y, s, sample_weight=w)
        f = 2 * p * r / np.maximum(p + r, 1e-9)
        k = int(np.argmax(f[:-1])) if len(t) else 0
        out["best_f1"] = float(f[k])
        out["best_thr"] = float(t[k]) if len(t) else thr
    out["fp_rate_by_class"] = {str(c): float(wv[pred & (lab == c)].sum() / max(wv[lab == c].sum(), 1e-12))
                               for c in sorted(set(lab.tolist())) if c != positive}
    return out


def segment_metrics(gt_by_video: dict[str, list[str | None]], scores_by_video: dict[str, list[float]], positive: str,
                    window_s: float, thr: float = 0.5, iou: float = 0.5) -> dict:
    """Event-level P/R/F1: predicted segments (merged windows >= thr) matched to GT positive segments at IoU."""
    tp = n_pred = n_gt = 0
    for vid, labs in gt_by_video.items():
        if vid not in scores_by_video:
            continue
        gts = [s for s in window_labels_to_segments([l if l else "" for l in labs], window_s, skip=("",))
               if s["label"] == positive]
        sc = scores_by_video[vid][:len(labs)]
        # windows nobody labelled (None) or marked unsure cannot produce false positives
        sc = [0.0 if (x is None or labs[i] in (None, UNSURE)) else x for i, x in enumerate(sc)]
        preds = scores_to_segments(sc, window_s, thr=thr)
        n_gt += len(gts)
        n_pred += len(preds)
        used = set()
        for p in preds:
            for j, g in enumerate(gts):
                if j in used:
                    continue
                inter = max(0.0, min(p["t1"], g["t1"]) - max(p["t0"], g["t0"]))
                union = max(p["t1"], g["t1"]) - min(p["t0"], g["t0"])
                if union > 0 and inter / union >= iou:
                    used.add(j)
                    tp += 1
                    break
    P = tp / max(n_pred, 1)
    R = tp / max(n_gt, 1)
    return {"seg_precision": P, "seg_recall": R, "seg_f1": 2 * P * R / max(P + R, 1e-9), "n_gt_segments": n_gt,
            "n_pred_segments": n_pred, "iou": iou}


# ---- Platt calibration ---------------------------------------------------------------------------------------
# cal = {"a", "b", "x": "logit" | "raw", "eps"}: p = sigmoid(a * z + b) with z = the score's input transform.
#   "raw"    z = score. For unbounded scores (zero-shot logits), where sigmoid(a*z+b) reaches all of (0, 1).
#   "logit"  z = log(p / (1 - p)) on p clipped to [eps, 1 - eps]. For scores that are already probabilities
#            (VLM p_yes, students): on a raw p in [0, 1] the fit is bounded to [sigmoid(b), sigmoid(a + b)]
#            (shaving_face, Qwen3-VL: a=5.737, b=-3.840 -> [0.021, 0.869]), so a QC band high of 0.9 was
#            unreachable and no window was ever auto-accepted as positive. In logit space the fit reaches
#            both ends again; eps (1e-4 -> |z| <= 9.21) bounds the hard 0/1 a VLM gives without logprobs.
# A missing "x" means "raw" (calibrations stored before the transform existed); cal None = pass-through.
PLATT_EPS = 1e-4
PLATT_SPACES = ("logit", "raw")


def platt_space(scores) -> str:
    """The input transform fit_platt picks: "logit" when every score is within [0, 1], else "raw"."""
    s = np.asarray([x for x in scores if x is not None], dtype=np.float64)
    return "logit" if s.size and bool(np.all((s >= 0.0) & (s <= 1.0))) else "raw"


def platt_z(scores, x: str = "raw", eps: float = PLATT_EPS) -> np.ndarray:
    """The calibration input z for scores (array in, array out) under transform x."""
    s = np.asarray(scores, dtype=np.float64)
    if x == "raw":
        return s
    if x == "logit":
        p = np.clip(s, eps, 1.0 - eps)
        return np.log(p / (1.0 - p))
    raise ValueError(f"unknown Platt input transform {x!r} (expected one of {PLATT_SPACES})")


def _sigmoid(t: float) -> float:
    """Overflow-free logistic (a large a * z must give 0 or 1, not a RuntimeWarning)."""
    if t >= 0:
        return 1.0 / (1.0 + float(np.exp(-t)))
    e = float(np.exp(t))
    return e / (1.0 + e)


def fit_platt(scores: list[float], y: list[bool], x: str | None = None, eps: float = PLATT_EPS) -> dict | None:
    """1-D logistic calibration of a score into a probability: {"a", "b", "x", "eps"} (see PLATT_EPS above).

    x=None picks the input transform from the scores (platt_space): "logit" when all are within [0, 1]
    (VLM probabilities, students), else "raw" (zero-shot logits). Single-class y -> None (pass-through)."""
    from sklearn.linear_model import LogisticRegression

    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    if len(set(y.tolist())) < 2:   # nothing to calibrate against: None = pass scores through unchanged
        return None
    x = platt_space(s) if x is None else x
    z = platt_z(s, x, eps).reshape(-1, 1)
    m = LogisticRegression(C=100.0, max_iter=2000).fit(z, y)
    return {"a": float(m.coef_[0, 0]), "b": float(m.intercept_[0]), "x": x, "eps": float(eps)}


FUSE = "fuse"   # calibration "x" of a fused pipeline: classifier and prefilter scores combined


def is_fused(cal: dict | None) -> bool:
    return isinstance(cal, dict) and cal.get("x") == FUSE


def fit_fusion(cls_scores, pre_scores, y, eps: float = PLATT_EPS) -> dict | None:
    """2-input logistic calibration p = sigmoid(a * logit(classifier) + c * logit(prefilter) + b), for a pipeline
    whose prefilter is a trained student and whose classifier is a VLM (both probabilities). Single-class -> None."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y, dtype=int)
    if len(set(y.tolist())) < 2:
        return None
    Z = np.stack([platt_z(cls_scores, "logit", eps), platt_z(pre_scores, "logit", eps)], axis=1)
    m = LogisticRegression(C=100.0, max_iter=2000).fit(Z, y)
    return {"x": FUSE, "a": float(m.coef_[0, 0]), "c": float(m.coef_[0, 1]), "b": float(m.intercept_[0]),
            "eps": float(eps)}


def apply_fusion(score: float | None, pre: float | None, cal: dict) -> float | None:
    """A fitted fusion (fit_fusion) on one window; None when either score is missing or it is not fitted yet."""
    if score is None or pre is None:
        return None
    if "a" not in cal:   # not fitted yet: a two-VLM pipeline (fuse:<v1>+<v2>) averages until a bake-off fits weights
        if cal.get("default") != "mean":
            return None
        w = float(cal.get("w", 0.5))   # weight of the classifier score (video-level bake-off picks it)
        return w * float(score) + (1 - w) * float(pre)
    eps = float(cal.get("eps") or PLATT_EPS)
    z = float(cal["a"]) * float(platt_z(float(score), "logit", eps)) + float(cal["c"]) * float(
        platt_z(float(pre), "logit", eps)) + float(cal["b"])
    return _sigmoid(z)


def apply_platt(score: float, cal: dict | None) -> float:
    """sigmoid(a * z + b) with z from cal["x"] (missing = "raw"); cal None: probabilities pass through, other
    scores (logits) go through a plain sigmoid."""
    if score is None:
        return None
    if not cal:
        return float(score) if 0.0 <= score <= 1.0 else _sigmoid(float(score))
    if is_fused(cal):
        raise ValueError("a fused calibration needs the prefilter score too: use apply_fusion")
    z = float(platt_z(float(score), cal.get("x") or "raw", float(cal.get("eps") or PLATT_EPS)))
    return _sigmoid(float(cal["a"]) * z + float(cal["b"]))
