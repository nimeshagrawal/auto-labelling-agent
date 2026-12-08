"""Box and mask geometry: IoU, NMS, compact masks (COCO uncompressed RLE), polygons.

Boxes are [x1, y1, x2, y2] in pixels of the 4 fps frame they were drawn on (x2 > x1, y2 > y1).
Masks are COCO-style uncompressed RLE {"size": [H, W], "counts": [...]}: column-major (Fortran order) run lengths
starting with a run of zeros, so pycocotools.mask.frPyObjects can read them; an empty mask is counts [H*W].
"""
from __future__ import annotations

import numpy as np


def box_area(b) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = float(iw) * float(ih)
    u = box_area(a) + box_area(b) - inter
    return inter / u if u > 0 else 0.0


def iou_matrix(A, B) -> np.ndarray:
    A = np.asarray(A, dtype=float).reshape(-1, 4)
    B = np.asarray(B, dtype=float).reshape(-1, 4)
    if not len(A) or not len(B):
        return np.zeros((len(A), len(B)))
    iw = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = iw * ih
    aa = np.clip(A[:, 2] - A[:, 0], 0, None) * np.clip(A[:, 3] - A[:, 1], 0, None)
    ab = np.clip(B[:, 2] - B[:, 0], 0, None) * np.clip(B[:, 3] - B[:, 1], 0, None)
    u = aa[:, None] + ab[None, :] - inter
    return np.where(u > 0, inter / np.where(u > 0, u, 1), 0.0)


def nms(boxes, scores, thr: float = 0.5, labels=None) -> list[int]:
    """Greedy NMS; indices kept, best score first. With labels, boxes only suppress boxes of the same label."""
    order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
    keep: list[int] = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) <= thr or (labels is not None and labels[i] != labels[j]) for j in keep):
            keep.append(i)
    return keep


def clip_box(b, W: float, H: float) -> list[float]:
    return [min(max(float(b[0]), 0.0), W), min(max(float(b[1]), 0.0), H),
            min(max(float(b[2]), 0.0), W), min(max(float(b[3]), 0.0), H)]


def valid_box(b) -> bool:
    return (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
            and b[2] > b[0] and b[3] > b[1])


# ---- masks ----------------------------------------------------------------------------------------------------
def rle_encode(mask) -> dict:
    m = np.asarray(mask, dtype=bool)
    H, W = m.shape
    flat = m.flatten(order="F").astype(np.uint8)
    if flat.size == 0:
        return {"size": [H, W], "counts": []}
    change = np.flatnonzero(np.diff(flat)) + 1
    runs = np.diff(np.concatenate([[0], change, [flat.size]])).tolist()
    if flat[0] == 1:
        runs = [0] + runs
    return {"size": [int(H), int(W)], "counts": [int(r) for r in runs]}


def rle_decode(rle: dict) -> np.ndarray:
    H, W = rle["size"]
    flat = np.zeros(H * W, dtype=bool)
    pos, val = 0, False
    for r in rle["counts"]:
        if val:
            flat[pos:pos + r] = True
        pos += r
        val = not val
    return flat.reshape((W, H)).T


def rle_area(rle: dict) -> int:
    return int(sum(rle["counts"][1::2]))


def rle_box(rle: dict) -> list[float] | None:
    """Tight [x1, y1, x2, y2] of a mask (pixel edges), None when empty."""
    m = rle_decode(rle)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def resize_mask(m, H: int, W: int) -> np.ndarray:
    """Nearest-neighbour resize of a boolean mask to H x W (pixel centres map to the nearest source pixel)."""
    m = np.asarray(m, dtype=bool)
    h, w = m.shape
    if (h, w) == (H, W):
        return m
    ys = np.minimum((np.arange(H) + 0.5) * h / H, h - 1).astype(int) if H else np.zeros(0, int)
    xs = np.minimum((np.arange(W) + 0.5) * w / W, w - 1).astype(int) if W else np.zeros(0, int)
    return m[ys[:, None], xs[None, :]]


def mask_iou(a: dict, b: dict, resize: bool = False) -> float:
    """IoU of two RLE masks. Different sizes raise, unless resize=True: then b is resized (nearest) to a's size
    (a GT mask drawn on another resolution than the prediction's frame)."""
    ma, mb = rle_decode(a), rle_decode(b)
    if ma.shape != mb.shape:
        if not resize:
            raise ValueError(f"mask sizes differ: {ma.shape} vs {mb.shape}")
        mb = resize_mask(mb, *ma.shape)
    u = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / u) if u else 0.0


def mask_polygons(mask, tolerance: float = 1.0) -> list[list[float]]:
    """Outer contours as flat [x1, y1, x2, y2, ...] lists (needs OpenCV; [] without it)."""
    try:
        import cv2
    except ImportError:   # pragma: no cover - cv2 is on the host and in the images we use
        return []
    m = np.asarray(mask, dtype=np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        c = cv2.approxPolyDP(c, tolerance, True)
        if len(c) >= 3:
            out.append([float(v) for v in c.reshape(-1)])
    return out


def fuse_boxes(lists: list[list[dict]], weights: list[float], iou_thr: float = 0.55) -> list[dict]:
    """Weighted box fusion of several detectors' boxes on one image ({"box", "score", "label", ...} each).

    Per class, boxes of all detectors are clustered greedily by IoU (highest score first); the fused box is the
    score x weight weighted mean of the cluster, the fused score sum(weight x the detector's best score in the
    cluster) / sum(weights): an object only one detector found keeps a lower score than one all of them found.
    Other fields (e.g. a mask) come from the cluster's best-scoring box."""
    total = float(sum(weights)) or 1.0
    by_cls: dict[str, list] = {}
    for m, boxes in enumerate(lists):
        for b in boxes:
            by_cls.setdefault(b["label"], []).append((float(b["score"]), m, b))
    out = []
    for label, items in by_cls.items():
        items.sort(key=lambda t: -t[0])
        clusters: list[dict] = []
        for s, m, b in items:
            best, best_iou = None, 0.0
            for cl in clusters:
                v = iou(cl["box"], b["box"])
                if v > best_iou:
                    best, best_iou = cl, v
            if best is not None and best_iou >= iou_thr:
                best["members"].append((s, m, b))
                ws = [x[0] * weights[x[1]] + 1e-9 for x in best["members"]]
                best["box"] = [sum(w * x[2]["box"][i] for w, x in zip(ws, best["members"])) / sum(ws)
                               for i in range(4)]
            else:
                clusters.append({"box": [float(v) for v in b["box"]], "members": [(s, m, b)]})
        for cl in clusters:
            per_model: dict[int, float] = {}
            for s, m, _ in cl["members"]:
                per_model[m] = max(per_model.get(m, 0.0), s)
            top = cl["members"][0][2]
            out.append({**top, "label": label, "box": [float(v) for v in cl["box"]],
                        "score": sum(weights[m] * s for m, s in per_model.items()) / total,
                        "n_models": len(per_model)})
    return out
