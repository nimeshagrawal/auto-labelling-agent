"""Shared open-vocabulary detector logic (Grounding-DINO, MM-Grounding-DINO, OWLv2, SAM3 concept mode).

A detector adapter only implements `_detect(files, queries, params) -> list[dict]` (one dict per image:
{"boxes": [[x1, y1, x2, y2], ...], "scores": [...], "labels": [query, ...], "W", "H"} in pixel coordinates of
the image). This base turns it into the `detect_boxes` task in three shapes:

  images mode   req.images given (no windows): one WindowResult per image,
                attributes = {"boxes", "scores", "labels", "W", "H"} (+ "masks" when the model returns them).
                This is what the box path (autolabel.boxes.executor) uses: it picks the keyframes itself.
  frames mode   req.windows + params.return_frames: one WindowResult per window, keyframes sampled at
                params.det_fps (>= 1) from the 4 fps frames dir, attributes = {"frames": [{"frame", "t", "W", "H",
                "boxes", "scores", "labels"}]}, score = best box score in the window.
  crop mode     req.windows, no return_frames: the original temporal `crops` role (square crop around the focus
                object + touching context objects; score = focus/tool touch score). Kept byte-compatible with the
                Grounding-DINO adapter the temporal bake-off has cached outputs for.

Labels are always mapped back to the caller's query strings (Grounding-DINO returns sub-phrases such as "razor"
for the query "a razor"), so downstream code can map queries to classes without fuzzy matching.
"""
from __future__ import annotations

import re

from autolabel.boxes.geometry import nms
from autolabel.media.video import window_frames
from autolabel.models.adapters.base import Adapter
from autolabel.models.contract import WindowResult

MIN_DET_FPS = 1.0   # keyframe floor for box labelling (the frames themselves are 4 fps)
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"a", "an", "the", "of"}


def split_prompt(prompt: str) -> list[str]:
    """'a human face. a hand. a razor.' -> ['a human face', 'a hand', 'a razor']."""
    return [q.strip() for q in str(prompt or "").split(".") if q.strip()]


def join_queries(queries: list[str]) -> str:
    """Grounding-DINO prompt format: lower case, every phrase ended by a period."""
    return " ".join(q.strip().lower().rstrip(".") + "." for q in queries if q.strip())


def queries_from_params(p: dict) -> list[str]:
    q = p.get("queries")
    if isinstance(q, str):
        q = split_prompt(q)
    q = [str(x).strip() for x in (q or []) if str(x).strip()]
    return q or split_prompt(p.get("prompt", ""))


def map_label(label: str, queries: list[str]) -> str:
    """Return the query a detector's (sub-)phrase belongs to: exact, then most shared content words."""
    lab = str(label or "").strip().lower()
    low = [q.lower().strip() for q in queries]
    if lab in low:
        return queries[low.index(lab)]
    words = set(_WORD.findall(lab)) - _STOP
    best, best_n = None, 0
    for q, ql in zip(queries, low):
        n = len(words & (set(_WORD.findall(ql)) - _STOP))
        if n > best_n or (n == best_n and n > 0 and best is not None and len(ql) < len(best.lower())):
            best, best_n = q, n
    return best if best is not None else str(label)


def keyframe_step(fps: float, det_fps: float) -> int:
    det_fps = float(det_fps)
    if det_fps < MIN_DET_FPS:
        raise ValueError(f"det_fps={det_fps:g} < {MIN_DET_FPS:g}: box keyframes must be sampled at >= 1 fps")
    return max(1, int(round(float(fps) / det_fps)))


def top_k(det: dict, k: int | None) -> dict:
    """Keep the k highest-scoring boxes of one image's detections (k None/0 = all)."""
    if not k or len(det.get("scores", [])) <= k:
        return det
    order = sorted(range(len(det["scores"])), key=lambda i: -det["scores"][i])[:int(k)]
    out = dict(det)
    for f in ("boxes", "scores", "labels", "masks"):
        if f in det and det[f] is not None:
            out[f] = [det[f][i] for i in order]
    return out


class DetectorAdapter(Adapter):
    """Subclasses implement _detect; legacy crop mode needs the focus/context params (see grounding_dino)."""

    default_threshold = 0.2

    def _detect(self, files: list[str], queries: list[str], p: dict) -> list[dict]:  # pragma: no cover
        raise NotImplementedError

    def _detect_mapped(self, files: list[str], queries: list[str], p: dict) -> list[dict]:
        dets = self._detect(files, queries, p) if files else []
        k = p.get("max_dets")
        out = []
        for d in dets:
            d = dict(d)
            d["labels"] = [map_label(l, queries) for l in d.get("labels", [])]
            if p.get("nms_iou") and len(d.get("scores", [])) > 1:   # OWLv2 has no NMS of its own
                keep = nms(d["boxes"], d["scores"], float(p["nms_iou"]), d["labels"])
                for f in ("boxes", "scores", "labels", "masks"):
                    if d.get(f) is not None:
                        d[f] = [d[f][i] for i in keep]
            out.append(top_k(d, int(k) if k else None))
        return out

    def detect_boxes(self, req):
        p = {**self.entry.params, **req.params}
        queries = queries_from_params(p)
        if not queries:
            raise ValueError(f"{self.entry.id} detect_boxes needs params.queries (or params.prompt)")
        if req.images and not req.windows:
            dets = self._detect_mapped(list(req.images), queries, p)
            res = [WindowResult(score=max(d["scores"], default=0.0),
                                label=(d["labels"][d["scores"].index(max(d["scores"]))] if d["scores"] else None),
                                attributes=d) for d in dets]
            return res, {"queries": queries}
        if p.get("return_frames"):
            return self._frames_mode(req, p, queries), {"queries": queries}
        return self._crop_mode(req, p), {}

    def _frames_mode(self, req, p: dict, queries: list[str]) -> list[WindowResult]:
        step = keyframe_step(req.fps, p.get("det_fps", 1))
        res = []
        for t0, t1 in req.windows:
            a = int(round(t0 * req.fps))
            files = window_frames(req.frames_dir, req.fps, t0, t1)[::step]
            dets = self._detect_mapped(files, queries, p)
            frames = []
            for j, d in enumerate(dets):
                k = a + j * step
                frames.append({"frame": k, "t": round(k / req.fps, 4), **d})
            best = max((s for f in frames for s in f["scores"]), default=0.0)
            res.append(WindowResult(t0=t0, t1=t1, score=float(best), attributes={"frames": frames}))
        return res

    def _crop_mode(self, req, p: dict) -> list[WindowResult]:
        """Per window: the crop around the focus (person / hand) and the context objects, and the touch score (the
        focus box overlapping a context box, min of the two scores) used by touch:<detector> pipelines. Grounding-DINO
        overrides this with its single-prompt call; any detector with _detect gets it here (OWLv2's hand-on-mop was the
        best mopping-interaction signal on the floor-cleaning test, our benchmark log 11.3)."""
        from autolabel.models.adapters.grounding_dino import crop_box, touch_score

        queries = queries_from_params(p)
        focus, context = p.get("focus", "person"), list(p.get("context", []))
        step = keyframe_step(req.fps, p.get("det_fps", 1))
        res = []
        for t0, t1 in req.windows:
            files = window_frames(req.frames_dir, req.fps, t0, t1)[::step]
            dets = self._detect_mapped(files, queries, p) if files else []
            W = next((d["W"] for d in dets if d.get("W")), 0)
            H = next((d["H"] for d in dets if d.get("H")), 0)
            box = crop_box(dets, focus, context, W, H) if dets and W and H else None
            res.append(WindowResult(t0=t0, t1=t1, score=touch_score(dets, focus, context),
                                    attributes={"crop": box, "W": W, "H": H,
                                                "n_focus": sum(focus in l for d in dets for l in d["labels"])}))
        return res
