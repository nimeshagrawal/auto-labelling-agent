"""Open-vocabulary detector adapter (Grounding-DINO and MM-Grounding-DINO, both via transformers'
AutoModelForZeroShotObjectDetection).

Trials: as a classifier ("tool box touching the face box") it is weak (AUC ~0.80), so its temporal role in the
library is `crops`: a tight square crop around the focus object (face) plus touching context objects
(hand, razor), which the VLM then classifies (crop mode, unchanged).

For box labelling (label_type bbox_track / mask) the same adapter returns per-frame boxes for text queries
(images mode or frames mode, see adapters.detection). MM-Grounding-DINO large
(openmmlab-community/mm_grounding_dino_large_all) is the strongest open-vocab detector we measured (in-house
benchmark: +2.6 phrase-matched F1 over OWLv2-large); it loads through the same class.
"""
from __future__ import annotations

import numpy as np

from autolabel.media.video import window_frames
from autolabel.models.adapters.detection import DetectorAdapter, join_queries
from autolabel.models.contract import WindowResult


def _inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def crop_box(dets: list[dict], focus: str, context: list[str], W: int, H: int, min_score: float = 0.3):
    """Square crop around the focus boxes (+ context boxes touching them); None when the focus is absent."""
    faces, others = [], []
    for d in dets:
        for bb, s, lab in zip(d["boxes"], d["scores"], d["labels"]):
            lab = str(lab)
            if focus in lab and s >= min_score:
                faces.append((s, bb))
            elif any(c in lab for c in context) and s >= min_score:
                others.append((s, bb))
    if not faces:
        return None
    fb = np.array([b for _, b in sorted(faces, key=lambda x: -x[0])[:4]])
    x1, y1, x2, y2 = fb[:, 0].min(), fb[:, 1].min(), fb[:, 2].max(), fb[:, 3].max()
    ex = [x1 - (x2 - x1) * 0.5, y1 - (y2 - y1) * 0.5, x2 + (x2 - x1) * 0.5, y2 + (y2 - y1) * 0.5]
    for _, ob in others:
        if ob[2] > ex[0] and ob[0] < ex[2] and ob[3] > ex[1] and ob[1] < ex[3]:
            x1, y1, x2, y2 = min(x1, ob[0]), min(y1, ob[1]), max(x2, ob[2]), max(y2, ob[3])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = min(max(max(x2 - x1, y2 - y1) * 1.4, 0.45 * H), W, H)
    x = int(np.clip(cx - s / 2, 0, W - s))
    y = int(np.clip(cy - s / 2, 0, H - s))
    return [x, y, int(s) // 2 * 2]


def touch_score(dets: list[dict], focus: str, context: list[str]) -> float:
    best = 0.0
    for d in dets:
        faces = [(s, b) for b, s, l in zip(d["boxes"], d["scores"], d["labels"]) if focus in str(l)]
        tools = [(s, b) for b, s, l in zip(d["boxes"], d["scores"], d["labels"])
                 if any(c in str(l) for c in context if c not in ("hand",))]
        for fs, fb in faces:
            w, h = fb[2] - fb[0], fb[3] - fb[1]
            ex = [fb[0] - 0.25 * w, fb[1] - 0.1 * h, fb[2] + 0.25 * w, fb[3] + 0.35 * h]
            for ts, tb in tools:
                if _inter(ex, tb) > 0:
                    best = max(best, min(fs, ts))
    return float(best)


class GroundingDinoAdapter(DetectorAdapter):
    def __init__(self, entry, cfg, paths, registry=None):
        super().__init__(entry, cfg, paths, registry)
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        torch.set_num_threads(int(cfg["resources"]["torch_threads"]))
        p = entry.params
        self.proc = AutoProcessor.from_pretrained(p["hf_id"])
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(p["hf_id"]).cuda().eval()
        self.batch = int(p.get("batch", 4))

    def _detect_raw(self, files: list[str], prompt: str, box_thr: float, text_thr: float) -> list[dict]:
        torch = self.torch
        from PIL import Image

        out = []
        for i in range(0, len(files), self.batch):
            ims = [Image.open(f).convert("RGB") for f in files[i:i + self.batch]]
            inp = self.proc(images=ims, text=[prompt] * len(ims), return_tensors="pt").to("cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = self.model(**inp)
            pp = self.proc.post_process_grounded_object_detection(
                o, inp.input_ids, threshold=box_thr, text_threshold=text_thr, target_sizes=[im.size[::-1] for im in ims])
            for p, im in zip(pp, ims):
                labels = p.get("text_labels", p.get("labels"))
                out.append({"boxes": [[round(float(v), 1) for v in b] for b in p["boxes"].tolist()],
                            "scores": [round(float(s), 3) for s in p["scores"].tolist()],
                            "labels": [str(l) for l in labels], "W": im.size[0], "H": im.size[1]})
        return out

    def _detect(self, files: list[str], queries: list[str], p: dict) -> list[dict]:
        thr = float(p.get("box_threshold", 0.2))
        return self._detect_raw(files, join_queries(queries), thr, float(p.get("text_threshold", thr)))

    def _crop_mode(self, req, p: dict):
        prompt, focus, context = p["prompt"], p.get("focus", "face"), list(p.get("context", []))
        step = max(1, int(req.fps // int(p.get("det_fps", 1))))
        res = []
        for t0, t1 in req.windows:
            files = window_frames(req.frames_dir, req.fps, t0, t1)[::step]
            dets = self._detect_raw(files, prompt, float(p.get("box_threshold", 0.2)),
                                    float(p.get("text_threshold", 0.2)))
            W = next((d["W"] for d in dets if "W" in d), 0)
            H = next((d["H"] for d in dets if "H" in d), 0)
            box = crop_box(dets, focus, context, W, H) if dets else None
            res.append(WindowResult(t0=t0, t1=t1, score=touch_score(dets, focus, context),
                                    attributes={"crop": box, "W": W, "H": H,
                                                "n_focus": sum(focus in l for d in dets for l in d["labels"])}))
        return res
