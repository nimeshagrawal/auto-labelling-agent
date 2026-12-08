"""Segment-Anything family adapter: box-prompted masks (`segment_boxes`) and, for SAM3, text-prompted
detection (`detect_boxes`, SAM3 "concept" segmentation returns boxes + masks for a noun phrase).

Why several backends: transformers 4.57 (host 4.57.0, vLLM image 4.57.3) has SamModel / Sam2Model but no SAM3
classes, and the only SAM weights in the HF cache are facebook/sam3 (+ sam3.1, video multiplex only). SAM3 loads in
two places that work offline:

  backend "sam3"          Meta's sam3 package, present only in the local `sam3:latest` image. Our generic model
                          server runs inside that image (compose service sam3, code bind-mounted), so SAM3 speaks the
                          usual /infer contract (kind http). Box prompts and text "concept" prompts, same calls as
                          that image's own sam3_server.py.
  backend "ultralytics"   ultralytics 8.4 on the host (SAM3Predictor / SAM2Predictor / SAM Predictor picked from the
                          checkpoint name), box prompts only. Used for AUTOLABEL_INPROCESS=1 runs on the host.
  backend "auto"          (default) sam3 when the package imports, else ultralytics; same checkpoint (sam3.pt).
  backend "transformers"  SamModel / Sam2Model by hf_id, for when SAM / SAM2 weights in HF format are on disk.

segment_boxes request: images = frame files; params.boxes = one list of [x1, y1, x2, y2] per image; optional
params.labels (one list of phrases per image; SAM3 conditions the mask on the text when params.use_labels);
params.mask_format = "rle" (default) | "polygon" | "both". One WindowResult per image:
attributes = {"W", "H", "masks": [{"rle", "polygon"?, "score", "box" (tight box of the mask, None if empty),
"area"} aligned with the input boxes]}, score = mean mask score.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from autolabel.boxes.geometry import iou, mask_polygons, rle_box, rle_encode
from autolabel.models.adapters.detection import DetectorAdapter
from autolabel.models.contract import WindowResult


def _mask_entry(mask: np.ndarray | None, score: float, fmt: str) -> dict:
    if mask is None or not mask.any():
        return {"rle": None, "score": float(score), "box": None, "area": 0}
    rle = rle_encode(mask)
    out = {"rle": rle if fmt in ("rle", "both") else None, "score": round(float(score), 4), "box": rle_box(rle),
           "area": int(mask.sum())}
    if fmt in ("polygon", "both"):
        out["polygon"] = mask_polygons(mask)
    return out


def _np(x):
    """torch tensor / numpy array / list -> numpy array (float for scores and boxes, as-is for masks)."""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach()
        if hasattr(x, "float") and str(getattr(x, "dtype", "")) in ("torch.bfloat16", "torch.float16"):
            x = x.float()
        x = x.cpu().numpy()
    return np.asarray(x)


def _mask_tight_box(m) -> list[float] | None:
    ys, xs = np.nonzero(np.asarray(m, dtype=bool))
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def pick_for_box(prompt, boxes, scores) -> int | None:
    """Index of the output that belongs to the prompt box: the highest IoU with it, ties broken by score.
    SAM3 returns every instance it finds (a box prompt also acts as an exemplar), so taking the top score
    anywhere in the frame would give two prompted objects the same mask."""
    best, best_key = None, None
    for j, b in enumerate(boxes):
        s = float(scores[j]) if scores is not None and j < len(scores) else 0.0
        v = iou(list(map(float, prompt)), list(map(float, b))) if b is not None else 0.0
        key = (round(v, 6), s)
        if best_key is None or key > best_key:
            best, best_key = j, key
    return best


class _Sam3Backend:
    """Meta's sam3 package (inside the sam3:latest image), same calls as that image's own sam3_server.py."""

    def __init__(self, ckpt: str):
        import torch
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.torch = torch
        self.model = build_sam3_image_model(device="cuda", checkpoint_path=ckpt, load_from_HF=False)
        self.proc = Sam3Processor(self.model, confidence_threshold=0.0, device="cuda")

    def _state(self, file: str, thr: float):
        from PIL import Image

        im = Image.open(file).convert("RGB")
        self.proc.set_confidence_threshold(thr)
        return im.size, self.proc.set_image(im)

    def segment(self, file: str, boxes: list, labels: list | None, thr: float):
        torch = self.torch
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            (W, H), state = self._state(file, thr)
            for i, (x1, y1, x2, y2) in enumerate(boxes):
                self.proc.reset_all_prompts(state)
                if labels and i < len(labels) and labels[i]:
                    state = self.proc.set_text_prompt(str(labels[i]), state)
                norm = [(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
                state = self.proc.add_geometric_prompt(state=state, box=norm, label=True)
                if state.get("masks") is not None and len(state["masks"]) > 0:
                    masks = _np(state["masks"])
                    masks = masks[:, 0] if masks.ndim == 4 else masks
                    masks = masks.astype(bool)
                    scores = _np(state.get("scores"))
                    scores = scores.reshape(-1) if scores is not None else np.ones(len(masks))
                    bx = _np(state.get("boxes"))
                    boxes = ([list(map(float, bx[i])) for i in range(len(masks))]
                             if bx is not None and len(bx) == len(masks) else [_mask_tight_box(m) for m in masks])
                    j = pick_for_box([x1, y1, x2, y2], boxes, scores)
                    out.append((masks[j], float(scores[j])))
                else:
                    out.append((None, 0.0))
        return W, H, out

    def concepts(self, file: str, queries: list[str], thr: float, want_masks: bool):
        torch = self.torch
        dets, masks = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            (W, H), state = self._state(file, thr)
            for q in queries:
                self.proc.reset_all_prompts(state)
                state = self.proc.set_text_prompt(q, state)
                bx, ms, sc = state.get("boxes"), state.get("masks"), state.get("scores")
                if bx is None or len(bx) == 0:
                    continue
                for i in range(len(bx)):
                    dets.append({"concept": q, "box": [float(v) for v in bx[i].tolist()],
                                 "score": float(sc[i].item())})
                    if want_masks:
                        masks.append(ms[i, 0].cpu().numpy().astype(bool))
        return W, H, dets, (masks if want_masks else None)


class _UltralyticsBackend:
    def __init__(self, ckpt: str, half: bool = True):
        from ultralytics.models.sam import Predictor, SAM2Predictor, SAM3Predictor

        stem = Path(ckpt).stem
        cls = SAM3Predictor if "sam3" in stem else SAM2Predictor if "sam2" in stem else Predictor
        self.pred = cls(overrides=dict(model=ckpt, task="segment", mode="predict", half=half, verbose=False,
                                       save=False, device=0))
        self.pred.setup_model(None, verbose=False)   # build now, not on the first request
        self._warm_up()

    def _warm_up(self) -> None:
        """The first predict compiles / tunes kernels (~18 s for SAM3): pay it at load, before /health answers."""
        import tempfile

        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "warm.jpg")
            Image.new("RGB", (64, 48)).save(f)
            self.segment(f, [[8, 8, 40, 40]], None, 0.0)

    def segment(self, file: str, boxes: list, labels, thr: float):
        from PIL import Image

        W, H = Image.open(file).size
        self.pred.set_image(file)
        out = []
        try:
            for b in boxes:   # one prompt per call: batched box prompts can merge objects
                r = self.pred(bboxes=[list(map(float, b))])[0]
                if r.masks is None or not len(r.masks.data):
                    out.append((None, 0.0))
                    continue
                conf = _np(r.boxes.conf).reshape(-1) if r.boxes is not None and len(r.boxes) else None
                masks = _np(r.masks.data).astype(bool)
                xyxy = _np(r.boxes.xyxy) if conf is not None and getattr(r.boxes, "xyxy", None) is not None else None
                boxes = ([list(map(float, xyxy[i])) for i in range(len(masks))]
                         if xyxy is not None and len(xyxy) == len(masks) else [_mask_tight_box(m) for m in masks])
                j = pick_for_box(b, boxes, conf) if len(masks) > 1 else 0
                out.append((masks[j], float(conf[j]) if conf is not None and j < len(conf) else 1.0))
        finally:
            self.pred.reset_image()
        return W, H, out


class _TransformersBackend:
    def __init__(self, hf_id: str):
        import torch
        from transformers import AutoProcessor

        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(hf_id)
        try:
            from transformers import Sam2Model

            self.model = Sam2Model.from_pretrained(hf_id).cuda().eval()
        except Exception:   # not a SAM2 checkpoint
            from transformers import SamModel

            self.model = SamModel.from_pretrained(hf_id).cuda().eval()

    def segment(self, file: str, boxes: list, labels, thr: float):
        from PIL import Image

        torch = self.torch
        im = Image.open(file).convert("RGB")
        inp = self.proc(images=im, input_boxes=[[list(map(float, b)) for b in boxes]], return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = self.model(**inp, multimask_output=False)
        masks = self.proc.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu())[0]
        scores = o.iou_scores[0].reshape(len(boxes), -1)[:, 0].float().cpu().tolist()
        return im.size[0], im.size[1], [(np.asarray(masks[i]).reshape(masks.shape[-2:]) > 0, scores[i])
                                        for i in range(len(boxes))]


class SamAdapter(DetectorAdapter):
    default_threshold = 0.3

    def __init__(self, entry, cfg, paths, registry=None):
        super().__init__(entry, cfg, paths, registry)
        p = entry.params
        name = p.get("backend", "auto")
        if name == "auto":   # the sam3 package exists only in the sam3:latest image; the host has ultralytics
            try:
                import sam3  # noqa: F401

                name = "sam3"
            except ImportError:
                name = "ultralytics"
        self.backend_name = name
        if name == "sam3":
            self.backend = _Sam3Backend(str(p["checkpoint"]))
        elif name == "ultralytics":
            self.backend = _UltralyticsBackend(str(p["checkpoint"]), bool(p.get("half", True)))
        elif name == "transformers":
            self.backend = _TransformersBackend(p["hf_id"])
        else:
            raise ValueError(f"{entry.id}: unknown SAM backend {name!r}")

    # ---- box-prompted masks ----------------------------------------------------------------------------------
    def segment_boxes(self, req):
        p = {**self.entry.params, **req.params}
        boxes = p.get("boxes")
        if not req.images or boxes is None or len(boxes) != len(req.images):
            raise ValueError("segment_boxes needs images and params.boxes (one list of boxes per image)")
        labels = p.get("labels") or [None] * len(req.images)
        fmt, thr = str(p.get("mask_format", "rle")), float(p.get("mask_threshold", 0.0))
        res = []
        for f, bs, ls in zip(req.images, boxes, labels):
            if not bs:
                from PIL import Image

                W, H = Image.open(f).size
                res.append(WindowResult(score=None, attributes={"W": W, "H": H, "masks": []}))
                continue
            W, H, outs = self.backend.segment(f, [list(b) for b in bs], ls if p.get("use_labels") else None, thr)
            masks = [_mask_entry(m, s, fmt) for m, s in outs]
            res.append(WindowResult(score=float(np.mean([m["score"] for m in masks])) if masks else None,
                                    attributes={"W": W, "H": H, "masks": masks}))
        return res, {"backend": self.backend_name}

    # ---- SAM3 text-prompted detection (concept segmentation) --------------------------------------------------
    def _detect(self, files: list[str], queries: list[str], p: dict) -> list[dict]:
        if not hasattr(self.backend, "concepts"):
            raise ValueError(f"{self.entry.id}: text-prompted detect_boxes needs the sam3 backend "
                             f"(this process uses {self.backend_name})")
        thr = float(p.get("box_threshold", self.default_threshold))
        want = bool(p.get("return_masks"))
        fmt = str(p.get("mask_format", "rle"))
        out = []
        for f in files:
            W, H, dets, masks = self.backend.concepts(f, queries, thr, want)
            d = {"boxes": [[round(float(v), 1) for v in x["box"]] for x in dets],
                 "scores": [round(float(x["score"]), 3) for x in dets],
                 "labels": [str(x["concept"]) for x in dets], "W": W, "H": H}
            if want:
                d["masks"] = [_mask_entry(m, x["score"], fmt) for m, x in zip(masks, dets)]
            out.append(d)
        return out
