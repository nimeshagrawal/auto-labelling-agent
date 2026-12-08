"""Run box / mask pipelines over keyframes, with a per-stage cache (like orchestrator.executor for windows).

Keyframes: every round(fps / det_fps)-th frame of ctx.frames_dir(video) (4 fps JPEGs; det_fps >= 1), or exactly the
frames asked for (GT frames during a bake-off, reviewed frames when the ranker shadow-scores).

Cache: data/cache/boxes/<key>/<video>.json = {"frames": {"<frame>": result}, "timing_s", "n"}; key = sha1 of the
model, version, model-affecting registry params, task, stage params and, for segmenter / verifier stages, the
detector stage's key. Changing queries or thresholds re-runs only what they affect.

Output of run(): {"frames": {video: {frame: {"t", "W", "H", "boxes": [box]}}}, "cost": {role: seconds},
"n_frames": n} with box = {"box", "score", "det_score", "label" (box class), "query", "mask"?, "det_box"?,
"verify"?}. `score` is what metrics rank by: the detector score, or sqrt(det score * VLM p_yes) when verified.
A box whose verifier answer failed (VLM "ERR", no p_yes) is dropped from that run (never kept at its raw detector
score) and its failed answer is never cached, so the next run asks again.

Stage order is execution order for segmenter and verifier: detector -> segmenter -> verifier (masks for every box,
as box:<det>+seg:<sam> pipelines always did; with the segmenter's params.min_score only for detector boxes at or
above it) or detector -> verifier -> segmenter (box:<det>+verify:<vlm>+seg:<sam>):
then only boxes whose verified score is >= the segmenter's params.min_score (default: the verifier's min_score) get
a mask, so segmenter time follows the verified boxes; the others keep their box without a mask. Their segment
cache is keyed by the verifier stage and that floor too, and each frame's entry by the exact boxes sent.
"""
from __future__ import annotations

import glob
import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path

from autolabel.boxes.geometry import clip_box, nms
from autolabel.boxes.spec import box_spec
from autolabel.models.contract import InferRequest
from autolabel.orchestrator.pipeline import Pipeline, Stage

FUSE_IOU = 0.55   # boxes of different detectors with IoU >= this are one object (geometry.fuse_boxes)
log = logging.getLogger(__name__)

NON_MODEL_PARAMS = frozenset({"concurrency", "timeout", "timeout_s", "retries", "retry_wait_s", "batch",
                              "batch_size", "api_key", "media_root", "half", "send_files", "chunk"})   # transport
CHUNK = 64            # images per detect / segment request
STAGE_TRANSPORT_PARAMS = frozenset({"chunk"})
MAX_SIDE = 2048       # longer frames go to detectors as a downscaled copy (boxes scaled back)   # stage params that change how, not what, a model answers
VERIFY_CHUNK = 256    # crops per verifier request
MIN_CROP = 224        # crops are upscaled to at least this side for the VLM
MAX_CROP = 640        # ... and downscaled to at most this side and MAX_CROP_PIXELS: a VLM gains nothing from more,
MAX_CROP_PIXELS = 640 * 360   # and vLLM sizes its image buffers for a bounded image (the low-memory profile: 640x360);
                              # larger crops (a square 640 x 640 one) crashed Qwen3-VL ("masked scatter")


def _sha(blob) -> str:
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:16]


def verify_failed(result) -> bool:
    """A verifier answer that is a model failure (VLM "ERR ..." text or no p_yes), not a verdict."""
    return not isinstance(result, dict) or result.get("p_yes") is None or \
        str(result.get("text") or "").startswith("ERR")


class BoxExecutor:
    def __init__(self, ctx, manage_models: bool = True):
        self.ctx, self.manage_models = ctx, manage_models
        self.bs = box_spec(ctx)
        self.root = ctx.paths.cache / "boxes"
        self._files: dict[str, list[str]] = {}

    # ---- frames ----------------------------------------------------------------------------------------------
    def frame_files(self, vid: str) -> list[str]:
        if vid not in self._files:
            self._files[vid] = sorted(glob.glob(os.path.join(str(self.ctx.frames_dir(vid)), "*.jpg")))
        return self._files[vid]

    def keyframes(self, vid: str, det_fps: float, frames=None) -> list[int]:
        n = len(self.frame_files(vid))
        if frames is not None:
            return sorted({int(k) for k in frames if 0 <= int(k) < n})
        from autolabel.models.adapters.detection import keyframe_step

        return list(range(0, n, keyframe_step(self.ctx.fps, det_fps)))

    # ---- cache -----------------------------------------------------------------------------------------------
    def key(self, stage: Stage, parent: str | None = None) -> str:
        e = self.ctx.registry[stage.model]
        return _sha({"model": e.id, "version": e.version, "task": stage.task,
                     "params": {k: v for k, v in stage.params.items() if k not in STAGE_TRANSPORT_PARAMS},
                     "entry_params": {k: v for k, v in sorted((e.params or {}).items()) if k not in NON_MODEL_PARAMS},
                     "fps": self.ctx.fps, "parent": parent})

    def _path(self, key: str, vid: str) -> Path:
        return self.root / key / f"{vid}.json"

    @staticmethod
    def _load(path: Path) -> dict:
        try:
            with open(path) as f:
                d = json.load(f)
            return {"frames": dict(d.get("frames") or {}), "timing_s": float(d.get("timing_s") or 0.0)}
        except FileNotFoundError:
            return {"frames": {}, "timing_s": 0.0}
        except (OSError, ValueError) as e:
            log.warning("ignoring unreadable box cache %s (%s)", path, e)
            return {"frames": {}, "timing_s": 0.0}

    @staticmethod
    def _save(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump({**data, "n": len(data["frames"])}, f)
        os.replace(tmp, path)

    def _ensure(self, model_id: str) -> None:
        if self.manage_models:
            from autolabel.orchestrator.executor import ensure_model

            ensure_model(self.ctx, model_id, True)

    def _cached(self, stage: Stage, key: str, vid: str, ids: list, call, cacheable=None) -> tuple[dict, float]:
        """ids -> cached results; `call(missing ids) -> (results, timing)` fills the gaps. Results failing
        `cacheable(result)` (failed model answers) are returned for this call but never cached, so they are retried."""
        path = self._path(key, vid)
        have = self._load(path)
        if cacheable is not None:   # a failure cached by an older version is retried too
            have["frames"] = {k: r for k, r in have["frames"].items() if cacheable(r)}
        missing = [i for i in ids if str(i) not in have["frames"]]
        spent = 0.0
        fresh: dict = {}
        if missing:
            self._ensure(stage.model)
            self.ctx.check_stop()
            res, spent = call(missing)
            fresh = {str(i): r for i, r in res.items()}
            cache = self._load(path)
            if cacheable is not None:
                cache["frames"] = {k: r for k, r in cache["frames"].items() if cacheable(r)}
            cache["frames"].update({k: r for k, r in fresh.items() if cacheable is None or cacheable(r)})
            cache["timing_s"] += spent
            self._save(path, cache)
            have = cache
        got = {**have["frames"], **fresh}
        return {i: got[str(i)] for i in ids if str(i) in got}, spent

    # ---- stages ----------------------------------------------------------------------------------------------
    @staticmethod
    def _fit(src: str, out: Path, max_side: int | None = None) -> tuple[str, float]:
        """(image to send, scale): a frame whose longest side exceeds max_side goes as a downscaled copy (written
        once): detectors downscale anyway, and some (SAM3) run out of GPU memory on 6000 x 4000 photos."""
        max_side = int(max_side or MAX_SIDE)
        from PIL import Image

        with Image.open(src) as im:
            W, H = im.size
            if max(W, H) <= max_side:
                return src, 1.0
            sc = max_side / max(W, H)
            dst = out / f"{hashlib.sha1(str(src).encode()).hexdigest()[:16]}_{max_side}.jpg"
            if not dst.exists():
                out.mkdir(parents=True, exist_ok=True)
                im.convert("RGB").resize((round(W * sc), round(H * sc))).save(dst, quality=95)
        return str(dst), sc

    def _tiles(self, src: str, n: int, overlap: float, out: Path) -> list[tuple[str, int, int, int, int]]:
        """n x n overlapping crops of a frame (written once): [(path, x0, y0, x1, y1)] in frame pixels."""
        from PIL import Image

        out.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            W, H = im.size
            tw, th = min(W, math.ceil(W / n * (1 + overlap))), min(H, math.ceil(H / n * (1 + overlap)))
            res = []
            for i in range(n):
                for j in range(n):
                    x0 = round(i * (W - tw) / max(1, n - 1))
                    y0 = round(j * (H - th) / max(1, n - 1))
                    p = out / f"{i}{j}.jpg"
                    if not p.exists():
                        im.convert("RGB").crop((x0, y0, x0 + tw, y0 + th)).save(p, quality=95)
                    res.append((str(p), x0, y0, x0 + tw, y0 + th))
        return res

    def _detect(self, stage: Stage, vid: str, frames: list[int]) -> tuple[dict, float]:
        """Detector answers per keyframe. params.tiles = n > 1 also runs the detector on an n x n grid of crops
        overlapping by params.tile_overlap (default 0.2) and adds their boxes in frame coordinates, except boxes
        cut by an inner crop edge (the full frame or a neighbouring crop has that object whole): small objects
        that the detector's input downscaling loses are found on the crops."""
        files = self.frame_files(vid)
        n = int(stage.params.get("tiles", 1) or 1)
        overlap = float(stage.params.get("tile_overlap", 0.2))
        params = {k: v for k, v in stage.params.items() if k not in ("det_fps", "tiles", "tile_overlap", "chunk")}
        tile_root = self.root / "tiles" / self.key(stage) / vid
        chunk = int(stage.params.get("chunk") or CHUNK)   # images per request (smaller: less detector memory)

        def detect(images: list[str]) -> tuple[list, float]:
            sent = [self._fit(f, tile_root.parent / "fit") if not params.get("return_masks") else (f, 1.0)
                    for f in images]
            out, t = [], 0.0
            for a in range(0, len(sent), chunk):
                part = sent[a:a + chunk]
                resp = self.ctx.client(stage.model).infer(InferRequest(
                    task="detect_boxes", video_id=vid, images=[f for f, _ in part], fps=self.ctx.fps, params=params))
                if len(resp.results) != len(part):
                    raise RuntimeError(f"{stage.model} returned {len(resp.results)} results for {len(part)} images")
                for (_, sc), r in zip(part, resp.results):
                    d = dict(r.attributes)
                    if sc != 1.0:   # boxes back in the frame's own pixels
                        d["boxes"] = [[v / sc for v in b] for b in d.get("boxes", [])]
                        d["W"], d["H"] = (round(d["W"] / sc) if d.get("W") else None,
                                          round(d["H"] / sc) if d.get("H") else None)
                    out.append(d)
                t += float(resp.timing_s or 0.0)
            return out, t

        def call(missing):
            full, t = detect([files[k] for k in missing])
            out = dict(zip(missing, full))
            if n <= 1:
                return out, t
            tiles = {k: self._tiles(files[k], n, overlap, tile_root / str(k)) for k in missing}
            flat = [(k, tl) for k in missing for tl in tiles[k]]
            res, t2 = detect([tl[0] for _, tl in flat])
            for (k, (_, x0, y0, x1, y1)), r in zip(flat, res):
                W, H = out[k].get("W"), out[k].get("H")
                d = out[k] = {**out[k], "boxes": list(out[k].get("boxes", [])),
                              "scores": list(out[k].get("scores", [])), "labels": list(out[k].get("labels", []))}
                d.pop("masks", None)   # tile boxes carry no full-frame masks: masks come from a segmenter stage
                for b, sc, lab in zip(r.get("boxes", []), r.get("scores", []), r.get("labels", [])):
                    bx = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                    cut = ((x0 > 0 and b[0] <= 2) or (y0 > 0 and b[1] <= 2) or (W and x1 < W and bx[2] >= x1 - 2)
                           or (H and y1 < H and bx[3] >= y1 - 2))
                    if not cut:
                        d["boxes"].append(bx)
                        d["scores"].append(float(sc))
                        d["labels"].append(lab)
            return out, t + t2

        return self._cached(stage, self.key(stage), vid, frames, call)

    def _segment(self, stage: Stage, parent: str, vid: str, boxes: dict[int, list[dict]],
                 signed: bool = False) -> tuple[dict, float]:
        """Masks per frame for the given boxes. signed: cache entries are keyed "<frame>|<sha of its boxes>", for
        box sets that can change between runs (verified boxes: a failed verifier answer is retried next run)."""
        files = self.frame_files(vid)
        ids = {(f"{k}|{_sha([b['box'] for b in bs])}" if signed else k): k for k, bs in boxes.items() if bs}

        def call(missing):
            out, t = {}, 0.0
            for a in range(0, len(missing), CHUNK):
                part = missing[a:a + CHUNK]
                ks = [ids[i] for i in part]
                resp = self.ctx.client(stage.model).infer(InferRequest(
                    task="segment_boxes", video_id=vid, images=[files[k] for k in ks], fps=self.ctx.fps,
                    params={**{k: v for k, v in stage.params.items() if k not in ("refine_box", "min_score")},
                            "boxes": [[b["box"] for b in boxes[k]] for k in ks],
                            "labels": [[b["label"] for b in boxes[k]] for k in ks]}))
                out.update({i: r.attributes for i, r in zip(part, resp.results)})
                t += float(resp.timing_s or 0.0)
            return out, t

        got, t = self._cached(stage, self.key(stage, parent), vid, list(ids), call)
        return {ids[i]: r for i, r in got.items()}, t

    @staticmethod
    def _apply_masks(seg: Stage, boxes: dict[int, list[dict]], sres: dict) -> None:
        for k, r in sres.items():
            for b, m in zip(boxes[k], (r or {}).get("masks", [])):
                if m.get("rle"):
                    b["mask"] = m["rle"]
                b["mask_score"] = m.get("score")
                if seg.params.get("refine_box") and m.get("box"):
                    b["det_box"], b["box"] = b["box"], [float(v) for v in m["box"]]

    def _crop(self, src: str, box: list[float], pad: float, out: Path) -> None:
        from PIL import Image

        im = Image.open(src).convert("RGB")
        W, H = im.size
        w, h = box[2] - box[0], box[3] - box[1]
        x1, y1, x2, y2 = clip_box([box[0] - pad * w, box[1] - pad * h, box[2] + pad * w, box[3] + pad * h], W, H)
        c = im.crop((int(x1), int(y1), max(int(x1) + 1, int(math.ceil(x2))), max(int(y1) + 1, int(math.ceil(y2)))))
        s = max(1.0, MIN_CROP / max(1, min(c.size)))   # small crops up to MIN_CROP on the short side
        s = min(s, MAX_CROP / max(c.size),             # long side at most MAX_CROP, area at most MAX_CROP_PIXELS
                math.sqrt(MAX_CROP_PIXELS / max(1, c.size[0] * c.size[1])))
        if s != 1:
            c = c.resize((max(1, round(c.size[0] * s)), max(1, round(c.size[1] * s))))
        out.parent.mkdir(parents=True, exist_ok=True)
        c.save(out, quality=92)

    def _verify(self, stage: Stage, det_key: str, vid: str, boxes: dict[int, list[dict]]) -> tuple[dict, float]:
        """p_yes per box ("<frame>:<box index>" -> score or None) for boxes with det_score >= min_score.

        The VLM adapter's images mode reads frames_dir at the request fps, so each class gets a crops dir where
        crop i is "frame" i and is asked as window [i / fps, (i + 1) / fps): one crop per question."""
        files, fps = self.frame_files(vid), self.ctx.fps
        p = stage.params
        min_s, pad = float(p.get("min_score", 0.05)), float(p.get("pad", 0.25))
        todo: dict[str, list[tuple[str, int, int]]] = {}
        for k, bs in boxes.items():
            for j, b in enumerate(bs):
                if b["det_score"] >= min_s:
                    todo.setdefault(b["label"], []).append((f"{k}:{j}", k, j))
        out, spent = {}, 0.0
        for cls, items in sorted(todo.items()):
            question = self.bs.verify_question(cls)
            params = {"prompt": question, "vocab": {"positive_label": cls, "hard_negatives": []}, "mode": "images",
                      "n_frames": 1}
            vstage = Stage(stage.model, stage.task, stage.role, {**params, "pad": pad, "max_crop": [MAX_CROP, MAX_CROP_PIXELS]})
            key = self.key(vstage, det_key)
            crops_dir = self.root / "crops" / key / vid

            def call(missing, items=items, crops_dir=crops_dir, params=params):
                # rebuild the crops dir for exactly the missing boxes (the dir is scratch, results are cached)
                if crops_dir.exists():
                    for f in crops_dir.glob("*.jpg"):
                        f.unlink()
                where = {bid: (k, j) for bid, k, j in items}
                for i, bid in enumerate(missing):
                    k, j = where[bid]
                    self._crop(files[k], boxes[k][j]["box"], pad, crops_dir / f"{i + 1:06d}.jpg")
                res, t = {}, 0.0
                for a in range(0, len(missing), VERIFY_CHUNK):
                    ids = list(range(a, min(a + VERIFY_CHUNK, len(missing))))
                    resp = self.ctx.client(stage.model).infer(InferRequest(
                        task="classify_windows", video_id=vid, frames_dir=str(crops_dir), fps=fps,
                        windows=[(i / fps, (i + 1) / fps) for i in ids], window_ids=ids, params=params))
                    for i, r in zip(ids, resp.results):
                        res[missing[i]] = {"p_yes": r.score, "text": r.text}
                    t += float(resp.timing_s or 0.0)
                return res, t

            got, t = self._cached(vstage, key, vid, [bid for bid, _, _ in items], call,
                                  cacheable=lambda r: not verify_failed(r))
            out.update(got)
            spent += t
        return out, spent

    def _rescore(self, stage: Stage, det_key: str, vid: str, boxes: dict[int, list[dict]]) -> tuple[dict, float]:
        """Trained re-scorer (autolabel.boxes.rescorer) score per box ("<frame>:<box index>" -> {"score"})."""
        from autolabel.boxes.rescorer import Head, embed_crops

        entry = self.ctx.registry[stage.model]
        fm, pad = entry.params["feature_model"], float(entry.params.get("pad", 0.1))
        if not hasattr(self, "_heads"):
            self._heads = {}
        head = self._heads.setdefault(entry.id, Head(entry.params["weights"]))
        items = {f"{k}:{j}": (k, j) for k, bs in boxes.items() for j in range(len(bs))}
        key = self.key(stage, det_key)

        def call(missing):
            t0 = time.perf_counter()
            E = embed_crops(self.ctx, self, fm, vid, [(items[i][0], boxes[items[i][0]][items[i][1]]["box"])
                                                      for i in missing], pad, self.root / "crops" / key / vid)
            bl = [boxes[items[i][0]][items[i][1]] for i in missing]
            return ({i: {"score": head.score(b["label"], e, b["det_score"])} for i, b, e in zip(missing, bl, E)},
                    time.perf_counter() - t0)

        if items and not all(str(i) in self._load(self._path(key, vid))["frames"] for i in items):
            self._ensure(fm)
        return self._cached(stage, key, vid, list(items), call)

    # ---- pipeline ---------------------------------------------------------------------------------------------
    def _class_boxes(self, dres: dict, ks: list[int], thr: float) -> tuple[dict, dict]:
        """One detector's raw answers -> ({keyframe: class boxes}, {keyframe: (W, H)}): labels mapped to the
        concept's classes (a label no class matches, e.g. a bare "a", is dropped), boxes under `thr` dropped, and
        per class one box per object (several queries of a class find the same object)."""
        boxes: dict[int, list[dict]] = {}
        meta: dict[int, tuple] = {}
        for k in ks:
            r = dres.get(k) or {}
            meta[k] = (r.get("W"), r.get("H"))
            bl = []
            masks = r.get("masks") or [None] * len(r.get("boxes", []))
            for b, s, q, m in zip(r.get("boxes", []), r.get("scores", []), r.get("labels", []), masks):
                cls = self.bs.class_of(q)
                if s < thr or cls is None:
                    continue
                d = {"box": [float(v) for v in b], "score": float(s), "det_score": float(s), "label": cls,
                     "query": q}
                if m and m.get("rle"):
                    d["mask"] = m["rle"]
                bl.append(d)
            keep = nms([b["box"] for b in bl], [b["score"] for b in bl], float(self.bs.merge_iou),
                       [b["label"] for b in bl])
            boxes[k] = [bl[i] for i in keep]
        return boxes, meta

    def _detect_boxes(self, dets: list[Stage], vid: str, ks: list[int]) -> tuple[dict, dict, float]:
        """Class boxes of the pipeline's detector stage(s) on the keyframes. Several detector stages are fused per
        keyframe (geometry.fuse_boxes, weights = params.fuse_weight, default 1): boxes several detectors agree
        on score higher, and each detector adds the objects only it finds."""
        from autolabel.boxes.geometry import fuse_boxes

        per, meta, spent = [], {}, 0.0
        for d in dets:
            dres, t = self._detect(d, vid, ks)
            spent += t
            b, m = self._class_boxes(dres, ks, float(d.params.get("box_threshold", 0.0)))
            per.append(b)
            for k, wh in m.items():   # the first detector that reports the frame size
                if not (meta.get(k) or (None,))[0]:
                    meta[k] = wh
        if len(per) == 1:
            return per[0], meta, spent
        w = [float(d.params.get("fuse_weight", 1.0)) for d in dets]
        iou_thr = float(dets[0].params.get("fuse_iou", FUSE_IOU))
        fused = {}
        for k in ks:
            bl = fuse_boxes([p.get(k, []) for p in per], w, iou_thr)
            fused[k] = [{**b, "det_score": b["score"]} for b in sorted(bl, key=lambda b: -b["score"])]
        return fused, meta, spent

    def run(self, pipeline: Pipeline, video_ids, frames: dict | None = None) -> dict:
        dets = [s for s in pipeline.stages if s.role == "detector"]
        det = dets[0] if dets else None
        if det is None:
            raise ValueError(f"box pipeline {pipeline.id} has no detector stage")
        seg, ver, rsc = pipeline.stage("segmenter"), pipeline.stage("verifier"), pipeline.stage("rescorer")
        roles = [s.role for s in pipeline.stages]
        scorer = ver or rsc   # the stage that re-scores boxes before the segmenter, if any
        verify_first = seg is not None and scorer is not None and roles.index(scorer.role) < roles.index("segmenter")
        det_key = f"{self.key(det)}:m{float(self.bs.merge_iou):g}"   # parent of segmenter / verifier caches
        if len(dets) > 1:
            det_key = _sha({"fused": [self.key(d) for d in dets], "merge_iou": float(self.bs.merge_iou)})
        seg_thr = seg_parent = None
        if verify_first:
            seg_thr = float(seg.params.get("min_score", scorer.params.get("min_score", 0.05)))
            seg_parent = _sha({"det": det_key, "verifier": self.key(scorer, det_key), "prompt": self.bs.verify_prompt,
                               "min_score": seg_thr})
        out: dict[str, dict] = {}
        cost = {"detector": 0.0, "segmenter": 0.0, "verifier": 0.0, "rescorer": 0.0}
        n = n_verify_failed = n_seg_skipped = 0
        for vid in video_ids:
            ks = self.keyframes(vid, float(det.params.get("det_fps", self.bs.det_fps)),
                                None if frames is None else frames.get(vid, []))
            boxes, meta, t = self._detect_boxes(dets, vid, ks)
            cost["detector"] += t
            if seg is not None and not verify_first:
                floor = seg.params.get("min_score")
                if floor is None:   # masks for every detector box
                    sres, t = self._segment(seg, det_key, vid, boxes)
                    self._apply_masks(seg, boxes, sres)
                else:               # masks only for detector boxes >= floor (segmenter time follows them)
                    todo = {k: [b for b in bl if b["score"] >= float(floor) - 1e-12] for k, bl in boxes.items()}
                    n_seg_skipped += sum(len(bl) - len(todo[k]) for k, bl in boxes.items())
                    sres, t = self._segment(seg, _sha({"det": det_key, "min_score": float(floor)}), vid, todo,
                                            signed=True)
                    self._apply_masks(seg, todo, sres)
                cost["segmenter"] += t
            if ver is not None:
                vres, t = self._verify(ver, det_key, vid, boxes)
                cost["verifier"] += t
                for k, bl in boxes.items():
                    for j, b in enumerate(bl):
                        v = vres.get(f"{k}:{j}")
                        p = None if v is None else v.get("p_yes")
                        b["verify"] = p
                        if v is None:                 # below min_score: not verified; dropped, or kept under every
                            b["score"] = (b["det_score"] * float(ver.params.get("min_score", 0.05))   # verified box
                                          if ver.params.get("keep_unverified") else 0.0)
                        elif p is None:               # the VLM failed on this crop (ERR / no answer): never the
                            b["score"] = 0.0          # raw detector score, dropped (retried on the next run)
                            b["verify_failed"] = True
                            n_verify_failed += 1
                        else:
                            b["score"] = math.sqrt(max(0.0, b["det_score"]) * max(0.0, float(p)))
                    boxes[k] = [b for b in bl if b["score"] > 0]
            if rsc is not None:
                rres, t = self._rescore(rsc, det_key, vid, boxes)
                cost["rescorer"] += t
                for k, bl in boxes.items():
                    for j, b in enumerate(bl):
                        b["rescore"] = b["score"] = float((rres.get(f"{k}:{j}") or {}).get("score", b["det_score"]))
            if verify_first:   # masks only for verified boxes at or above the floor
                todo = {k: [b for b in bl if b["score"] >= seg_thr - 1e-12] for k, bl in boxes.items()}
                n_seg_skipped += sum(len(bl) - len(todo[k]) for k, bl in boxes.items())
                sres, t = self._segment(seg, seg_parent, vid, todo, signed=True)
                cost["segmenter"] += t
                self._apply_masks(seg, todo, sres)
            out[vid] = {k: {"t": round(k / self.ctx.fps, 4), "W": meta[k][0], "H": meta[k][1], "boxes": boxes[k]}
                        for k in ks}
            n += len(ks)
        if n_verify_failed:
            log.warning("%s: verifier failed on %d box(es); dropped this run, retried next run", pipeline.id,
                        n_verify_failed)
        return {"frames": out, "cost": cost, "n_frames": n, "pipeline": pipeline.id,
                "n_verify_failed": n_verify_failed, "n_seg_skipped": n_seg_skipped}


# ---- adapters to the rest of the engine ---------------------------------------------------------------------------
def frame_preds(result: dict) -> dict[tuple[str, int], list[dict]]:
    """run() output -> {(video, frame): [box dicts with W/H]} for boxes.metrics.evaluate."""
    out = {}
    for vid, frames in result["frames"].items():
        for k, f in frames.items():
            out[(vid, int(k))] = [{**b, "W": f.get("W"), "H": f.get("H")} for b in f["boxes"]]
    return out


def window_rows(ctx, result: dict, score_thr: float | None = None) -> list[dict]:
    """run() output -> prediction rows (one per window that has keyframes, the store's row format):
    score = best box score in the window, label = that box's class, attributes.frames = the window's boxes."""
    w, fps = ctx.window_s, ctx.fps
    rows = []
    for vid, frames in result["frames"].items():
        by_w: dict[int, list] = {}
        for k, f in sorted(frames.items(), key=lambda x: int(x[0])):
            by_w.setdefault(int(int(k) / (w * fps)), []).append({"frame": int(k), **f})
        for i, fl in sorted(by_w.items()):
            best = max((b for f in fl for b in f["boxes"]), key=lambda b: b["score"], default=None)
            s = float(best["score"]) if best else 0.0
            rows.append({"video_id": vid, "t0": i * w, "t1": (i + 1) * w, "window_id": i, "score": s, "raw_score": s,
                         "label": (best["label"] if best and (score_thr is None or s >= score_thr) else None),
                         "attributes": {"frames": fl, "score_thr": score_thr},
                         "stage_scores": {"detector": max((b["det_score"] for f in fl for b in f["boxes"]),
                                                          default=0.0)}})
    return rows


def label_run(ctx, pipeline: Pipeline, video_ids, executor: BoxExecutor | None = None) -> dict:
    """A box label run (the box counterpart of orchestrator.executor.Executor.run(kind="label")): BoxExecutor on
    the videos' keyframes, stored as window_rows predictions (score = best box score in the window, the boxes in
    attributes.frames, label set at the pipeline's fitted score threshold) so QC routing, review export and the
    reports work on it like on a window run. Refuses seed / test videos (their frames are GT)."""
    from autolabel.orchestrator.executor import LABEL_FORBIDDEN_SPLITS

    vids = list(dict.fromkeys(video_ids))
    splits = ctx.store.splits(ctx.concept)
    gt_vids = [v for v in vids if splits.get(v) in LABEL_FORBIDDEN_SPLITS]
    if gt_vids:
        raise ValueError(f"refusing to write auto-labels onto {len(gt_vids)} GT video(s) of the seed/test splits: "
                         + ", ".join(f"{v} ({splits[v]})" for v in gt_vids[:10]))
    ex = executor or BoxExecutor(ctx)
    thr = (pipeline.calibration or {}).get("score_thr")
    run_id = ctx.store.new_run(ctx.concept, "label", pipeline.to_dict(), {"videos": vids, "label_type": "boxes"})
    try:
        res = ex.run(pipeline, vids)
        rows = window_rows(ctx, res, score_thr=thr)
        n_boxes = sum(len(f["boxes"]) for fr in res["frames"].values() for f in fr.values())
        stats = {"pipeline": pipeline.id, "n_videos": len(vids), "n_windows": len(rows), "n_frames": res["n_frames"],
                 "n_boxes": n_boxes, "score_thr": thr, "gpu_sec_new": round(sum(res["cost"].values()), 3)}
        ctx.store.add_predictions(run_id, ctx.concept, rows)
        ctx.store.finish_run(run_id, "done", stats)
    except BaseException as e:   # never leave a run "running"
        ctx.store.finish_run(run_id, "failed", {"error": f"{type(e).__name__}: {e}"})
        raise
    return {"run_id": run_id, "rows": rows, "cost": res["cost"], "stats": stats, "result": res}


def result_from_predictions(rows: list[dict], pipeline_id: str | None = None) -> dict:
    """Stored box label rows (window_rows) -> the BoxExecutor.run result shape (for boxes.review.export_review)."""
    frames: dict[str, dict] = {}
    for r in rows:
        for f in (r.get("attributes") or {}).get("frames") or []:
            k = int(f["frame"])
            frames.setdefault(r["video_id"], {})[k] = {"t": f.get("t"), "W": f.get("W"), "H": f.get("H"),
                                                        "boxes": list(f.get("boxes") or [])}
    return {"frames": frames, "cost": {}, "n_frames": sum(len(v) for v in frames.values()), "pipeline": pipeline_id}
