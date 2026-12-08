"""Closed-set detector fine-tuned on a concept's own box GT (autolabel.boxes.detector_train): Ultralytics YOLO or
RT-DETR weights, run in-process on the pinned GPU (cuda:0 = GPU1).

Unlike the open-vocabulary detectors it ignores the queries: it knows the concept's classes (params.classes) and
returns them as labels, which BoxSpec.class_of maps to themselves. params.names is the full training label set
(the base model's classes first, detector_train.class_names); boxes of the base model's other classes are dropped.
"""
from __future__ import annotations

from pathlib import Path

from autolabel.models.adapters.detection import DetectorAdapter, top_k

PREDICT_CONF = 0.001   # keep low-score boxes: AP, QC routing and fusion use the whole ranking
PREDICT_IOU = 0.6      # the model's own NMS (class-aware)
BATCH = 16


class YoloDetectorAdapter(DetectorAdapter):
    _model = None

    def _load(self):
        if self._model is None:
            from ultralytics import RTDETR, YOLO

            w = self.entry.params["weights"]
            self._model = (RTDETR if "rtdetr" in Path(w).name.lower() else YOLO)(w)
        return self._model

    def _detect(self, files: list[str], queries: list[str], p: dict) -> list[dict]:
        import torch

        model = self._load()
        names = list(self.entry.params.get("names") or self.entry.params["classes"])   # training index -> name
        keep = set(self.entry.params["classes"])   # the concept's classes; the base model's others are dropped
        imgsz = int(self.entry.params.get("imgsz", 1024))
        from autolabel.resources import ultralytics_device

        device = ultralytics_device(self.cfg) if torch.cuda.is_available() else "cpu"
        out = []
        for a in range(0, len(files), BATCH):
            for r in model.predict(files[a:a + BATCH], imgsz=imgsz, conf=PREDICT_CONF, iou=PREDICT_IOU,
                                   max_det=300, device=device, verbose=False):
                H, W = r.orig_shape
                rows = [(b, s, names[int(c)]) for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                                                 r.boxes.cls.tolist()) if names[int(c)] in keep]
                out.append({"boxes": [x[0] for x in rows], "scores": [x[1] for x in rows],
                            "labels": [x[2] for x in rows], "W": int(W), "H": int(H)})
        return out

    def _detect_mapped(self, files: list[str], queries: list[str], p: dict) -> list[dict]:
        """Labels are class names already: no query mapping; only the max_dets cap applies."""
        k = p.get("max_dets")
        return [top_k(d, int(k) if k else None) for d in (self._detect(files, queries, p) if files else [])]
