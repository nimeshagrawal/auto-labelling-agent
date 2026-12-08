"""Adapter base class and loader. An adapter turns InferRequests into model calls for one library model."""
from __future__ import annotations

import importlib
import time

from autolabel.models.contract import InferRequest, InferResponse

ADAPTERS = {
    "dual_encoder": "autolabel.models.adapters.dual_encoder:DualEncoderAdapter",
    "onnx_dual_encoder": "autolabel.models.adapters.onnx_dual_encoder:OnnxDualEncoderAdapter",   # opt-in ONNX Runtime
    "grounding_dino": "autolabel.models.adapters.grounding_dino:GroundingDinoAdapter",
    "owlv2": "autolabel.models.adapters.owlv2:Owlv2Adapter",
    "sam": "autolabel.models.adapters.sam:SamAdapter",
    "vlm": "autolabel.models.adapters.vlm:VLMAdapter",
    "student": "autolabel.models.adapters.student:StudentAdapter",
    "yolo_detector": "autolabel.models.adapters.yolo_detector:YoloDetectorAdapter",   # boxes.detector_train
}


class Adapter:
    def __init__(self, entry, cfg: dict, paths, registry=None):
        self.entry, self.cfg, self.paths, self.registry = entry, cfg, paths, registry

    def infer(self, req: InferRequest) -> InferResponse:
        if not self.entry.can(req.task):
            raise ValueError(f"{self.entry.id} does not support task {req.task!r} (tasks: {self.entry.tasks})")
        fn = getattr(self, req.task, None)
        if fn is None:
            raise NotImplementedError(f"adapter {type(self).__name__} lacks {req.task}")
        t = time.time()
        results, artifacts = fn(req)
        n = len(results) if results else len(req.windows or req.images or req.texts)
        return InferResponse(model_id=self.entry.id, version=self.entry.version, task=req.task, results=results,
                             artifacts=artifacts or {}, timing_s=time.time() - t, n_items=n)


def load_adapter(entry, cfg: dict, paths, registry=None) -> Adapter:
    if entry.adapter not in ADAPTERS:
        raise KeyError(f"unknown adapter {entry.adapter!r}; add it to autolabel.models.adapters.base.ADAPTERS")
    mod, cls = ADAPTERS[entry.adapter].split(":")
    return getattr(importlib.import_module(mod), cls)(entry, cfg, paths, registry)
