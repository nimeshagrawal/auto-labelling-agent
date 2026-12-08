"""Detector / segmenter adapter logic without weights: query handling, label mapping, NMS, keyframe sampling,
images and frames modes, SAM mask packing, and the registry / compose wiring of the new box models."""
from __future__ import annotations

import importlib

import numpy as np
import pytest
import yaml

from autolabel.config import DEFAULT_REGISTRY, ROOT
from autolabel.models.adapters.base import ADAPTERS
from autolabel.models.adapters.detection import (DetectorAdapter, join_queries, keyframe_step, map_label,
                                                 queries_from_params, split_prompt)
from autolabel.models.contract import TASKS, InferRequest
from autolabel.models.registry import ModelEntry, Registry


class FakeDet(DetectorAdapter):
    """_detect returns two overlapping 'razor' boxes and one 'hand' box per image (GDINO-style sub-phrases)."""

    def __init__(self, params=None):
        entry = ModelEntry(id="fake-det", kind="inprocess", adapter="fake", version="t", tasks=["detect_boxes"],
                           roles=["detector"], label_types=["bbox_track"], params=params or {})
        super().__init__(entry, {}, None)
        self.seen = []

    def _detect(self, files, queries, p):
        self.seen.append((list(files), list(queries)))
        return [{"boxes": [[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], "scores": [0.9, 0.8, 0.5],
                 "labels": ["razor", "razor", "hand"], "W": 32, "H": 18} for _ in files]


def test_query_helpers():
    assert split_prompt("a human face. a hand. a razor.") == ["a human face", "a hand", "a razor"]
    assert join_queries(["A Razor", "a hand."]) == "a razor. a hand."
    assert queries_from_params({"queries": "a razor. a hand"}) == ["a razor", "a hand"]
    assert queries_from_params({"prompt": "a razor."}) == ["a razor"]
    q = ["a razor", "a safety razor", "an electric shaver", "a hand"]
    assert map_label("razor", q) == "a razor"                     # shortest query sharing the word
    assert map_label("safety razor", q) == "a safety razor"
    assert map_label("electric shaver", q) == "an electric shaver"
    assert map_label("A Hand", q) == "a hand"
    assert map_label("dog", q) == "dog"
    assert keyframe_step(4, 1) == 4 and keyframe_step(4, 2) == 2 and keyframe_step(4, 8) == 1
    with pytest.raises(ValueError, match=">= 1 fps"):
        keyframe_step(4, 0.5)


def test_images_mode_maps_labels_nms_and_topk():
    a = FakeDet({"nms_iou": 0.5})
    r = a.infer(InferRequest(task="detect_boxes", images=["/x/1.jpg", "/x/2.jpg"],
                             params={"queries": ["a razor", "a hand"], "max_dets": 5}))
    assert r.n_items == 2 and len(r.results) == 2
    at = r.results[0].attributes
    assert at["boxes"] == [[0, 0, 10, 10], [20, 20, 30, 30]] and at["labels"] == ["a razor", "a hand"]
    assert r.results[0].score == 0.9 and r.results[0].label == "a razor" and at["W"] == 32
    r1 = FakeDet().infer(InferRequest(task="detect_boxes", images=["/x/1.jpg"],
                                      params={"queries": ["a razor", "a hand"], "max_dets": 1}))
    assert r1.results[0].attributes["scores"] == [0.9]
    with pytest.raises(ValueError, match="queries"):
        FakeDet().infer(InferRequest(task="detect_boxes", images=["/x/1.jpg"], params={}))


def test_frames_mode_samples_keyframes(tmp_path):
    for k in range(1, 33):
        (tmp_path / f"{k:06d}.jpg").write_bytes(b"")
    a = FakeDet()
    r = a.infer(InferRequest(task="detect_boxes", frames_dir=str(tmp_path), fps=4, windows=[(0, 4), (4, 8)],
                             params={"queries": ["a razor"], "return_frames": True, "det_fps": 1}))
    fr = r.results[1].attributes["frames"]
    assert [f["frame"] for f in fr] == [16, 20, 24, 28] and fr[1]["t"] == 5.0
    assert [p.rsplit("/", 1)[-1] for p in a.seen[1][0]] == ["000017.jpg", "000021.jpg", "000025.jpg", "000029.jpg"]
    assert r.results[0].score == 0.9 and r.results[0].t0 == 0
    r2 = FakeDet().infer(InferRequest(task="detect_boxes", frames_dir=str(tmp_path), fps=4, windows=[(0, 4)],
                                      params={"queries": ["a razor"], "return_frames": True, "det_fps": 2}))
    assert [f["frame"] for f in r2.results[0].attributes["frames"]] == [0, 2, 4, 6, 8, 10, 12, 14]
    with pytest.raises(ValueError, match=">= 1 fps"):
        FakeDet().infer(InferRequest(task="detect_boxes", frames_dir=str(tmp_path), fps=4, windows=[(0, 4)],
                                     params={"queries": ["a razor"], "return_frames": True, "det_fps": 0.25}))


def test_sam_segment_boxes_packs_masks(tmp_path):
    from PIL import Image

    from autolabel.boxes.geometry import rle_decode
    from autolabel.models.adapters.sam import SamAdapter

    f = tmp_path / "000001.jpg"
    Image.new("RGB", (16, 8)).save(f)

    class Backend:
        def segment(self, file, boxes, labels, thr):
            out = []
            for b in boxes:
                m = np.zeros((8, 16), bool)
                m[int(b[1]):int(b[3]), int(b[0]):int(b[2])] = True
                out.append((m, 0.7))
            out.append((None, 0.0)) if len(boxes) > 1 else None
            return 16, 8, out[:len(boxes)]

    a = SamAdapter.__new__(SamAdapter)
    a.entry = ModelEntry(id="sam3", kind="http", adapter="sam", version="t", tasks=["segment_boxes", "detect_boxes"],
                         roles=["segmenter"], label_types=["mask"], params={})
    a.backend, a.backend_name = Backend(), "fake"
    r = a.infer(InferRequest(task="segment_boxes", images=[str(f), str(f)],
                             params={"boxes": [[[2, 1, 6, 5]], []], "mask_format": "both"}))
    m = r.results[0].attributes["masks"][0]
    assert m["box"] == [2.0, 1.0, 6.0, 5.0] and m["area"] == 16 and m["score"] == 0.7 and m["polygon"]
    assert rle_decode(m["rle"])[1:5, 2:6].all()
    assert r.results[1].attributes == {"W": 16, "H": 8, "masks": []}
    with pytest.raises(ValueError, match="one list of boxes per image"):
        a.infer(InferRequest(task="segment_boxes", images=[str(f)], params={"boxes": []}))
    with pytest.raises(ValueError, match="sam3 backend"):   # text detection needs the sam3 package backend
        a.infer(InferRequest(task="detect_boxes", images=[str(f)], params={"queries": ["a razor"]}))


def test_registry_and_compose_wiring():
    reg = Registry.load(DEFAULT_REGISTRY)
    assert "segment_boxes" in TASKS
    for mid, adapter in (("mmgdino-large", "grounding_dino"), ("owlv2-large", "owlv2"), ("owlv2-base", "owlv2"),
                         ("sam3", "sam")):
        e = reg[mid]
        assert e.adapter == adapter and e.kind == "http" and set(e.tasks) <= set(TASKS)
        assert "temporal_segment" not in e.label_types and "crops" not in e.roles   # not temporal candidates
        assert float(e.params.get("det_fps", 1)) >= 1
        mod, cls = ADAPTERS[adapter].split(":")
        assert hasattr(importlib.import_module(mod), cls)
    assert reg["sam3"].can("segment_boxes") and reg["sam3"].params["checkpoint"].endswith("sam3.pt")
    compose = yaml.safe_load(open(ROOT / "docker" / "docker-compose.models.yml"))
    for mid in ("mmgdino-large", "owlv2-large", "owlv2-base", "sam3"):
        svc = compose["services"][reg[mid].docker_service]
        assert svc["command"][:2] == ["--model", mid] and svc["profiles"] == ["boxes"]
        assert svc["ports"][0] == f"127.0.0.1:{reg[mid].endpoint.rsplit(':', 1)[1]}:8000"
        # GPU1 only by default (AUTOLABEL_GPU moves the stack to another machine's GPU)
        assert svc["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["${AUTOLABEL_GPU:-1}"]
    assert compose["services"]["sam3"]["image"] == "${SAM3_IMAGE:-sam3:latest}"
