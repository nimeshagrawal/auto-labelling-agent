"""Detector fusion (geometry.fuse_boxes, BoxExecutor with several detector stages), fused / trained-detector
candidates, and the trained detector's adapter (labels are class names, no query mapping)."""
from __future__ import annotations

import pytest

from test_boxes_pipeline import FP_BOX, POS, FakeBoxModel, bctx, make_frames  # noqa: F401 - bctx is a fixture


def test_fuse_boxes_rewards_agreement_and_keeps_single_finds():
    from autolabel.boxes.geometry import fuse_boxes

    a = [{"label": "cup", "box": [0, 0, 10, 10], "score": 0.8}, {"label": "cup", "box": [50, 50, 60, 60], "score": 0.6}]
    b = [{"label": "cup", "box": [1, 1, 11, 11], "score": 0.4}, {"label": "bowl", "box": [0, 0, 10, 10], "score": 0.9}]
    out = {(o["label"], round(o["box"][0])): o for o in fuse_boxes([a, b], [3.0, 1.0])}
    both = out[("cup", 0)]
    assert both["n_models"] == 2 and both["score"] == pytest.approx((3 * 0.8 + 0.4) / 4)
    assert 0 < both["box"][0] < 1   # weighted toward the higher score x weight
    assert out[("cup", 50)]["score"] == pytest.approx(3 * 0.6 / 4) and out[("cup", 50)]["n_models"] == 1
    assert out[("bowl", 0)]["score"] == pytest.approx(0.9 / 4)   # other class: never merged with the cup
    assert len(out) == 3


def test_fused_and_trained_detector_candidates(bctx):
    from autolabel.boxes.pipelines import TRAINED_FUSE_WEIGHT, box_candidates
    from autolabel.models.registry import ModelEntry

    ids = [p.id for p in box_candidates(bctx)]
    assert "box:fuse(sam3,owlv2-base,mmgdino-large)" in ids
    fused = next(p for p in box_candidates(bctx) if p.id.startswith("box:fuse("))
    assert [s.role for s in fused.stages] == ["detector"] * 3
    bctx.registry.entries["box-detector-razor_box-v1"] = ModelEntry(
        id="box-detector-razor_box-v1", kind="inprocess", adapter="yolo_detector", version="v1",
        tasks=["detect_boxes"], roles=["detector"], label_types=["bbox_track", "mask"], concept="razor_box",
        params={"weights": "/x/best.pt", "classes": ["razor"]})
    by_id = {p.id: p for p in box_candidates(bctx)}
    t = by_id["box:box-detector-razor_box-v1"]
    assert t.stages[0].params["box_threshold"] < 0.1   # a trained detector keeps its low-score tail
    tf = by_id["box:fuse(box-detector-razor_box-v1,sam3,owlv2-base,mmgdino-large)"]
    assert tf.stages[0].params["fuse_weight"] == TRAINED_FUSE_WEIGHT and len(tf.stages) == 4
    assert "box:fuse(sam3,owlv2-base,mmgdino-large)" in by_id   # the zero-shot fusion stays a candidate
    assert not [p for p in box_candidates(bctx, include=["mmgdino-large"]) if "fuse" in p.id]
    bctx.spec.boxes = bctx.spec.boxes.model_copy(update={"fuse": ["sam3@2", "mmgdino-large"]})
    tiled = next(p for p in box_candidates(bctx) if p.id == "box:fuse(sam3@2,mmgdino-large)")
    assert tiled.stages[0].params["tiles"] == 2 and "tiles" not in tiled.stages[1].params


def test_executor_fuses_detector_stages(bctx, monkeypatch):
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.pipelines import detector_params
    from autolabel.boxes.spec import box_spec
    from autolabel.orchestrator.pipeline import Pipeline, Stage

    make_frames(bctx)
    clients = {"mmgdino-large": FakeBoxModel("mmgdino-large", "good"), "owlv2-large": FakeBoxModel("owlv2-large", "bad")}
    monkeypatch.setattr(bctx, "client", lambda mid: clients[mid])
    dp = detector_params(box_spec(bctx))
    p = Pipeline("box:fuse(mmgdino-large,owlv2-large)", "bbox_track",
                 [Stage("mmgdino-large", "detect_boxes", "detector", dict(dp)),
                  Stage("owlv2-large", "detect_boxes", "detector", dict(dp))])
    res = BoxExecutor(bctx, manage_models=False).run(p, ["v1"])
    f0 = res["frames"]["v1"][0]["boxes"]
    by_box = {tuple(round(v) for v in b["box"]): b for b in f0}
    assert by_box[tuple(POS[0])]["score"] == pytest.approx(0.9 / 2)    # only the good detector finds the object
    assert by_box[tuple(FP_BOX)]["score"] == pytest.approx(0.3 / 2)
    assert by_box[(30, 30, 50, 46)]["score"] == pytest.approx(0.9 / 2)  # the bad detector's own box
    assert all(b["label"] == "razor" and b["det_score"] == b["score"] for b in f0)
    single = BoxExecutor(bctx, manage_models=False).run(
        Pipeline("box:mmgdino-large", "bbox_track", [Stage("mmgdino-large", "detect_boxes", "detector", dict(dp))]),
        ["v1"])
    assert {round(b["score"], 2) for b in single["frames"]["v1"][0]["boxes"]} == {0.9, 0.3}   # unchanged path


def test_trained_detector_adapter_keeps_class_labels(bctx, monkeypatch):
    from autolabel.models.adapters.yolo_detector import YoloDetectorAdapter
    from autolabel.models.contract import InferRequest
    from autolabel.models.registry import ModelEntry

    e = ModelEntry(id="box-detector-x-v1", kind="inprocess", adapter="yolo_detector", version="v1",
                   tasks=["detect_boxes"], roles=["detector"], label_types=["bbox_track"], concept="x",
                   params={"weights": "/x/best.pt", "classes": ["commercial_dispenser", "roll_holder"]})
    a = YoloDetectorAdapter(e, bctx.cfg, bctx.paths)
    monkeypatch.setattr(a, "_detect", lambda files, q, p: [
        {"boxes": [[0, 0, 5, 5], [1, 1, 4, 4]], "scores": [0.9, 0.2], "labels": ["roll_holder", "commercial_dispenser"],
         "W": 10, "H": 10} for _ in files])
    r = a.infer(InferRequest(task="detect_boxes", images=["a.jpg"], params={"queries": ["a dispenser"], "max_dets": 1}))
    assert r.results[0].attributes["labels"] == ["roll_holder"]   # not mapped onto the query; capped at max_dets


def test_detector_training_export_writes_yolo_labels(bctx, tmp_path):
    from autolabel.boxes.detector_train import export

    make_frames(bctx)
    gt = {("v1", 0): [{"label": "razor", "box": [10, 10, 30, 30], "W": 64, "H": 48},
                      {"label": "dog", "box": [0, 0, 5, 5], "W": 64, "H": 48},            # not a class: skipped
                      {"label": "razor", "box": [60, 40, 90, 70], "W": 64, "H": 48}],     # clipped to the image
          ("v1", 8): []}                                                                  # labelled, no object
    n = export(bctx, gt, sorted(gt), ["razor"], tmp_path / "train")
    assert n == 2 and (tmp_path / "train/images/000000.jpg").resolve().name == "000001.jpg"
    lines = (tmp_path / "train/labels/000000.txt").read_text().split("\n")
    assert lines[0] == "0 0.312500 0.416667 0.312500 0.416667" and lines[1].startswith("0 0.968750 0.916667")
    assert (tmp_path / "train/labels/000001.txt").read_text() == ""


def test_in_process_models_never_default_to_gpu0(monkeypatch):
    from autolabel.resources import torch_device

    cfg = {"resources": {"gpu": 1}}
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("AUTOLABEL_IN_CONTAINER", raising=False)
    assert torch_device(cfg) == 1          # unpinned process: the configured GPU itself
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert torch_device(cfg) == 0          # pinned: GPU1 is cuda:0


def test_tiled_detection_maps_tile_boxes_and_drops_cut_ones(bctx, monkeypatch):
    from PIL import Image

    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.pipelines import detector_params
    from autolabel.boxes.spec import box_spec
    from autolabel.models.contract import InferResponse, WindowResult
    from autolabel.orchestrator.pipeline import Pipeline, Stage

    make_frames(bctx)

    class TileModel:   # full frame (64 x 48): one big box; every crop: one small box inside, one cut at its right edge
        def infer(self, req):
            res = []
            for f in req.images:
                W, H = Image.open(f).size
                if (W, H) == (64, 48):
                    a = {"boxes": [[10, 10, 30, 30]], "scores": [0.9]}
                else:
                    a = {"boxes": [[4, 4, 8, 8], [W - 5, 4, W, 8]], "scores": [0.8, 0.7]}
                q = req.params["queries"][0]
                res.append(WindowResult(score=0.9, attributes={**a, "labels": [q] * len(a["boxes"]), "W": W, "H": H}))
            return InferResponse(model_id="t", version="t", task=req.task, results=res, n_items=len(res))

    monkeypatch.setattr(bctx, "client", lambda mid: TileModel())
    dp = dict(detector_params(box_spec(bctx)), tiles=2, tile_overlap=0.25)
    p = Pipeline("box:mmgdino-large", "bbox_track", [Stage("mmgdino-large", "detect_boxes", "detector", dp)])
    boxes = BoxExecutor(bctx, manage_models=False).run(p, ["v1"], {"v1": [0]})["frames"]["v1"][0]["boxes"]
    got = sorted(tuple(round(v) for v in b["box"]) for b in boxes)
    # crops are 40 x 30 at x0 in (0, 24), y0 in (0, 18); the small box shifts by the crop's offset; the box at a
    # crop's right edge is kept only for the right-hand crops (their right edge is the frame's)
    assert (10, 10, 30, 30) in got
    assert {(4, 4, 8, 8), (4, 22, 8, 26), (28, 4, 32, 8), (28, 22, 32, 26)} <= set(got)
    assert (35, 4, 40, 8) not in got and (59, 4, 64, 8) in got


def test_oversized_frames_go_downscaled_and_boxes_come_back_in_frame_pixels(bctx, monkeypatch, tmp_path):
    from PIL import Image

    from autolabel.boxes import executor as exe
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.pipelines import detector_params
    from autolabel.boxes.spec import box_spec
    from autolabel.models.contract import InferResponse, WindowResult
    from autolabel.orchestrator.pipeline import Pipeline, Stage

    fd = bctx.frames_dir("big")
    fd.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 200)).save(fd / "000001.jpg")
    monkeypatch.setattr(exe, "MAX_SIDE", 100)
    seen = []

    class Model:   # answers in the pixels of the image it got
        def infer(self, req):
            W, H = Image.open(req.images[0]).size
            seen.append((W, H))
            q = req.params["queries"][0]
            return InferResponse(model_id="m", version="m", task=req.task, n_items=1, results=[WindowResult(
                score=0.9, attributes={"boxes": [[10, 10, 50, 30]], "scores": [0.9], "labels": [q], "W": W, "H": H})])

    monkeypatch.setattr(bctx, "client", lambda mid: Model())
    p = Pipeline("box:mmgdino-large", "bbox_track",
                 [Stage("mmgdino-large", "detect_boxes", "detector", detector_params(box_spec(bctx)))])
    f = BoxExecutor(bctx, manage_models=False).run(p, ["big"], {"big": [0]})["frames"]["big"][0]
    assert seen == [(100, 50)] and (f["W"], f["H"]) == (400, 200)
    assert [round(v) for v in f["boxes"][0]["box"]] == [40, 40, 200, 120]
