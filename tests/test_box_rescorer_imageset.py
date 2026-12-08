"""Box re-scorer (the trainable box / mask stage) and image datasets as pseudo-videos (synthetic frames and fake
models: no GPU, network or docker)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from autolabel.models.contract import InferResponse, WindowResult
from test_boxes_pipeline import FP_BOX, POS, bctx, gt_lines, make_frames, pipe, world, write_jsonl  # noqa: F401


class FakeEmbedder:
    """embed_images: a bright crop (the object) and a dark crop (the false box) land on different axes."""

    def __init__(self):
        self.id, self.n_items = "siglip-so400m", 0

    def infer(self, req):
        from PIL import Image

        assert req.task == "embed_images"
        res = []
        for f in req.images:
            b = np.asarray(Image.open(f).convert("L"), float).mean() / 255.0
            res.append(WindowResult(attributes={"emb": [b, 1.0 - b, 0.1]}))
        self.n_items += len(res)
        return InferResponse(model_id=self.id, version="t", task=req.task, results=res, n_items=len(res))


@pytest.fixture
def trained(bctx, world, tmp_path, monkeypatch):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes import rescorer

    world["siglip-so400m"] = FakeEmbedder()
    monkeypatch.setattr(rescorer, "MIN_PER_SIDE", 2)
    make_frames(bctx, "v2")   # two videos: the crop head is fitted out of fold by video
    boxgt.import_box_jsonl(bctx, write_jsonl(tmp_path / "gt.jsonl", gt_lines() + [
        {**x, "video_id": "v2"} for x in gt_lines()]))
    from autolabel.boxes.executor import BoxExecutor

    out = rescorer.train(bctx, "mmgdino-large", video_ids=["v1", "v2"],
                         executor=BoxExecutor(bctx, manage_models=False))
    rescorer.load_entry(bctx, out["model_yaml"])
    return out


def test_fit_head_fuses_with_the_detector_and_skips_thin_classes():
    from autolabel.boxes.rescorer import fit_head

    rng = np.random.default_rng(0)
    n = 120
    y = (rng.random(n) < 0.4).astype(int)
    det = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.15, n), 0.01, 0.99)      # an informative detector
    groups = [f"g{i % 6}" for i in range(n)]
    noise = rng.normal(0, 1, (n, 8))                                                  # crops with no signal
    arrays, info = fit_head(noise, det, y, ["a"] * n, groups)
    a, b, _ = arrays["fuse"][0]
    assert a > 1 and abs(b) < 0.5 * a                       # the detector score keeps the ranking
    assert info["a"]["oof_ap_fused"] >= info["a"]["oof_ap_detector"] - 0.05
    signal = noise.copy()
    signal[:, 0] += 3 * y                                   # crops that do tell right from wrong boxes
    _, info2 = fit_head(signal, det, y, ["a"] * n, groups)
    assert info2["a"]["oof_ap_fused"] > info2["a"]["oof_ap_detector"] + 0.05
    _, info3 = fit_head(noise[:3], det[:3], np.array([1, 0, 0]), ["b"] * 3, groups[:3])
    assert info3["b"]["head"] is False


def test_train_rescorer_then_rescored_candidate(bctx, world, trained, tmp_path):
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.pipelines import box_candidates
    from autolabel.boxes.rescorer import Head

    m = trained["metrics"]
    assert (m["tp"], m["fp"], m["n_videos"]) == (6, 8, 2)   # 4 GT frames per video (one negative): a false box on each
    head = Head(trained["entry"]["params"]["weights"])
    assert head.classes == ["razor"]
    pid = f"box:mmgdino-large+rescore:{trained['model_id']}"
    assert pid in [p.id for p in box_candidates(bctx)]
    ex = BoxExecutor(bctx, manage_models=False)
    res = ex.run(pipe(bctx, pid), ["v1"])
    f0 = {tuple(b["box"]): b for b in res["frames"]["v1"][0]["boxes"]}
    assert f0[tuple(POS[0])]["score"] > 0.5 > f0[tuple(FP_BOX)]["score"]     # the false box drops below the object
    assert f0[tuple(FP_BOX)]["det_score"] == 0.3 and "rescore" in f0[tuple(FP_BOX)]
    n = world["siglip-so400m"].n_items
    BoxExecutor(bctx, manage_models=False).run(pipe(bctx, pid), ["v1"])
    assert world["siglip-so400m"].n_items == n                               # re-scores are cached per box


def test_promote_gate(bctx, world, trained):
    from autolabel.boxes.rescorer import promote

    mid = trained["model_id"]
    base, mine = pipe(bctx, "box:mmgdino-large"), pipe(bctx, f"box:mmgdino-large+rescore:{mid}")
    report = {"split": "test", "rows": [{"id": base.id, "pipeline": base, "primary": 0.60},
                                        {"id": mine.id, "pipeline": mine, "primary": 0.61}]}
    assert not promote(bctx, mid, report, margin=0.02)["promoted"]
    assert not promote(bctx, mid, {**report, "split": "seed"})["promoted"]
    report["rows"][1]["primary"] = 0.70
    d = promote(bctx, mid, report, margin=0.02)
    assert d["promoted"] and d["current_pipeline"] == mine.id
    assert bctx.store.get_state("razor_box", "current_pipeline")["id"] == mine.id
    assert mid in (bctx.registry.overlay_path.read_text())


def _image(path, box=None, size=(64, 48)):
    from PIL import Image

    a = np.zeros((size[1], size[0], 3), np.uint8)
    if box:
        a[box[1]:box[3], box[0]:box[2]] = 255
    Image.fromarray(a).save(path)


def test_coco_and_yolo_image_sets_become_pseudo_videos(bctx, tmp_path):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.imageset import coco_groups, import_groups, split_groups, yolo_groups

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for i, box in enumerate([[10, 10, 30, 30], None, [5, 5, 20, 20], [0, 0, 10, 10]]):
        _image(imgs / f"{i}.jpg", box)
    poly = lambda b: [[b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3]]]   # noqa: E731
    coco = {"images": [{"id": i, "file_name": f"{i}.jpg", "width": 64, "height": 48} for i in range(4)],
            "categories": [{"id": 1, "name": "scissors"}, {"id": 2, "name": "cup"}],
            "annotations": [
                {"id": 1, "image_id": 0, "category_id": 1, "bbox": [10, 10, 20, 20], "iscrowd": 0, "area": 400,
                 "segmentation": poly([10, 10, 30, 30])},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [1, 1, 5, 5], "iscrowd": 0, "area": 25,
                 "segmentation": poly([1, 1, 6, 6])},
                {"id": 3, "image_id": 2, "category_id": 1, "bbox": [5, 5, 15, 15], "iscrowd": 0, "area": 225,
                 "segmentation": poly([5, 5, 20, 20])},
                {"id": 4, "image_id": 3, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 1, "area": 100,
                 "segmentation": poly([0, 0, 10, 10])}]}
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps(coco))
    groups = coco_groups(ann, imgs, {"razor": ["scissors"]}, n_images=3, group_size=2, negatives=0.34)
    frames = [f for g in groups.values() for f in g]
    assert len(frames) == 3 and not any("3.jpg" in f["image"] for f in frames)   # the crowd image is skipped
    assert sum(1 for f in frames if not f["objects"]) == 1                        # image 1: a cup only = negative
    info = import_groups(bctx, groups, split_groups(groups, 0.5))
    assert info["objects"] == {"razor": 2} and info["images"] == 3
    gt = boxgt.gt_frames(bctx)
    assert len(gt) == 3 and sum(len(v) for v in gt.values()) == 2
    g = next(x for v in gt.values() for x in v)
    assert g.get("mask") and g["label"] == "razor"
    vid = next(iter(groups))
    assert (bctx.frames_dir(vid) / "000001.jpg").resolve().parent == imgs.resolve()
    assert set(bctx.store.splits("razor_box").values()) <= {"seed", "test"}

    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text("7 0.3125 0.4166 0.3125 0.4166\n3 0.1 0.1 0.1 0.1\n")
    yg = yolo_groups([imgs / "0.jpg", imgs / "2.jpg"], labels, {7: "spray_bottle", 3: "cup"},
                     {"razor": ["spray_bottle"]}, group_of=lambda name: "clipA")
    fr = yg["yolo_clipA"]
    assert [len(f["objects"]) for f in fr] == [1, 0]
    assert np.allclose(fr[0]["objects"][0]["box"], [10, 10, 30, 30], atol=0.1)
    (labels / "2.txt").write_text("7 0.078125 0.104167 0.3125 0.104167 0.3125 0.416667 0.078125 0.416667\n")
    o = yolo_groups([imgs / "2.jpg"], labels, {7: "spray_bottle"}, {"razor": ["spray_bottle"]},
                    group_of=lambda name: "c")["yolo_c"][0]["objects"][0]   # YOLO-seg polygon -> box + mask
    assert np.allclose(o["box"], [5, 5, 20, 20], atol=0.1) and o["rle"]["size"] == [48, 64]


def test_cli_import_images_yolo(bctx, tmp_path):
    from autolabel import cli
    from autolabel.boxes import gt as boxgt

    imgs, labels = tmp_path / "i", tmp_path / "l"
    imgs.mkdir()
    labels.mkdir()
    for i in range(4):
        _image(imgs / f"{i}.jpg", [10, 10, 30, 30] if i % 2 == 0 else None)
        (labels / f"{i}.txt").write_text("5 0.3125 0.4166 0.3125 0.4166\n" if i % 2 == 0 else "")
    (tmp_path / "names.yaml").write_text("names:\n  5: shaver\n")
    cli.main(["boxes", "import-images", "--concept", "razor_box", "--format", "yolo", "--images", str(imgs),
              "--labels", str(labels), "--names", str(tmp_path / "names.yaml"), "--classes", "razor=shaver",
              "--group-size", "2", "--split", "seed"])
    gt = boxgt.gt_frames(bctx)
    assert len(gt) == 4 and sum(len(v) for v in gt.values()) == 2
    assert set(bctx.store.splits("razor_box").values()) == {"seed"}


def test_segmenter_min_score_masks_only_confident_boxes(bctx, world):
    import copy

    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.pipelines import box_candidates
    from autolabel.orchestrator.pipeline import Pipeline, Stage

    base = next(p for p in box_candidates(bctx) if p.id == "box:mmgdino-large+seg:sam3")
    stages = [copy.deepcopy(s) for s in base.stages]
    stages[1] = Stage(stages[1].model, stages[1].task, stages[1].role, {**stages[1].params, "min_score": 0.5})
    res = BoxExecutor(bctx, manage_models=False).run(Pipeline(base.id, base.label_type, stages), ["v1"])
    f0 = {tuple(b.get("det_box") or b["box"]): b for b in res["frames"]["v1"][0]["boxes"]}
    assert f0[tuple(POS[0])].get("mask") and not f0[tuple(FP_BOX)].get("mask")   # the 0.3 box got no mask
    assert res["n_seg_skipped"] == 4                                             # one low box on each keyframe


def test_box_run_labels_apply_review_verdicts(bctx, world, tmp_path):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.labels import box_run_labels

    run = bctx.store.new_run("razor_box", "label", {"id": "box:p"})
    fr = [{"frame": 0, "t": 0.0, "W": 64, "H": 48, "boxes": [
        {"label": "razor", "box": [10, 10, 30, 30], "score": 0.9, "det_score": 0.9},
        {"label": "razor", "box": [40, 30, 60, 46], "score": 0.6, "det_score": 0.6},
        {"label": "razor", "box": [2, 2, 8, 8], "score": 0.2, "det_score": 0.2}]},
        {"frame": 4, "t": 1.0, "W": 64, "H": 48, "boxes": [
            {"label": "razor", "box": [10, 10, 30, 30], "score": 0.8, "det_score": 0.8}]}]
    bctx.store.add_predictions(run, "razor_box", [{"video_id": "v1", "t0": 0.0, "t1": 4.0, "window_id": 0, "score": 0.9,
                                                   "raw_score": 0.9, "label": "razor",
                                                   "attributes": {"frames": fr, "score_thr": 0.5}}])
    out = box_run_labels(bctx, run)
    f0 = out["videos"][0]["frames"][0]["boxes"]
    assert [b["box"] for b in f0] == [[10, 10, 30, 30], [40, 30, 60, 46]]      # the 0.2 box is under the threshold
    common = {"kind": "review", "video_id": "v1", "label": "razor", "run_id": run, "pipeline_id": "box:p", "reviewer": "r"}
    lines = [{**common, "frame": 0, "pred_box": [40, 30, 60, 46], "score": 0.6, "verdict": "reject"},
             {**common, "frame": 0, "pred_box": [2, 2, 8, 8], "score": 0.2, "verdict": "accept"},
             {**common, "frame": 4, "pred_box": [10, 10, 30, 30], "score": 0.8, "verdict": "correct",
              "box": [11, 11, 31, 31]},
             {**common, "frame": 4, "verdict": "missed", "box": [40, 30, 60, 46]}]
    path = tmp_path / "review.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    boxgt.import_box_jsonl(bctx, path, replace=False)
    v = box_run_labels(bctx, run)["videos"][0]
    by = {f["frame"]: sorted((b["box"], b["source"]) for b in f["boxes"]) for f in v["frames"]}
    assert by[0] == [([2, 2, 8, 8], "review"), ([10, 10, 30, 30], "auto")]        # reject dropped, accept kept
    assert by[4] == [([11, 11, 31, 31], "review"), ([40, 30, 60, 46], "review")]  # corrected + missed added


def test_action_boxes_on_positive_windows(tmp_path, monkeypatch, world):
    """An action concept with a `boxes:` block gets boxes (who / where) on the keyframes of its positive windows."""
    from autolabel import bridge
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.labels import action_boxes, merge_action_boxes
    from autolabel.context import Ctx
    from autolabel.spec import Boxes
    from test_boxes_pipeline import make_frames

    ctx = Ctx.load("shaving_face")
    make_frames(ctx)
    monkeypatch.setattr(ctx, "client", lambda mid: world[mid])
    ctx.spec.boxes = Boxes(classes={"shaving_face": ["an electric shaver"]}, det_fps=1, detectors=["mmgdino-large"],
                           verifiers=["qwen3vl-8b"], verify_prompt="Is this a razor being used? yes or no")
    monkeypatch.setattr(bridge, "_window_decisions",
                        lambda c, r: {"v1": [{"t0": 0.0, "t1": 4.0, "label": "shaving_face"}]})
    doc = action_boxes(ctx, "run1", executor=BoxExecutor(ctx, manage_models=False), pad=0.25)
    fr = doc["videos"]["v1"]
    assert doc["pipeline"] == "box:mmgdino-large+verify:qwen3vl-8b"
    assert {k: [b["box"] for b in f["boxes"]] for k, f in fr.items()} == {
        "0": [POS[0]], "4": [POS[4]], "8": [], "12": [POS[12]]}                 # the dark false box is dropped
    labels = merge_action_boxes(ctx, {"run_id": "run1", "videos": [{"video_id": "v1"}]})
    assert labels["videos"][0]["n_boxes"] == 3 and labels["action_boxes"]["min_score"] == 0.3


def test_review_boxes_on_the_review_windows_keyframes(tmp_path, monkeypatch, world):
    """Boxes for a review tool: keyframes of the windows sent to review (by task id), at the requested rate."""
    from types import SimpleNamespace

    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.labels import review_boxes
    from autolabel.context import Ctx
    from autolabel.spec import Boxes
    from test_boxes_pipeline import make_frames

    ctx = Ctx.load("shaving_face")
    make_frames(ctx)
    monkeypatch.setattr(ctx, "client", lambda mid: world[mid])
    ctx.spec.boxes = Boxes(classes={"shaving_face": ["an electric shaver"]}, det_fps=1, detectors=["mmgdino-large"],
                           verifiers=["qwen3vl-8b"], verify_prompt="Is this a razor being used? yes or no")
    preds = [{"id": 7, "video_id": "v1", "t0": 0.0, "t1": 4.0, "qc_status": "review"},
             {"id": 8, "video_id": "v1", "t0": 4.0, "t1": 8.0, "qc_status": "auto_pos"}]
    monkeypatch.setattr(ctx, "store", SimpleNamespace(predictions=lambda run_id: preds))
    doc = review_boxes(ctx, "run1", executor=BoxExecutor(ctx, manage_models=False), det_fps=1, pad=0.25)
    assert sorted(doc["videos"]["v1"], key=int) == ["0", "4", "8", "12"]   # only window 7 (0-4 s), 1 keyframe/s
    assert (ctx.paths.qc / "run1-review-boxes.json").exists()
    doc = review_boxes(ctx, "run1", task_ids=["8"], executor=BoxExecutor(ctx, manage_models=False), det_fps=1)
    assert sorted(doc["videos"].get("v1", {}), key=int) in ([], ["16", "20", "24", "28"])   # window 8 (4-8 s)


def test_frame_ap_vs_box_ap():
    """Right class in the wrong place: perfect frame identification (tagging), zero box accuracy."""
    from autolabel.boxes.metrics import evaluate

    gt = {("v", 0): [{"label": "cup", "box": [0, 0, 10, 10]}], ("v", 1): []}
    preds = {("v", 0): [{"label": "cup", "box": [50, 50, 60, 60], "score": 0.9}],
             ("v", 1): [{"label": "cup", "box": [50, 50, 60, 60], "score": 0.1}]}
    m = evaluate(preds, gt)
    assert m["frame_per_class_ap"] == {"cup": 1.0} and m["frame_map"] == 1.0 and m["ap50"] == 0.0


def test_review_effort_counts_clicks_and_draws():
    from autolabel.boxes.metrics import review_effort

    box = lambda x, s=None, lab="cup": {"label": lab, "box": [x, 0, x + 10, 10], **({"score": s} if s is not None else {})}
    gt = {("v", k): [box(0), box(100)] for k in range(20)}
    # seed frames 0-9: a sure correct box (0.9), an unsure wrong one (0.5), a low correct one (0.2)
    preds = {("v", k): [box(0, 0.9), box(50, 0.5), box(100, 0.2)] for k in range(20)}
    e = review_effort(preds, gt, [("v", k) for k in range(10)], [("v", k) for k in range(10, 20)])
    assert e["n_gt"] == 20 and e["n_pred"] == 30
    assert e["auto_accept"] == 10 and e["accepted_wrong"] == 0   # 0.9 boxes: all correct
    assert e["auto_accept"] + e["auto_reject"] + e["review"] == 30
    assert e["gt_to_draw"] == e["n_gt"] - e["gt_found_by_model"] and 0 <= e["time_saved"] <= 1


def test_review_effort_min_effort_never_costs_more_on_seed():
    from autolabel.boxes.metrics import review_effort

    box = lambda x, s=None, lab="cup": {"label": lab, "box": [x, 0, x + 10, 10], **({"score": s} if s is not None else {})}
    gt = {("v", k): [box(0), box(100)] for k in range(40)}
    preds = {("v", k): [box(0, 0.9), box(50, 0.6 + 0.001 * k), box(100, 0.3), box(200, 0.1)] for k in range(40)}
    keys = [("v", k) for k in range(40)]
    safe = review_effort(preds, gt, keys, keys)
    cheap = review_effort(preds, gt, keys, keys, mode="min_effort")
    assert cheap["effort_s"] <= safe["effort_s"] and cheap["mode"] == "min_effort"
    assert cheap["accepted_precision"] is None or cheap["accepted_precision"] >= 0.95
