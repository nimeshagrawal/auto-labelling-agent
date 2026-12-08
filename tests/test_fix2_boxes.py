"""Regression tests for the box fixes B1 (verdict_scores known / unknown counts), B2 (import_review run_id),
B3 (idempotent review re-import), B4 (verifier errors never cached nor scored), B5 (mask GT at another
resolution), B6 (box-only GT frames left out of mask eval) and B7 (SAM3 box prompt picks its own object)."""
from __future__ import annotations

import contextlib
import json

import numpy as np
import pytest
from test_boxes_pipeline import FP_BOX, POS, FakeBoxModel, make_frames, pipe, write_jsonl


@pytest.fixture
def bctx(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / "data"))
    from autolabel.context import Ctx
    from autolabel.models.client import reset_clients

    reset_clients()
    return Ctx.load("razor_box")


@pytest.fixture
def world(bctx, monkeypatch):
    make_frames(bctx)
    clients = {"mmgdino-large": FakeBoxModel("mmgdino-large", "good"),
               "owlv2-large": FakeBoxModel("owlv2-large", "bad"),
               "sam3": FakeBoxModel("sam3", "good"),
               "qwen3vl-8b": FakeBoxModel("qwen3vl-8b")}
    monkeypatch.setattr(bctx, "client", lambda mid: clients[mid])
    return clients


def review_lines(run_id="r1"):
    return [{"kind": "review", "video_id": "v1", "frame": 0, "label": "razor", "pred_box": POS[0], "score": 0.9,
             "verdict": "accept", "run_id": run_id},
            {"kind": "review", "video_id": "v1", "frame": 0, "label": "razor", "pred_box": FP_BOX, "score": 0.3,
             "verdict": "reject", "run_id": run_id},
            {"kind": "review", "video_id": "v1", "frame": 4, "label": "razor", "pred_box": POS[4], "score": 0.9,
             "verdict": "correct", "box": [11, 11, 30, 30], "run_id": run_id},
            {"kind": "review", "video_id": "v1", "frame": 8, "label": "razor", "verdict": "missed",
             "box": [2, 2, 8, 8], "run_id": run_id, "frame_complete": True}]


# ---- B3: re-import is idempotent ------------------------------------------------------------------------------------
def test_reimport_review_is_idempotent(bctx, tmp_path):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.review import import_review, review_status

    bctx.store.set_state(bctx.concept, "box_review_export:r1", {"exported": 3, "path": "x"})
    path = write_jsonl(tmp_path / "rev.jsonl", review_lines())
    import_review(bctx, path, reviewer="bob")
    revs1 = boxgt.box_reviews(bctx, run_id="r1")
    gt1 = boxgt.gt_frames(bctx)
    n_gt1 = len(bctx.store.q("SELECT * FROM box_gt WHERE source='review'"))
    st1 = review_status(bctx, "r1")
    import_review(bctx, path, reviewer="bob")
    import_review(bctx, path, reviewer="bob")
    revs2 = boxgt.box_reviews(bctx, run_id="r1")
    assert len(revs2) == len(revs1) == 4
    assert len(bctx.store.q("SELECT * FROM box_gt WHERE source='review'")) == n_gt1 == 3
    assert boxgt.gt_frames(bctx) == gt1
    assert review_status(bctx, "r1") == st1 and st1["answered"] == 3 and st1["reviews"] == 4 and st1["pending"] == 0


def test_reimport_changed_verdict_replaces_old_one(bctx, tmp_path):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.review import import_review

    lines = review_lines()
    import_review(bctx, write_jsonl(tmp_path / "a.jsonl", lines), reviewer="bob")
    lines[0]["verdict"] = "reject"              # bob changes his mind about the frame-0 box
    lines[3]["frame_complete"] = False          # and frame 8 is no longer declared complete
    import_review(bctx, write_jsonl(tmp_path / "b.jsonl", lines), reviewer="bob")
    revs = boxgt.box_reviews(bctx, run_id="r1")
    assert len(revs) == 4
    assert [r["verdict"] for r in revs if r["frame"] == 0 and r["pred_box"] == [float(v) for v in POS[0]]] == ["reject"]
    gt_boxes = [json.loads(r["box"]) for r in bctx.store.q("SELECT box FROM box_gt WHERE source='review'")]
    assert [float(v) for v in POS[0]] not in gt_boxes          # the mirror of the withdrawn accept is gone
    assert ("v1", 8) not in boxgt.gt_frames(bctx)                # coverage of the withdrawn frame_complete too
    # another reviewer's verdict on the same box is a separate verdict
    import_review(bctx, write_jsonl(tmp_path / "c.jsonl", lines[:1]), reviewer="carol")
    assert len(boxgt.box_reviews(bctx, run_id="r1")) == 5


# ---- B2: run_id ---------------------------------------------------------------------------------------------------------
def test_import_review_run_id_fills_and_refuses(bctx, tmp_path):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.gt import BoxGTError
    from autolabel.boxes.review import import_review

    lines = review_lines(run_id=None)
    for x in lines:
        x.pop("run_id")
    import_review(bctx, write_jsonl(tmp_path / "a.jsonl", lines), run_id="r7", reviewer="bob")
    assert len(boxgt.box_reviews(bctx, run_id="r7")) == 4
    other = review_lines(run_id="r8")
    with pytest.raises(BoxGTError, match="r8"):
        import_review(bctx, write_jsonl(tmp_path / "b.jsonl", other), run_id="r7")
    assert boxgt.box_reviews(bctx, run_id="r8") == []
    import_review(bctx, write_jsonl(tmp_path / "c.jsonl", review_lines("r7")), "r7")   # positional run_id
    assert len(boxgt.box_reviews(bctx, run_id="r7")) == 8   # reviewer unknown here: other key than bob's


# ---- B4: verifier errors ------------------------------------------------------------------------------------------------
class FlakyVLM(FakeBoxModel):
    """First classify_windows request fails on every crop (VLM "ERR"), later ones answer."""

    def __init__(self, model_id):
        super().__init__(model_id)
        self.failed = False

    def infer(self, req):
        from autolabel.models.contract import InferResponse, WindowResult

        if req.task == "classify_windows" and not self.failed:
            self.failed = True
            self.calls += 1
            res = [WindowResult(t0=a, t1=b, score=None, text="ERR timeout") for a, b in req.windows]
            return InferResponse(model_id=self.id, version="test", task=req.task, results=res, timing_s=0.0,
                                 n_items=len(res))
        return super().infer(req)


def test_verifier_errors_are_not_cached_nor_scored_as_detector(bctx, world):
    from autolabel.boxes.executor import BoxExecutor

    world["qwen3vl-8b"] = FlakyVLM("qwen3vl-8b")
    ex = BoxExecutor(bctx, manage_models=False)
    p = pipe(bctx, "box:mmgdino-large+verify:qwen3vl-8b")
    r1 = ex.run(p, ["v1"])
    boxes1 = [b for f in r1["frames"]["v1"].values() for b in f["boxes"]]
    assert boxes1 == []                                   # failed verdicts: dropped, not kept at det score
    assert r1["n_verify_failed"] > 0
    calls = world["qwen3vl-8b"].calls
    r2 = ex.run(p, ["v1"])
    assert world["qwen3vl-8b"].calls > calls              # the failure was not cached: asked again
    b0 = r2["frames"]["v1"][0]["boxes"][0]
    assert b0["score"] == pytest.approx((0.9 * 0.95) ** 0.5) and r2["n_verify_failed"] == 0
    calls = world["qwen3vl-8b"].calls
    ex.run(p, ["v1"])
    assert world["qwen3vl-8b"].calls == calls             # real answers are cached


# ---- B5 / B6: mask evaluation -----------------------------------------------------------------------------------------
def _mask(H, W, box):
    m = np.zeros((H, W), bool)
    m[box[1]:box[3], box[0]:box[2]] = True
    return m


def test_mask_eval_resizes_gt_mask_of_another_resolution():
    from autolabel.boxes.geometry import mask_iou, rle_encode
    from autolabel.boxes.metrics import evaluate

    pred = {("v", 0): [{"box": [10, 10, 30, 30], "score": 0.9, "label": "razor", "W": 64, "H": 48,
                        "mask": rle_encode(_mask(48, 64, [10, 10, 30, 30]))}]}
    gt = {("v", 0): [{"box": [20, 20, 60, 60], "label": "razor", "W": 128, "H": 96,
                      "mask": rle_encode(_mask(96, 128, [20, 20, 60, 60]))}]}
    m = evaluate(pred, gt, 0.5, use_masks=True)
    assert m["mask_ap50"] == pytest.approx(1.0) and m["mask_mean_iou"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        mask_iou(pred[("v", 0)][0]["mask"], gt[("v", 0)][0]["mask"])


def test_mask_ap_drops_box_only_gt_frames(bctx, world, tmp_path, monkeypatch):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.geometry import rle_encode
    from autolabel.boxes.rank import evaluate_candidates, mask_gt

    lines = [{"kind": "mask", "video_id": "v1", "frame": k, "label": "razor",
              "rle": rle_encode(_mask(48, 64, POS[k]))} for k in (0, 4)]
    lines.append({"kind": "box", "video_id": "v1", "frame": 12, "label": "razor", "box": POS[12]})   # box only
    boxgt.import_box_jsonl(bctx, write_jsonl(tmp_path / "m.jsonl", lines))
    gt = boxgt.gt_frames(bctx)
    assert set(mask_gt(gt)) == {("v1", 0), ("v1", 4)}
    monkeypatch.setattr(bctx.spec, "label_type", "mask")
    rows = evaluate_candidates(bctx, [pipe(bctx, "box:sam3")], executor=BoxExecutor(bctx, manage_models=False))
    m = rows[0]["metrics"]
    assert m["mask_ap50"] == pytest.approx(1.0)        # the frame-12 razor is not a mask false positive
    assert m["mask_precision"] == pytest.approx(1.0) and m["n_frames"] == 2
    assert m["ap50"] == pytest.approx(1.0) and m["n_gt"] == 2   # mask keys win; box metrics used all 3 frames


# ---- B7: SAM3 box prompt ----------------------------------------------------------------------------------------------
def test_pick_for_box_prefers_overlap_over_score():
    from autolabel.models.adapters.sam import pick_for_box

    boxes = [[0, 0, 10, 10], [20, 20, 30, 30], None]
    assert pick_for_box([20, 20, 30, 30], boxes, [0.99, 0.5, 0.9]) == 1
    assert pick_for_box([0, 0, 10, 10], boxes, [0.99, 0.5, 0.9]) == 0
    assert pick_for_box([0, 0, 10, 10], [[0, 0, 10, 10], [0, 0, 10, 10]], [0.2, 0.7]) == 1   # tie: score


def test_sam3_segment_gives_each_prompt_its_own_mask(tmp_path):
    torch = pytest.importorskip("torch")
    from PIL import Image

    from autolabel.models.adapters.sam import _Sam3Backend

    H, W = 48, 64
    objs = [[4, 4, 20, 20], [36, 20, 60, 44]]
    f = tmp_path / "im.jpg"
    Image.new("RGB", (W, H)).save(f)

    class Proc:   # SAM3 returns every instance it finds for a box prompt; object 0 always scores highest
        def set_confidence_threshold(self, thr):
            pass

        def set_image(self, im):
            return {}

        def reset_all_prompts(self, state):
            pass

        def add_geometric_prompt(self, state, box, label):
            ms = torch.stack([torch.from_numpy(_mask(H, W, b)) for b in objs])[:, None]
            return {"masks": ms, "scores": torch.tensor([0.95, 0.80]),
                    "boxes": torch.tensor(objs, dtype=torch.float32)}

    class FakeTorch:
        def no_grad(self):
            return contextlib.nullcontext()

        def autocast(self, *a, **k):
            return contextlib.nullcontext()

        bfloat16 = None

    be = object.__new__(_Sam3Backend)
    be.torch, be.proc = FakeTorch(), Proc()
    w, h, out = be.segment(str(f), objs, None, 0.0)
    assert (w, h) == (W, H)
    assert np.array_equal(out[0][0], _mask(H, W, objs[0])) and out[0][1] == pytest.approx(0.95)
    assert np.array_equal(out[1][0], _mask(H, W, objs[1])) and out[1][1] == pytest.approx(0.80)


# ---- B1: known / unknown counts -----------------------------------------------------------------------------------------
def test_verdict_scores_known_unknown_and_complete_only():
    from autolabel.boxes.review import verdict_scores

    revs = [{"video_id": "v", "frame": 0, "label": "razor", "verdict": "accept", "pred_box": [0, 0, 10, 10],
             "box": None, "frame_complete": False},
            {"video_id": "v", "frame": 1, "label": "razor", "verdict": "accept", "pred_box": [0, 0, 10, 10],
             "box": None, "frame_complete": True}]
    preds = {("v", 0): [{"box": [0, 0, 10, 10], "score": 0.9, "label": "razor"},
                        {"box": [30, 30, 40, 40], "score": 0.8, "label": "razor"}],      # unknown
             ("v", 1): [{"box": [0, 0, 10, 10], "score": 0.9, "label": "razor"},
                        {"box": [30, 30, 40, 40], "score": 0.8, "label": "razor"}]}      # FP (complete frame)
    m = verdict_scores(preds, revs)
    assert (m["n_known"], m["n_unknown"], m["unknown_share"]) == (3, 1, 0.25)
    assert m["n_known"] == m["n_known_preds"] and m["n_unknown"] == m["n_unknown_preds"]
    assert m["n_frames_complete"] == 1 and m["complete_only"] is False
    c = verdict_scores(preds, revs, complete_only=True)
    assert (c["n_known"], c["n_unknown"], c["unknown_share"]) == (2, 0, 0.0)
    assert c["n_frames"] == 1 and c["n_confirmed"] == 1 and c["precision_known"] == 0.5
    assert verdict_scores({}, [])["unknown_share"] is None
