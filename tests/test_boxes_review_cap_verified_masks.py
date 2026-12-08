"""Box review files keep the top boxes per class and keyframe; mask pipelines can segment only verified boxes
(synthetic frames and fake models: no GPU, network or docker)."""
from __future__ import annotations

import json

import pytest

from autolabel.models.contract import InferResponse, WindowResult
from test_boxes_pipeline import FP_BOX, POS, FakeBoxModel, bctx, pipe, world  # noqa: F401 - fixtures

MANY = [[10, 10, 30, 30], [11, 10, 31, 30], [10, 11, 30, 31],      # one object, three near-duplicate boxes
        [40, 30, 60, 46], [2, 2, 8, 8], [34, 2, 44, 12], [50, 2, 62, 12]]
SCORES = [0.9, 0.85, 0.8, 0.3, 0.6, 0.5, 0.4]


class Crowded(FakeBoxModel):
    """A detector that floods every keyframe: 7 boxes (3 overlapping), several queries of one class."""

    def infer(self, req):
        q = req.params["queries"]
        res = [WindowResult(score=0.9, attributes={"boxes": MANY, "scores": SCORES,
                                                   "labels": [q[i % len(q)] for i in range(len(MANY))],
                                                   "W": 64, "H": 48}) for _ in req.images]
        return InferResponse(model_id=self.id, version="t", task=req.task, results=res, n_items=len(res))


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_cap_boxes_nms_then_top_n_per_class():
    from autolabel.boxes.review import cap_boxes, n_boxes

    boxes = [{"box": b, "score": s, "label": "a" if i < 5 else "b"} for i, (b, s) in enumerate(zip(MANY, SCORES))]
    res = {"frames": {"v": {0: {"t": 0.0, "boxes": boxes}}}, "pipeline": "p"}
    capped = cap_boxes(res, 2, 0.7)
    kept = capped["frames"]["v"][0]["boxes"]
    # class a: the 3 duplicates merge to 0.9; then 0.6 (0.3 dropped by the cap); class b: both kept
    assert [(b["label"], b["score"]) for b in kept] == [("a", 0.9), ("a", 0.6), ("b", 0.5), ("b", 0.4)]
    assert n_boxes(res) == 7 and len(res["frames"]["v"][0]["boxes"]) == 7     # the input is not changed
    assert n_boxes(cap_boxes(res, 0, 0.7)) == 5                                # 0 = no cap, NMS only
    assert capped["pipeline"] == "p" and capped["frames"]["v"][0]["t"] == 0.0


def test_export_review_caps_per_class_and_keyframe(bctx, world, tmp_path, monkeypatch):
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.review import export_review

    world["mmgdino-large"] = Crowded("mmgdino-large")
    res = BoxExecutor(bctx, manage_models=False).run(pipe(bctx, "box:mmgdino-large"), ["v1"])
    assert sum(len(f["boxes"]) for f in res["frames"]["v1"].values()) == 4 * 5   # executor NMS: 5 per frame
    path = tmp_path / "r.jsonl"
    assert export_review(bctx, res, path, run_id="r1") == 4 * 2                   # default review_max_per_class 2
    lines = _lines(path)
    assert {x["frame"] for x in lines} == {0, 4, 8, 12}
    assert all(sorted(x["score"] for x in lines if x["frame"] == k) == [0.6, 0.9] for k in (0, 4, 8, 12))
    assert export_review(bctx, res, path, max_per_class=0) == 20
    monkeypatch.setattr(bctx.spec.boxes, "review_max_per_class", 1)
    assert export_review(bctx, res, path) == 4
    assert export_review(bctx, res, path, budget=3, score_thr=0.9) == 3           # the budget selects after the cap


def test_export_run_accounting_follows_the_capped_file(bctx, world, tmp_path):
    from autolabel.boxes.executor import BoxExecutor, label_run
    from autolabel.boxes.review import export_run, import_review, review_status

    world["mmgdino-large"] = Crowded("mmgdino-large")
    run = label_run(bctx, pipe(bctx, "box:mmgdino-large"), ["v1"],
                    executor=BoxExecutor(bctx, manage_models=False))["run_id"]   # never start a real container
    path = tmp_path / "review.jsonl"
    info = export_run(bctx, run, path)
    assert (info["exported"], info["boxes"], info["capped"], info["max_per_class"]) == (8, 20, 12, 2)
    st = review_status(bctx, run)
    assert (st["exported"], st["answered"], st["pending"]) == (8, 0, 8)
    lines = _lines(path)
    for x in lines[:5]:
        x["verdict"] = "accept"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    import_review(bctx, path, reviewer="ann")
    assert review_status(bctx, run)["pending"] == 3


def test_settings_validation():
    from autolabel.boxes.spec import from_dict

    with pytest.raises(ValueError, match="review_max_per_class"):
        from_dict({"classes": {"a": ["an a"]}, "review_max_per_class": -1})
    with pytest.raises(ValueError, match="segment_min_score"):
        from_dict({"classes": {"a": ["an a"]}, "segment_min_score": 2})
    bs = from_dict({"classes": {"a": ["an a"]}, "verify_min_score": 0.1})
    assert bs.review_max_per_class == 2 and bs.seg_min_score == 0.1
    assert from_dict({"classes": {"a": ["an a"]}, "segment_min_score": 0.4}).seg_min_score == 0.4


# ---- SAM only on verified boxes ------------------------------------------------------------------------------------
def test_mask_candidates_add_verify_then_segment(bctx, monkeypatch):
    from autolabel.boxes.pipelines import box_candidates

    assert not any("+verify:" in p.id and "+seg:" in p.id for p in box_candidates(bctx))   # bbox_track: unchanged
    monkeypatch.setattr(bctx.spec, "label_type", "mask")
    monkeypatch.setattr(bctx.spec.boxes, "segment_min_score", 0.5)
    mask = {p.id: p for p in box_candidates(bctx)}
    p = mask["box:mmgdino-large+verify:qwen3vl-8b+seg:sam3"]
    assert [s.role for s in p.stages] == ["detector", "verifier", "segmenter"]
    assert p.stages[2].params == {"refine_box": False, "mask_format": "rle", "min_score": 0.5}
    assert "box:mmgdino-large+seg:sam3" in mask and "box:mmgdino-large+verify:qwen3vl-8b" not in mask
    assert "box:sam3+verify:qwen3vl-8b+seg:sam3" not in mask
    monkeypatch.setattr(bctx.spec.boxes, "verifiers", [])
    assert not any("+verify:" in i for i in (p.id for p in box_candidates(bctx)))


def test_segmenter_runs_only_on_verified_boxes(bctx, world, monkeypatch):
    from autolabel.boxes.executor import BoxExecutor

    monkeypatch.setattr(bctx.spec, "label_type", "mask")
    monkeypatch.setattr(bctx.spec.boxes, "segment_min_score", 0.5)
    ex = BoxExecutor(bctx, manage_models=False)
    p = pipe(bctx, "box:mmgdino-large+verify:qwen3vl-8b+seg:sam3")
    res = ex.run(p, ["v1"])
    sam = world["sam3"]
    assert sam.n_items == 3                     # frames 0, 4, 12 hold a verified razor; frame 8 only the FP
    assert res["n_seg_skipped"] == 4            # the FP box on every keyframe: verified score 0.12 < 0.5
    for k, f in res["frames"]["v1"].items():
        fp = next(b for b in f["boxes"] if b["box"] == FP_BOX)
        assert "mask" not in fp and fp["score"] == pytest.approx((0.3 * 0.05) ** 0.5)
        if k in POS:
            razor = next(b for b in f["boxes"] if b["box"] != FP_BOX)
            assert razor["mask"]["size"] == [48, 64] and razor["score"] == pytest.approx((0.9 * 0.95) ** 0.5)
            assert "det_box" not in razor        # mask concept: the box is kept as detected
    n_ver = world["qwen3vl-8b"].n_items
    again = BoxExecutor(bctx, manage_models=False).run(p, ["v1"])
    assert sam.n_items == 3 and world["qwen3vl-8b"].n_items == n_ver   # both stages cached
    assert again["frames"] == res["frames"]

    # the plain detector + segmenter candidate still segments every box
    ex.run(pipe(bctx, "box:mmgdino-large+seg:sam3"), ["v1"])
    assert sam.n_items == 3 + 4


def test_failed_verifier_answer_is_retried_and_segment_cache_follows_the_boxes(bctx, world, monkeypatch):
    from autolabel.boxes.executor import BoxExecutor

    monkeypatch.setattr(bctx.spec, "label_type", "mask")
    p = pipe(bctx, "box:mmgdino-large+verify:qwen3vl-8b+seg:sam3")   # floor = verify_min_score 0.05
    vlm, real = world["qwen3vl-8b"], FakeBoxModel.infer

    def flaky(self, req):   # the first verifier request fails on every crop
        resp = real(self, req)
        if self.calls == 1:
            for r in resp.results:
                r.score, r.text = None, "ERR timeout"
        return resp

    monkeypatch.setattr(FakeBoxModel, "infer", flaky)
    first = BoxExecutor(bctx, manage_models=False).run(p, ["v1"])
    assert first["n_verify_failed"] > 0 and world["sam3"].n_items == 0   # nothing verified: nothing segmented
    second = BoxExecutor(bctx, manage_models=False).run(p, ["v1"])
    assert second["n_verify_failed"] == 0 and world["sam3"].n_items == 4   # every frame: all boxes >= 0.05
    assert all("mask" in b for f in second["frames"]["v1"].values() for b in f["boxes"])
    assert vlm.calls >= 2
