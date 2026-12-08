"""Box labelling end to end on synthetic frames: spec, GT import, candidates, executor (+ cache, segmenter,
VLM verifier), metrics-based ranking on GT, review export / import and ranking on reviewer verdicts."""
from __future__ import annotations

import json

import numpy as np
import pytest

POS = {0: [10, 10, 30, 30], 4: [10, 10, 30, 30], 12: [12, 14, 32, 34]}   # frame -> object box (frame 8: none)
FP_BOX = [40, 30, 60, 46]
N_FRAMES = 16


@pytest.fixture
def bctx(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / "data"))
    from autolabel.context import Ctx
    from autolabel.models.client import reset_clients

    reset_clients()
    return Ctx.load("razor_box")


def make_frames(ctx, vid: str = "v1"):
    from PIL import Image

    fd = ctx.frames_dir(vid)
    fd.mkdir(parents=True, exist_ok=True)
    for k in range(N_FRAMES):
        a = np.zeros((48, 64, 3), np.uint8)
        if k in POS:
            x1, y1, x2, y2 = POS[k]
            a[y1:y2, x1:x2] = 255
        Image.fromarray(a).save(fd / f"{k + 1:06d}.jpg", quality=95)
    return vid


def frame_index(path: str) -> int:
    return int(path.rsplit("/", 1)[-1].split(".")[0]) - 1


class FakeBoxModel:
    """detect_boxes / segment_boxes / classify_windows on the synthetic frames (reads the pixels)."""

    def __init__(self, model_id: str, kind: str = "good"):
        self.id, self.kind, self.calls, self.n_items = model_id, kind, 0, 0

    def infer(self, req):
        from PIL import Image

        from autolabel.boxes.geometry import rle_encode
        from autolabel.media.video import window_frames
        from autolabel.models.contract import InferResponse, WindowResult

        self.calls += 1
        res = []
        if req.task == "detect_boxes":
            for f in req.images:
                k = frame_index(f)
                if self.kind == "good":
                    boxes, scores = ([POS[k]] if k in POS else []) + [FP_BOX], ([0.9] if k in POS else []) + [0.3]
                else:   # "bad": always the same wrong place
                    boxes, scores = [[30, 30, 50, 46]], [0.9]
                q = req.params["queries"]
                attrs = {"boxes": boxes, "scores": scores, "labels": [q[-1]] * len(boxes), "W": 64, "H": 48}
                if req.params.get("return_masks"):
                    attrs["masks"] = []
                    for b in boxes:
                        m = np.zeros((48, 64), bool)
                        m[int(b[1]):int(b[3]), int(b[0]):int(b[2])] = True
                        attrs["masks"].append({"rle": rle_encode(m), "score": 0.9})
                res.append(WindowResult(score=max(scores), attributes=attrs))
        elif req.task == "segment_boxes":
            for f, bs in zip(req.images, req.params["boxes"]):
                masks = []
                for b in bs:   # SAM tightens the box by 1 px on each side
                    m = np.zeros((48, 64), bool)
                    m[int(b[1]) + 1:int(b[3]) - 1, int(b[0]) + 1:int(b[2]) - 1] = True
                    masks.append({"rle": rle_encode(m), "score": 0.8, "box": [b[0] + 1, b[1] + 1, b[2] - 1, b[3] - 1]})
                res.append(WindowResult(score=0.8, attributes={"W": 64, "H": 48, "masks": masks}))
        elif req.task == "classify_windows":
            assert req.params["mode"] == "images" and "razor" in req.params["prompt"]
            for t0, t1 in req.windows:
                fs = window_frames(req.frames_dir, req.fps, t0, t1)
                assert len(fs) == 1
                bright = np.asarray(Image.open(fs[0]).convert("L"), float).mean()
                res.append(WindowResult(t0=t0, t1=t1, score=0.95 if bright > 60 else 0.05, text="yes; razor"))
        else:
            raise AssertionError(req.task)
        self.n_items += len(res)
        return InferResponse(model_id=self.id, version="test", task=req.task, results=res, timing_s=0.01 * len(res),
                             n_items=len(res))


@pytest.fixture
def world(bctx, monkeypatch):
    make_frames(bctx)
    clients = {"mmgdino-large": FakeBoxModel("mmgdino-large", "good"),
               "owlv2-large": FakeBoxModel("owlv2-large", "bad"),
               "sam3": FakeBoxModel("sam3", "good"),
               "qwen3vl-8b": FakeBoxModel("qwen3vl-8b")}
    monkeypatch.setattr(bctx, "client", lambda mid: clients[mid])
    return clients


def gt_lines() -> list[dict]:
    return [{"kind": "box", "video_id": "v1", "frame": 0, "label": "razor", "box": POS[0], "annotator": "a"},
            {"kind": "track", "video_id": "v1", "track_id": "r1", "label": "razor",
             "boxes": [{"frame": 4, "box": POS[4]}, {"t": 3.0, "box": POS[12]}]},
            {"kind": "frame", "video_id": "v1", "t": 2.0}]


def write_jsonl(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


# ---- spec ---------------------------------------------------------------------------------------------------------
def test_box_spec_from_yaml_and_fallback(bctx, ctx):
    from autolabel.boxes.spec import box_spec, from_dict

    bs = box_spec(bctx)
    assert list(bs.classes) == ["razor"] and "an electric shaver" in bs.queries and bs.det_fps == 1
    assert bs.class_of("a safety razor") == "razor" and bs.class_of("a dog") is None
    assert bs.class_of("safety") == "razor" and bs.class_of("a") is None   # part of a phrase; no content word
    assert "razor" in bs.verify_question("razor") and "qwen3vl-8b" in bs.verifiers
    ctx.spec = ctx.spec.model_copy(update={"concept": "no_boxes_block", "boxes": None})   # no boxes block anywhere
    fb = box_spec(ctx)   # -> classes from detect.prompt
    assert fb.classes == {"shaving_face": ["a human face", "a hand", "a razor", "an electric shaver"]}
    with pytest.raises(ValueError, match=">= 1"):
        from_dict({"classes": {"razor": ["a razor"]}, "det_fps": 0.5})
    with pytest.raises(ValueError, match="listed for classes"):
        from_dict({"classes": {"razor": ["a razor"], "blade": ["a razor"]}})
    with pytest.raises(ValueError, match="unknown boxes settings"):
        from_dict({"classes": {"razor": ["a razor"]}, "thresh": 1})


# ---- GT ------------------------------------------------------------------------------------------------------------
def test_gt_import_validates_and_is_idempotent(bctx, tmp_path):
    from autolabel.boxes import gt as boxgt

    bad = write_jsonl(tmp_path / "bad.jsonl", [
        {"kind": "box", "video_id": "v1", "frame": 0, "label": "dog", "box": [0, 0, 1, 1]},
        {"kind": "box", "video_id": "v1", "frame": 0, "label": "razor", "box": [5, 5, 1, 1]},
        {"kind": "box", "video_id": "v1", "label": "razor", "box": [0, 0, 1, 1]},
        {"kind": "box", "video_id": "v1", "frame": 3, "t": 2.0, "label": "razor", "box": [0, 0, 1, 1]},
        {"kind": "mask", "video_id": "v1", "frame": 0, "label": "razor", "rle": {"size": [2, 2], "counts": [1]}},
        {"kind": "review", "video_id": "v1", "frame": 0, "label": "razor", "verdict": "correct",
         "pred_box": [0, 0, 1, 1]},
        {"kind": "nope", "video_id": "v1"}])
    with pytest.raises(boxgt.BoxGTError) as e:
        boxgt.import_box_jsonl(bctx, bad)
    msg = str(e.value)
    assert "7 problem(s)" in msg and "bad.jsonl:1" in msg and "not a box class" in msg and "needs frame or t" in msg
    m = np.zeros((48, 64), bool)
    m[20:30, 20:40] = True
    from autolabel.boxes.geometry import rle_encode

    good = write_jsonl(tmp_path / "gt.jsonl", gt_lines() + [
        {"kind": "mask", "video_id": "v2", "frame": 4, "label": "razor", "rle": rle_encode(m)},
        {"kind": "box", "video_id": "v2", "frame": 8, "label": "razor", "box": [1, 1, 5, 5], "partial": True}])
    st = boxgt.import_box_jsonl(bctx, good)
    assert st == {"videos": 2, "boxes": 5, "frames": 5, "reviews": 0}
    boxgt.import_box_jsonl(bctx, good)                        # re-import replaces, no duplicates
    g = boxgt.gt_frames(bctx)
    assert sorted(g) == [("v1", 0), ("v1", 4), ("v1", 8), ("v1", 12), ("v2", 4)]   # partial box: frame not covered
    assert g[("v1", 8)] == [] and g[("v1", 12)][0]["box"] == POS[12] and g[("v1", 4)][0]["track_id"] == "r1"
    assert g[("v2", 4)][0]["box"] == [20.0, 20.0, 40.0, 30.0] and g[("v2", 4)][0]["mask"]["size"] == [48, 64]
    assert boxgt.gt_videos(bctx) == ["v1", "v2"]
    out = tmp_path / "export.jsonl"
    boxgt.export_box_jsonl(bctx, out, ["v1"])
    again = boxgt.parse_records(boxgt.read_jsonl(out), ["razor"])
    assert len(again["boxes"]) == 3 and len({(f["video_id"], f["frame"]) for f in again["frames"]}) == 4


# ---- candidates ----------------------------------------------------------------------------------------------------
def test_candidates_bbox_and_mask_and_planner_registration(bctx, monkeypatch):
    from autolabel.boxes import register
    from autolabel.boxes.pipelines import box_candidates
    from autolabel.orchestrator import planner

    ids = [p.id for p in box_candidates(bctx)]
    for want in ("box:mmgdino-large", "box:owlv2-large", "box:owlv2-base", "box:gdino-base", "box:sam3",
                 "box:mmgdino-large+seg:sam3", "box:owlv2-large+seg:sam3", "box:mmgdino-large+verify:qwen3vl-8b"):
        assert want in ids, want
    assert "box:sam3+seg:sam3" not in ids and not any("internvl" in i for i in ids)   # verifiers: only listed VLMs
    p = next(p for p in box_candidates(bctx) if p.id == "box:mmgdino-large+seg:sam3")
    assert [s.role for s in p.stages] == ["detector", "segmenter"] and p.stages[1].params["refine_box"] is True
    assert p.stages[0].params["queries"][0] == "a razor" and p.label_type == "bbox_track"
    inc = [p.id for p in box_candidates(bctx, include=["mmgdino-large", "sam3"])]
    assert inc == ["box:mmgdino-large", "box:mmgdino-large+seg:sam3", "box:sam3"]
    monkeypatch.setattr(bctx.spec, "label_type", "mask")
    mask = {p.id: p for p in box_candidates(bctx)}
    assert "box:mmgdino-large" not in mask and "box:mmgdino-large+seg:sam3" in mask
    assert mask["box:sam3"].stages[0].params["return_masks"] is True
    assert mask["box:mmgdino-large+seg:sam3"].stages[1].params["refine_box"] is False
    monkeypatch.setattr(planner, "CANDIDATE_BUILDERS", dict(planner.CANDIDATE_BUILDERS))   # no leak to other tests
    register()
    assert planner.CANDIDATE_BUILDERS["mask"] is planner.CANDIDATE_BUILDERS["bbox_track"]
    assert {p.id for p in planner.enumerate_candidates(bctx)} == set(mask)


# ---- executor + ranking on GT --------------------------------------------------------------------------------------
def pipe(bctx, pid: str):
    from autolabel.boxes.pipelines import box_candidates

    return next(p for p in box_candidates(bctx) if p.id == pid)


def test_executor_keyframes_cache_and_rows(bctx, world):
    from autolabel.boxes.executor import BoxExecutor, frame_preds, window_rows

    ex = BoxExecutor(bctx, manage_models=False)
    assert ex.keyframes("v1", 1) == [0, 4, 8, 12] and ex.keyframes("v1", 2) == list(range(0, 16, 2))
    with pytest.raises(ValueError, match=">= 1 fps"):
        ex.keyframes("v1", 0.5)
    p = pipe(bctx, "box:mmgdino-large")
    res = ex.run(p, ["v1"])
    assert sorted(res["frames"]["v1"]) == [0, 4, 8, 12] and res["n_frames"] == 4
    b0 = res["frames"]["v1"][0]["boxes"]
    assert b0[0]["box"] == POS[0] and b0[0]["label"] == "razor" and b0[0]["query"] == "an electric shaver"
    calls = world["mmgdino-large"].calls
    ex2 = BoxExecutor(bctx, manage_models=False)
    assert ex2.run(p, ["v1"])["frames"] == res["frames"] and world["mmgdino-large"].calls == calls   # cached
    ex2.run(p, ["v1"], frames={"v1": [1, 4]})
    assert world["mmgdino-large"].n_items == 5                                     # only frame 1 was new
    rows = window_rows(bctx, res, score_thr=0.5)
    assert len(rows) == 1 and rows[0]["score"] == 0.9 and rows[0]["label"] == "razor"
    assert len(rows[0]["attributes"]["frames"]) == 4
    assert len(frame_preds(res)[("v1", 8)]) == 1


def test_segmenter_refines_and_verifier_drops_fp(bctx, world):
    from autolabel.boxes.executor import BoxExecutor

    ex = BoxExecutor(bctx, manage_models=False)
    seg = ex.run(pipe(bctx, "box:mmgdino-large+seg:sam3"), ["v1"])
    b = seg["frames"]["v1"][0]["boxes"][0]
    assert b["det_box"] == POS[0] and b["box"] == [11, 11, 29, 29] and b["mask"]["size"] == [48, 64]
    ver = ex.run(pipe(bctx, "box:mmgdino-large+verify:qwen3vl-8b"), ["v1"])
    for k, f in ver["frames"]["v1"].items():   # the black FP crop gets p_yes 0.05: re-scored below every razor
        fp = next(x for x in f["boxes"] if x["box"] == FP_BOX)
        assert fp["verify"] == 0.05 and fp["score"] == pytest.approx((0.3 * 0.05) ** 0.5)
    assert ver["frames"]["v1"][0]["boxes"][0]["score"] == pytest.approx((0.9 * 0.95) ** 0.5)
    n = world["qwen3vl-8b"].n_items
    ex.run(pipe(bctx, "box:mmgdino-large+verify:qwen3vl-8b"), ["v1"])
    assert world["qwen3vl-8b"].n_items == n                                         # verdicts cached


def test_evaluate_candidates_ranks_on_gt(bctx, world, tmp_path):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.rank import evaluate_candidates

    boxgt.import_box_jsonl(bctx, write_jsonl(tmp_path / "gt.jsonl", gt_lines()))
    cands = [pipe(bctx, i) for i in ("box:owlv2-large", "box:mmgdino-large", "box:mmgdino-large+verify:qwen3vl-8b",
                                     "box:mmgdino-large+seg:sam3")]
    rows = evaluate_candidates(bctx, cands, executor=BoxExecutor(bctx, manage_models=False))
    by = {r["id"]: r for r in rows}
    assert rows[-1]["id"] == "box:owlv2-large" and by["box:owlv2-large"]["primary"] == 0.0
    assert by["box:mmgdino-large"]["primary"] == pytest.approx(1.0)
    m = by["box:mmgdino-large"]["metrics"]
    assert m["n_gt"] == 3 and m["n_frames"] == 4 and m["precision"] == 1.0 and m["score_thr"] == 0.9
    assert by["box:mmgdino-large"]["pipeline"].calibration["score_thr"] == 0.9
    v = by["box:mmgdino-large+verify:qwen3vl-8b"]["metrics"]
    assert v["ap50"] == pytest.approx(1.0) and v["score_thr"] == pytest.approx((0.9 * 0.95) ** 0.5)
    assert by["box:mmgdino-large+seg:sam3"]["metrics"]["mean_iou"] < 1.0
    assert by["box:mmgdino-large"]["s_per_frame"] > 0


def test_mask_pipeline_scored_on_mask_gt(bctx, world, tmp_path, monkeypatch):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.geometry import rle_encode
    from autolabel.boxes.rank import evaluate_candidates

    lines = []
    for k, (x1, y1, x2, y2) in POS.items():
        m = np.zeros((48, 64), bool)
        m[y1:y2, x1:x2] = True
        lines.append({"kind": "mask", "video_id": "v1", "frame": k, "label": "razor", "rle": rle_encode(m)})
    boxgt.import_box_jsonl(bctx, write_jsonl(tmp_path / "m.jsonl", lines))
    monkeypatch.setattr(bctx.spec, "label_type", "mask")
    cands = [pipe(bctx, "box:sam3"), pipe(bctx, "box:mmgdino-large+seg:sam3")]
    rows = {r["id"]: r for r in evaluate_candidates(bctx, cands, executor=BoxExecutor(bctx, manage_models=False))}
    assert rows["box:sam3"]["primary"] == pytest.approx(1.0)                        # exact masks
    assert rows["box:sam3"]["metrics"]["mask_ap50"] == pytest.approx(1.0)
    seg = rows["box:mmgdino-large+seg:sam3"]["metrics"]
    assert seg["mask_mean_iou"] == pytest.approx(np.mean([18 * 18 / 400] * 3))     # shrunk masks


# ---- review loop ---------------------------------------------------------------------------------------------------
def test_review_export_import_and_rank_on_verdicts(bctx, world, tmp_path):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.rank import rank_on_reviews
    from autolabel.boxes.review import export_review, import_review, verdict_summary

    ex = BoxExecutor(bctx, manage_models=False)
    res = ex.run(pipe(bctx, "box:mmgdino-large"), ["v1"])
    path = tmp_path / "review.jsonl"
    assert export_review(bctx, res, path, run_id="r1") == 7
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert all(x["verdict"] is None and x["pipeline_id"] == "box:mmgdino-large" for x in lines)
    assert lines[0]["image"].endswith("000001.jpg")
    for x in lines:   # the reviewer: real razors accepted (frame 12 corrected), the FP rejected, one left open
        if x["pred_box"] == FP_BOX:
            x["verdict"] = "reject" if x["frame"] != 8 else None
        elif x["frame"] == 12:
            x["verdict"], x["box"] = "correct", [12, 14, 33, 34]
        else:
            x["verdict"] = "accept"
    lines.append({"kind": "review", "video_id": "v1", "frame": 8, "label": "razor", "verdict": "missed",
                  "box": [2, 2, 8, 8], "run_id": "r1", "frame_complete": True})
    write_jsonl(path, lines)
    st = import_review(bctx, path, reviewer="bob")
    assert st["reviews"] == 7 and st["skipped_unanswered"] == 1 and st["verdict_reject"] == 3
    revs = boxgt.box_reviews(bctx, run_id="r1")
    assert {r["reviewer"] for r in revs} == {"bob"}
    s = verdict_summary(revs)
    assert s["n_boxes"] == 6 and s["accept"] == 2 and s["correct"] == 1 and s["precision"] == 0.5
    assert boxgt.gt_frames(bctx)[("v1", 8)] == [{"box": [2.0, 2.0, 8.0, 8.0], "label": "razor", "mask": None,
                                                 "W": None, "H": None, "track_id": "", "source": "review"}]
    cands = [pipe(bctx, "box:owlv2-large"), pipe(bctx, "box:mmgdino-large")]
    rows = rank_on_reviews(bctx, cands, run_id="r1", executor=ex)
    assert [r["id"] for r in rows] == ["box:mmgdino-large", "box:owlv2-large"]
    m = rows[0]["metrics"]
    assert m["n_confirmed"] == 4 and m["recall_reviewed"] == 0.75 and m["precision_known"] == pytest.approx(3 / 7)
    assert rows[1]["primary"] == 0.0


def test_same_class_boxes_from_different_queries_are_merged(bctx, world, monkeypatch):
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.models.contract import InferResponse, WindowResult

    class Dup(FakeBoxModel):
        def infer(self, req):
            res = [WindowResult(score=0.9, attributes={
                "boxes": [[10, 10, 30, 30], [10, 11, 30, 30], [40, 30, 60, 46]], "scores": [0.6, 0.9, 0.3],
                "labels": ["a razor", "a safety razor", "a straight razor"], "W": 64, "H": 48}) for _ in req.images]
            return InferResponse(model_id=self.id, version="t", task=req.task, results=res, n_items=len(res))

    world["mmgdino-large"] = Dup("mmgdino-large")
    res = BoxExecutor(bctx, manage_models=False).run(pipe(bctx, "box:mmgdino-large"), ["v1"], frames={"v1": [0]})
    bs = res["frames"]["v1"][0]["boxes"]
    assert [(b["query"], b["score"]) for b in bs] == [("a safety razor", 0.9), ("a straight razor", 0.3)]
