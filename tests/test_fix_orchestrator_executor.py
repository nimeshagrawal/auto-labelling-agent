"""Executor fixes: registry params in the stage cache key, crop rebuilt after a whole-frame fallback, label runs
never write onto GT (seed/test) videos."""
from __future__ import annotations

from pathlib import Path

import pytest

from autolabel.media import video as mv
from autolabel.models.registry import ModelEntry
from autolabel.orchestrator.executor import Executor
from autolabel.orchestrator.pipeline import Pipeline, Stage

LT = "temporal_segment"


class Rec:
    def __init__(self, inner, post=None):
        self.inner, self.post, self.requests = inner, post, []

    @property
    def calls(self) -> int:
        return len(self.requests)

    def infer(self, req):
        self.requests.append(req)
        resp = self.inner.infer(req)
        if self.post:
            self.post(req, resp)
        return resp


def vlm(model: str = "qwen3vl-8b") -> Pipeline:
    return Pipeline(f"vlm:{model}", LT, [Stage(model, "classify_windows", "classifier", {})])


def crops_pipeline() -> Pipeline:
    return Pipeline("crops:gdino-base>qwen3vl-8b", LT, [Stage("gdino-base", "detect_boxes", "crops", {}),
                                                        Stage("qwen3vl-8b", "classify_windows", "classifier", {})])


@pytest.fixture
def cutter(monkeypatch):
    """Fake crop_clip: windows in `fail` fail (nothing written, as mv.crop_clip leaves no file), others get a clip."""
    state = {"calls": [], "fail": set()}

    def fake_crop(cfg, src, out, t0, dur, box, fps=4, size=448, frame_size=None):
        state["calls"].append(int(Path(out).stem))
        if int(Path(out).stem) in state["fail"]:
            return False
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"crop")
        return True

    monkeypatch.setattr(mv, "crop_clip", fake_crop)
    return state


def test_fix_registry_entry_params_are_in_the_stage_cache_key(ctx, media, fake_client, monkeypatch, cutter):
    media("v1", 3)
    det = Rec(fake_client("gdino-base", lambda v, i: 0.5))
    q = Rec(fake_client("qwen3vl-8b", lambda v, i: 0.8))
    sig = Rec(fake_client("siglip-so400m", lambda v, i: 0.3))
    st = Rec(fake_client("student-x", lambda v, i: 0.6))
    clients = {"gdino-base": det, "qwen3vl-8b": q, "siglip-so400m": sig, "student-x": st}
    monkeypatch.setattr(ctx, "client", lambda mid: clients[mid])
    reg = ctx.registry.entries
    reg["student-x"] = ModelEntry(id="student-x", kind="inprocess", adapter="student", version="ds-v1",
                                  tasks=["classify_windows"], roles=["classifier"], label_types=[LT],
                                  concept="shaving_face", params={"weights": "h.npz", "feature_model": "siglip-so400m"})
    ex = Executor(ctx, manage_models=False)
    p = crops_pipeline()
    ex.run(p, ["v1"], write=False)
    assert det.calls == 1 and q.calls == 1 and len(cutter["calls"]) == 3

    # throughput-only params: same key, everything cached
    k_det, k_vlm = ex.stage_key(p.crops), ex.stage_key(vlm().classifier)
    reg["gdino-base"].params["batch"] = 16
    reg["qwen3vl-8b"].params["concurrency"] = 2
    assert ex.stage_key(p.crops) == k_det and ex.stage_key(vlm().classifier) == k_vlm
    ex.run(p, ["v1"], write=False)
    assert det.calls == 1 and q.calls == 1 and len(cutter["calls"]) == 3

    # a detector's det_fps / box_threshold: new boxes, new crop clips, and the VLM re-asked on them
    reg["gdino-base"].params["det_fps"] = 2
    assert ex.stage_key(p.crops) != k_det
    ex.run(p, ["v1"], write=False)
    assert det.calls == 2 and q.calls == 2 and len(cutter["calls"]) == 6
    k2 = ex.stage_key(p.crops)
    reg["gdino-base"].params["box_threshold"] = 0.35
    assert ex.stage_key(p.crops) not in (k_det, k2)

    # a VLM's mode/fps change its outputs
    reg["qwen3vl-8b"].params["fps"] = 2
    assert ex.stage_key(vlm().classifier) != k_vlm

    # an encoder's resolution: zero-shot outputs and a student's (it pools its feature model's embeddings)
    zs = Stage("siglip-so400m", "zero_shot_windows", "classifier", {})
    stu = Stage("student-x", "classify_windows", "classifier", {})
    ex.stage_outputs(zs, "v1")
    ex.stage_outputs(stu, "v1")
    k_zs, k_st = ex.stage_key(zs), ex.stage_key(stu)
    reg["siglip-so400m"].params["resolution"] = 512
    assert ex.stage_key(zs) != k_zs and ex.stage_key(stu) != k_st
    ex.stage_outputs(zs, "v1")
    ex.stage_outputs(stu, "v1")
    assert sig.calls == 2 and st.calls == 2


def test_fix_crop_rebuilt_after_a_fallback_answer_is_reasked_on_the_crop(ctx, media, fake_client, monkeypatch,
                                                                         cutter):
    media("v1", 4)

    def clip_source(req, resp):   # what the VLM adapter reports: crop clip if it exists, else the fallback
        for wid, r in zip(req.window_ids, resp.results):
            c = mv.clip_path(req.clips_dir, wid)
            r.attributes = {"clip_source": "primary" if c.is_file() and c.stat().st_size > 0 else "fallback"}

    det = Rec(fake_client("gdino-base", lambda v, i: 0.5))
    q = Rec(fake_client("qwen3vl-8b", lambda v, i: 0.8), post=clip_source)
    monkeypatch.setattr(ctx, "client", lambda mid: {"gdino-base": det, "qwen3vl-8b": q}[mid])
    ex = Executor(ctx, manage_models=False)
    p = crops_pipeline()
    cdir = ctx.crops_dir("gdino-base", "v1")

    cutter["fail"] = {2}                                       # window 2's crop fails: the VLM sees the whole frame
    r1 = ex.run(p, ["v1"], write=False)
    assert q.requests[0].window_ids == [0, 1, 2, 3]
    assert [r["attributes"]["clip_source"] for r in r1["rows"]] == ["primary", "primary", "fallback", "primary"]
    ex.run(p, ["v1"], write=False)                             # crop still failing: the fallback answer stands
    assert q.calls == 1 and cutter["calls"].count(2) == 2

    cutter["fail"] = set()                                     # the crop is rebuilt on the next run ...
    r3 = ex.run(p, ["v1"], write=False)
    assert mv.clip_path(cdir, 2).stat().st_size > 0
    assert q.calls == 2 and q.requests[1].window_ids == [2] and q.requests[1].clips_dir == str(cdir)
    assert r3["rows"][2]["attributes"]["clip_source"] == "primary"   # ... and the VLM answered on the crop
    ex.run(p, ["v1"], write=False)
    assert q.calls == 2                                        # now cached for good

    ex.run(vlm(), ["v1"], write=False)                         # whole-frame variant: no crops, no re-asking
    ex.run(vlm(), ["v1"], write=False)
    assert q.calls == 3


def test_fix_label_run_refuses_seed_and_test_videos(ctx, media, fake_client, monkeypatch):
    for v in ("t0", "s0", "p0"):
        media(v, 2)
    ctx.store.set_splits(ctx.concept, {"t0": "test", "s0": "seed", "p0": "pool"})
    q = Rec(fake_client("qwen3vl-8b", lambda v, i: 0.8))
    monkeypatch.setattr(ctx, "client", lambda mid: q)
    ex = Executor(ctx, manage_models=False)
    with pytest.raises(ValueError, match=r"t0 \(test\)"):
        ex.run(vlm(), ["p0", "t0"], kind="label")
    with pytest.raises(ValueError, match=r"s0 \(seed\)"):
        ex.run(vlm(), ["s0"])                                  # kind defaults to "label"
    assert q.calls == 0 and ctx.store.runs(ctx.concept, "label") == []   # refused before any work or run record

    assert ex.run(vlm(), ["t0", "s0"], kind="label", write=False)["run_id"] is None   # evaluation still works
    res = ex.run(vlm(), ["p0"], kind="label")                  # pool videos are what a label run is for
    assert {p["video_id"] for p in ctx.store.predictions(res["run_id"])} == {"p0"}
