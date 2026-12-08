"""Executor: stage params/cache keys, caching, prefilter thresholds + cost, crops path, run records (no GPU)."""
from __future__ import annotations

import json
import sys
import types

import pytest

from autolabel import resources
from autolabel.eval.metrics import apply_platt
from autolabel.models.contract import InferResponse, WindowResult
from autolabel.models.registry import ModelEntry
from autolabel.orchestrator import executor as exmod
from autolabel.orchestrator.executor import Executor, StageError
from autolabel.orchestrator.pipeline import Pipeline, Stage

LT = "temporal_segment"


class Rec:
    """Wraps a FakeClient: fixed seconds per window, records every request, optional post-processing."""

    def __init__(self, inner, sec: float = 0.01, post=None):
        self.inner, self.sec, self.post, self.requests = inner, sec, post, []

    @property
    def calls(self) -> int:
        return len(self.requests)

    def infer(self, req):
        self.requests.append(req)
        resp = self.inner.infer(req)
        resp.timing_s = self.sec * len(resp.results)
        if self.post:
            self.post(req, resp)
        return resp


def use(ctx, monkeypatch, clients: dict) -> None:
    monkeypatch.setattr(ctx, "client", lambda mid: clients[mid])


def vlm(model="qwen3vl-8b") -> Pipeline:
    return Pipeline(f"vlm:{model}", LT, [Stage(model, "classify_windows", "classifier", {})])


def test_cache_second_run_makes_no_calls(ctx, media, fake_client, monkeypatch):
    media("v1", 6)
    media("v2", 4)
    q = Rec(fake_client("qwen3vl-8b", lambda v, i: 0.1 * i), sec=0.5)
    use(ctx, monkeypatch, {"qwen3vl-8b": q})
    ex = Executor(ctx, manage_models=False)
    r1 = ex.run(vlm(), ["v1", "v2"], write=False)
    assert q.calls == 2                                     # one request per video per stage
    assert [r.window_ids for r in q.requests] == [list(range(6)), list(range(4))]
    assert len(r1["rows"]) == 10 and r1["run_id"] is None
    r2 = ex.run(vlm(), ["v1", "v2"], write=False)
    assert q.calls == 2                                     # everything came from the cache
    assert [r["raw_score"] for r in r2["rows"]] == [r["raw_score"] for r in r1["rows"]]
    Executor(ctx, manage_models=False).run(vlm(), ["v1"], write=False)   # a new process reads the same files
    assert q.calls == 2

    key = ex.stage_key(vlm().classifier)
    d = json.loads((ctx.paths.stages / key / "v1.json").read_text())
    assert d["n"] == 6 and d["timing_s"] == pytest.approx(3.0) and set(d["windows"]) == {str(i) for i in range(6)}
    assert json.loads((ctx.paths.stages / key / "_key.json").read_text())["model"] == "qwen3vl-8b"
    assert ex.stage_cost(vlm().classifier) == pytest.approx(0.5)
    assert r2["cost"]["sec_per_window"] == pytest.approx(0.5)
    assert r2["stats"]["gpu_sec_new"] == 0.0 and r1["stats"]["gpu_sec_new"] == pytest.approx(5.0)


def test_only_missing_windows_are_requested(ctx, media, fake_client, monkeypatch):
    media("v1", 6)
    q = Rec(fake_client("qwen3vl-8b", lambda v, i: 0.1 * i))
    use(ctx, monkeypatch, {"qwen3vl-8b": q})
    ex = Executor(ctx, manage_models=False)
    out = ex.stage_outputs(vlm().classifier, "v1", window_ids=[1, 3])
    assert sorted(out) == [1, 3] and out[3]["score"] == pytest.approx(0.3)
    assert q.requests[0].windows == [(4.0, 8.0), (12.0, 16.0)]
    out = ex.stage_outputs(vlm().classifier, "v1")
    assert sorted(out) == list(range(6))
    assert q.requests[1].window_ids == [0, 2, 4, 5]
    req = q.requests[1]
    assert req.task == "classify_windows" and req.video_id == "v1" and req.fps == ctx.fps
    assert req.frames_dir == str(ctx.frames_dir("v1")) and req.clips_dir == str(ctx.clips_dir("v1"))
    with pytest.raises(ValueError, match="outside"):
        ex.stage_outputs(vlm().classifier, "v1", window_ids=[6])


def test_stage_params_from_spec_and_cache_key(ctx, media, fake_client, monkeypatch):
    media("v1", 3)
    sig = Rec(fake_client("siglip-so400m", lambda v, i: 0.2))
    q = Rec(fake_client("qwen3vl-8b", lambda v, i: 0.7))
    det = Rec(fake_client("gdino-base", lambda v, i: 0.4))
    use(ctx, monkeypatch, {"siglip-so400m": sig, "qwen3vl-8b": q, "gdino-base": det})
    ex = Executor(ctx, manage_models=False)
    spec = ctx.spec

    zs = Stage("siglip-so400m", "zero_shot_windows", "classifier", {})
    ex.stage_outputs(zs, "v1")
    assert sig.requests[0].params == {"prompts": spec.prompts.positive, "agg": "mean"}
    ex.stage_outputs(vlm().classifier, "v1")
    assert q.requests[0].params == {"prompt": ctx.vlm_prompt(), "vocab": ctx.vlm_vocab()}
    ex.stage_outputs(Stage("gdino-base", "detect_boxes", "crops", {}), "v1")
    assert det.requests[0].params == {"prompt": spec.detect.prompt, "focus": "face", "context": spec.detect.context}

    # thr / recall: never sent, never in the key; other stage params override the spec and change the key
    pre = Stage("siglip-so400m", "zero_shot_windows", "prefilter", {"thr": 0.3, "recall": 0.95})
    assert ex.stage_key(pre) == ex.stage_key(zs)
    ex.stage_outputs(pre, "v1")
    assert sig.calls == 1
    agg = Stage("siglip-so400m", "zero_shot_windows", "classifier", {"agg": "max", "thr": 0.1})
    assert ex.stage_key(agg) != ex.stage_key(zs)
    ex.stage_outputs(agg, "v1")
    assert sig.requests[-1].params == {"prompts": spec.prompts.positive, "agg": "max"}

    # a review note changes the generated VLM prompt: VLM outputs recompute, zero-shot ones stay cached
    k_vlm, k_zs = ex.stage_key(vlm().classifier), ex.stage_key(zs)
    ctx.store.set_state(ctx.concept, "prompt_notes", ["A razor held near the face without contact is no."])
    assert ex.stage_key(vlm().classifier) != k_vlm and ex.stage_key(zs) == k_zs
    ex.stage_outputs(vlm().classifier, "v1")
    ex.stage_outputs(zs, "v1")
    assert q.calls == 2 and sig.calls == 2
    assert "without contact" in q.requests[-1].params["prompt"]

    # model version is part of the key
    ctx.registry.entries["qwen3vl-8b"].version = "Qwen3-VL-8B-Instruct-v2"
    assert ex.stage_key(vlm().classifier) != k_vlm


def test_student_classifier_gets_no_spec_params(ctx, media, fake_client, monkeypatch):
    media("v1", 3)
    ctx.registry.entries["student-x"] = ModelEntry(
        id="student-x", kind="inprocess", adapter="student", version="ds-v1", tasks=["classify_windows"],
        roles=["classifier", "prefilter"], label_types=[LT], concept="shaving_face",
        params={"weights": "head.npz", "feature_model": "siglip-so400m"})
    st = Rec(fake_client("student-x", lambda v, i: 0.6))
    use(ctx, monkeypatch, {"student-x": st})
    p = Pipeline("student:student-x", LT, [Stage("student-x", "classify_windows", "classifier", {})])
    res = Executor(ctx, manage_models=False).run(p, ["v1"], write=False)
    assert st.requests[0].params == {}
    assert res["rows"][0]["raw_score"] == pytest.approx(0.6)


def test_prefilter_threshold_rows_and_cost(ctx, media, fake_client, monkeypatch):
    media("v1", 10)
    sig = Rec(fake_client("siglip-so400m", lambda v, i: i / 10), sec=0.02)
    q = Rec(fake_client("qwen3vl-8b", lambda v, i: 0.9, label_fn=lambda v, i: "shaving_face"), sec=1.0)
    use(ctx, monkeypatch, {"siglip-so400m": sig, "qwen3vl-8b": q})
    cal = {"a": 2.0, "b": -1.0}
    p = Pipeline("cascade", LT, [Stage("siglip-so400m", "zero_shot_windows", "prefilter", {"thr": 0.5}),
                                 Stage("qwen3vl-8b", "classify_windows", "classifier", {})], calibration=cal)
    res = Executor(ctx, manage_models=False).run(p, ["v1"], write=False)
    assert sig.requests[0].window_ids == list(range(10))
    assert q.requests[0].window_ids == [5, 6, 7, 8, 9]      # score < thr never reaches the classifier
    rows = res["rows"]
    for r in rows[:5]:
        assert r["score"] == 0.0 and r["raw_score"] is None and r["label"] is None
        assert r["reached"] == ["prefilter"] and r["stage_scores"]["classifier"] is None
    for r in rows[5:]:
        assert r["reached"] == ["prefilter", "classifier"] and r["label"] == "shaving_face"
        assert r["raw_score"] == pytest.approx(0.9) and r["score"] == pytest.approx(apply_platt(0.9, cal))
    assert [r["stage_scores"]["prefilter"] for r in rows] == pytest.approx([i / 10 for i in range(10)])
    assert rows[3]["t0"] == 12.0 and rows[3]["t1"] == 16.0 and rows[3]["window_id"] == 3

    c = res["cost"]
    assert c["stages"]["prefilter"] == {"model": "siglip-so400m", "task": "zero_shot_windows",
                                        "sec_per_window": pytest.approx(0.02), "frac": 1.0}
    assert c["stages"]["classifier"]["frac"] == pytest.approx(0.5)
    assert c["sec_per_window"] == pytest.approx(0.02 + 1.0 * 0.5)
    st = res["stats"]
    assert st["n_videos"] == 1 and st["n_windows"] == 10 and st["n_classified"] == 5 and st["n_filtered"] == 5
    assert st["gpu_sec_per_video_min"] == pytest.approx(0.52 * 60 / 4)
    assert st["gpu_sec_total"] == pytest.approx(5.2)

    # without thr every window reaches the classifier (prefilter still scored and reported)
    p.prefilter.params = {}
    res = Executor(ctx, manage_models=False).run(p, ["v1"], write=False)
    assert all(r["reached"] == ["prefilter", "classifier"] for r in res["rows"])
    assert q.requests[-1].window_ids == [0, 1, 2, 3, 4]      # only the windows not cached yet


def test_crops_path(ctx, media, fake_client, monkeypatch):
    from autolabel.media import video as mv

    media("v1", 4)

    def no_crop_for_window_2(req, resp):
        for wid, r in zip(req.window_ids, resp.results):
            if wid == 2 or req.params["prompt"] == "nothing.":
                r.attributes = {"crop": None}

    det = Rec(fake_client("gdino-base", lambda v, i: 0.5), sec=0.1, post=no_crop_for_window_2)
    q = Rec(fake_client("qwen3vl-8b", lambda v, i: 0.8), sec=1.0)
    use(ctx, monkeypatch, {"gdino-base": det, "qwen3vl-8b": q})
    calls = []

    def fake_crop(cfg, src, out, t0, dur, box, fps=4, size=448, frame_size=None):
        calls.append((src, str(out), t0, dur, box, fps))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"crop")
        return True

    monkeypatch.setattr(mv, "crop_clip", fake_crop)
    p = Pipeline("crops:gdino-base>qwen3vl-8b", LT, [Stage("gdino-base", "detect_boxes", "crops", {}),
                                                     Stage("qwen3vl-8b", "classify_windows", "classifier", {})])
    ex = Executor(ctx, manage_models=False)
    res = ex.run(p, ["v1"], write=False)
    cdir = ctx.crops_dir("gdino-base", "v1")
    src = ctx.store.get_video("v1")["path"]
    assert sorted(calls) == sorted((src, str(cdir / f"{i:05d}.mp4"), i * 4.0, 4.0, (0, 0, 16), 4) for i in (0, 1, 3))
    assert sorted(f.name for f in cdir.glob("*.mp4")) == ["00000.mp4", "00001.mp4", "00003.mp4"]
    req = q.requests[0]
    assert req.clips_dir == str(cdir) and req.params["fallback_clips_dir"] == str(ctx.clips_dir("v1"))
    assert "fallback_clips_dir" not in json.loads(
        (ctx.paths.stages / ex.stage_key(p.classifier, f"crops:gdino-base:{ex.stage_key(p.crops)}") / "_key.json")
        .read_text())["params"]
    assert all(r["reached"] == ["crops", "classifier"] and r["stage_scores"]["crops"] == 0.5 for r in res["rows"])
    assert res["cost"]["stages"]["crops"]["frac"] == 1.0
    assert res["cost"]["sec_per_window"] == pytest.approx(0.1 + 1.0)
    assert res["stats"]["crops"] == {"built": 3, "failed": 0, "windows": 3}

    ex.run(p, ["v1"], write=False)                          # all cached: detector, crop clips and VLM
    assert det.calls == 1 and q.calls == 1 and len(calls) == 3
    ex.run(vlm(), ["v1"], write=False)                      # whole-frame clips are a different cache variant
    assert q.calls == 2 and q.requests[1].clips_dir == str(ctx.clips_dir("v1"))
    assert "fallback_clips_dir" not in q.requests[1].params

    # a different detector config invalidates the crops cut from the old boxes
    ex.run(Pipeline("crops2", LT, [Stage("gdino-base", "detect_boxes", "crops", {"prompt": "a face."}),
                                   Stage("qwen3vl-8b", "classify_windows", "classifier", {})]), ["v1"], write=False)
    assert det.calls == 2 and len(calls) == 6 and q.calls == 3
    # ... also when the new config finds no box at all: the VLM must not read the old crops
    ex.run(Pipeline("crops3", LT, [Stage("gdino-base", "detect_boxes", "crops", {"prompt": "nothing."}),
                                   Stage("qwen3vl-8b", "classify_windows", "classifier", {})]), ["v1"], write=False)
    assert det.calls == 3 and len(calls) == 6 and not list(cdir.glob("*.mp4"))


def test_write_true_records_run_and_predictions(ctx, media, fake_client, monkeypatch):
    media("v1", 3)
    media("v2", 2)
    q = Rec(fake_client("qwen3vl-8b", lambda v, i: 0.25 * (i + 1), label_fn=lambda v, i: "holding_razor"))
    use(ctx, monkeypatch, {"qwen3vl-8b": q})
    res = Executor(ctx, manage_models=False).run(vlm(), ["v1", "v2"], kind="label", params={"split": "pool"})
    run = ctx.store.run(res["run_id"])
    assert run["kind"] == "label" and run["status"] == "done" and run["pipeline"]["id"] == "vlm:qwen3vl-8b"
    assert run["params"] == {"videos": ["v1", "v2"], "split": "pool"}
    assert run["stats"]["n_windows"] == 5 and run["stats"]["n_videos"] == 2
    preds = ctx.store.predictions(res["run_id"])
    assert len(preds) == 5 and preds[0]["label"] == "holding_razor" and preds[0]["qc_status"] == "unrouted"
    assert preds[1]["stage_scores"] == {"prefilter": None, "crops": None, "classifier": 0.5}


def test_failure_and_stop_mark_the_run_failed(ctx, media, fake_client, monkeypatch):
    media("v1", 2)

    class Broken:
        def infer(self, req):
            raise ConnectionError("container is down")

    use(ctx, monkeypatch, {"qwen3vl-8b": Broken()})
    ex = Executor(ctx, manage_models=False)
    with pytest.raises(StageError, match="qwen3vl-8b classify_windows on v1: ConnectionError"):
        ex.run(vlm(), ["v1"])
    run = ctx.store.latest_run(ctx.concept, "label", status="failed")
    assert "container is down" in run["stats"]["error"]

    use(ctx, monkeypatch, {"qwen3vl-8b": Rec(fake_client("qwen3vl-8b", lambda v, i: 0.1))})
    resources.request_stop(ctx.paths)
    try:
        with pytest.raises(resources.Stopped):
            ex.run(vlm(), ["v1"])
    finally:
        resources.clear_stop(ctx.paths)
    assert len(ctx.store.runs(ctx.concept, "label")) == 2
    assert all(r["status"] == "failed" for r in ctx.store.runs(ctx.concept, "label"))


def test_failed_vlm_windows_are_not_cached(ctx, media, monkeypatch):
    media("v1", 3)

    class Flaky:
        def __init__(self):
            self.requests = []

        def infer(self, req):
            self.requests.append(req)
            first = len(self.requests) == 1
            res = [WindowResult(t0=t0, t1=t1, score=None, text="ERR timeout") if first and wid == 1
                   else WindowResult(t0=t0, t1=t1, score=0.7, label="other", text="no; other; none")
                   for (t0, t1), wid in zip(req.windows, req.window_ids)]
            return InferResponse(model_id="qwen3vl-8b", version="t", task=req.task, results=res,
                                 timing_s=0.3 * len(res), n_items=len(res))

    fl = Flaky()
    use(ctx, monkeypatch, {"qwen3vl-8b": fl})
    ex = Executor(ctx, manage_models=False)
    r1 = ex.run(vlm(), ["v1"])
    assert r1["rows"][1]["raw_score"] is None and r1["rows"][1]["score"] is None   # QC routes it as "error"
    assert r1["rows"][1]["reached"] == ["classifier"] and r1["stats"]["errors"] == 1
    assert ctx.store.predictions(r1["run_id"])[1]["score"] is None
    assert exmod.final_score(None, True, None, unscored=exmod.UNSCORED_EVAL) == 0.5     # evaluation: uncertain
    assert exmod.final_score(None, False, None) == 0.0
    r2 = ex.run(vlm(), ["v1"], write=False)
    assert fl.requests[1].window_ids == [1]                 # only the failed window is retried
    assert r2["rows"][1]["raw_score"] == pytest.approx(0.7)
    d = json.loads((ctx.paths.stages / ex.stage_key(vlm().classifier) / "v1.json").read_text())
    assert d["n"] == 3 and d["timing_s"] == pytest.approx(0.3 * 2 + 0.3)


def test_prepare_extracts_media_and_reports_missing_files(ctx, monkeypatch, tmp_path):
    from autolabel.media import video as mv

    ctx.store.upsert_video("gone", source="test", path=str(tmp_path / "gone.mp4"))
    ctx.store.upsert_video("nopath", source="test")
    ex = Executor(ctx, manage_models=False)
    with pytest.raises(FileNotFoundError, match="2 video\\(s\\) have no local media.*gone.*nopath"):
        ex.prepare(["gone", "nopath"])

    src = tmp_path / "ok.mp4"
    src.write_bytes(b"fake")
    ctx.store.upsert_video("ok", source="test", path=str(src))
    calls = []

    def fake_frames(cfg, s, out_dir, fps=4, height=360):
        calls.append(("frames", s, str(out_dir), fps))
        out_dir.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        for k in range(1, 3 * 16 + 1):   # 3 windows at 4 fps x 4 s
            Image.new("RGB", (8, 8)).save(out_dir / f"{k:06d}.jpg")
        (out_dir / mv.DONE).touch()
        return 48

    def fake_clips(cfg, s, out_dir, window_s=4, fps=4):
        calls.append(("clips", s, str(out_dir), window_s, fps))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / mv.DONE).touch()
        return 3

    monkeypatch.setattr(mv, "extract_frames", fake_frames)
    monkeypatch.setattr(mv, "cut_clips", fake_clips)
    assert ex.prepare(["ok"]) == {"ok": {"frames": 48, "clips": 3}}
    assert calls == [("frames", str(src), str(ctx.frames_dir("ok")), 4),
                     ("clips", str(src), str(ctx.clips_dir("ok")), 4.0, 4)]
    assert ex.prepare(["ok"]) == {} and len(calls) == 2      # done markers: nothing to do
    assert ctx.n_windows("ok") == 3


def test_manage_models_starts_down_containers_once(ctx, media, fake_client, monkeypatch):
    media("v1", 2)
    ensured = []

    class FakeManager:
        def __init__(self, c):
            assert c is ctx

        def ensure(self, ids):
            ensured.append(list(ids))
            return list(ids)

    monkeypatch.setitem(sys.modules, "autolabel.models.manager", types.SimpleNamespace(ModelManager=FakeManager))
    healthy = {"qwen3vl-8b": False}
    monkeypatch.setattr(exmod, "health", lambda e: healthy.get(e.id, True))
    use(ctx, monkeypatch, {"qwen3vl-8b": Rec(fake_client("qwen3vl-8b", lambda v, i: 0.1))})
    ex = Executor(ctx)                                     # manage_models=True
    ex.run(vlm(), ["v1"], write=False)
    assert ensured == [["qwen3vl-8b"]]
    ex.run(vlm(), ["v1"], write=False)                      # cached: no container needed at all
    assert ensured == [["qwen3vl-8b"]]
    Executor(ctx, manage_models=False).run(vlm(), ["v1", ], write=False)
    assert ensured == [["qwen3vl-8b"]]

    # a student pulls up its feature model (the student itself has no container)
    media("v2", 2)
    ctx.registry.entries["student-x"] = ModelEntry(
        id="student-x", kind="inprocess", adapter="student", version="ds-v1", tasks=["classify_windows"],
        roles=["classifier"], label_types=[LT], concept="shaving_face",
        params={"weights": "head.npz", "feature_model": "siglip-so400m"})
    healthy["siglip-so400m"] = False
    use(ctx, monkeypatch, {"student-x": Rec(fake_client("student-x", lambda v, i: 0.3))})
    ex.run(Pipeline("student:student-x", LT, [Stage("student-x", "classify_windows", "classifier", {})]), ["v2"],
           write=False)
    assert ensured[-1] == ["siglip-so400m"]


def test_unknown_role_is_rejected(ctx, media, fake_client, monkeypatch):
    media("v1", 2)
    use(ctx, monkeypatch, {"qwen3vl-8b": Rec(fake_client("qwen3vl-8b", lambda v, i: 0.1))})
    p = Pipeline("odd", LT, [Stage("siglip-so400m", "embed_windows", "features", {}),
                             Stage("qwen3vl-8b", "classify_windows", "classifier", {})])
    with pytest.raises(ValueError, match="unsupported stage role 'features'"):
        Executor(ctx, manage_models=False).run(p, ["v1"], write=False)


def test_crop_clip_scales_to_detector_frame_size(tmp_path, monkeypatch):
    """Boxes live in the detector's frame space (e.g. 202x360 frames of a 144x256 source): ffmpeg must scale
    the source to exactly that size before cropping, and a failure must leave no file behind."""
    import subprocess as sp

    from autolabel.media import video as mvid

    seen = {}

    def fake_run(cmd, **kw):
        seen["vf"] = cmd[cmd.index("-vf") + 1]
        out = cmd[-1]
        if "fail" in out:
            open(out, "wb").close()        # ffmpeg leaves an empty file on error
            return sp.CompletedProcess(cmd, 1, "", "Error reinitializing filters!")
        open(out, "wb").write(b"x")
        return sp.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mvid.subprocess, "run", fake_run)
    cfg = {"tools": {"ffmpeg": "ffmpeg"}}
    ok = mvid.crop_clip(cfg, "src.mp4", tmp_path / "a.mp4", 0.0, 4.0, (10, 0, 200), frame_size=(202, 360))
    assert ok and "scale=202:360,crop=200:200:10:0" in seen["vf"] and (tmp_path / "a.mp4").stat().st_size > 0
    bad = tmp_path / "fail.mp4"
    assert not mvid.crop_clip(cfg, "src.mp4", bad, 0.0, 4.0, (0, 0, 10)) and not bad.exists()
    assert not list(tmp_path.glob("*.part.mp4"))


def test_final_score_applies_logit_raw_and_old_calibrations():
    import math

    logit = {"a": 1.2, "b": -0.4, "x": "logit", "eps": 1e-4}
    raw = {"a": 1.2, "b": -0.4, "x": "raw", "eps": 1e-4}
    old = {"a": 1.2, "b": -0.4}                               # stored before "x" existed: raw
    sig = lambda t: 1 / (1 + math.exp(-t))                     # noqa: E731
    assert exmod.final_score(0.97, True, logit) == pytest.approx(sig(1.2 * math.log(0.97 / 0.03) - 0.4))
    assert exmod.final_score(0.97, True, raw) == exmod.final_score(0.97, True, old) == pytest.approx(sig(1.2 * 0.97 - 0.4))
    for cal in (logit, raw, old):                             # prefilter-stopped: below every classified window
        assert exmod.final_score(None, False, cal) == 0.0 < exmod.final_score(0.0, True, cal)
    for cal in (logit, raw, old, None):
        assert exmod.final_score(None, True, cal) is None
        assert exmod.final_score(0.5, True, cal) == apply_platt(0.5, cal)
    assert exmod.final_score(1.0, True, logit) == pytest.approx(sig(1.2 * math.log((1 - 1e-4) / 1e-4) - 0.4))
