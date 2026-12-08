"""Bake-off: selection by metric then cost, container grouping, cache reuse, cascade thresholds, persisted state."""
from __future__ import annotations

import json

import numpy as np
import pytest

from autolabel.models.contract import InferResponse, WindowResult
from autolabel.orchestrator.bakeoff import current_pipeline, run_bakeoff
from autolabel.orchestrator.executor import Executor, StageError
from autolabel.orchestrator.pipeline import Pipeline, Stage
from autolabel.orchestrator.planner import enumerate_candidates

LT = "temporal_segment"
VLMS = ("qwen3vl-8b", "internvl3.5-8b", "qwen2.5vl-7b", "tarsier2-7b", "reviso-9b")
SMALL = ("siglip-so400m", "clip-vit-l14", "gdino-base")
POS = {"s0": {1, 2, 3, 4}, "s1": {3, 4, 5, 6}, "s2": {0, 1, 2}, "s3": {5, 6, 7, 8, 9}}   # 16 of 40 windows
HARD = {("s0", 6): "holding_razor", ("s1", 9): "applying_lather"}


def is_pos(v: str, i: int) -> bool:
    return i in POS.get(v, ())


class Rec:
    """FakeClient wrapper: fixed seconds per window, request log, shared call-order log."""

    def __init__(self, inner, sec: float, log: list | None = None):
        self.inner, self.sec, self.log, self.requests = inner, sec, log, []

    @property
    def calls(self) -> int:
        return len(self.requests)

    def infer(self, req):
        self.requests.append(req)
        if self.log is not None:
            self.log.append(self.inner.entry.id)
        resp = self.inner.infer(req)
        resp.timing_s = self.sec * len(resp.results)
        return resp


def seed_world(ctx, media) -> list[str]:
    for k, v in enumerate(POS):
        media(v, 10, f"ch{k}")
        segs = [{"t0": i * 4.0, "t1": i * 4.0 + 4.0, "label": "shaving_face"} for i in POS[v]]
        segs += [{"t0": i * 4.0, "t1": i * 4.0 + 4.0, "label": lab} for (vv, i), lab in HARD.items() if vv == v]
        ctx.store.add_gt(ctx.concept, v, segs, "tester", "gt", [(0.0, 40.0)])
    ctx.store.set_splits(ctx.concept, {v: "seed" for v in POS})
    return list(POS)


def siglip_fn(v, i):   # separates well, but the lather look-alike (s1, 9) outranks every positive
    if (v, i) == ("s1", 9):
        return 0.65
    return 0.6 + 0.02 * (i % 3) if is_pos(v, i) else 0.2 + 0.04 * (i % 5)


def clip_fn(v, i):     # close to noise
    return ((i * 37 + int(v[1]) * 11) % 100) / 100


def qwen25_fn(v, i):   # fooled by both look-alikes
    return 0.8 if (v, i) in HARD else 0.7 if is_pos(v, i) else 0.3


def perfect(v, i):
    return 0.95 if is_pos(v, i) else 0.05


def fakes(fake_client, log=None, internvl_sec=2.0, internvl_fn=perfect) -> dict:
    return {"siglip-so400m": Rec(fake_client("siglip-so400m", siglip_fn), 0.01, log),
            "clip-vit-l14": Rec(fake_client("clip-vit-l14", clip_fn), 0.01, log),
            "gdino-base": Rec(fake_client("gdino-base", lambda v, i: 0.5), 0.1, log),
            "qwen3vl-8b": Rec(fake_client("qwen3vl-8b", perfect), 1.0, log),
            "internvl3.5-8b": Rec(fake_client("internvl3.5-8b", internvl_fn), internvl_sec, log),
            "qwen2.5vl-7b": Rec(fake_client("qwen2.5vl-7b", qwen25_fn), 1.0, log),
            "tarsier2-7b": Rec(fake_client("tarsier2-7b", qwen25_fn), 1.0, log),
            "reviso-9b": Rec(fake_client("reviso-9b", qwen25_fn), 1.0, log)}


@pytest.fixture
def crops(monkeypatch):
    from autolabel.media import video as mv

    calls = []

    def fake_crop(cfg, src, out, t0, dur, box, fps=4, size=448, frame_size=None):
        calls.append(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"crop")
        return True

    monkeypatch.setattr(mv, "crop_clip", fake_crop)
    return calls


def test_full_bakeoff_selects_cheapest_tie_and_persists(ctx, media, fake_client, monkeypatch, crops):
    vids = seed_world(ctx, media)
    media("nogt", 5, "ch9")                                  # in the seed split but without GT: skipped
    ctx.store.set_splits(ctx.concept, {"nogt": "seed"})
    log: list[str] = []
    cl = fakes(fake_client, log)
    monkeypatch.setattr(ctx, "client", lambda mid: cl[mid])
    rep = run_bakeoff(ctx, executor=Executor(ctx, manage_models=False))

    chosen = "cascade:siglip-so400m>qwen3vl-8b@r0.95"
    assert rep["chosen"] == chosen and rep["meets_floor"] is True
    assert rep["videos"] == vids and rep["n_pos"] == 16 and rep["n_windows"] == 40
    by = {r["id"]: r for r in rep["candidates"]}
    assert set(by) == {c.id for c in enumerate_candidates(ctx)}
    assert by[chosen]["metrics"]["ap"] == pytest.approx(1.0)
    for tied in ("vlm:qwen3vl-8b", "vlm:internvl3.5-8b", "crops:gdino-base>qwen3vl-8b",
                 "cascade:siglip-so400m>internvl3.5-8b@r0.95"):
        assert by[tied]["metrics"]["ap"] == pytest.approx(1.0)
        assert by[tied]["sec_per_window"] > by[chosen]["sec_per_window"]
    assert by["zs:siglip-so400m"]["metrics"]["ap"] < 0.95 and by["vlm:qwen2.5vl-7b"]["metrics"]["ap"] < 0.95
    assert "holding_razor" in by["vlm:qwen2.5vl-7b"]["metrics"]["fp_rate_by_class"]

    # cascade threshold = 5% quantile of the prefilter's GT-positive scores; the VLM sees 17 of 40 windows
    pos_scores = [siglip_fn(v, i) for v in POS for i in sorted(POS[v])]
    thr = float(np.quantile(pos_scores, 0.05))
    assert by[chosen]["thr"] == pytest.approx(thr)
    assert by[chosen]["pipeline"]["stages"][0]["params"] == {"recall": 0.95, "thr": pytest.approx(thr)}
    assert by[chosen]["vlm_share"] == pytest.approx(17 / 40)
    assert by[chosen]["sec_per_window"] == pytest.approx(0.01 + 1.0 * 17 / 40)
    assert by[chosen]["gpu_sec_per_video_min"] == pytest.approx((0.01 + 17 / 40) * 15)
    assert by["vlm:qwen3vl-8b"]["vlm_share"] == 1.0 and by["zs:siglip-so400m"]["vlm_share"] == 0.0
    assert by["crops:gdino-base>qwen3vl-8b"]["sec_per_window"] == pytest.approx(1.1)

    # every small model ran before any VLM; each VLM container was needed in one contiguous block
    first = next(k for k, m in enumerate(log) if m in VLMS)
    assert set(log[:first]) == set(SMALL) and all(m in VLMS for m in log[first:])
    blocks = [m for k, m in enumerate(log) if k >= first and (k == first or log[k - 1] != m)]
    assert sorted(blocks) == sorted(VLMS)
    # one request per video per (model, clips variant); cascades only re-read the VLM cache
    assert {m: cl[m].calls for m in cl} == {"siglip-so400m": 4, "clip-vit-l14": 4, "gdino-base": 4,
                                            "qwen3vl-8b": 8, "internvl3.5-8b": 8, "qwen2.5vl-7b": 8,
                                            "tarsier2-7b": 8, "reviso-9b": 8}
    assert len(crops) == 40                                  # crop clips cut once, before the VLMs

    # persisted: current pipeline (with thr + calibration), report files, model scores, run record
    cur = ctx.store.get_state(ctx.concept, "current_pipeline")
    assert cur == by[chosen]["pipeline"] and cur["calibration"]["a"] > 0
    assert cur["calibration"]["x"] == "logit"                # VLM p_yes: fitted on logit(p), not raw p
    assert {by[c]["pipeline"]["calibration"]["x"] for c in by} == {"logit"}   # every fake here scores in [0, 1]
    p = current_pipeline(ctx)
    assert isinstance(p, Pipeline) and p.prefilter.params["thr"] == pytest.approx(thr)
    jpath = ctx.store.get_state(ctx.concept, "bakeoff_report")
    assert jpath == rep["paths"]["json"] and jpath.endswith(f"{rep['run_id']}.json") and "bakeoff-bakeoff" not in jpath
    assert json.load(open(jpath))["chosen"] == chosen
    md = open(rep["paths"]["md"]).read()
    assert "| candidate | AP | AUC | F1 | seg F1 | VLM share of windows | GPU s per video-minute | chosen |" in md
    assert [ln for ln in md.splitlines() if ln.startswith(f"| {chosen} |")][0].endswith("| yes |")
    scores = {(r["model_id"], r["metric"]): r for r in ctx.store.model_scores(ctx.concept) if r["source"] == "bakeoff"}
    assert all((c, "ap") in scores for c in by)
    assert scores[("qwen3vl-8b", "ap")]["value"] == pytest.approx(1.0) and scores[("qwen3vl-8b", "ap")]["n"] == 40
    assert ("siglip-so400m", "auc") in scores and ("gdino-base", "ap") not in scores   # multi-model: id only
    run = ctx.store.run(rep["run_id"])
    assert run["kind"] == "bakeoff" and run["status"] == "done" and run["stats"]["chosen"] == chosen
    assert run["params"]["videos"] == vids and len(run["params"]["candidates"]) == 22
    assert ctx.store.events(ctx.concept, "bakeoff")[-1]["payload"]["chosen"] == chosen

    # a second bake-off is answered from the cache
    before = {m: cl[m].calls for m in cl}
    rep2 = run_bakeoff(ctx, executor=Executor(ctx, manage_models=False))
    assert rep2["chosen"] == chosen and {m: cl[m].calls for m in cl} == before


def flawed(v, i):   # one look-alike just above one positive: AP = (15 + 16/17) / 16 = 0.9963
    if (v, i) == ("s0", 1):
        return 0.5
    if (v, i) == ("s0", 0):
        return 0.6
    return perfect(v, i)


@pytest.mark.parametrize("internvl_fn,tie_eps,expected", [
    (perfect, 0.005, "vlm:internvl3.5-8b"),      # exact tie -> the cheaper one
    (flawed, 0.005, "vlm:internvl3.5-8b"),       # within tie_eps -> the cheaper one
    (flawed, 0.001, "vlm:qwen3vl-8b"),           # outside tie_eps -> the better one, although it costs 2x
])
def test_tie_break_by_cost(ctx, media, fake_client, monkeypatch, internvl_fn, tie_eps, expected):
    seed_world(ctx, media)
    cl = fakes(fake_client, internvl_sec=0.5, internvl_fn=internvl_fn)
    monkeypatch.setattr(ctx, "client", lambda mid: cl[mid])
    cands = [c for c in enumerate_candidates(ctx) if c.id in ("vlm:qwen3vl-8b", "vlm:internvl3.5-8b")]
    rep = run_bakeoff(ctx, candidates=cands, tie_eps=tie_eps, executor=Executor(ctx, manage_models=False))
    by = {r["id"]: r for r in rep["candidates"]}
    assert by["vlm:qwen3vl-8b"]["value"] == pytest.approx(1.0)
    assert by["vlm:internvl3.5-8b"]["value"] == pytest.approx(1.0 if internvl_fn is perfect else (15 + 16 / 17) / 16)
    assert rep["chosen"] == expected
    assert ctx.store.get_state(ctx.concept, "current_pipeline")["id"] == expected
    assert [r["chosen"] for r in rep["candidates"]].count(True) == 1
    assert all(c.calibration is None and "thr" not in str(c.stages) for c in cands)   # caller's objects untouched


def test_llm_planner_shortlists_and_floor_flag(ctx, media, fake_client, monkeypatch):
    seed_world(ctx, media)
    ctx.spec.target.floor = 1.01                             # unreachable: chosen anyway, flagged
    vlm = Rec(fake_client("qwen3vl-8b", perfect), 1.0)
    asked = []

    class LLMAndVLM:      # qwen3vl-8b is also the planning LLM (runtime.yaml llm.model)
        def infer(self, req):
            if req.task == "chat_json":
                asked.append(req.texts[0])
                return InferResponse(model_id="qwen3vl-8b", version="t", task=req.task,
                                     results=[WindowResult(text="")], artifacts={"json": {"ids": ["vlm:qwen3vl-8b"]}})
            return vlm.infer(req)

    cl = {"qwen3vl-8b": LLMAndVLM(), "clip-vit-l14": Rec(fake_client("clip-vit-l14", clip_fn), 0.01)}
    monkeypatch.setattr(ctx, "client", lambda mid: cl[mid])
    rep = run_bakeoff(ctx, planner="llm", executor=Executor(ctx, manage_models=False))
    assert len(asked) == 1 and rep["planner"] == "llm"
    assert [r["id"] for r in rep["candidates"]] == ["vlm:qwen3vl-8b", "zs:clip-vit-l14"]   # zero-shot kept
    assert rep["chosen"] == "vlm:qwen3vl-8b" and rep["meets_floor"] is False
    assert "floor 1.01 NOT met" in open(rep["paths"]["md"]).read()
    assert ctx.store.get_state(ctx.concept, "current_pipeline")["id"] == "vlm:qwen3vl-8b"


def test_failure_marks_run_failed_and_keeps_state(ctx, media, fake_client, monkeypatch):
    seed_world(ctx, media)

    class Broken:
        def infer(self, req):
            raise TimeoutError("vLLM did not answer")

    cl = {"siglip-so400m": Rec(fake_client("siglip-so400m", siglip_fn), 0.01), "qwen3vl-8b": Broken()}
    monkeypatch.setattr(ctx, "client", lambda mid: cl[mid])
    cands = [c for c in enumerate_candidates(ctx) if c.id in ("zs:siglip-so400m", "vlm:qwen3vl-8b")]
    with pytest.raises(StageError, match="qwen3vl-8b"):
        run_bakeoff(ctx, candidates=cands, executor=Executor(ctx, manage_models=False))
    run = ctx.store.latest_run(ctx.concept, "bakeoff", status="failed")
    assert "vLLM did not answer" in run["stats"]["error"]
    assert ctx.store.get_state(ctx.concept, "current_pipeline") is None and current_pipeline(ctx) is None


def test_bakeoff_input_validation(ctx, media, fake_client, monkeypatch):
    ex = Executor(ctx, manage_models=False)
    with pytest.raises(ValueError, match="no GT videos"):
        run_bakeoff(ctx, executor=ex)                         # empty seed split
    media("n0", 4)
    ctx.store.add_gt(ctx.concept, "n0", [], "tester", "gt", [(0.0, 16.0)])   # all background
    ctx.store.set_splits(ctx.concept, {"n0": "seed"})          # a bake-off runs on seed videos only
    with pytest.raises(ValueError, match="positive and negative"):
        run_bakeoff(ctx, video_ids=["n0"], candidates=[Pipeline("zs", LT, [
            Stage("siglip-so400m", "zero_shot_windows", "classifier", {})])], executor=ex)
    with pytest.raises(ValueError, match="planner"):
        run_bakeoff(ctx, video_ids=["n0"], planner="magic", executor=ex)


# ---- calibration input space (fit_calibration) ------------------------------------------------------------------
def cal_rows(scores: dict, filtered=()) -> list[dict]:
    """Executor-style rows for one video "v": classified windows carry raw_score, filtered ones never reached."""
    rows = [{"video_id": "v", "window_id": i, "raw_score": s, "reached": ["prefilter", "classifier"]}
            for i, s in scores.items()]
    rows += [{"video_id": "v", "window_id": i, "raw_score": None, "reached": ["prefilter"]} for i in filtered]
    return sorted(rows, key=lambda r: r["window_id"])


def capture_fit(monkeypatch) -> list:
    from autolabel.orchestrator import bakeoff as bk

    seen = []
    real = bk.fit_platt

    def spy(xs, ys, x=None):
        seen.append((list(xs), list(ys), x))
        return real(xs, ys, x=x)

    monkeypatch.setattr(bk, "fit_platt", spy)
    return seen


def test_cascade_calibration_keeps_vlm_probabilities_in_logit_space(monkeypatch):
    from autolabel.eval.metrics import apply_platt, fit_platt, platt_z
    from autolabel.orchestrator.bakeoff import fit_calibration
    from autolabel.orchestrator.executor import final_score

    # VLM p_yes behind a prefilter: positives near 1, a look-alike at 0.98, a hard 0.0 (no logprobs)
    clf = {0: 0.0, 1: 0.02, 2: 0.97, 3: 0.995, 4: 0.9995, 5: 0.98, 6: 0.01, 7: 0.03, 8: 0.2, 9: 0.999,
           10: 0.9999, 11: 0.998, 12: 0.05, 13: 0.6}
    pos = {2, 3, 4, 9, 10, 11}
    filtered = range(14, 24)                                  # stopped by the prefilter, all GT background
    gt = {"v": ["shaving_face" if i in pos else "background" for i in range(24)]}
    seen = capture_fit(monkeypatch)
    cal = fit_calibration(cal_rows(clf, filtered), gt, "shaving_face")

    # the old floor min(raw) - 1 = -1.0 is not a probability and would have flipped the space to "raw"
    assert cal["x"] == "logit" and cal["eps"] == pytest.approx(1e-4) and cal["a"] > 0
    zs, ys, x = seen[0]
    z_cls = platt_z(list(clf.values()), "logit")
    assert x == "raw" and len(zs) == 24                       # a, b are fitted on z as given
    assert zs[-10:] == [pytest.approx(float(z_cls.min()) - 1.0)] * 10   # below every classified window in z ...
    assert max(zs[-10:]) < min(zs[:14])                       # ... including the hard 0.0 clipped to eps
    # ... and in score space: filtered windows score 0.0, below every calibrated classified window
    calibrated = [final_score(p, True, cal) for p in clf.values()]
    assert final_score(None, False, cal) == 0.0 < min(calibrated)
    assert calibrated == [apply_platt(p, cal) for p in clf.values()]
    assert max(calibrated) > 0.99                             # QC (high 0.9) can auto-accept confident positives
    old = fit_platt(list(clf.values()) + [-1.0] * 10, [i in pos for i in clf] + [False] * 10, x="raw")
    assert apply_platt(1.0, old) < 0.9                        # the old raw-p fit: unreachable by construction
    order = sorted(clf, key=clf.get)
    assert [calibrated[k] for k in order] == sorted(calibrated)   # monotone in p


def test_zero_shot_calibration_stays_raw_with_floor_below_min_logit(monkeypatch):
    from autolabel.orchestrator.bakeoff import fit_calibration

    clf = {0: -6.0, 1: -5.5, 2: -1.0, 3: -0.5, 4: -4.8, 5: -0.8}   # SigLIP-style logits
    gt = {"v": ["shaving_face" if i in (2, 3, 5) else "background" for i in range(9)]}
    seen = capture_fit(monkeypatch)
    cal = fit_calibration(cal_rows(clf, filtered=(6, 7, 8)), gt, "shaving_face")
    assert cal["x"] == "raw" and cal["a"] > 0
    assert seen[0][0][-3:] == [pytest.approx(-7.0)] * 3       # min(raw) - 1, as before


def test_anti_correlated_and_single_class_calibration():
    from autolabel.eval.metrics import apply_platt
    from autolabel.orchestrator.bakeoff import fit_calibration

    clf = {0: 0.95, 1: 0.9, 2: 0.1, 3: 0.05, 4: 0.92, 5: 0.08}     # positives score low: reversed ranking
    gt = {"v": ["shaving_face" if i in (2, 3) else "background" for i in range(6)]}
    cal = fit_calibration(cal_rows(clf), gt, "shaving_face")
    assert cal["a"] == pytest.approx(1e-6) and cal["x"] == "logit" and cal["eps"] == pytest.approx(1e-4)
    assert {round(apply_platt(p, cal), 4) for p in (0.0, 0.5, 1.0)} == {round(2 / 6, 4)}   # ~ the GT prior
    assert fit_calibration(cal_rows(clf), {"v": ["background"] * 6}, "shaving_face") is None
    assert fit_calibration(cal_rows({}, filtered=(0, 1)), {"v": ["background"] * 2}, "shaving_face") == \
        {"a": 1.0, "b": 0.0, "x": "raw", "eps": pytest.approx(1e-4)}


def test_model_that_cannot_start_is_skipped_not_fatal(ctx, media, fake_client, monkeypatch, crops):
    # 2026-10-15: InternVL (33 GB) could not start beside another service on GPU1 and the whole bake-off died
    from autolabel.orchestrator import executor as exmod
    from autolabel.resources import ResourceError

    seed_world(ctx, media)
    cl = fakes(fake_client)
    monkeypatch.setattr(ctx, "client", lambda mid: cl[mid])
    tried = []

    def ensure(self, model_id):
        if model_id == "internvl3.5-8b":
            tried.append(model_id)
            raise ResourceError("GPU1: 28531 MB free, need 35840 MB to start internvl3.5-8b")

    monkeypatch.setattr(exmod.Executor, "_ensure_model", ensure)
    rep = run_bakeoff(ctx, executor=Executor(ctx, manage_models=False))
    measured = {r["id"] for r in rep["candidates"]}
    skipped = {cid for cid in rep["dropped"] if "internvl3.5-8b" in cid}
    assert skipped and not skipped & measured and tried == ["internvl3.5-8b"]   # tried once, then skipped fast
    assert all("could not start" in rep["dropped"][cid] for cid in skipped)
    assert rep["chosen"] in measured and current_pipeline(ctx) is not None
