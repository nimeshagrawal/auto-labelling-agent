"""Fused pipelines: VLM score + student prefilter score, the combination fitted on SEED GT with the student's
out-of-fold seed scores (never on the split being scored). Fakes only."""
from __future__ import annotations

import math

import pytest

import test_fix_orchestrator_crossfit as cfw
from autolabel.eval.benchmark import benchmark
from autolabel.eval.metrics import apply_fusion, apply_platt, fit_fusion, is_fused
from autolabel.orchestrator.agent import student_pipelines
from autolabel.orchestrator.executor import FILTERED_SCORE, Executor, final_score
from autolabel.orchestrator.pipeline import Pipeline, Stage

world = cfw.world   # the crossfit world: 4 seed channels, a pool video, 2 test videos, a trained linear student


def test_fit_and_apply_fusion():
    cls = [0.9, 0.8, 0.85, 0.2, 0.7, 0.1]
    pre = [0.9, 0.7, 0.2, 0.1, 0.1, 0.3]
    y = [1, 1, 0, 0, 0, 0]          # the VLM alone ranks a look-alike (0.85) above a positive; the student does not
    cal = fit_fusion(cls, pre, y)
    assert is_fused(cal) and set(cal) >= {"a", "b", "c", "eps"} and cal["c"] > 0
    fused = [apply_fusion(c, p, cal) for c, p in zip(cls, pre)]
    assert min(fused[:2]) > max(fused[2:])
    z = cal["a"] * math.log(0.9 / 0.1) + cal["c"] * math.log(0.9 / 0.1) + cal["b"]
    assert fused[0] == pytest.approx(1 / (1 + math.exp(-z)))
    assert fit_fusion([0.1, 0.2], [0.3, 0.4], [0, 0]) is None
    assert apply_fusion(0.5, None, cal) is None and apply_fusion(0.5, 0.5, {"x": "fuse"}) is None
    with pytest.raises(ValueError, match="prefilter score"):
        apply_platt(0.5, cal)
    # executor rows: filtered windows stay 0, a missing prefilter score counts as unscored
    assert final_score(0.9, False, cal, pre=0.9) == FILTERED_SCORE
    assert final_score(0.9, True, cal, unscored=0.5) == 0.5
    assert final_score(0.9, True, cal, pre=0.9) == pytest.approx(fused[0])


def test_student_pipelines_add_fused_variants(ctx, world):
    entry = world["entry"]
    cur = Pipeline("vlm:qwen3vl-8b", "temporal_segment", [Stage("qwen3vl-8b", "classify_windows", "classifier")],
                   calibration={"a": 1.0, "b": 0.0, "x": "logit", "eps": 1e-4})
    assert [p.id for p in student_pipelines(ctx, cur, entry)] == [f"student:{entry.id}",
                                                                  f"cascade:{entry.id}>qwen3vl-8b@r0.95"]
    ps = student_pipelines(ctx, cur, entry, fuse=True)
    fused, fcas = ps[2], ps[3]
    assert fused.id == f"fuse:{entry.id}+qwen3vl-8b" and fcas.id == f"fuse:{entry.id}>qwen3vl-8b@r0.95"
    assert fused.prefilter.params == {} and fcas.prefilter.params == {"recall": 0.95}
    assert is_fused(fused.calibration) and "a" not in fused.calibration


def test_benchmark_fits_fusion_on_seed_out_of_fold_scores(ctx, world):
    entry = world["entry"]
    cur = Pipeline("vlm:qwen3vl-8b", "temporal_segment", [Stage("qwen3vl-8b", "classify_windows", "classifier")],
                   calibration={"a": 1.0, "b": 0.0, "x": "logit", "eps": 1e-4})
    _, cascade, fused, fcas = student_pipelines(ctx, cur, entry, fuse=True)
    rep = benchmark(ctx, [cascade, fused, fcas], executor=Executor(ctx, manage_models=False))
    by = {r["id"]: r for r in rep["pipelines"]}
    for pid in (fused.id, fcas.id):
        cal = by[pid]["pipeline"]["calibration"]
        assert is_fused(cal) and "a" in cal and cal["fit"]["prefilter"].startswith("out-of-fold")
        assert any("fused on seed GT" in n for n in by[pid]["notes"])
        assert by[pid]["value"] is not None
    assert by[fused.id]["pipeline"]["calibration"]["fit"]["n"] == 40          # every seed window
    assert by[fcas.id]["thr"] == pytest.approx(by[cascade.id]["thr"])         # same out-of-fold threshold
    assert by[fcas.id]["pipeline"]["calibration"]["fit"]["n"] < 40            # fitted where the VLM is asked
    # the student itself only ever scored the split being benchmarked; seed scores were out-of-fold
    assert {q.video_id for q in world["student"].requests} == set(cfw.TEST)


def test_bakeoff_fits_fusion_weights_from_rows():
    # bake-off candidates "fuse:..." get their weights from the run's rows (prefilter = student out-of-fold scores)
    from autolabel.orchestrator.bakeoff import fit_fusion_rows

    gt = {"v": ["shaving_face"] * 6 + ["background"] * 6}
    rows = [{"video_id": "v", "window_id": i, "reached": ["prefilter", "classifier"],
             "raw_score": 0.9 if i < 6 else 0.6 if i < 9 else 0.1,           # VLM fooled by three look-alikes
             "stage_scores": {"prefilter": 0.8 if i < 6 else 0.1}} for i in range(12)]
    cal = fit_fusion_rows(rows, gt, "shaving_face")
    assert cal["x"] == "fuse" and cal["fit"] == {"n": 12, "pos": 6} and cal["c"] > 0
    assert fit_fusion_rows(rows[:6], {"v": gt["v"][:6]}, "shaving_face") is None   # one class: nothing to fit


def test_ranker_keeps_fused_weights():
    from types import SimpleNamespace
    from autolabel.orchestrator.pipeline import Pipeline, Stage
    from autolabel.orchestrator.ranker import _refit_calibration

    p = Pipeline("fuse:s+qwen3vl-8b", "temporal_segment",
                 [Stage("s", "classify_windows", "prefilter", {}), Stage("qwen3vl-8b", "classify_windows", "classifier")],
                 calibration={"x": "fuse", "a": 1.0, "c": 1.0, "b": 0.0})
    cal, why = _refit_calibration(SimpleNamespace(), [], p, {"calib_min_per_class": 1})
    assert cal is None and "fused" in why
