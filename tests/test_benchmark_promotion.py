"""Benchmark on the frozen test split + student promotion gate with a registry overlay in the temp data dir."""
from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from autolabel.config import DEFAULT_REGISTRY
from autolabel.eval.benchmark import benchmark, promote_student
from autolabel.models.registry import Registry
from autolabel.orchestrator.executor import Executor
from autolabel.orchestrator.pipeline import Pipeline, Stage
from autolabel.orchestrator.planner import enumerate_candidates

LT = "temporal_segment"
POS_T = {"t0": {0, 1, 2}, "t1": {4, 5, 6, 7}, "t2": {2, 3}}   # test split: 9 of 30 windows positive
POS_S = {"s0": {1, 2, 3}, "s1": {5, 6}}                      # seed split


def is_pos(v: str, i: int) -> bool:
    return i in {**POS_T, **POS_S}.get(v, ())


def add_videos(ctx, media, pos: dict, split: str) -> None:
    for k, v in enumerate(pos):
        media(v, 10, f"{split}-ch{k}")
        segs = [{"t0": i * 4.0, "t1": i * 4.0 + 4.0, "label": "shaving_face"} for i in pos[v]]
        ctx.store.add_gt(ctx.concept, v, segs, "tester", "gt", [(0.0, 40.0)])
    ctx.store.set_splits(ctx.concept, {v: split for v in pos})


def write_student(ctx, n: int) -> tuple[str, str]:
    """model.yaml exactly as training.student_trainer writes it (data/models/<concept>/student-vN/model.yaml)."""
    mid = f"student-shaving_face-v{n}"
    d = ctx.paths.models / ctx.concept / f"student-v{n}"
    d.mkdir(parents=True)
    entry = {"id": mid, "kind": "inprocess", "adapter": "student", "version": f"shaving_face-v{n}",
             "tasks": ["classify_windows"], "roles": ["classifier", "prefilter"], "label_types": [LT],
             "gpu_mem_gb": 0.0, "concept": "shaving_face",
             "params": {"weights": str(d / "head.npz"), "feature_model": "siglip-so400m", "pooling": "mean"},
             "metrics": {"ap": 0.9, "n_train": 100}}
    with open(d / "model.yaml", "w") as f:
        yaml.safe_dump(entry, f, sort_keys=False)
    return mid, str(d / "model.yaml")


def student_pipeline(mid: str) -> Pipeline:
    return Pipeline(f"student:{mid}", LT, [Stage(mid, "classify_windows", "classifier", {})])


ZS = Pipeline("zs:siglip-so400m", LT, [Stage("siglip-so400m", "zero_shot_windows", "classifier", {})])


def siglip_fn(v, i):   # test split: a look-alike outranks every positive -> AP 0.9
    if (v, i) == ("t1", 9):
        return 0.7
    return 0.6 if is_pos(v, i) else 0.2


def good_fn(v, i):     # AP (8 + 9/10) / 9 = 0.9889: one positive below one negative
    if (v, i) == ("t0", 0):
        return 0.3
    if (v, i) == ("t1", 9):
        return 0.5
    return 0.9 if is_pos(v, i) else 0.1


def perfect_fn(v, i):
    return 0.9 if is_pos(v, i) else 0.1


@pytest.fixture
def world(ctx, media, fake_client, monkeypatch):
    add_videos(ctx, media, POS_T, "test")
    add_videos(ctx, media, POS_S, "seed")
    clients = {"siglip-so400m": fake_client("siglip-so400m", siglip_fn),
               "student-shaving_face-v1": fake_client("student-shaving_face-v1", good_fn),
               "student-shaving_face-v2": fake_client("student-shaving_face-v2", good_fn),      # ties v1
               "student-shaving_face-v3": fake_client("student-shaving_face-v3", perfect_fn),
               "qwen3vl-8b": fake_client("qwen3vl-8b", perfect_fn)}
    monkeypatch.setattr(ctx, "client", lambda mid: clients[mid])
    return clients


def test_benchmark_report_scores_and_no_fitting(ctx, world):
    ctx.store.set_state(ctx.concept, "current_pipeline", ZS.to_dict())
    m1, y1 = write_student(ctx, 1)
    rep = benchmark(ctx, [ZS, student_pipeline(m1)], executor=Executor(ctx, manage_models=False))
    by = {r["id"]: r for r in rep["pipelines"]}
    assert rep["split"] == "test" and rep["videos"] == ["t0", "t1", "t2"] and rep["n_pos"] == 9
    assert by["zs:siglip-so400m"]["value"] == pytest.approx(0.9)
    assert by[f"student:{m1}"]["value"] == pytest.approx((8 + 9 / 10) / 9)
    assert all(r["pipeline"]["calibration"] is None for r in rep["pipelines"])   # nothing fitted on test
    assert rep["students"][m1] == {"model_yaml": y1, "pipeline_id": f"student:{m1}",
                                   "value": by[f"student:{m1}"]["value"]}
    assert m1 not in ctx.registry                             # evaluated, but not registered until promoted
    scores = {(r["model_id"], r["metric"]) for r in ctx.store.model_scores(ctx.concept) if r["source"] == "benchmark"}
    assert {("zs:siglip-so400m", "ap"), ("siglip-so400m", "ap"), (f"student:{m1}", "ap"), (m1, "seg_f1")} <= scores
    j = json.load(open(rep["paths"]["json"]))
    assert j["run_id"] == rep["run_id"] and "benchmark-" in rep["paths"]["json"]
    assert "| student:student-shaving_face-v1 |" in open(rep["paths"]["md"]).read()
    # every benchmarked pipeline carries the threshold grid + readiness verdict on this held-out split
    rd = by["zs:siglip-so400m"]["readiness"]
    assert rd["verdict"] in ("ready", "not ready") and len(rd["grid"]) == 19 and "scores" not in by["zs:siglip-so400m"]
    assert rd["overall"]["ap"] == pytest.approx(by["zs:siglip-so400m"]["value"])
    assert "## Readiness on held-out GT" in open(rep["paths"]["md"]).read()
    assert all("readiness" in r for r in j["pipelines"])
    run = ctx.store.run(rep["run_id"])
    assert run["kind"] == "benchmark" and run["status"] == "done" and run["params"]["split"] == "test"

    # a given calibration is used as-is (here an inverted one), never refitted on the test split
    inv = Pipeline("zs:inverted", LT, ZS.stages, calibration={"a": -5.0, "b": 0.0})
    rep2 = benchmark(ctx, [inv], executor=Executor(ctx, manage_models=False))
    assert rep2["pipelines"][0]["value"] < 0.5 and rep2["pipelines"][0]["pipeline"]["calibration"]["a"] == -5.0
    assert rep2["paths"]["json"] != rep["paths"]["json"]


def test_benchmark_applies_stored_calibration_unchanged(ctx, world):
    from autolabel.eval.metrics import apply_platt

    old = {"a": 4.0, "b": -2.0}                                   # stored before "x" existed: raw
    logit = {"a": 1.5, "b": -0.5, "x": "logit", "eps": 1e-4}
    ps = [Pipeline("zs:old", LT, ZS.stages, calibration=dict(old)),
          Pipeline("zs:logit", LT, ZS.stages, calibration=dict(logit))]
    rep = benchmark(ctx, ps, executor=Executor(ctx, manage_models=False))
    by = {r["id"]: r for r in rep["pipelines"]}
    assert by["zs:old"]["pipeline"]["calibration"] == old         # not refitted, no keys added on the test split
    assert by["zs:logit"]["pipeline"]["calibration"] == logit
    for pid, cal in (("zs:old", old), ("zs:logit", logit)):
        # precision at 0.5 from the stored calibration: 9 positives at 0.6, the look-alike at 0.7, 20 negatives at 0.2
        tp = 9 * int(apply_platt(0.6, cal) >= 0.5)
        fp = int(apply_platt(0.7, cal) >= 0.5) + 20 * int(apply_platt(0.2, cal) >= 0.5)
        assert tp == 9 and by[pid]["metrics"]["precision"] == pytest.approx(tp / (tp + fp))
        assert by[pid]["value"] == pytest.approx(0.9)               # AP: any monotone calibration keeps the ranking
    md = open(rep["paths"]["md"]).read()
    assert "| zs:old |" in md and md.count("platt (raw)") == 1 and md.count("platt (logit)") == 1


def test_promotion_gate_overlay_and_champion(ctx, world):
    ctx.store.set_state(ctx.concept, "current_pipeline", ZS.to_dict())
    ex = Executor(ctx, manage_models=False)
    m1, y1 = write_student(ctx, 1)
    m2, _ = write_student(ctx, 2)
    m3, _ = write_student(ctx, 3)

    # 1. first student: no previous student, and it beats the champion (zs:siglip, AP 0.9) by > margin
    rep = benchmark(ctx, [ZS, student_pipeline(m1)], executor=ex)
    d = promote_student(ctx, m1, rep)
    assert d["promoted"] is True and "first promoted student" in d["reason"] and d["new_champion"] == f"student:{m1}"
    assert d["champion"] == {"id": "zs:siglip-so400m", "value": pytest.approx(0.9), "beaten": True}
    overlay = ctx.paths.registry_overlay
    assert overlay.exists() and str(overlay).startswith(str(ctx.paths.data)) and d["overlay"] == str(overlay)
    reg = Registry.load(DEFAULT_REGISTRY, overlay)
    e = reg[m1]
    assert (e.kind, e.adapter, e.concept, e.version) == ("inprocess", "student", "shaving_face", "shaving_face-v1")
    assert e.metrics["benchmark"]["ap"] == pytest.approx(d["value"]) and e.metrics["n_train"] == 100
    assert "qwen3vl-8b" in reg and m1 in ctx.registry
    students = ctx.store.get_state(ctx.concept, "students")
    assert [s["id"] for s in students] == [m1] and students[0]["metric"] == pytest.approx(d["value"])
    assert ctx.store.get_state(ctx.concept, "champion")["id"] == f"student:{m1}"
    assert f"student:{m1}" in [c.id for c in enumerate_candidates(ctx)]
    assert promote_student(ctx, m1, rep)["reason"] == f"{m1} is already promoted"

    # 2. a student that only ties the promoted one is rejected (needs + promote_margin)
    rep2 = benchmark(ctx, [student_pipeline(m1), student_pipeline(m2)], executor=ex)
    d2 = promote_student(ctx, m2, rep2)
    assert d2["promoted"] is False and "margin" in d2["reason"]
    assert d2["previous"] == {"id": m1, "value": pytest.approx(d["value"]), "source": "report"}
    assert m2 not in ctx.registry and m2 not in Registry.load(DEFAULT_REGISTRY, overlay)
    assert len(ctx.store.get_state(ctx.concept, "students")) == 1
    assert not [c for c in enumerate_candidates(ctx) if m2 in c.id]

    # 3. a clearly better student is promoted and replaces the student champion
    rep3 = benchmark(ctx, [student_pipeline(m1), student_pipeline(m3)], executor=ex)
    d3 = promote_student(ctx, m3, rep3)
    assert d3["promoted"] is True and d3["new_champion"] == f"student:{m3}"
    assert [s["id"] for s in ctx.store.get_state(ctx.concept, "students")] == [m1, m3]
    champ = ctx.store.get_state(ctx.concept, "champion")
    assert Pipeline.from_dict(champ).classifier.model == m3
    assert {m1, m3} <= set(Registry.load(DEFAULT_REGISTRY, overlay).entries)

    events = [ev["payload"] for ev in ctx.store.events(ctx.concept, "promotion")]
    assert [ev["promoted"] for ev in events] == [True, False, False, True]


def test_previous_student_from_state_when_not_in_report(ctx, world):
    from autolabel.eval.benchmark import eval_set

    m1, _ = write_student(ctx, 1)
    m3, _ = write_student(ctx, 3)
    rep = benchmark(ctx, [student_pipeline(m3)], executor=Executor(ctx, manage_models=False))
    # stored metric measured on this very evaluation set: usable as the gate's baseline
    ctx.store.set_state(ctx.concept, "students", [{"id": m1, "metric": 0.999, "metric_name": "ap",
                                                   "eval_set": eval_set(rep), "ts": "2026-01-01T00:00:00"}])
    d = promote_student(ctx, m3, rep)                       # 1.0 < 0.999 + 0.005
    assert d["promoted"] is False and d["previous"] == {"id": m1, "value": 0.999, "source": "state"}
    assert "margin" in d["reason"] and "champion" not in d


def test_cascade_threshold_comes_from_seed_never_from_test(ctx, world, monkeypatch):
    def split_scores(v, i):   # seed positives score 0.6, test positives 0.9: the threshold reveals its source
        return (0.6 if v.startswith("s") else 0.9) if is_pos(v, i) else 0.1

    world["siglip-so400m"].fn = split_scores
    cascade = next(c for c in enumerate_candidates(ctx) if c.id == "cascade:siglip-so400m>qwen3vl-8b@r0.95")
    rep = benchmark(ctx, [cascade], executor=Executor(ctx, manage_models=False))
    r = rep["pipelines"][0]
    seed_pos = [0.6] * sum(len(s) for s in POS_S.values())
    assert r["thr"] == pytest.approx(float(np.quantile(seed_pos, 0.05)))
    assert any("seed" in n for n in r["notes"]) and r["pipeline"]["stages"][0]["params"]["thr"] == pytest.approx(0.6)
    assert "thr" not in cascade.prefilter.params              # the caller's pipeline is untouched
    # test negatives score 0.1 < 0.6: only the 9 test positives reach the VLM
    assert r["value"] == pytest.approx(1.0) and r["stats"]["n_classified"] == 9 and r["stats"]["n_windows"] == 30


def test_promotion_rejections_without_report_entry_or_yaml(ctx, world):
    d = promote_student(ctx, "student-shaving_face-v9", {"pipelines": [], "split": "test"})
    assert d["promoted"] is False and "no ap" in d["reason"]
    fake_report = {"split": "test", "kind": "benchmark", "concept": ctx.concept, "metric": "ap",
                   "spec_version": ctx.spec.version, "positive_label": ctx.spec.positive_label,
                   "fps": ctx.fps, "window_s": ctx.window_s, "gt_sha256": "a" * 64, "n_pos": 1, "n_neg": 1,
                   "pipelines": [{"id": "student:ghost", "value": 0.99,
                                                   "pipeline": student_pipeline("ghost").to_dict()}]}
    d = promote_student(ctx, "ghost", fake_report)
    assert d["promoted"] is False and "model.yaml" in d["reason"]
    assert not ctx.paths.registry_overlay.exists()
    with pytest.raises(KeyError, match="neither in the registry nor a trained student"):
        benchmark(ctx, [student_pipeline("ghost")], executor=Executor(ctx, manage_models=False))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1, "bad", True])
def test_invalid_metric_cannot_promote_first_student(ctx, world, value):
    mid, _ = write_student(ctx, 1)
    report = benchmark(ctx, [student_pipeline(mid)], executor=Executor(ctx, manage_models=False))
    report["pipelines"][0]["value"] = value
    result = promote_student(ctx, mid, report)
    assert not result["promoted"] and "invalid ap" in result["reason"]
    assert not ctx.paths.registry_overlay.exists() and mid not in ctx.registry


def test_first_student_must_meet_absolute_quality_floor(ctx, world):
    mid, _ = write_student(ctx, 1)
    report = benchmark(ctx, [student_pipeline(mid)], executor=Executor(ctx, manage_models=False))
    report["pipelines"][0]["value"] = ctx.spec.target.floor - 0.01
    result = promote_student(ctx, mid, report)
    assert not result["promoted"] and "floor" in result["reason"]
    assert not ctx.paths.registry_overlay.exists()


@pytest.mark.parametrize("key,value", [("concept", "another_concept"), ("metric", "f1"),
                                      ("spec_version", 999), ("window_s", 2), ("kind", "bakeoff"),
                                      ("gt_sha256", None), ("n_pos", 0)])
def test_promotion_rejects_incompatible_report(ctx, world, key, value):
    mid, _ = write_student(ctx, 1)
    report = benchmark(ctx, [student_pipeline(mid)], executor=Executor(ctx, manage_models=False))
    report[key] = value
    assert not promote_student(ctx, mid, report)["promoted"]
    assert not ctx.paths.registry_overlay.exists()


def test_changed_model_configuration_requires_new_benchmark(ctx, world):
    mid, path = write_student(ctx, 1)
    report = benchmark(ctx, [student_pipeline(mid)], executor=Executor(ctx, manage_models=False))
    with open(path) as f:
        entry = yaml.safe_load(f)
    entry["params"]["weights"] = "/different/head.npz"
    with open(path, "w") as f:
        yaml.safe_dump(entry, f)
    result = promote_student(ctx, mid, report)
    assert not result["promoted"] and "configuration changed" in result["reason"]
    assert not ctx.paths.registry_overlay.exists()


def test_equal_counts_do_not_hide_changed_gt(ctx, world):
    from autolabel.eval.benchmark import eval_set

    mid, _ = write_student(ctx, 1)
    ex = Executor(ctx, manage_models=False)
    old = benchmark(ctx, [student_pipeline(mid)], executor=ex)
    # Move one positive to another window: videos and class counts are identical.
    ctx.store.remove_gt(ctx.concept, "t0", "gt", "tester", 0, 4, label="shaving_face")
    ctx.store.add_gt(ctx.concept, "t0", [{"t0": 36, "t1": 40, "label": "shaving_face"}],
                     "tester", "gt", [(0, 40)])
    new = benchmark(ctx, [student_pipeline(mid)], executor=ex)
    assert (old["videos"], old["n_pos"], old["n_windows"]) == (new["videos"], new["n_pos"], new["n_windows"])
    assert eval_set(old) != eval_set(new)
    ctx.store.set_state(ctx.concept, "students", [{"id": "previous", "metric": 0.1, "metric_name": "ap",
                                                   "eval_set": eval_set(old)}])
    ctx.spec.target.floor = 0.0
    result = promote_student(ctx, mid, new)
    assert not result["promoted"] and "not comparable" in result["reason"]
