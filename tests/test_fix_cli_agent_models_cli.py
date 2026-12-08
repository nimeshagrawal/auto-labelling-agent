"""Regression tests (CLI): label never writes onto seed/test, the bake-off fits only on seed GT, promotion only on
the test split with the previous student on the same report, and --accept-partial reaches the loop.

Step modules are recording fakes in sys.modules (no GPU, no containers, no network)."""
from __future__ import annotations

import sys
import types

import pytest
import yaml

from autolabel.cli import main
from autolabel.orchestrator.pipeline import Pipeline, Stage

C = "shaving_face"
CUR = Pipeline("vlm:qwen3vl-8b", "temporal_segment", [Stage("qwen3vl-8b", "classify_windows", "classifier")],
               calibration={"a": 2.0, "b": -1.0})


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("AUTOLABEL_CONCEPT", raising=False)
    monkeypatch.delenv("AUTOLABEL_RUNTIME", raising=False)


@pytest.fixture
def module(monkeypatch):
    def make(name: str, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    return make


def _exit(argv) -> int:
    try:
        return main(argv)
    except SystemExit as e:
        return e.code


class Executor:
    runs: list = []

    def __init__(self, c, manage_models=True):
        self.manage_models = manage_models

    def run(self, pipeline, video_ids, kind="label"):
        Executor.runs.append(list(video_ids))
        return {"run_id": "label-x", "rows": [], "stats": {}}


# ---- [0] label ------------------------------------------------------------------------------------------------
def test_label_refuses_test_seed_and_unsplit_videos(ctx, module, capsys):
    ctx.store.set_splits(C, {"p1": "pool", "s1": "seed", "t1": "test"})
    Executor.runs = []
    module("autolabel.orchestrator.executor", Executor=Executor)
    module("autolabel.orchestrator.bakeoff", current_pipeline=lambda c: CUR)
    for vids, refused in (("p1,t1", "refused test: t1"), ("s1", "refused seed: s1"), ("new", "refused no split: new")):
        assert _exit(["label", "--videos", vids]) == 1, vids
        err = capsys.readouterr().err
        assert refused in err and "pool videos only" in err
    assert _exit(["label", "--split", "test"]) == 2   # not even a choice
    assert _exit(["label", "--split", "seed"]) == 2
    assert Executor.runs == []                        # nothing was labelled, nothing stored
    assert main(["label", "--videos", "p1"]) == 0 and main(["label"]) == 0
    assert Executor.runs == [["p1"], ["p1"]]


# ---- [1] bake-off -------------------------------------------------------------------------------------------------
def test_bakeoff_fits_on_seed_only_unless_pool_is_allowed_and_never_on_test(ctx, module, capsys):
    ctx.store.set_splits(C, {"s1": "seed", "p1": "pool", "t1": "test"})
    seen = []

    def run_bakeoff(c, video_ids=None, candidates=None, planner="deterministic", executor=None,
                    allow_non_seed=False):
        seen.append((list(video_ids), allow_non_seed))
        return {}

    module("autolabel.orchestrator.executor", Executor=Executor)
    module("autolabel.orchestrator.planner", enumerate_candidates=lambda c, include=None: ["cand"])
    module("autolabel.orchestrator.bakeoff", run_bakeoff=run_bakeoff)
    for argv, refused in ((["--videos", "s1,t1"], "refused test: t1"), (["--videos", "p1"], "refused pool: p1"),
                          (["--split", "pool"], "refused pool: p1"),
                          (["--videos", "t1", "--allow-non-seed"], "refused test: t1"),
                          (["--videos", "x9", "--allow-non-seed"], "refused no split: x9")):
        assert _exit(["bakeoff", *argv]) == 1, argv
        assert refused in capsys.readouterr().err
    assert _exit(["bakeoff", "--split", "test"]) == 2
    assert seen == []   # no candidate was measured, so no calibration or current_pipeline came from test/pool GT
    assert main(["bakeoff"]) == 0
    assert main(["bakeoff", "--videos", "s1,p1", "--allow-non-seed"]) == 0
    assert seen == [(["s1"], False), (["s1", "p1"], True)]


# ---- [2] benchmark --promote ---------------------------------------------------------------------------------------
def _student(ctx, n: int) -> str:
    sid = f"student-{C}-v{n}"
    d = ctx.paths.models / C / f"student-v{n}"
    d.mkdir(parents=True)
    (d / "model.yaml").write_text(yaml.safe_dump({
        "id": sid, "kind": "inprocess", "adapter": "student", "version": f"{C}-v{n}", "tasks": ["classify_windows"],
        "roles": ["classifier", "prefilter"], "label_types": ["temporal_segment"], "concept": C,
        "params": {"weights": "/m/head.npz", "feature_model": "siglip-so400m"}}))
    return sid


def _benchmark_modules(ctx, module, seen: dict):
    def benchmark(c, pipelines, split="test", executor=None):
        ids = [p.id for p in pipelines]
        if len(set(ids)) != len(ids):   # as eval.benchmark does
            raise ValueError(f"duplicate pipeline ids: {ids}")
        seen.update(ids=ids, split=split)
        return {"split": split, "pipelines": [], "paths": {}}

    def promote_student(c, model_id, report):
        seen["promote"] = (model_id, report["split"])
        return {"promoted": False, "reason": "test"}

    def find_student_yaml(c, model_id, report=None):
        p = next(c.paths.models.glob(f"{C}/*/model.yaml"), None)
        return ({"id": model_id}, p) if p else None

    module("autolabel.eval.benchmark", benchmark=benchmark, promote_student=promote_student,
           find_student_yaml=find_student_yaml)
    module("autolabel.orchestrator.bakeoff", current_pipeline=lambda c: CUR)


def test_promote_requires_the_test_split(ctx, module, capsys):
    seen: dict = {}
    _benchmark_modules(ctx, module, seen)
    _student(ctx, 1)
    for split in ("seed", "pool"):
        assert _exit(["benchmark", "--split", split, "--promote"]) == 1
        assert "--promote needs --split test" in capsys.readouterr().err
    assert seen == {}   # refused before anything was benchmarked or promoted
    assert main(["benchmark", "--split", "seed"]) == 0 and seen["split"] == "seed" and "promote" not in seen
    assert main(["benchmark", "--promote"]) == 0
    assert seen["promote"] == (f"student-{C}-v1", "test")


def test_benchmark_puts_the_previous_student_on_the_same_report(ctx, module):
    seen: dict = {}
    _benchmark_modules(ctx, module, seen)
    v1, v2 = _student(ctx, 1), _student(ctx, 2)
    ctx.store.set_state(C, "students", [{"id": v1, "metric": 0.99, "metric_name": "ap"}])
    assert main(["benchmark", "--promote"]) == 0
    assert seen["ids"] == [CUR.id, f"student:{v2}", f"cascade:{v2}>qwen3vl-8b@r0.95", f"student:{v1}"]
    # the current pipeline already is the new student: ids stay unique (eval.benchmark refuses duplicates)
    module("autolabel.orchestrator.bakeoff", current_pipeline=lambda c: Pipeline(
        f"student:{v2}", "temporal_segment", [Stage(v2, "classify_windows", "classifier")]))
    assert main(["benchmark"]) == 0
    assert seen["ids"] == [f"student:{v2}", f"cascade:{v2}>qwen3vl-8b@r0.95", f"student:{v1}"]


# ---- [18] run --accept-partial ------------------------------------------------------------------------------------
def test_run_accept_partial_reaches_the_loop(ctx, module, capsys):
    calls = []

    def run_loop(c, **kw):
        calls.append(kw)
        return {"status": "waiting_for_review", "round": 1, "round_status": "waiting_for_review",
                "review_csv": "/qc/r-review.csv", "answered": 3, "pending": 2}

    module("autolabel.orchestrator.agent", run_loop=run_loop)
    assert main(["run"]) == 0 and main(["run", "--accept-partial"]) == 0
    assert [k["accept_partial"] for k in calls] == [False, True]
    out = capsys.readouterr().out
    assert "once every routed window has a verdict" in out and "autolabel run --accept-partial" in out
    assert "/qc/r-review.csv" in out
