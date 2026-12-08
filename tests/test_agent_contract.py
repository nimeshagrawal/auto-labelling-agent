"""Every call the agent makes binds to the real step module's signature (interface drift between packages).

Only signatures are checked (nothing runs); a module that is not importable is skipped, not failed.
"""
from __future__ import annotations

import inspect

import pytest

# (module, function, args, kwargs) exactly as autolabel.orchestrator.agent calls them
CALLS = [
    ("autolabel.sourcing.youtube", "discover", ("ctx",), {}),
    ("autolabel.screening.funnel", "run_screen", ("ctx",), {}),
    ("autolabel.sourcing.youtube", "fetch_accepted", ("ctx",), {"approve_gb": 0.15}),
    ("autolabel.datasets.splits", "assign_splits", ("ctx",), {}),
    ("autolabel.orchestrator.planner", "enumerate_candidates", ("ctx",), {"include": ["siglip-so400m"]}),
    ("autolabel.orchestrator.bakeoff", "run_bakeoff", ("ctx", None, [], "deterministic"), {}),
    ("autolabel.orchestrator.bakeoff", "current_pipeline", ("ctx",), {}),
    ("autolabel.qc.router", "route", ("ctx", "run"), {}),
    ("autolabel.qc.reviewfile", "export_csv", ("ctx", "run", "x.csv"), {}),
    ("autolabel.qc.reviewfile", "import_csv", ("ctx", "run", "x.csv"), {"reviewer": "simulated_gt"}),
    ("autolabel.qc.labelstudio", "export_tasks", ("ctx", "run", "dir"), {}),
    ("autolabel.qc.simulate", "simulate_review_csv", ("ctx", "run", "in.csv", "out.csv"), {}),
    ("autolabel.feedback.loop", "apply_feedback", ("ctx", "run"), {}),
    ("autolabel.orchestrator.ranker", "rerank", ("ctx", "run"), {"include": ["siglip-so400m"]}),
    ("autolabel.datasets.build", "build_dataset", ("ctx", ["run"]), {}),
    ("autolabel.training", "get_trainer", ("student",), {}),
    ("autolabel.training", "generate_config", ("ctx", "manifest.json", "trainer", "out"), {}),
    ("autolabel.eval.benchmark", "benchmark", ("ctx", []), {}),
    ("autolabel.eval.benchmark", "promote_student", ("ctx", "student-x-v1", {}), {}),
    ("autolabel.report", "concept_report", ("ctx",), {}),
]


@pytest.mark.parametrize("mod,fn,args,kwargs", CALLS, ids=[f"{m.rsplit('.', 1)[-1]}.{f}" for m, f, _, _ in CALLS])
def test_function_calls_bind(mod, fn, args, kwargs):
    m = pytest.importorskip(mod)
    inspect.signature(getattr(m, fn)).bind(*args, **kwargs)


def test_method_calls_and_constants_bind():
    ex = pytest.importorskip("autolabel.orchestrator.executor")
    inspect.signature(ex.Executor).bind("ctx")
    inspect.signature(ex.Executor.prepare).bind("self", ["vid"])
    inspect.signature(ex.Executor.run).bind("self", "pipeline", ["vid"], kind="label")

    training = pytest.importorskip("autolabel.training")
    trainer = training.get_trainer("student")
    assert trainer.name == "student"
    inspect.signature(trainer.train).bind("ctx", "manifest.json", "train_config.yaml")

    mm = pytest.importorskip("autolabel.models.manager")
    inspect.signature(mm.ModelManager).bind("ctx")
    inspect.signature(mm.ModelManager.down).bind("self")

    assert pytest.importorskip("autolabel.qc.router").REVIEW == "review"
    assert isinstance(pytest.importorskip("autolabel.qc.simulate").REVIEWER, str)


def test_student_pipeline_ids_match_what_promotion_looks_up(ctx):
    """promote_student finds the student's row as "student:<model_id>"; the agent must name it so."""
    benchmark = pytest.importorskip("autolabel.eval.benchmark")
    from autolabel.orchestrator import agent
    from autolabel.orchestrator.pipeline import Pipeline, Stage

    src = inspect.getsource(benchmark.promote_student)
    student = agent.register_student(ctx, {"entry": {
        "id": "student-shaving_face-v9", "kind": "inprocess", "adapter": "student", "version": "v9",
        "tasks": ["classify_windows"], "roles": ["classifier", "prefilter"], "label_types": ["temporal_segment"],
        "params": {"weights": "/x.npz", "feature_model": "siglip-so400m"}}})
    cur = Pipeline(id="cur", label_type="temporal_segment",
                   stages=[Stage("qwen3vl-8b", "classify_windows", "classifier")])
    alone = agent.student_pipelines(ctx, cur, student)[0]
    assert 'f"student:{model_id}"' in src and alone.id == f"student:{student.id}"
