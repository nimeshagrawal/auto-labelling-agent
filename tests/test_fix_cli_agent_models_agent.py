"""Regression tests (agent): the review wait lasts until every routed window has a verdict (explicit accept_partial
otherwise), the loop lock is global for the data dir, and the benchmark step never hands duplicate pipeline ids
(and adds the previously promoted student) to eval.benchmark. Every other step is a recorder; no GPU or docker."""
from __future__ import annotations

import sys
import types

import pytest
import yaml

from autolabel.config import CONCEPTS_DIR
from autolabel.orchestrator import agent
from autolabel.orchestrator.pipeline import Pipeline, Stage

SID = "student-shaving_face-v2"
PREV = "student-shaving_face-v1"


def _entry(sid: str) -> dict:
    return {"id": sid, "kind": "inprocess", "adapter": "student", "version": sid, "tasks": ["classify_windows"],
            "roles": ["classifier", "prefilter"], "label_types": ["temporal_segment"], "concept": "shaving_face",
            "params": {"weights": "/x/head.npz", "feature_model": "siglip-so400m"}}


@pytest.fixture
def env(ctx, monkeypatch):
    """Recorder steps (review stays real), fake qc modules for the review step, a fake ModelManager."""
    e = types.SimpleNamespace(calls=[], downs=[], review_rows=[])

    def make(name):
        def step(c, st):
            e.calls.append(name)
            if name == "label":
                rid = c.store.new_run(c.concept, "label", pipeline={"id": "p"})
                c.store.add_predictions(rid, c.concept, e.review_rows)
                st.loop["label_run"] = rid
            if name == "qc_export":
                p = agent.review_paths(c, st.loop["label_run"])["csv"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("task_id,verdict\n")
            return {"step": name}
        return step

    for name in agent.ALL_STEPS:
        if name != "review":
            monkeypatch.setitem(agent.STEPS, name, make(name))
    monkeypatch.setattr(agent.resources, "require_ram", lambda cfg, need_gb=None: 64.0)

    def module(name, **attrs):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))

    class FakeModelManager:
        def __init__(self, c):
            pass

        def running_services(self):
            return set()

        def down(self, model_ids=None):
            e.downs.append(model_ids)
            return []

    module("autolabel.models.manager", ModelManager=FakeModelManager)
    module("autolabel.qc.router", REVIEW="review")
    e.module = module
    return e


def _windows(n_review: int, video: str = "v1") -> list[dict]:
    rows = [{"video_id": video, "t0": 4.0 * i, "t1": 4.0 * i + 4, "score": 0.5, "qc_status": "review"}
            for i in range(n_review)]
    return rows + [{"video_id": video, "t0": 400.0, "t1": 404.0, "score": 0.99, "qc_status": "auto_pos"}]


def _answer(ctx, run_id: str, k: int, reviewer: str = "alice") -> None:
    preds = ctx.store.predictions(run_id, qc_status="review")[:k]
    ctx.store.add_reviews([{"prediction_id": p["id"], "run_id": run_id, "reviewer": reviewer,
                            "verdict": "shaving_face"} for p in preds])


# ---- [18] review wait ----------------------------------------------------------------------------------------------
def test_partial_import_keeps_the_round_waiting_until_every_window_is_answered(ctx, env):
    env.review_rows = _windows(3)
    res = agent.run_loop(ctx)
    assert res["status"] == "waiting_for_review" and res["pending"] == 3
    run_id = res["label_run"]

    _answer(ctx, run_id, 1)   # the team sends a third of the file
    env.calls.clear()
    res = agent.run_loop(ctx)
    assert res["status"] == "waiting_for_review" and (res["pending"], res["answered"]) == (2, 1)
    assert "feedback" not in env.calls and "--accept-partial" in res["message"]

    _answer(ctx, run_id, 2, reviewer="bob")   # the rest arrives: now the whole file is fed back
    env.calls.clear()
    res = agent.run_loop(ctx)
    assert res["status"] == "done" and env.calls[0] == "feedback"
    rv = res["steps"]["review"]["result"]
    assert (rv["answered"], rv["pending"], rv["partial"]) == (3, 0, False)


def test_accept_partial_continues_with_the_verdicts_so_far_but_never_with_none(ctx, env):
    env.review_rows = _windows(3)
    run_id = agent.run_loop(ctx)["label_run"]
    assert agent.run_loop(ctx, accept_partial=True)["status"] == "waiting_for_review"   # no verdict at all yet
    _answer(ctx, run_id, 1)
    env.calls.clear()
    res = agent.run_loop(ctx, accept_partial=True)
    assert res["status"] == "done" and "feedback" in env.calls
    rv = res["steps"]["review"]["result"]
    assert (rv["answered"], rv["pending"], rv["partial"]) == (1, 2, True)


def test_simulated_review_is_not_blocked_by_windows_without_hidden_gt(ctx, env):
    env.review_rows = _windows(1, "gt_video") + _windows(2, "sourced_video")

    def simulate_review_csv(c, run_id, in_csv, out_csv):
        out_csv.write_text("task_id,verdict\n")
        return 1

    def import_csv(c, run_id, path, reviewer=None):   # hidden GT covers only the GT video's window
        preds = [p for p in c.store.predictions(run_id, qc_status="review") if p["video_id"] == "gt_video"]
        return c.store.add_reviews([{"prediction_id": p["id"], "run_id": run_id, "reviewer": reviewer,
                                     "verdict": "shaving_face"} for p in preds])

    env.module("autolabel.qc.simulate", REVIEWER="simulated_gt", simulate_review_csv=simulate_review_csv)
    env.module("autolabel.qc.reviewfile", import_csv=import_csv)
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done"
    rv = res["steps"]["review"]["result"]
    assert (rv["answered"], rv["pending"]) == (1, 2) and rv["reviewers"] == {"simulated_gt": 1}


# ---- [20] one loop per data dir ------------------------------------------------------------------------------------
def _other_concept(tmp_path):
    from autolabel.context import Ctx

    d = yaml.safe_load((CONCEPTS_DIR / "shaving_face.yaml").read_text())
    d.update(concept="shaving_head", positive_label="shaving_head")
    path = tmp_path / "shaving_head.yaml"
    path.write_text(yaml.safe_dump(d))
    return Ctx.load(str(path))


def test_a_second_concepts_loop_is_refused_while_one_runs(ctx, env, tmp_path):
    other = _other_concept(tmp_path)
    assert other.concept == "shaving_head" and other.paths.data == ctx.paths.data
    with agent._loop_lock(ctx):
        with pytest.raises(RuntimeError, match="already running") as e:
            agent.run_loop(other)
        assert "concept shaving_face" in str(e.value)
    assert env.calls == [] and env.downs == []   # the running loop keeps its models
    assert (ctx.paths.data / ".loop.lock").is_file()
    assert not list(ctx.paths.data.glob(".loop-*.lock"))
    env.review_rows = _windows(0)   # nothing routed to review: the round runs through
    assert agent.run_loop(other)["status"] == "done"   # free again afterwards


# ---- [22] benchmark step ids ---------------------------------------------------------------------------------------
def _benchmark_setup(ctx, env, current: Pipeline) -> tuple[dict, agent.LoopState]:
    seen: dict = {}

    def benchmark(c, pipelines, split="test"):
        ids = [p.id for p in pipelines]
        if len(set(ids)) != len(ids):   # eval.benchmark refuses duplicate ids
            raise ValueError(f"duplicate pipeline ids: {ids}")
        seen.update(ids=ids, split=split)
        return {"split": split, "pipelines": [{"id": i, "value": 0.5} for i in ids], "paths": {}}

    env.module("autolabel.eval.benchmark", benchmark=benchmark)
    env.module("autolabel.orchestrator.bakeoff", current_pipeline=lambda c: current)
    st = agent.LoopState({"round": 1, "steps": {}, "student": {"id": SID, "entry": _entry(SID)}})
    return seen, st


def test_benchmark_step_dedupes_when_the_current_pipeline_is_the_student(ctx, env):
    cur = Pipeline(f"student:{SID}", "temporal_segment", [Stage(SID, "classify_windows", "classifier")])
    seen, st = _benchmark_setup(ctx, env, cur)
    out = agent.step_benchmark(ctx, st)
    assert seen["ids"] == [f"student:{SID}", f"cascade:{SID}>qwen3vl-8b@r0.95"] and seen["split"] == "test"
    assert out["pipelines"] == seen["ids"]


def test_benchmark_step_adds_the_previously_promoted_student(ctx, env):
    cur = Pipeline("vlm:qwen3vl-8b", "temporal_segment", [Stage("qwen3vl-8b", "classify_windows", "classifier")])
    seen, st = _benchmark_setup(ctx, env, cur)
    agent.register_student(ctx, _entry(PREV))   # promoted earlier: in the registry overlay
    ctx.store.set_state(ctx.concept, "students", [{"id": PREV, "metric": 0.9}])
    agent.step_benchmark(ctx, st)
    assert seen["ids"] == ["vlm:qwen3vl-8b", f"student:{SID}", f"cascade:{SID}>qwen3vl-8b@r0.95", f"student:{PREV}"]
