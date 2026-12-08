"""Label-only default loop: rerank after feedback, training steps off unless enabled, bake-off only for the first
choice (or when forced), resume keeps the round's training choice, the rerank step's result."""
from __future__ import annotations

import sys
import types

import pytest

from autolabel.orchestrator import agent

LABEL_ORDER = ["splits", "prepare", "bakeoff", "label", "qc_route", "qc_export", "review", "feedback", "boxes", "rerank",
               "report"]
TRAIN_ORDER = LABEL_ORDER[:-1] + ["dataset", "train", "benchmark", "promote", "report"]
CUR = {"id": "vlm:qwen3vl-8b", "label_type": "temporal_segment",
       "stages": [{"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}


@pytest.fixture
def env(ctx, monkeypatch):
    calls: list[str] = []
    real_bakeoff = agent.STEPS["bakeoff"]

    def make(name):
        def step(c, st):
            calls.append(name)
            if name == "label":
                st.loop["label_run"] = "label-test"
            return {"step": name}
        return step

    for name in agent.ALL_STEPS:
        monkeypatch.setitem(agent.STEPS, name, make(name))

    # bakeoff: the real step (its skip rule) over a fake bake-off module
    def run_bakeoff(c, video_ids=None, candidates=None, planner="deterministic"):
        calls.append("run_bakeoff")
        c.store.set_state(c.concept, "current_pipeline", CUR)
        return {"chosen": CUR["id"]}

    monkeypatch.setitem(sys.modules, "autolabel.orchestrator.bakeoff", types.SimpleNamespace(
        run_bakeoff=run_bakeoff, current_pipeline=lambda c: None))
    monkeypatch.setitem(sys.modules, "autolabel.orchestrator.planner", types.SimpleNamespace(
        enumerate_candidates=lambda c, include=None: ["a"]))

    def bakeoff(c, st):
        calls.append("bakeoff")
        return real_bakeoff(c, st)

    monkeypatch.setitem(agent.STEPS, "bakeoff", bakeoff)
    rams = []
    monkeypatch.setattr(agent.resources, "require_ram", lambda cfg, need_gb=None: rams.append(1) or 64.0)

    class FakeManager:
        def __init__(self, c):
            pass

        def down(self, model_ids=None):
            return []

    monkeypatch.setitem(sys.modules, "autolabel.models.manager", types.SimpleNamespace(ModelManager=FakeManager))
    return types.SimpleNamespace(calls=calls, rams=rams)


def steps_run(calls):
    return [c for c in calls if c != "run_bakeoff"]


def test_default_round_is_label_only_with_rerank_after_feedback(ctx, env):
    assert ctx.cfg["loop"]["training"] is False and agent.training_default(ctx) is False
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done" and res["round_status"] == "done"
    assert steps_run(env.calls) == LABEL_ORDER
    st = ctx.store.get_state(ctx.concept, "loop")
    assert st["training"] is False and not any(s in st["steps"] for s in agent.TRAINING_STEPS)


def test_training_can_be_enabled_by_flag_or_config(ctx, env, monkeypatch):
    res = agent.run_loop(ctx, simulate_review=True, training=True)
    assert res["status"] == "done" and steps_run(env.calls) == TRAIN_ORDER
    env.calls.clear()
    monkeypatch.setitem(ctx.cfg, "loop", {"training": True})
    res = agent.run_loop(ctx, simulate_review=True)   # round 2, training from runtime.yaml
    assert res["round"] == 2 and "train" in env.calls
    assert ctx.store.get_state(ctx.concept, "loop")["history"][0]["training"] is True


def test_bakeoff_runs_for_the_first_choice_then_is_skipped(ctx, env):
    agent.run_loop(ctx, simulate_review=True)
    assert env.calls.count("run_bakeoff") == 1
    n_ram = len(env.rams)
    env.calls.clear()
    res = agent.run_loop(ctx, simulate_review=True)   # round 2: the ranker chooses from here
    assert res["round"] == 2 and "run_bakeoff" not in env.calls and "bakeoff" in env.calls
    bk = ctx.store.get_state(ctx.concept, "loop")["steps"]["bakeoff"]
    assert bk["status"] == "done" and bk["result"]["skipped"] is True and "reranking" in bk["result"]["reason"]
    assert len(env.rams) == n_ram + 1   # prepare checks RAM; a skipped bake-off does not


def test_forced_or_listed_bakeoff_re_measures(ctx, env):
    agent.run_loop(ctx, simulate_review=True)
    env.calls.clear()
    agent.run_loop(ctx, simulate_review=True, force_bakeoff=True)
    assert env.calls.count("run_bakeoff") == 1
    env.calls.clear()
    agent.run_loop(ctx, steps=["bakeoff"])
    assert env.calls == ["bakeoff", "run_bakeoff"]


def test_resume_keeps_the_rounds_training_choice(ctx, env):
    def stop(c, st):
        from autolabel import resources
        raise resources.Stopped("STOP")

    agent.STEPS["train"] = stop   # the fixture's monkeypatch.setitem restores the real step at teardown
    res = agent.run_loop(ctx, simulate_review=True, training=True)
    assert res["status"] == "stopped" and res["next_step"] == "train"
    agent.STEPS["train"] = lambda c, st: env.calls.append("train") or {}
    env.calls.clear()
    res = agent.run_loop(ctx, simulate_review=True)   # plain resume: still a training round
    assert res["status"] == "done" and env.calls == ["train", "benchmark", "promote", "report"]


def test_explicit_feedback_rerun_marks_rerank_stale(ctx, env):
    agent.run_loop(ctx, simulate_review=True)
    agent.run_loop(ctx, steps=["feedback"])
    st = ctx.store.get_state(ctx.concept, "loop")["steps"]
    assert st["rerank"]["status"] == "stale" and st["report"]["status"] == "stale"


def test_rerank_step_calls_the_ranker_and_keeps_a_compact_result(ctx, monkeypatch):
    seen = {}

    def rerank(c, run_id, include=None):
        seen.update(run_id=run_id, include=include)
        return {"run_id": run_id, "metric": "ap", "current_before": "a", "current_after": "b", "switched": True,
                "decision": {"reasons": ["switch a -> b"]}, "budget": {"used_windows": 3},
                "ranking": [{"id": f"p{k}", "value": 1 - k / 10, "support": 40.0} for k in range(8)]}

    monkeypatch.setitem(sys.modules, "autolabel.orchestrator.ranker", types.SimpleNamespace(rerank=rerank))
    st = agent.LoopState({"round": 1, "steps": {}, "label_run": "label-x"}, models=["qwen3vl-8b"])
    out = agent.step_rerank(ctx, st)
    assert seen == {"run_id": "label-x", "include": ["qwen3vl-8b"]}
    assert out["switched"] and out["current_after"] == "b" and out["reasons"] == ["switch a -> b"]
    assert len(out["top"]) == 5 and "ranking" not in out
