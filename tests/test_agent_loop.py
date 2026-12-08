"""Agent loop mechanics with every step faked: order, resume, review pause, STOP, failures, GPU release, rounds."""
from __future__ import annotations

import sys
import types

import pytest

from autolabel import resources
from autolabel.orchestrator import agent

CORE = list(agent.LABEL_STEPS)            # the default round: label-only, no training
TRAIN_CORE = list(agent.CORE_STEPS)       # with training=True
# require_ram runs right before each heavy step; the recorder logs it as "ram"
FULL_ORDER = ["splits", "ram", "prepare", "ram", "bakeoff", "label", "qc_route", "qc_export", "review", "feedback",
              "boxes", "rerank", "report"]
TRAIN_ORDER = ["splits", "ram", "prepare", "ram", "bakeoff", "label", "qc_route", "qc_export", "review", "feedback",
               "boxes", "rerank", "dataset", "ram", "train", "benchmark", "promote", "report"]


# the fake ModelManager reports gdino running before every loop and qwen3vl + siglip added during it: release_models stops
# only those two (F20), never the gdino someone else started
RELEASED = ["qwen3vl-8b", "siglip-so400m"]


class Env:
    def __init__(self):
        self.calls: list[str] = []
        self.svc_calls = 0
        self.downs: list = []
        self.down_error: Exception | None = None
        self.behaviour: dict = {}   # step name -> callable(ctx, st) run instead of the default recorder body


@pytest.fixture
def env(ctx, monkeypatch):
    e = Env()

    def make(name):
        def step(c, st):
            e.calls.append(name)
            if name in e.behaviour:
                return e.behaviour[name](c, st)
            if name == "label":
                st.loop["label_run"] = "label-test"
            return {"step": name}
        return step

    for name in agent.ALL_STEPS:
        monkeypatch.setitem(agent.STEPS, name, make(name))
    monkeypatch.setattr(agent.resources, "require_ram", lambda cfg, need_gb=None: e.calls.append("ram") or 64.0)

    class FakeManager:
        def __init__(self, c):
            self.ctx = c

        def running_services(self):
            e.svc_calls += 1   # odd calls: as the loop starts; even calls: as it ends
            return {"gdino"} if e.svc_calls % 2 else {"gdino", "qwen3vl", "siglip"}

        def down(self, model_ids=None):
            e.downs.append(model_ids)
            if e.down_error:
                raise e.down_error
            return ["qwen3vl", "siglip"]

    monkeypatch.setitem(sys.modules, "autolabel.models.manager", types.SimpleNamespace(ModelManager=FakeManager))
    return e


def state(ctx) -> dict:
    return ctx.store.get_state(ctx.concept, "loop")


def test_full_loop_runs_every_step_in_order(ctx, env, capsys):
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done" and res["round"] == 1
    assert env.calls == FULL_ORDER
    assert res["label_run"] == "label-test"
    st = state(ctx)
    assert st["status"] == "done" and st["label_run"] == "label-test"
    assert [s for s in CORE if st["steps"][s]["status"] == "done"] == CORE
    assert st["steps"]["bakeoff"]["result"] == {"step": "bakeoff"}
    assert all(isinstance(st["steps"][s]["elapsed_s"], float) and st["steps"][s]["ts"] for s in CORE)
    ev = ctx.store.events(ctx.concept, "loop_step")
    assert [e["payload"]["step"] for e in ev] == CORE
    assert {e["payload"]["status"] for e in ev} == {"done"}
    assert env.downs == [RELEASED]   # what the loop started released once, at the end
    out = capsys.readouterr().out
    assert "[loop 1/11] splits ..." in out and "[loop 11/11] report done in" in out
    assert "GPU released" in out


def test_with_sourcing_runs_discover_screen_fetch_first(ctx, env):
    res = agent.run_loop(ctx, simulate_review=True, with_sourcing=True, approve_gb=0.15)
    assert res["status"] == "done"
    assert env.calls[:4] == ["discover", "screen", "fetch", "splits"]
    assert env.calls[3:] == FULL_ORDER


def test_options_reach_the_steps(ctx, env):
    seen = {}

    def bake(c, st):
        seen.update(models=st.models, planner=st.planner, approve=st.approve_gb, sim=st.simulate_review)
        return {}

    env.behaviour["bakeoff"] = bake
    agent.run_loop(ctx, steps=["bakeoff"], models="siglip-so400m, gdino-base", planner="llm", approve_gb=0.5)
    assert seen == {"models": ["siglip-so400m", "gdino-base"], "planner": "llm", "approve": 0.5, "sim": False}


def _real_review_with_routed_windows(ctx, env, monkeypatch):
    """label creates a real run with one window routed to review; review is the real step (no simulation)."""
    def label(c, st):
        rid = c.store.new_run(c.concept, "label", pipeline={"id": "p"})
        c.store.add_predictions(rid, c.concept, [
            {"video_id": "v1", "t0": 0.0, "t1": 4.0, "score": 0.5, "qc_status": "review"},
            {"video_id": "v1", "t0": 4.0, "t1": 8.0, "score": 0.99, "qc_status": "auto_pos"}])
        st.loop["label_run"] = rid
        return {"run_id": rid}

    env.behaviour["label"] = label
    real = agent.step_review

    def review(c, st):
        env.calls.append("review")
        return real(c, st)

    monkeypatch.setitem(agent.STEPS, "review", review)


def test_waiting_for_review_pauses_before_feedback_and_resumes(ctx, env, monkeypatch):
    _real_review_with_routed_windows(ctx, env, monkeypatch)
    res = agent.run_loop(ctx)
    assert res["status"] == "waiting_for_review"
    assert env.calls[-2:] == ["qc_export", "review"] and "feedback" not in env.calls
    run_id = res["label_run"]
    assert res["review_csv"] == str(ctx.paths.qc / f"{run_id}-review.csv")
    assert res["labelstudio"] == str(ctx.paths.qc / f"{run_id}-labelstudio")
    assert res["pending"] == 1 and "autolabel qc import" in res["message"]
    st = state(ctx)
    assert st["status"] == "waiting_for_review" and st["steps"]["review"]["status"] == "waiting"
    assert st["steps"]["qc_export"]["status"] == "done"
    assert env.downs == [RELEASED]   # GPU is not held while humans review

    # still no answers: the pause is stable, nothing before review re-runs
    env.calls.clear()
    assert agent.run_loop(ctx)["status"] == "waiting_for_review"
    assert env.calls == ["review"]

    # `autolabel qc import` stores the team's verdicts; the next call resumes at review
    pid = ctx.store.predictions(run_id, qc_status="review")[0]["id"]
    ctx.store.add_reviews([{"prediction_id": pid, "run_id": run_id, "reviewer": "alice", "verdict": "shaving_face"}])
    env.calls.clear()
    res = agent.run_loop(ctx)
    assert res["status"] == "done" and res["round"] == 1 and res["label_run"] == run_id
    assert env.calls == ["review", "feedback", "boxes", "rerank", "report"]
    rv = state(ctx)["steps"]["review"]
    assert rv["status"] == "done" and rv["result"]["reviews"] == 1 and rv["result"]["reviewers"] == {"alice": 1}
    assert rv["attempt"] == 3


def test_nothing_routed_to_review_does_not_wait(ctx, env, monkeypatch):
    _real_review_with_routed_windows(ctx, env, monkeypatch)

    def label(c, st):
        rid = c.store.new_run(c.concept, "label", pipeline={"id": "p"})
        c.store.add_predictions(rid, c.concept, [{"video_id": "v1", "t0": 0.0, "t1": 4.0, "score": 0.99,
                                                  "qc_status": "auto_pos"}])
        st.loop["label_run"] = rid
        return {}

    env.behaviour["label"] = label
    res = agent.run_loop(ctx)
    assert res["status"] == "done"
    assert state(ctx)["steps"]["review"]["result"]["reviews"] == 0


def test_stop_file_halts_between_steps_and_keeps_progress(ctx, env):
    env.behaviour["bakeoff"] = lambda c, st: resources.request_stop(c.paths) or {"winner": "p"}
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "stopped" and res["next_step"] == "label"
    assert env.calls == ["splits", "ram", "prepare", "ram", "bakeoff"]
    st = state(ctx)
    assert st["status"] == "stopped"
    assert [s for s in CORE if s in st["steps"]] == ["splits", "prepare", "bakeoff"]
    assert all(st["steps"][s]["status"] == "done" for s in ("splits", "prepare", "bakeoff"))
    assert env.downs == [RELEASED]

    # still stopped: nothing runs at all
    env.calls.clear()
    assert agent.run_loop(ctx, simulate_review=True)["status"] == "stopped" and env.calls == []

    resources.clear_stop(ctx.paths)
    del env.behaviour["bakeoff"]
    env.calls.clear()
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done" and res["round"] == 1
    assert env.calls == FULL_ORDER[FULL_ORDER.index("label"):]


def test_stop_inside_a_step_marks_it_stopped_and_reruns_it(ctx, env):
    def train(c, st):
        raise resources.Stopped("STOP file present")

    env.behaviour["train"] = train
    res = agent.run_loop(ctx, simulate_review=True, training=True)
    assert res["status"] == "stopped" and res["next_step"] == "train"
    assert state(ctx)["steps"]["train"]["status"] == "stopped"
    del env.behaviour["train"]
    env.calls.clear()
    assert agent.run_loop(ctx, simulate_review=True)["status"] == "done"   # the round keeps training=True
    assert env.calls == ["ram", "train", "benchmark", "promote", "report"]


def test_failure_is_recorded_gpu_released_and_resume_retries(ctx, env):
    def train(c, st):
        raise RuntimeError("boom: no positives")

    env.behaviour["train"] = train
    res = agent.run_loop(ctx, simulate_review=True, training=True)
    assert res["status"] == "failed" and res["failed_step"] == "train"
    assert "RuntimeError: boom: no positives" in res["error"]
    assert "benchmark" not in env.calls
    st = state(ctx)
    tr = st["steps"]["train"]
    assert st["status"] == "failed" and tr["status"] == "failed" and "boom" in tr["error"]
    assert "Traceback" in tr["traceback"] and "boom" in tr["traceback"]
    last = ctx.store.events(ctx.concept, "loop_step")[-1]["payload"]
    assert last["step"] == "train" and last["status"] == "failed" and "boom" in last["error"]
    assert env.downs == [RELEASED]

    del env.behaviour["train"]
    env.calls.clear()
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done" and res["round"] == 1
    assert env.calls == ["ram", "train", "benchmark", "promote", "report"]
    assert state(ctx)["steps"]["train"]["attempt"] == 2


def test_system_exit_in_a_step_is_recorded_released_and_reraised(ctx, env):
    def bakeoff(c, st):
        raise SystemExit(4)

    env.behaviour["bakeoff"] = bakeoff
    with pytest.raises(SystemExit):
        agent.run_loop(ctx)
    st = state(ctx)
    assert st["status"] == "failed" and st["steps"]["bakeoff"]["status"] == "failed"
    assert env.downs == [RELEASED]


def test_ram_shortage_fails_the_heavy_step(ctx, env, monkeypatch):
    def short(cfg, need_gb=None):
        raise resources.ResourceError("only 10 GB RAM available, need 32 GB headroom")

    monkeypatch.setattr(agent.resources, "require_ram", short)
    res = agent.run_loop(ctx)
    assert res["status"] == "failed" and res["failed_step"] == "prepare" and "RAM" in res["error"]
    assert env.calls == ["splits"]   # the step body never ran


def test_release_failure_does_not_mask_the_real_error(ctx, env, capsys):
    def label(c, st):
        raise ValueError("bad pipeline")

    env.down_error = RuntimeError("docker daemon not reachable")
    env.behaviour["label"] = label
    res = agent.run_loop(ctx)
    assert res["status"] == "failed" and res["error"] == "ValueError: bad pipeline"
    assert env.downs == [RELEASED]
    assert "could not stop the model containers" in capsys.readouterr().out


def test_release_gpu_false_keeps_models_up(ctx, env):
    assert agent.run_loop(ctx, simulate_review=True, release_gpu=False)["status"] == "done"
    assert env.downs == []


def test_explicit_steps_rerun_and_invalidate_later_steps(ctx, env):
    agent.run_loop(ctx, simulate_review=True)
    env.calls.clear()
    res = agent.run_loop(ctx, steps="label")   # done steps run again when listed explicitly
    assert res["status"] == "done" and res["round"] == 1 and env.calls == ["label"]
    st = state(ctx)
    after = CORE[CORE.index("label") + 1:]
    assert {st["steps"][s]["status"] for s in after} == {"stale"}
    assert st["status"] == "incomplete" and res["round_status"] == "incomplete"

    env.calls.clear()   # the next plain call finishes the same round from the first stale step
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done" and res["round"] == 1
    assert env.calls == FULL_ORDER[FULL_ORDER.index("qc_route"):]
    assert state(ctx)["status"] == "done"


def test_plain_call_resumes_from_the_first_step_not_done(ctx, env):
    agent.run_loop(ctx, steps=["splits", "label"])   # label ran without prepare/bakeoff of this round
    env.calls.clear()
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done" and res["round"] == 1
    assert env.calls == FULL_ORDER[1:]   # from prepare on, so label re-runs after its upstream steps


def test_explicit_steps_run_in_loop_order_and_gap_marks_stale(ctx, env):
    agent.run_loop(ctx, simulate_review=True, training=True)
    env.calls.clear()
    agent.run_loop(ctx, steps=["benchmark", "dataset"])
    assert env.calls == ["dataset", "benchmark"]
    st = state(ctx)["steps"]
    # train was skipped between them, so everything from train on is out of date (benchmark included)
    assert [s for s in TRAIN_CORE if st[s]["status"] == "stale"] == ["train", "benchmark", "promote", "report"]
    assert st["dataset"]["status"] == "done"


def test_explicit_tail_step_keeps_round_done_and_next_call_starts_new_round(ctx, env):
    agent.run_loop(ctx, simulate_review=True)
    env.calls.clear()
    res = agent.run_loop(ctx, steps=["report"])
    assert res["round"] == 1 and env.calls == ["report"] and state(ctx)["status"] == "done"

    env.calls.clear()
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done" and res["round"] == 2 and env.calls == FULL_ORDER
    hist = state(ctx)["history"]
    assert [h["round"] for h in hist] == [1] and hist[0]["label_run"] == "label-test"


def test_bad_arguments_raise_before_anything_runs(ctx, env):
    with pytest.raises(ValueError, match="unknown step"):
        agent.run_loop(ctx, steps=["splits", "lable"])
    with pytest.raises(ValueError, match="not in the registry"):
        agent.run_loop(ctx, models=["no-such-model"])
    assert env.calls == [] and env.downs == [] and state(ctx) is None


def test_second_loop_is_refused_and_leaves_the_gpu_alone(ctx, env):
    with agent._loop_lock(ctx):
        with pytest.raises(RuntimeError, match="already running"):
            agent.run_loop(ctx)
    assert env.calls == [] and env.downs == []
    assert agent.run_loop(ctx, simulate_review=True)["status"] == "done"   # lock released afterwards
