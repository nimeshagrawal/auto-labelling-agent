"""The loop's screen step starts its own models first: with reviso-9b as the window labeller and qwen3vl-8b as the
LLM (both do not fit on GPU1 at once), a label step swaps the LLM out, and the text screen would otherwise fall back
to keywords without anyone noticing."""
from __future__ import annotations

import pytest

from autolabel.orchestrator import agent, executor
from autolabel.screening import funnel


def test_screen_step_starts_its_llm_and_storyboard_model_first(ctx, monkeypatch):
    seen = []
    monkeypatch.setattr(executor, "ensure_model", lambda c, m, manage=True: seen.append(("ensure", m)))
    monkeypatch.setattr(funnel, "run_screen", lambda c: seen.append(("screen",)) or {"counts": {}, "decisions": {}})
    out = agent.step_screen(ctx, None)
    assert seen == [("ensure", ctx.llm_model), ("ensure", funnel.SB_MODEL), ("screen",)]
    assert ctx.llm_model == "qwen3vl-8b" and "decisions" not in out


def test_screen_step_still_screens_when_a_model_cannot_start(ctx, monkeypatch, caplog):
    def broken(c, m, manage=True):
        raise RuntimeError("GPU1 full")

    monkeypatch.setattr(executor, "ensure_model", broken)
    monkeypatch.setattr(funnel, "run_screen", lambda c: {"counts": {"screened_in": 1}})
    assert agent.step_screen(ctx, None) == {"counts": {"screened_in": 1}}
    assert "could not start qwen3vl-8b" in caplog.text


@pytest.mark.parametrize("model", ["reviso-9b"])
def test_window_labeller_and_llm_are_different_models(ctx, model):
    """The reason for the step above: the registry's window labeller is not the LLM (reviso-9b has no llm role)."""
    assert "llm" not in ctx.registry[model].roles and "llm" in ctx.registry[ctx.llm_model].roles
