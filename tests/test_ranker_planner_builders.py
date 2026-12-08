"""Planner candidate builders keyed by label type (the hook the box / mask path registers into)."""
from __future__ import annotations

import pytest

from autolabel.orchestrator import planner
from autolabel.orchestrator.pipeline import Pipeline, Stage


@pytest.fixture
def builders(monkeypatch):
    monkeypatch.setattr(planner, "CANDIDATE_BUILDERS", dict(planner.CANDIDATE_BUILDERS))
    return planner.CANDIDATE_BUILDERS


def test_temporal_builder_is_registered_and_unchanged(ctx, builders):
    assert builders["temporal_segment"] is planner.temporal_candidates
    assert [c.id for c in planner.enumerate_candidates(ctx)] == [c.id for c in planner.temporal_candidates(ctx)]
    ids = [c.id for c in planner.enumerate_candidates(ctx, recall_targets=(0.9,))]
    assert any(i.endswith("@r0.9") for i in ids)


def test_a_registered_builder_serves_its_label_type(ctx, builders):
    seen = {}

    def boxes(c, include):
        seen["include"] = include
        return [Pipeline("track:gdino-base", "bbox_track", [Stage("gdino-base", "detect_boxes", "classifier")])]

    planner.register_candidate_builder("bbox_track", boxes)
    ctx.spec = ctx.spec.model_copy(update={"label_type": "bbox_track"})
    assert [c.id for c in planner.enumerate_candidates(ctx, include=["gdino-base"])] == ["track:gdino-base"]
    assert seen["include"] == ["gdino-base"]   # recall_targets is not passed to a builder without it


def test_builder_returning_another_label_type_is_refused(ctx, builders):
    builders["mask"] = lambda c, include: [Pipeline("x", "temporal_segment", [Stage("m", "t", "classifier")])]
    ctx.spec = ctx.spec.model_copy(update={"label_type": "mask"})
    with pytest.raises(ValueError, match="label_type"):
        planner.enumerate_candidates(ctx)


def test_unregistered_label_type_is_not_implemented(ctx, builders):
    builders.pop("bbox_track", None)
    ctx.spec = ctx.spec.model_copy(update={"label_type": "bbox_track"})
    with pytest.raises(NotImplementedError, match="register_candidate_builder"):
        planner.enumerate_candidates(ctx)


def test_feedback_ranked_scores_are_trusted_first(ctx):
    assert planner.SOURCE_PRIORITY[0] == "feedback_ranked"
    a = Pipeline("a", "temporal_segment", [Stage("m1", "t", "classifier")])
    b = Pipeline("b", "temporal_segment", [Stage("m2", "t", "classifier")])
    ctx.store.upsert_model_score(ctx.concept, "a", "ap", 0.95, 100, "bakeoff")
    ctx.store.upsert_model_score(ctx.concept, "a", "ap", 0.70, 60, "feedback_ranked")
    ctx.store.upsert_model_score(ctx.concept, "b", "ap", 0.80, 60, "feedback_ranked")
    assert [c.id for c in planner.prior_rank(ctx, [a, b])] == ["b", "a"]
