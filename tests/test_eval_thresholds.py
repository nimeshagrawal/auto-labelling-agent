"""Threshold grid + readiness verdict on held-out GT (autolabel.eval.thresholds)."""
from __future__ import annotations

import numpy as np
import pytest

from autolabel.eval.thresholds import grid_rows, readiness, readiness_markdown, recall_at_precision

POS = "shaving_face"


def test_grid_counts_and_metrics():
    y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    s = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.1])
    row = {r["thr"]: r for r in grid_rows(y, s)}[0.5]
    assert (row["tp"], row["fp"], row["fn"], row["predicted"]) == (2, 1, 1, 3)
    assert row["precision"] == pytest.approx(2 / 3) and row["recall"] == pytest.approx(2 / 3)
    assert {r["thr"]: r for r in grid_rows(y, s)}[0.95]["precision"] is None   # nothing predicted: undefined


def test_recall_at_precision_is_the_max_recall_meeting_the_target():
    y = np.array([1, 1, 0, 1, 0, 0], dtype=bool)
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    at = recall_at_precision(y, s, 0.95)
    assert at["recall"] == pytest.approx(2 / 3) and at["thr"] == pytest.approx(0.8)   # 0.6 would drop precision
    assert recall_at_precision(np.array([0, 1], bool), np.array([0.9, 0.1]), 0.95)["recall"] == 0.0


def world(ctx, bathroom_good: bool):
    """Two sources, 40 positive windows each: YouTube separates perfectly; bathroom only if bathroom_good."""
    gt, scores = {}, {}
    for src, good in (("youtube", True), ("legacy_gcs", bathroom_good)):
        for k in range(4):
            v = f"{src}{k}"
            ctx.store.upsert_video(v, source=src)
            labs = [POS] * 10 + ["background"] * 10 + ["unsure", None]
            sc = [0.9] * 10 + [0.1] * 10 + [0.99, 0.99] if good else [0.4] * 10 + [0.6] * 10 + [0.5, 0.5]
            gt[v], scores[v] = labs, sc
    return gt, scores


def test_ready_needs_every_source(ctx):
    from autolabel.eval.thresholds import video_sources

    gt, sc = world(ctx, bathroom_good=True)
    rd = readiness(ctx, gt, sc, video_sources(ctx, gt))
    assert rd["verdict"] == "ready" and all(rd["checks"].values())
    assert rd["overall"]["ap"] == pytest.approx(1.0) and rd["overall"]["n"] == 160   # unsure/None excluded

    gt, sc = world(ctx, bathroom_good=False)
    rd = readiness(ctx, gt, sc, video_sources(ctx, gt))
    assert rd["verdict"] == "not ready" and not rd["checks"]["every_source"]
    assert any("source legacy_gcs" in r for r in rd["reasons"])
    assert rd["by_source"]["youtube"]["ap"] == pytest.approx(1.0) and rd["by_source"]["legacy_gcs"]["videos"] == 4


def test_small_sources_are_reported_not_judged(ctx):
    from autolabel.eval.thresholds import video_sources

    gt, sc = world(ctx, bathroom_good=False)
    ctx.spec.target.min_group_pos = 1000   # no source has enough positives to be judged on its own
    rd = readiness(ctx, gt, sc, video_sources(ctx, gt))
    assert rd["checks"]["every_source"] and "legacy_gcs" in rd["by_source"]


def test_markdown_lists_verdicts_and_grids(ctx):
    from autolabel.eval.thresholds import video_sources

    gt, sc = world(ctx, bathroom_good=True)
    rep = {"pipelines": [{"id": "vlm:x", "readiness": readiness(ctx, gt, sc, video_sources(ctx, gt))}]}
    md = "\n".join(readiness_markdown(rep))
    assert "## Readiness on held-out GT" in md and "| vlm:x | **ready** |" in md
    assert "| 0.5 | 1.000 | 1.000 | 1.000 |" in md and "AP legacy_gcs" in md


def test_reason_shows_enough_decimals_to_explain_a_near_miss(ctx):
    from autolabel.eval.thresholds import video_sources

    gt, sc = world(ctx, bathroom_good=True)
    ctx.spec.target.floor = 1.0
    sc = {v: list(x) for v, x in sc.items()}
    sc["youtube0"][0] = 0.05   # one positive drops to the bottom: AP just under 1.0
    rd = readiness(ctx, gt, sc, video_sources(ctx, gt))
    assert rd["verdict"] == "not ready" and any(r.startswith("ap 0.99") for r in rd["reasons"])
