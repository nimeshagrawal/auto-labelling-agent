"""Fix 10: test-split videos are frozen GT: never routed, never answered from their GT, never fed back."""
from __future__ import annotations

import pytest

PIPE = {"id": "p-test", "label_type": "temporal_segment", "stages": [
    {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}


def _run(ctx, wins: dict[str, list[tuple[float, str | None]]]) -> str:
    """An unrouted label run: video -> [(score, model label)] per window."""
    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, [
        {"video_id": vid, "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": s, "label": lab,
         "stage_scores": {"classifier": s}} for vid, ws in wins.items() for i, (s, lab) in enumerate(ws)])
    return run


def _answer(ctx, run: str, verdict) -> None:
    ctx.store.add_reviews([{"prediction_id": p["id"], "run_id": run, "reviewer": "alice", "verdict": verdict(p)}
                           for p in ctx.store.predictions(run)])


def test_fix_qc_route_refuses_a_run_with_test_split_windows(ctx):
    from autolabel.qc.router import route

    ctx.store.set_splits(ctx.concept, {"vP": "pool", "vT": "test"})
    run = _run(ctx, {"vP": [(0.5, None)] * 3, "vT": [(0.95, None), (0.5, None)]})
    with pytest.raises(ValueError, match="test-split video.*vT"):
        route(ctx, run)
    assert {p["qc_status"] for p in ctx.store.predictions(run)} == {"unrouted"}   # nothing routed
    assert ctx.store.get_state(ctx.concept, f"qc_route:{run}") is None
    assert route(ctx, _run(ctx, {"vP": [(0.5, None)] * 3}))["N"] == 3              # pool-only runs still route


def test_fix_qc_simulate_refuses_to_answer_test_windows_from_gt(ctx, tmp_path):
    from autolabel.qc.reviewfile import COLUMNS, write_rows
    from autolabel.qc.simulate import simulate_review_csv

    ctx.store.set_splits(ctx.concept, {"vP": "pool", "vT": "test"})
    for vid in ("vP", "vT"):
        ctx.store.add_gt(ctx.concept, vid, [{"t0": 0.0, "t1": 8.0, "label": "shaving_face"}],
                         annotator="ann", source="gt", coverage=[(0.0, 8.0)])
    run = _run(ctx, {"vP": [(0.5, None)] * 2, "vT": [(0.5, None)] * 2})
    rows = [{"task_id": p["id"], "video_id": p["video_id"], "t0": p["t0"], "t1": p["t1"], "score": p["score"],
             "verdict": "", "reviewer": ""} for p in ctx.store.predictions(run)]   # e.g. a hand-made review file
    write_rows(tmp_path / "in.csv", COLUMNS, rows)
    with pytest.raises(ValueError, match="test-split"):
        simulate_review_csv(ctx, run, tmp_path / "in.csv", tmp_path / "out.csv")
    assert not (tmp_path / "out.csv").exists() and ctx.store.events(ctx.concept, "qc_simulate") == []

    write_rows(tmp_path / "pool.csv", COLUMNS, [r for r in rows if r["video_id"] == "vP"])
    assert simulate_review_csv(ctx, run, tmp_path / "pool.csv", tmp_path / "out.csv") == 2


def test_fix_qc_feedback_drops_reviews_of_test_split_videos(ctx):
    from autolabel.feedback.loop import apply_feedback

    ctx.store.set_splits(ctx.concept, {"vP": "pool", "vT": "test"})
    pool = [(0.9, None), (0.8, None), (0.2, None), (0.1, None)]
    run = _run(ctx, {"vP": pool, "vT": [(0.95, "shaving_face")] * 10})
    # on vT every window is a confident false positive: fed back, it would add a prompt note and move scores
    _answer(ctx, run, lambda p: "beard_trimmer" if p["video_id"] == "vT"
            else "shaving_face" if p["score"] >= 0.5 else "background")
    rep = apply_feedback(ctx, run)

    assert rep["reviews"]["test_split_dropped"] == 10 and rep["reviews"]["test_split_videos"] == ["vT"]
    assert rep["reviews"]["rows"] == rep["reviews"]["windows"] == 4 and rep["verdicts"] == {
        "shaving_face": 2, "background": 2}
    assert rep["prompt_notes"] == {"false_positives_by_class": {}, "added": [], "notes": []}
    assert rep["errors"]["false_positives_by_verdict"] == {}
    assert rep["model_scores"]["pipeline:p-test"]["n"] == 4
    assert {(m["model_id"], m["n"]) for m in ctx.store.model_scores(ctx.concept)} == {("p-test", 4),
                                                                                      ("qwen3vl-8b", 4)}
    assert ctx.store.gt_videos(ctx.concept, "review") == ["vP"]               # no review GT on the test video
    assert ctx.store.events(ctx.concept, "feedback")[-1]["payload"]["test_split_dropped"] == 10


def test_fix_qc_feedback_retracts_gt_of_a_video_later_frozen_into_test(ctx):
    """A video reviewed before it joined the test split (re-split with force) loses its consensus review GT."""
    from autolabel.feedback.loop import apply_feedback

    ctx.store.set_splits(ctx.concept, {"vM": "pool"})
    run = _run(ctx, {"vM": [(0.9, None), (0.1, None)]})
    _answer(ctx, run, lambda p: "shaving_face" if p["score"] >= 0.5 else "background")
    assert apply_feedback(ctx, run)["reviews"]["gt"]["gt_written"] == 2

    ctx.store.set_splits(ctx.concept, {"vM": "test"}, force=True)
    rep = apply_feedback(ctx, run)
    assert rep["reviews"]["gt"]["retracted"] == 2 and rep["reviews"]["windows"] == 0
    assert ctx.store.gt_window_labels(ctx.concept, "vM", 2, 4.0, sources=("review",)) == [None, None]
    assert ctx.store.gt_videos(ctx.concept, "review") == []
