"""Fix 9: review GT is the consolidated verdict of a window's reviewers (background votes, unsure abstains, ties
write nothing), one annotator='consensus' row set per window, replaced when the consensus changes."""
from __future__ import annotations

PIPE = {"id": "p-test", "label_type": "temporal_segment", "stages": [
    {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}
BG, POS = "background", "shaving_face"


def _run(ctx, vid: str, n: int) -> tuple[str, list[int]]:
    """A routed, finished label run of n in-band windows (all routed to review); returns (run, prediction ids)."""
    from autolabel.qc.router import route

    ctx.spec.budgets.human_review_pct = 100
    ctx.spec.budgets.audit_pct = 0
    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, [{"video_id": vid, "t0": i * 4.0, "t1": (i + 1) * 4.0,
                                                  "score": 0.6, "label": None} for i in range(n)])
    route(ctx, run)
    ctx.store.finish_run(run)
    return run, [p["id"] for p in ctx.store.predictions(run)]


def _review(ctx, run: str, pids: list[int], votes: dict[int, dict[str, str]]) -> None:
    """votes: window index -> {reviewer: verdict}."""
    ctx.store.add_reviews([{"prediction_id": pids[i], "run_id": run, "reviewer": who, "verdict": v}
                           for i, vs in votes.items() for who, v in vs.items()])


def _review_gt(ctx) -> tuple[list[tuple], list[tuple]]:
    segs = ctx.store.q("SELECT t0, t1, label, annotator FROM gt_segments WHERE source='review' ORDER BY t0")
    cov = ctx.store.q("SELECT t0, t1, annotator FROM gt_coverage WHERE source='review' ORDER BY t0")
    return [tuple(s.values()) for s in segs], [tuple(c.values()) for c in cov]


def test_fix_qc_consensus_background_majority_beats_a_lone_label(ctx, media):
    from autolabel.datasets.build import build_dataset, load_manifest
    from autolabel.feedback.loop import apply_feedback

    media("vC", 4)
    ctx.store.set_splits(ctx.concept, {"vC": "pool"})
    run, pids = _run(ctx, "vC", 4)
    _review(ctx, run, pids, {0: {"alice": BG, "bob": BG, "carol": POS},              # the finding's scenario
                             1: {"alice": POS, "bob": BG},                           # tie
                             2: {"alice": "unsure"},                                 # unsure only
                             3: {"alice": POS, "bob": POS, "carol": "beard_trimmer"}})
    rep = apply_feedback(ctx, run)
    assert (rep["reviews"]["windows"], rep["reviews"]["no_consensus"], rep["reviews"]["unsure_only"]) == (2, 1, 1)
    assert rep["reviews"]["gt"]["gt_written"] == 2

    assert ctx.store.gt_window_labels(ctx.concept, "vC", 4, 4.0, sources=("review",)) == [BG, None, None, POS]
    segs, cov = _review_gt(ctx)
    assert segs == [(12.0, 16.0, POS, "consensus")]      # carol's lone shaving_face on w0 wrote nothing
    assert cov == [(0.0, 4.0, "consensus"), (12.0, 16.0, "consensus")]

    m = load_manifest(build_dataset(ctx)["manifest"])
    got = {it["window_id"]: (it["label"], it["source"]) for it in m["items"]["train"] if it["video_id"] == "vC"}
    assert got == {0: (BG, "review"), 3: (POS, "review")}   # tie / unsure-only windows: no training label
    assert m["stats"]["excluded"] == {"qc_reviewed": 2}


def test_fix_qc_consensus_reapply_replaces_and_retracts(ctx):
    from autolabel.feedback.loop import apply_feedback

    run, pids = _run(ctx, "vR", 4)
    _review(ctx, run, pids, {0: {"alice": BG, "bob": BG, "carol": POS},
                             1: {"alice": POS, "bob": BG},
                             3: {"alice": POS, "bob": POS, "carol": "beard_trimmer"}})
    apply_feedback(ctx, run)
    # more reviewers: w0 flips to shaving_face (3 vs 2), w1 resolves (bob changes his mind), w3 becomes a tie
    _review(ctx, run, pids, {0: {"dave": POS, "erin": POS}, 1: {"bob": POS}, 3: {"dave": BG, "erin": BG}})
    rep = apply_feedback(ctx, run)
    assert rep["reviews"]["gt"] == {"new": 1, "changed": 1, "retracted": 1, "already_applied": 0, "gt_written": 2}
    assert ctx.store.gt_window_labels(ctx.concept, "vR", 4, 4.0, sources=("review",)) == [POS, POS, None, None]
    segs, cov = _review_gt(ctx)
    assert segs == [(0.0, 4.0, POS, "consensus"), (4.0, 8.0, POS, "consensus")]
    assert cov == [(0.0, 4.0, "consensus"), (4.0, 8.0, "consensus")]   # one row set per window, never stacked

    again = apply_feedback(ctx, run)
    assert again["reviews"]["gt"]["already_applied"] == 2 and again["reviews"]["gt"]["gt_written"] == 0
    assert _review_gt(ctx) == (segs, cov)


def test_fix_qc_consensus_retracts_legacy_per_reviewer_gt(ctx):
    """GT written per reviewer by the old loop (state feedback_applied) is retracted and replaced by consensus."""
    from autolabel.feedback.loop import apply_feedback

    run, pids = _run(ctx, "vL", 1)
    _review(ctx, run, pids, {0: {"alice": BG, "bob": BG, "carol": POS}})
    for who, segs in (("alice", []), ("bob", []), ("carol", [{"t0": 0.0, "t1": 4.0, "label": POS}])):
        ctx.store.add_gt(ctx.concept, "vL", segs, annotator=who, source="review", coverage=[(0.0, 4.0)])
    ctx.store.set_state(ctx.concept, f"feedback_applied:{run}",
                        {f"{pids[0]}|alice": BG, f"{pids[0]}|bob": BG, f"{pids[0]}|carol": POS})
    assert ctx.store.gt_window_labels(ctx.concept, "vL", 1, 4.0, sources=("review",)) == [POS]   # the old bug

    rep = apply_feedback(ctx, run)
    assert rep["reviews"]["gt"]["legacy_retracted"] == 3
    assert ctx.store.gt_window_labels(ctx.concept, "vL", 1, 4.0, sources=("review",)) == [BG]
    assert _review_gt(ctx) == ([], [(0.0, 4.0, "consensus")])
    assert ctx.store.get_state(ctx.concept, f"feedback_applied:{run}") == {}
    assert "legacy_retracted" not in apply_feedback(ctx, run)["reviews"]["gt"]
