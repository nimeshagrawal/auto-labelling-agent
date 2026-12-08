"""QC router: review budget and priorities, activity conflicts, stratified deterministic audit, stats + state."""
from __future__ import annotations

import pytest

PIPE = {"id": "p-test", "label_type": "temporal_segment", "stages": [
    {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}


def _rows(vid, scores, labels=None, w=4.0):
    labels = labels or {}
    return [{"video_id": vid, "t0": i * w, "t1": (i + 1) * w, "score": s, "label": labels.get(i)}
            for i, s in enumerate(scores)]


def _run(ctx, rows, pipeline=PIPE):
    run_id = ctx.store.new_run(ctx.concept, "label", pipeline)
    ctx.store.add_predictions(run_id, ctx.concept, rows)
    return run_id


def _by_t0(ctx, run_id, vid):
    return {p["t0"]: p for p in ctx.store.predictions(run_id) if p["video_id"] == vid}


def test_cap_keeps_closest_to_half_and_defers_the_rest(ctx):
    from autolabel.qc.router import route

    uncertain = [0.15 + 0.02 * i for i in range(30)]           # all inside the initial band (0.1, 0.9)
    run = _run(ctx, _rows("v1", uncertain + [0.95] * 40 + [0.03] * 30))
    st = route(ctx, run)

    assert st["N"] == 100 and st["band"] == [0.1, 0.9] and st["band_source"] == "initial_band"
    assert st["max_reviews"] == 12                              # ceil(12% of 100)
    assert (st["N_band"], st["n_band_reviewed"]) == (30, 12)
    assert (st["N_auto_pos"], st["n_audit_pos"]) == (40, 2)     # ceil(5% of 40)
    assert (st["N_auto_neg"], st["n_audit_neg"]) == (30, 2)     # ceil(5% of 30)
    assert st["by_status"] == {"review": 16, "deferred": 18, "auto_pos": 38, "auto_neg": 28}
    assert st["by_reason"] == {"review": {"audit": 4, "uncertain": 12}, "deferred": {"uncertain": 18}}
    assert st["review_share"] == pytest.approx(0.16) and st["audit_share"] == pytest.approx(0.04)
    assert st["sampling_rates"] == {"band": pytest.approx(0.4), "auto_pos": pytest.approx(0.05),
                                    "auto_neg": pytest.approx(2 / 30)}

    preds = ctx.store.predictions(run)
    reviewed = sorted(p["score"] for p in preds if p["qc_reason"] == "uncertain" and p["qc_status"] == "review")
    closest = sorted(sorted(uncertain, key=lambda s: abs(s - 0.5))[:12])
    assert reviewed == pytest.approx(closest)
    assert all(p["qc_reason"] == "uncertain" for p in preds if p["qc_status"] == "deferred")
    assert all(p["qc_reason"] is None for p in preds if p["qc_status"] in ("auto_pos", "auto_neg"))
    # stats are kept for the feedback loop's weights and logged
    assert ctx.store.get_state(ctx.concept, f"qc_route:{run}") == st
    assert [e["payload"]["run_id"] for e in ctx.store.events(ctx.concept, "qc_route")] == [run]


def test_priority_errors_then_conflicts_then_uncertain(ctx):
    from autolabel.qc.router import route

    ctx.spec.budgets.audit_pct = 0
    scores = [None, None, 0.97, 0.02, 0.95] + [0.5 + 0.01 * i for i in range(10)] + [0.99] * 5
    labels = {2: "beard_trimmer", 3: "shaving_face", 4: "manikin"}
    run = _run(ctx, _rows("v1", scores, labels))
    st = route(ctx, run)                                         # cap = ceil(12% of 20) = 3

    p = _by_t0(ctx, run, "v1")
    # both errors, then the conflict closest to 0.5 (0.95); everything else waits
    assert [p[i * 4.0]["qc_status"] for i in range(5)] == ["review", "review", "deferred", "deferred", "review"]
    assert [p[i * 4.0]["qc_reason"] for i in range(5)] == ["error", "error", "activity_conflict",
                                                           "activity_conflict", "activity_conflict"]
    assert all(p[i * 4.0]["qc_status"] == "deferred" for i in range(5, 15))
    assert (st["N_error"], st["n_error_reviewed"], st["N_conflict"], st["n_conflict_reviewed"]) == (2, 2, 3, 1)
    assert st["by_status"] == {"review": 3, "deferred": 12, "auto_pos": 5, "auto_neg": 0}
    assert st["n_audit_pos"] == 0                                # audit_pct 0 disables the audit


def test_activity_conflict_switch(ctx):
    from autolabel.qc.router import route

    ctx.spec.budgets.human_review_pct = 100
    ctx.spec.budgets.audit_pct = 0
    rows = _rows("v1", [0.97, 0.02, 0.96, 0.03, 0.5], {0: "beard_trimmer", 1: "shaving_face", 2: "shaving_face",
                                                       3: "applying_lather", 4: "manikin"})
    run = _run(ctx, rows)
    route(ctx, run)
    p = _by_t0(ctx, run, "v1")
    assert [(p[t]["qc_status"], p[t]["qc_reason"]) for t in (0.0, 4.0, 8.0, 12.0, 16.0)] == [
        ("review", "activity_conflict"), ("review", "activity_conflict"), ("auto_pos", None), ("auto_neg", None),
        ("review", "uncertain")]                                 # inside the band 'uncertain' wins

    ctx.spec.qc.review_on_activity_conflict = False
    run2 = _run(ctx, rows)
    route(ctx, run2)
    p = _by_t0(ctx, run2, "v1")
    assert [p[t]["qc_status"] for t in (0.0, 4.0)] == ["auto_pos", "auto_neg"]


def test_audit_is_stratified_and_deterministic(ctx):
    from autolabel.qc.router import route

    run = _run(ctx, _rows("v1", [0.95 + 0.0001 * i for i in range(100)] + [0.05 - 0.0001 * i for i in range(100)]))

    def audited():
        return sorted(p["id"] for p in ctx.store.predictions(run) if p["qc_reason"] == "audit")

    st = route(ctx, run, seed=0)
    assert (st["n_audit_pos"], st["n_audit_neg"]) == (5, 5)
    first = audited()
    pos_ids = {p["id"] for p in ctx.store.predictions(run) if p["score"] >= 0.5}
    assert len(set(first) & pos_ids) == 5                         # same rate on both sides
    route(ctx, run, seed=0)
    assert audited() == first                                     # same seed, same sample
    route(ctx, run, seed=1)
    assert audited() != first

    # at least one audit per non-empty side, even when the rate rounds to zero
    small = _run(ctx, _rows("v2", [0.95, 0.96, 0.97, 0.01, 0.02, 0.03]))
    st = route(ctx, small)
    assert (st["n_audit_pos"], st["n_audit_neg"]) == (1, 1)


def test_feedback_thresholds_replace_initial_band_and_reviewed_rows_stay(ctx):
    from autolabel.qc.router import route

    ctx.spec.budgets.human_review_pct = 100
    ctx.spec.budgets.audit_pct = 0
    ctx.store.set_thresholds(ctx.concept, "p-test", 0.3, 0.7)
    run = _run(ctx, _rows("v1", [0.8, 0.25, 0.5, None]))
    st = route(ctx, run)
    assert st["band"] == [0.3, 0.7] and st["band_source"] == "thresholds v1"
    p = _by_t0(ctx, run, "v1")
    assert [p[t]["qc_status"] for t in (0.0, 4.0, 8.0, 12.0)] == ["auto_pos", "auto_neg", "review", "review"]

    ctx.store.add_reviews([{"prediction_id": p[8.0]["id"], "run_id": run, "reviewer": "a", "verdict": "background"}])
    st = route(ctx, run)
    assert st["N"] == 3 and st["already_reviewed"] == 1
    assert _by_t0(ctx, run, "v1")[8.0]["qc_status"] == "reviewed"


def test_run_checks(ctx):
    from autolabel.qc.router import route

    with pytest.raises(KeyError):
        route(ctx, "label-nope")
    run = _run(ctx, _rows("v1", [0.5]), pipeline=None)
    with pytest.raises(ValueError, match="pipeline"):
        route(ctx, run)


def test_prior_review_windows_are_not_rerouted(ctx):
    """A window a human already judged (review GT from an earlier round) is marked known, not reviewed again."""
    from autolabel.qc.router import route

    run = ctx.store.new_run(ctx.concept, "label", {"id": "vlm:x", "label_type": "temporal_segment", "stages": []}, {})
    rows = [{"video_id": "vP", "t0": i * 4.0, "t1": i * 4.0 + 4, "score": 0.5, "label": None} for i in range(4)]
    ctx.store.add_predictions(run, ctx.concept, rows)
    ctx.store.add_gt(ctx.concept, "vP", [], annotator="team", source="review", coverage=[(4.0, 8.0)])
    stats = route(ctx, run)
    st = {p["t0"]: p["qc_status"] for p in ctx.store.predictions(run)}
    assert st[4.0] == "known" and stats["prior_review"] == 1 and stats["N"] == 3
