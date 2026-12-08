"""Fix 12: inverse-sampling weights divide each region's population (route stats) by the windows of that region
actually answered (one consolidated verdict each), not by the windows routed to review."""
from __future__ import annotations

import pytest

PIPE = {"id": "p-test", "label_type": "temporal_segment", "stages": [
    {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}


def test_fix_qc_weights_use_answered_windows_per_region(ctx):
    from autolabel.feedback.loop import apply_feedback
    from autolabel.qc.router import region_weights, route

    uncertain = [0.15 + 0.02 * i for i in range(30)]
    scores = uncertain + [0.95 + 0.0001 * i for i in range(40)] + [0.03 - 0.0001 * i for i in range(30)]
    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, [{"video_id": "vW", "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": s,
                                                  "label": None} for i, s in enumerate(scores)])
    st = route(ctx, run)
    assert (st["N_band"], st["n_band_reviewed"], st["N_auto_pos"], st["n_audit_pos"], st["N_auto_neg"],
            st["n_audit_neg"]) == (30, 12, 40, 2, 30, 2)

    routed = [p for p in ctx.store.predictions(run) if p["qc_status"] == "review"]
    band = [p for p in routed if p["qc_reason"] == "uncertain"]
    pos = [p for p in routed if p["qc_reason"] == "audit" and p["score"] >= 0.5]
    neg = [p for p in routed if p["qc_reason"] == "audit" and p["score"] < 0.5]

    def verdict(p):
        return "shaving_face" if p["score"] >= 0.5 else "background"

    # the team sends back half the band, one of the two auto_pos audits and both auto_neg audits; one more band
    # window comes back as a tie, which is no answer
    answered = band[:6] + pos[:1] + neg
    rows = [{"prediction_id": p["id"], "run_id": run, "reviewer": "alice", "verdict": verdict(p)} for p in answered]
    rows += [{"prediction_id": band[6]["id"], "run_id": run, "reviewer": who, "verdict": v}
             for who, v in (("alice", "shaving_face"), ("bob", "background"))]
    ctx.store.add_reviews(rows)

    rep = apply_feedback(ctx, run, min_support=10**6)
    assert rep["weights"] == {"source": "qc_route", "uncertain": 30 / 6, "audit_pos": 40 / 1, "audit_neg": 30 / 2,
                              "answered": {"uncertain": 6, "audit_pos": 1, "audit_neg": 2}}
    # the routed counts would have under-weighted every partly answered region
    assert region_weights(st) == {"uncertain": 30 / 12, "audit_pos": 40 / 2, "audit_neg": 30 / 2}

    # the weights reach the threshold search: support above 0.5 = weighted answered windows with score >= 0.5
    expected = sum(30 / 6 for p in band[:6] if p["score"] >= 0.5) + 40 / 1
    assert rep["thresholds"]["high_search"]["max_support"] == pytest.approx(expected)
    assert rep["thresholds"]["low_search"]["max_support"] == pytest.approx(
        sum(30 / 6 for p in band[:6] if p["score"] <= 0.5) + 2 * 30 / 2)


def test_fix_qc_region_weights_from_answered_counts(ctx):
    from autolabel.qc.router import answered_by_region, region_weights, review_weight

    stats = {"band": [0.1, 0.9], "N_band": 20, "n_band_reviewed": 10, "N_auto_pos": 50, "n_audit_pos": 5,
             "N_auto_neg": 30, "n_audit_neg": 3}
    wins = ([{"qc_reason": "uncertain", "score": 0.4}] * 4 + [{"qc_reason": "audit", "score": 0.95}] * 5
            + [{"qc_reason": "error", "score": None}, {"qc_reason": None, "score": 0.5}])
    ans = answered_by_region(stats, wins)
    assert ans == {"uncertain": 4, "audit_pos": 5, "audit_neg": 0}
    w = region_weights(stats, ans)
    assert w == {"uncertain": 5.0, "audit_pos": 10.0, "audit_neg": 1.0}   # nothing answered: no weight to give
    assert review_weight(stats, "uncertain", 0.4, w) == 5.0 and review_weight(stats, "error", None, w) == 1.0
    assert answered_by_region(None, wins) == {"uncertain": 0, "audit_pos": 0, "audit_neg": 0}
    assert region_weights(None, ans) == {}
