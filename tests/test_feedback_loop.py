"""Feedback loop: reviews -> GT (idempotent), weighted threshold moves, silver quality, model scores, prompt notes."""
from __future__ import annotations

import json

import pytest

PIPE = {"id": "p-test", "label_type": "temporal_segment", "stages": [
    {"model": "siglip-so400m", "task": "zero_shot_windows", "role": "prefilter", "params": {"thr": 0.2}},
    {"model": "gdino-base", "task": "detect_boxes", "role": "crops", "params": {}},
    {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}


def _make_run(ctx, wins, vid="vF", route=True, reviewer="alice"):
    """wins: [(score, verdict, model_label, stage_scores)] (trailing fields optional). Routes the run, then answers
    every window routed to review (or every window, if not routed) with its verdict."""
    from autolabel.qc.router import route as route_run

    wins = [tuple(w) + (None,) * (4 - len(w)) for w in wins]
    rows = [{"video_id": vid, "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": s, "label": lab, "stage_scores": ss or {}}
            for i, (s, _, lab, ss) in enumerate(wins)]
    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, rows)
    if route:
        route_run(ctx, run)
    preds = ctx.store.predictions(run)            # ordered by t0 = order of `wins`
    ctx.store.add_reviews([{"prediction_id": p["id"], "run_id": run, "reviewer": reviewer, "verdict": w[1]}
                           for p, w in zip(preds, wins) if not route or p["qc_status"] == "review"])
    return run


def _review_all(ctx):
    ctx.spec.budgets.human_review_pct = 100
    ctx.spec.budgets.audit_pct = 100


def _gt_rows(ctx):
    q = "SELECT COUNT(*) AS n FROM {} WHERE source='review'"
    return ctx.store.q(q.format("gt_segments"))[0]["n"], ctx.store.q(q.format("gt_coverage"))[0]["n"]


def test_high_rises_on_fps_above_band_and_low_drops_on_fns_below(ctx):
    from autolabel.feedback.loop import apply_feedback
    from autolabel.qc.router import route

    _review_all(ctx)
    wins = [(0.91 + 0.01 * (i % 3), "background") for i in range(30)]           # FPs just above the band
    wins += [(0.96 + 0.01 * (i % 4), "shaving_face") for i in range(70)]
    wins += [(0.01 + 0.01 * (i % 5), "background") for i in range(50)]
    wins += [(0.08, "shaving_face") for _ in range(10)]                          # FNs just below the band
    wins += [(0.4 + 0.02 * i, "shaving_face" if i % 2 else "background") for i in range(10)]
    run = _make_run(ctx, wins)
    rep = apply_feedback(ctx, run)

    th = rep["thresholds"]
    assert th["old"] == {"low": 0.1, "high": 0.9, "source": "initial_band"}
    assert th["new"]["high"] == pytest.approx(0.96) and th["new"]["low"] == pytest.approx(0.05)
    assert th["changed"] and th["version"] == 1
    assert th["high_search"]["precision"] == 1.0 and th["high_search"]["support"] == 70
    t = ctx.store.thresholds(ctx.concept, "p-test")
    assert (t["low"], t["high"], t["info"]["run_id"]) == (pytest.approx(0.05), pytest.approx(0.96), run)

    sv = rep["silver"]   # every auto window was audited
    assert (sv["auto_pos_precision"]["n"], sv["auto_pos_precision"]["correct"]) == (100, 70)
    assert sv["auto_pos_precision"]["meets_target"] is False
    assert sv["auto_pos_precision"]["errors"] == {"background": 30}
    lo, hi = sv["auto_pos_precision"]["ci95"]
    assert lo < 0.7 < hi
    assert sv["auto_neg_npv"]["estimate"] == pytest.approx(50 / 60)
    assert rep["errors"]["false_positives_by_verdict"] == {"background": 32}   # 30 + 2 in the band above 0.5

    # the next label run of this pipeline is routed with the recalibrated band
    run2 = _make_run(ctx, [(0.93, "background")], vid="vG")
    assert ctx.store.get_state(ctx.concept, f"qc_route:{run2}")["band"] == [pytest.approx(0.05), pytest.approx(0.96)]
    assert ctx.store.predictions(run2)[0]["qc_reason"] == "uncertain"
    assert route(ctx, run2)["band_source"] == "thresholds v1"


def test_weights_follow_the_sampling_design_and_unmet_support_keeps_band(ctx):
    from autolabel.feedback.loop import apply_feedback

    # default budgets: 5% audit of 400 auto_pos (20 audited) and 100 auto_neg (5 audited) -> weight 20 each
    wins = [(0.95 + 0.0001 * i, "shaving_face") for i in range(400)]
    wins += [(0.02 + 0.0001 * i, "background") for i in range(100)]
    run = _make_run(ctx, wins)
    rep = apply_feedback(ctx, run, min_support=1000)
    assert rep["weights"] == {"source": "qc_route", "uncertain": 1.0, "audit_pos": 20.0, "audit_neg": 20.0,
                              "answered": {"uncertain": 0, "audit_pos": 20, "audit_neg": 5}}
    assert rep["thresholds"]["changed"] is False and ctx.store.thresholds(ctx.concept, "p-test") is None
    assert rep["thresholds"]["high_search"]["t"] is None and rep["thresholds"]["high_search"]["max_support"] == 400

    rep = apply_feedback(ctx, run)
    hs, ls = rep["thresholds"]["high_search"], rep["thresholds"]["low_search"]
    assert (hs["support"], hs["n"], ls["support"], ls["n"]) == (400, 20, 100, 5)
    audited = [p["score"] for p in ctx.store.predictions(run) if p["qc_reason"] == "audit"]
    assert rep["thresholds"]["new"] == {"low": max(s for s in audited if s < 0.5),
                                        "high": min(s for s in audited if s > 0.5)}
    assert rep["silver"]["auto_pos_precision"]["side_size"] == 400
    assert rep["silver"]["auto_neg_npv"]["meets_target"] is True


def test_gt_from_reviews_is_idempotent_and_follows_changed_verdicts(ctx):
    from autolabel.feedback.loop import apply_feedback

    _review_all(ctx)
    verdicts = ["shaving_face", "shaving_face", "beard_trimmer", "background", "unsure", "manikin"]
    wins = [(0.55 + 0.05 * i, v) for i, v in enumerate(verdicts)]               # in the band
    wins += [(0.95, "shaving_face")] * 10 + [(0.02, "background")] * 10          # both auto sides, all audited
    run = _make_run(ctx, wins)
    rep = apply_feedback(ctx, run)
    assert rep["reviews"]["gt"] == {"new": 25, "changed": 0, "retracted": 0, "already_applied": 0,
                                    "gt_written": 25}
    labels = ctx.store.gt_window_labels(ctx.concept, "vF", 6, 4.0, sources=("review",))
    assert labels == ["shaving_face", "shaving_face", "beard_trimmer", "background", None, "manikin"]
    assert _gt_rows(ctx) == (14, 25)                    # background = coverage without a segment
    assert rep["verdicts"]["unsure"] == 1 and rep["reviews"]["windows"] == 25   # unsure abstains
    assert rep["reviews"]["unsure_only"] == 1
    assert rep["thresholds"]["new"] == {"low": 0.02, "high": 0.95} and rep["thresholds"]["version"] == 1

    rep2 = apply_feedback(ctx, run)
    assert rep2["reviews"]["gt"]["already_applied"] == 25 and rep2["reviews"]["gt"]["gt_written"] == 0
    assert _gt_rows(ctx) == (14, 25)
    assert rep2["thresholds"]["new"] == rep["thresholds"]["new"] and not rep2["thresholds"]["changed"]
    assert ctx.store.thresholds(ctx.concept, "p-test")["version"] == 1

    # alice corrects window 0; bob disagrees with alice on window 1 (tie: no consensus, its GT is retracted)
    p = ctx.store.predictions(run)
    ctx.store.add_reviews([{"prediction_id": p[0]["id"], "run_id": run, "reviewer": "alice", "verdict": "background"},
                           {"prediction_id": p[1]["id"], "run_id": run, "reviewer": "bob", "verdict": "background"}])
    rep3 = apply_feedback(ctx, run)
    assert rep3["reviews"]["gt"] == {"new": 0, "changed": 1, "retracted": 1, "already_applied": 23,
                                     "gt_written": 1}
    assert rep3["reviews"]["no_consensus"] == 1 and rep3["reviews"]["windows"] == 24
    assert ctx.store.gt_window_labels(ctx.concept, "vF", 6, 4.0, sources=("review",))[:2] == ["background", None]
    assert _gt_rows(ctx) == (12, 24)                    # w0: segment retracted, coverage replaced; w1: both gone
    assert ctx.store.thresholds(ctx.concept, "p-test")["version"] == 1
    assert len(ctx.store.events(ctx.concept, "feedback")) == 3


def test_prompt_note_for_dominant_hard_negative(ctx):
    from autolabel.feedback.loop import apply_feedback

    _review_all(ctx)
    ctx.store.set_state(ctx.concept, "prompt_notes", ["Existing note."])
    wins = [(0.95, "beard_trimmer")] * 20 + [(0.93, "manikin")] * 3 + [(0.97, "holding_razor")]
    wins += [(0.97, "shaving_face")] * 10 + [(0.2, "applying_lather")] * 5        # below 0.5: not a false positive
    run = _make_run(ctx, wins)
    rep = apply_feedback(ctx, run)

    note = ("Important: trimming a beard with a guarded trimmer is NOT a person actively shaving their face or neck"
            " - answer no.")
    assert rep["prompt_notes"]["false_positives_by_class"] == {"beard_trimmer": 20, "manikin": 3, "holding_razor": 1}
    assert rep["prompt_notes"]["added"] == [note]          # manikin: 3 FPs but only 12.5% of them
    assert ctx.prompt_notes() == ["Existing note.", note]
    assert note in ctx.vlm_prompt()
    assert apply_feedback(ctx, run)["prompt_notes"]["added"] == []
    assert ctx.prompt_notes() == ["Existing note.", note]


def test_model_scores_per_stage_and_pipeline(ctx):
    from autolabel.feedback.loop import apply_feedback

    wins = []
    for i in range(20):
        pos = i % 2 == 0
        stage = {"prefilter": 0.8 + 0.01 * i if pos else 0.1 + 0.01 * i,      # separates perfectly
                 "classifier": 0.3 + 0.03 * i,                                  # uninformative
                 "crops": 0.9 if pos else None}                                 # only on positives: one class
        wins.append((0.6 if i < 10 else 0.4, "shaving_face" if pos else "background", None, stage))
    run = _make_run(ctx, wins, route=False)              # unrouted: every review weighs 1
    rep = apply_feedback(ctx, run)

    assert rep["weights"]["source"].startswith("unweighted")
    ms = {(m["model_id"], m["source"]): m for m in ctx.store.model_scores(ctx.concept)}
    assert ms[("siglip-so400m", "feedback")]["value"] == pytest.approx(1.0)
    assert ms[("siglip-so400m", "feedback")]["n"] == 20 and ms[("siglip-so400m", "feedback")]["metric"] == "ap"
    assert ("qwen3vl-8b", "feedback") in ms and ("p-test", "feedback") in ms
    assert ("gdino-base", "feedback") not in ms
    assert set(rep["model_scores"]) == {"prefilter:siglip-so400m", "classifier:qwen3vl-8b", "pipeline:p-test"}
    assert rep["model_scores"]["pipeline:p-test"]["ap"] == pytest.approx(ms[("p-test", "feedback")]["value"])
    assert rep["silver"]["auto_pos_precision"]["n"] == 0 and rep["silver"]["auto_pos_precision"]["estimate"] is None


def test_end_to_end_with_simulated_reviews(ctx, media, tmp_path):
    from autolabel.feedback.loop import apply_feedback
    from autolabel.qc.reviewfile import export_csv, import_csv
    from autolabel.qc.router import route
    from autolabel.qc.simulate import simulate_review_csv

    media("vE", 60)
    ctx.store.add_gt(ctx.concept, "vE", [{"t0": 0.0, "t1": 80.0, "label": "shaving_face"},
                                         {"t0": 80.0, "t1": 120.0, "label": "beard_trimmer"}],
                     annotator="annotator1", source="gt", coverage=[(0.0, 240.0)])
    rows = []
    for i in range(60):
        if i < 20:
            s, lab = 0.55 + 0.022 * i, "shaving_face"
        elif i < 30:
            s, lab = 0.75 + 0.02 * (i - 20), "beard_trimmer" if i % 3 == 0 else "shaving_face"
        else:
            s, lab = 0.02 + 0.012 * (i - 30), None
        rows.append({"video_id": "vE", "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": s, "label": lab,
                     "stage_scores": {"classifier": s}})
    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, rows)
    st = route(ctx, run)
    assert st["by_status"]["review"] > 0

    n = export_csv(ctx, run, tmp_path / "review.csv")
    assert simulate_review_csv(ctx, run, tmp_path / "review.csv", tmp_path / "answered.csv") == n
    assert import_csv(ctx, run, tmp_path / "answered.csv") == n
    rep = apply_feedback(ctx, run)

    hidden = ctx.store.gt_window_labels(ctx.concept, "vE", 60, 4.0, sources=("gt",))
    review = ctx.store.gt_window_labels(ctx.concept, "vE", 60, 4.0, sources=("review",))
    reviewed = [i for i, lab in enumerate(review) if lab is not None]
    assert len(reviewed) == n and all(review[i] == hidden[i] for i in reviewed)
    assert rep["reviews"]["reviewers"] == {"simulated_gt": n}
    saved = json.loads((ctx.paths.reports / f"feedback-{run}.json").read_text())
    assert saved["run_id"] == run and saved["thresholds"] == rep["thresholds"]
    assert ctx.store.events(ctx.concept, "feedback")[-1]["payload"]["report"] == rep["report_path"]
