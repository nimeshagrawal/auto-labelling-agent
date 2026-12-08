"""Reviewer-named look-alikes: `other:<name>` verdicts are background for GT and scoring, keep the name on the
review row, and feed back as prompt notes and proposed hard_negatives (fakes only: no GPU, network or docker)."""
from __future__ import annotations

import csv
import sqlite3

import pytest

from autolabel.schema import BACKGROUND

PIPE = {"id": "p-test", "label_type": "temporal_segment", "stages": [
    {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}


def _run(ctx, wins, vid="vL"):
    """wins: [(score, verdict text)]; every window answered by 'alice' through the review CSV import."""
    from autolabel.qc.reviewfile import import_csv

    rows = [{"video_id": vid, "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": s, "label": None}
            for i, (s, _) in enumerate(wins)]
    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, rows)
    path = ctx.paths.qc / f"{run}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_id", "verdict", "reviewer"])
        w.writeheader()
        for p, (_, v) in zip(ctx.store.predictions(run), wins):
            w.writerow({"task_id": p["id"], "verdict": v, "reviewer": "alice"})
    import_csv(ctx, run, path)
    return run


@pytest.mark.parametrize("raw,want", [
    ("other:towel_hanging", (BACKGROUND, "towel_hanging")),
    (" Other: Towel Hanging ", (BACKGROUND, "towel_hanging")),
    ("other:towel-hanging", (BACKGROUND, "towel_hanging")),
    ("other:beard_trimmer", ("beard_trimmer", None)),        # already a hard_negative: stored as that label
    ("other:background", (BACKGROUND, None)),
    ("other", (BACKGROUND, None)),
    ("yes", ("shaving_face", None)),
    ("manikin", ("manikin", None)),
    ("other:shaving_face", None),                            # the concept itself is not a look-alike
    ("other:unsure", None),
    ("other:", None),
    ("other:1towel", None),
    ("other:towel/hanging", None),
    ("towel_hanging", None),                                  # a bare unknown name is still refused
])
def test_parse_verdict(ctx, raw, want):
    from autolabel.qc.reviewfile import normalise_verdict, parse_verdict, verdict_text

    assert parse_verdict(ctx.spec, raw) == want
    assert normalise_verdict(ctx.spec, raw) == (None if want is None else want[0])
    if want is not None:
        assert parse_verdict(ctx.spec, verdict_text(*want)) == want      # round trip through the CSV cell


def test_import_keeps_the_name_and_stores_background(ctx):
    run = _run(ctx, [(0.9, "other:towel_hanging"), (0.8, "no"), (0.7, "yes")])
    got = [(r["verdict"], r["lookalike"]) for r in ctx.store.reviews(run)]
    assert got == [(BACKGROUND, "towel_hanging"), (BACKGROUND, None), ("shaving_face", None)]


def test_invalid_name_fails_the_whole_import(ctx, tmp_path):
    from autolabel.qc.reviewfile import import_csv

    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, [{"video_id": "v", "t0": 0.0, "t1": 4.0, "score": 0.9}])
    pid = ctx.store.predictions(run)[0]["id"]
    path = tmp_path / "r.csv"
    path.write_text(f"task_id,verdict\n{pid},other:shaving_face\n")
    with pytest.raises(ValueError, match="other:<look_alike>"):
        import_csv(ctx, run, path)
    assert ctx.store.reviews(run) == []


def test_old_store_gets_the_lookalike_column(tmp_path):
    from autolabel.store import Store

    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE reviews(id INTEGER PRIMARY KEY, prediction_id INTEGER, run_id TEXT, reviewer TEXT, "
                "verdict TEXT, created_at TEXT, UNIQUE(prediction_id, reviewer))")
    con.commit()
    con.close()
    st = Store(db)
    assert "lookalike" in {r["name"] for r in st.q("PRAGMA table_info(reviews)")}


def test_dominant_named_lookalike_gets_a_note_and_is_proposed(ctx):
    from autolabel.feedback.loop import apply_feedback

    wins = [(0.95, "other:towel_hanging")] * 6 + [(0.9, "beard_trimmer")] * 2 + [(0.92, "other:wiping_counter")] * 2
    wins += [(0.97, "yes")] * 5 + [(0.2, "other:towel_hanging")] + [(0.85, "no")] * 3   # plain background FPs
    run = _run(ctx, wins)
    rep = apply_feedback(ctx, run)

    note = "Important: towel hanging is NOT a person actively shaving their face or neck - answer no."
    pn = rep["prompt_notes"]
    assert pn["false_positives_by_class"] == {"towel_hanging": 6, "beard_trimmer": 2, "wiping_counter": 2}
    assert pn["added"] == [note]                        # 6 of 10 named FPs; the others are below min_count
    assert ctx.prompt_notes() == [note] and note in ctx.vlm_prompt()
    assert rep["verdicts"]["background"] == 12 and rep["lookalikes"] == {"towel_hanging": 7, "wiping_counter": 2}

    prop = rep["proposed_hard_negatives"]
    assert [p["name"] for p in prop] == ["towel_hanging", "wiping_counter"]
    top = prop[0]
    assert (top["windows"], top["false_positives"], top["prompt_note"], top["words"]) == (7, 6, True, "towel hanging")
    assert len(top["examples"]) == 5 and top["examples"][0]["score"] == 0.95 and top["examples"][-1]["t0"] >= 0
    assert prop[1]["prompt_note"] is False and prop[1]["yaml"].startswith("wiping_counter: ")

    # named windows are plain background for GT
    assert ctx.store.gt_window_labels(ctx.concept, "vL", len(wins), 4.0, sources=("review",))[0] == BACKGROUND
    ev = ctx.store.events(ctx.concept, "feedback")[-1]
    assert ev["payload"]["proposed_hard_negatives"] == ["towel_hanging", "wiping_counter"]
    # no config is written: the spec's hard_negatives are unchanged
    assert "towel_hanging" not in ctx.spec.hard_negatives


def test_feedback_summary_lists_proposals(ctx):
    from autolabel.feedback.loop import apply_feedback
    from autolabel.report import feedback_summary

    rep = apply_feedback(ctx, _run(ctx, [(0.95, "other:towel_hanging")] * 3))
    assert any("proposed hard_negative `towel_hanging`" in line for line in feedback_summary(rep))


def test_majority_name_wins_among_background_votes(ctx):
    from autolabel.feedback.loop import consolidated_windows

    run = _run(ctx, [(0.9, "other:towel_hanging")])
    pid = ctx.store.predictions(run)[0]["id"]
    ctx.store.add_reviews([{"prediction_id": pid, "run_id": run, "reviewer": r, "verdict": BACKGROUND,
                            "lookalike": n} for r, n in (("bob", "towel_hanging"), ("carl", "paper_roll"))])
    (w,) = consolidated_windows(ctx, run)
    assert w["verdict"] == BACKGROUND and w["lookalike"] == "towel_hanging"
