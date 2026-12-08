"""Label store: GT rasterisation, frozen splits, versioned thresholds, reviews, datasets, ledger and state."""
from __future__ import annotations

import sqlite3

import pytest

from autolabel.store import Store

C = "shaving_face"
W = 4.0


def seg(t0, t1, label):
    return {"t0": t0, "t1": t1, "label": label}


# ---- GT -------------------------------------------------------------------------------------------------
def test_gt_window_labels_none_without_coverage(ctx):
    assert ctx.store.gt_window_labels(C, "v", 3, W) == [None, None, None]
    # a segment alone does not mean a human looked at the window
    ctx.store.add_gt(C, "v", [seg(0, 12, "shaving_face")], "a", "gt", coverage=[])
    assert ctx.store.gt_window_labels(C, "v", 3, W) == [None, None, None]


def test_gt_window_labels_background_and_partial_coverage(ctx):
    ctx.store.add_gt(C, "v", [seg(4, 8, "shaving_face")], "a", "gt", coverage=[(0, 10)])
    # window 2 is half covered (>= half counts), window 3 was never looked at
    assert ctx.store.gt_window_labels(C, "v", 4, W) == ["background", "shaving_face", "background", None]


def test_review_labels_override_gt_when_requested(ctx):
    st = ctx.store
    st.add_gt(C, "v", [seg(0, 8, "shaving_face")], "a", "gt", coverage=[(0, 12)])
    st.add_gt(C, "v", [seg(4, 8, "holding_razor"), seg(8, 12, "shaving_face")], "qc", "review", coverage=[(4, 12)])
    assert st.gt_window_labels(C, "v", 3, W) == ["shaving_face", "shaving_face", "background"]   # default: GT only
    assert st.gt_window_labels(C, "v", 3, W, sources=("gt", "review")) == ["shaving_face", "holding_razor",
                                                                             "shaving_face"]
    assert st.gt_window_labels(C, "v", 4, W, sources=("review",)) == [None, "holding_razor", "shaving_face", None]


def test_clear_gt_only_touches_one_source(ctx):
    st = ctx.store
    st.add_gt(C, "v", [seg(0, 4, "shaving_face")], "a", "gt", coverage=[(0, 8)])
    st.add_gt(C, "v", [seg(4, 8, "manikin")], "qc", "review", coverage=[(4, 8)])
    st.clear_gt(C, "v", "gt")
    assert st.gt_videos(C, "gt") == [] and st.gt_videos(C, "review") == ["v"]
    assert [s["label"] for s in st.gt_segments(C, "v")] == ["manikin"]


def test_remove_gt_retracts_one_reviewed_window(ctx):
    st = ctx.store
    st.add_gt(C, "v", [seg(0, 4, "shaving_face")], "ann", "review", coverage=[(0, 4)])
    st.add_gt(C, "v", [], "ann", "review", coverage=[(4, 8)])                       # a background verdict
    st.add_gt(C, "v", [seg(0, 4, "shaving_face")], "bob", "review", coverage=[(0, 4)])
    st.remove_gt(C, "v", "review", "ann", 0.0, 4.0, label="shaving_face")
    st.remove_gt(C, "v", "review", "ann", 4.0, 8.0)                                 # label None: coverage only
    rows = st.q("SELECT annotator, t0 FROM gt_coverage ORDER BY id")
    assert rows == [{"annotator": "bob", "t0": 0.0}]
    assert [(s["annotator"], s["label"]) for s in st.gt_segments(C, "v")] == [("bob", "shaving_face")]


# ---- videos + membership ----------------------------------------------------------------------------------
def test_upsert_video_keeps_unspecified_fields_and_merges_meta(ctx):
    st = ctx.store
    st.upsert_video("v", source="youtube", title="t", duration=10.0, meta={"a": 1})
    added = st.get_video("v")["added_at"]
    st.upsert_video("v", path="/x.mp4", meta={"b": 2})
    v = st.get_video("v")
    assert (v["source"], v["title"], v["duration"], v["path"], v["added_at"]) == ("youtube", "t", 10.0, "/x.mp4", added)
    assert v["meta"] == {"a": 1, "b": 2}
    assert st.get_video("missing") is None


def test_concept_membership(ctx):
    st = ctx.store
    st.add_concept_video(C, "v", origin="sourced", status="discovered", info={"q": 1})
    st.add_concept_video(C, "v", origin="gt", status="downloaded")      # an existing row is kept as is
    st.set_concept_video(C, "v", "screened", info={"p": 0.9})           # info is merged
    (row,) = st.concept_videos(C)
    assert (row["origin"], row["status"], row["info"]) == ("sourced", "screened", {"q": 1, "p": 0.9})
    assert st.concept_videos(C, origin="gt") == [] and len(st.concept_videos(C, status="screened")) == 1


# ---- splits ---------------------------------------------------------------------------------------------
def test_splits_are_frozen_unless_forced(ctx):
    st = ctx.store
    assert st.set_splits(C, {"a": "seed", "b": "test"}) == 2
    assert st.set_splits(C, {"a": "seed", "c": "pool"}) == 2            # repeating the same split is fine
    with pytest.raises(ValueError, match="frozen"):
        st.set_splits(C, {"d": "pool", "b": "seed"})
    assert st.splits(C) == {"a": "seed", "b": "test", "c": "pool"}      # the failed call wrote nothing (not even d)
    st.set_splits(C, {"b": "seed"}, force=True)
    assert st.split_videos(C, "seed") == ["a", "b"] and st.split_videos(C, "test") == []
    assert st.splits("other_concept") == {}


# ---- runs, predictions, QC, reviews ------------------------------------------------------------------------
def _predict(ctx, n=3):
    run = ctx.store.new_run(C, "label", pipeline={"id": "p"})
    rows = [{"video_id": "v", "t0": i * W, "t1": (i + 1) * W, "score": 0.5, "label": "shaving_face",
             "stage_scores": {"classifier": 0.5}} for i in range(n)]
    ctx.store.add_predictions(run, C, rows)
    return run, ctx.store.predictions(run)


def test_runs_lifecycle(ctx):
    st = ctx.store
    r = st.new_run(C, "bakeoff", pipeline={"id": "p"}, params={"n": 1})
    assert st.run(r)["status"] == "running" and st.latest_run(C, "bakeoff") is None
    st.finish_run(r, stats={"ap": 0.9})
    got = st.latest_run(C, "bakeoff")
    assert (got["run_id"], got["stats"], got["pipeline"], got["params"]) == (r, {"ap": 0.9}, {"id": "p"}, {"n": 1})
    assert [x["run_id"] for x in st.runs(C, "bakeoff")] == [r] and st.run("nope") is None


def test_latest_run_breaks_same_second_ties(ctx):
    st = ctx.store
    first, second = st.new_run(C, "label"), st.new_run(C, "label")
    st.finish_run(first)
    st.finish_run(second)
    with st.tx() as db:   # both started within the same second (made deterministic here)
        db.execute("UPDATE runs SET started_at='2026-10-02T10:00:00'")
    assert st.latest_run(C, "label")["run_id"] == second


def test_predictions_and_qc_routing(ctx):
    run, preds = _predict(ctx)
    assert [p["qc_status"] for p in preds] == ["unrouted"] * 3
    assert preds[0]["stage_scores"] == {"classifier": 0.5} and preds[0]["attributes"] == {}
    ctx.store.set_qc([(preds[0]["id"], "review", "band"), (preds[1]["id"], "auto_accept", None)])
    routed = ctx.store.predictions(run, qc_status="review")
    assert [(p["id"], p["qc_reason"]) for p in routed] == [(preds[0]["id"], "band")]


def test_reviews_mark_predictions_reviewed(ctx):
    run, preds = _predict(ctx)
    ctx.store.set_qc([(p["id"], "review", "band") for p in preds[:2]])
    rid = preds[0]["id"]
    first = {"prediction_id": rid, "run_id": run, "reviewer": "ann", "verdict": "shaving_face"}
    assert ctx.store.add_reviews([first]) == 1
    status = {p["id"]: p["qc_status"] for p in ctx.store.predictions(run)}
    assert status == {rid: "reviewed", preds[1]["id"]: "review", preds[2]["id"]: "unrouted"}
    # the same reviewer changing their mind updates the verdict; a second reviewer adds a row
    ctx.store.add_reviews([{"prediction_id": rid, "run_id": run, "reviewer": "ann", "verdict": "holding_razor"},
                           {"prediction_id": rid, "run_id": run, "reviewer": "bob", "verdict": "shaving_face"}])
    revs = ctx.store.reviews(run)
    assert sorted((r["reviewer"], r["verdict"]) for r in revs) == [("ann", "holding_razor"), ("bob", "shaving_face")]
    assert all(r["id"] == rid and r["video_id"] == "v" and r["t0"] == 0.0 for r in revs)


# ---- thresholds, datasets, ledger, state ------------------------------------------------------------------
def test_thresholds_are_versioned(ctx):
    st = ctx.store
    assert st.thresholds(C, "p1") is None
    assert st.set_thresholds(C, "p1", 0.1, 0.9) == 1
    assert st.set_thresholds(C, "p1", 0.2, 0.8, info={"why": "feedback"}) == 2
    assert st.set_thresholds(C, "p2", 0.3, 0.7) == 1                    # versions are per pipeline
    t = st.thresholds(C, "p1")
    assert (t["low"], t["high"], t["version"], t["info"]) == (0.2, 0.8, 2, {"why": "feedback"})
    assert len(st.q("SELECT * FROM thresholds WHERE pipeline_id='p1'")) == 2   # history is kept


def test_datasets_are_versioned(ctx):
    st = ctx.store
    assert st.next_dataset_version(C) == 1
    assert st.add_dataset(C, 1, "/m1.jsonl", "ab" * 32, {"windows": 10}) == f"{C}-v1"
    assert st.next_dataset_version(C) == 2
    st.add_dataset(C, 2, "/m2.jsonl", "cd" * 32, {"windows": 12})
    assert [(d["version"], d["sha256"][:2], d["stats"]["windows"]) for d in st.datasets(C)] == [(1, "ab", 10),
                                                                                              (2, "cd", 12)]
    with pytest.raises(sqlite3.IntegrityError):                          # a version is never overwritten
        st.add_dataset(C, 2, "/other.jsonl", "ef" * 32, {})


def test_net_ledger_totals_and_since_hours(ctx):
    st = ctx.store
    st.add_net("r1", "v1", "video", 100)
    st.add_net("r1", "v2", "video", 50)
    st.add_net("r2", None, "storyboard", 7)
    with st.tx() as db:   # age one entry by two days
        db.execute("UPDATE net_ledger SET ts = ts - 2 * 86400 WHERE video_id = 'v2'")
    assert st.net_bytes() == 157 and st.net_bytes(run_id="r1") == 150
    assert st.net_bytes(since_hours=24) == 107 and st.net_bytes(run_id="r1", since_hours=24) == 100
    assert st.net_bytes(run_id="nope") == 0


def test_state_and_prompt_notes(ctx):
    st = ctx.store
    assert st.get_state(C, "prompt_notes", []) == [] and ctx.prompt_notes() == []
    st.set_state(C, "prompt_notes", ["note 1"])
    st.set_state(C, "prompt_notes", ["note 1", "note 2"])
    st.set_state(C, "champion", {"model": "qwen3vl-8b", "ap": 0.87})
    assert st.get_state(C, "prompt_notes") == ["note 1", "note 2"]
    assert st.get_state(C, "champion")["model"] == "qwen3vl-8b" and st.get_state("other", "champion") is None
    assert ctx.prompt_notes() == ["note 1", "note 2"] and "note 2" in ctx.vlm_prompt()


def test_model_scores_upsert_per_source(ctx):
    st = ctx.store
    st.upsert_model_score(C, "m", "ap", 0.8, 100, "bakeoff")
    st.upsert_model_score(C, "m", "ap", 0.85, 120, "bakeoff")
    st.upsert_model_score(C, "m", "ap", 0.83, 50, "feedback")
    assert [(r["source"], r["value"], r["n"]) for r in st.model_scores(C)] == [("bakeoff", 0.85, 120),
                                                                              ("feedback", 0.83, 50)]


def test_events_and_persistence(ctx):
    ctx.store.log(C, "x", {"a": 1})
    ctx.store.log(C, "y", {"b": 2})
    assert [(e["kind"], e["payload"]) for e in ctx.store.events(C)] == [("x", {"a": 1}), ("y", {"b": 2})]
    assert len(ctx.store.events(C, "y")) == 1
    ctx.store.set_state(C, "k", 1)
    assert Store(ctx.paths.store_db).get_state(C, "k") == 1             # a second connection sees committed data
