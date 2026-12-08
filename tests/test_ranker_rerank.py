"""Ranker: shadow scoring on reviewed windows, recency decay, the switch rule (margin + support + bootstrap lower
bound), budget, calibration refit, logging. Fake model clients only (no GPU, no network)."""
from __future__ import annotations

import pytest

from autolabel.orchestrator import ranker
from autolabel.orchestrator.executor import Executor
from autolabel.orchestrator.pipeline import Pipeline, Stage

DAY = 86400.0
T0 = 1_800_000_000.0
POOL = [f"p{k}" for k in range(6)]
POS = {"p0": {1, 2, 3}, "p1": {4, 5, 6}, "p2": {0, 1, 7}, "p3": {2, 3, 8, 9}, "p4": {5, 6}, "p5": {0, 4, 8}}
MODELS = ["qwen3vl-8b", "qwen2.5vl-7b"]


def is_pos(v, i):
    return i in POS.get(v, ())


def perfect(v, i):
    return 0.95 if is_pos(v, i) else 0.05


def noisy(v, i):   # qwen2.5: half the negatives look positive
    if is_pos(v, i):
        return 0.6 + 0.01 * (i % 3)
    return 0.7 if (i + int(v[1])) % 2 == 0 else 0.2


def slightly_better(v, i):   # like noisy, but one fewer confusion per video: a small gain only
    if not is_pos(v, i) and (i + int(v[1])) % 2 == 0 and i == min(j for j in range(10) if not is_pos(v, j)
                                                                   and (j + int(v[1])) % 2 == 0):
        return 0.1
    return noisy(v, i)


def mixed(v, i):   # perfect on one video, one extra miss on another, noisy elsewhere: a gain driven by one video
    if v == "p0":
        return perfect(v, i)
    if v == "p1" and is_pos(v, i) and i == min(POS[v]):
        return 0.1
    return noisy(v, i)


CURRENT = Pipeline("vlm:qwen2.5vl-7b", "temporal_segment", [Stage("qwen2.5vl-7b", "classify_windows", "classifier")],
                   notes="bake-off winner")


@pytest.fixture
def world(ctx, media, fake_client, monkeypatch):
    for k, v in enumerate(POOL):
        media(v, 10, f"ch{k}")
    ctx.store.set_splits(ctx.concept, {v: "pool" for v in POOL})
    ctx.store.set_state(ctx.concept, "current_pipeline", CURRENT.to_dict())
    clients = {"qwen3vl-8b": fake_client("qwen3vl-8b", perfect), "qwen2.5vl-7b": fake_client("qwen2.5vl-7b", noisy)}
    monkeypatch.setattr(ctx, "client", lambda mid: clients[mid])
    return clients


def label_and_review(ctx, vids=POOL, windows=None):
    """A real label run of the current pipeline (fills its stage cache), every chosen window reviewed by GT."""
    cur = ranker.Pipeline.from_dict(ctx.store.get_state(ctx.concept, "current_pipeline"))
    out = Executor(ctx, manage_models=False).run(cur, vids, kind="label")
    rid = out["run_id"]
    preds = ctx.store.predictions(rid)
    keep = [p for p in preds if windows is None or p["window_id"] in windows]
    ctx.store.add_reviews([{"prediction_id": p["id"], "run_id": rid, "reviewer": "alice",
                            "verdict": "shaving_face" if is_pos(p["video_id"], p["window_id"]) else "background"}
                           for p in keep])
    return rid


def ex(ctx):
    return Executor(ctx, manage_models=False)


def test_switches_when_a_shadow_model_is_clearly_better_with_support(ctx, world):
    rid = label_and_review(ctx)
    calls_before = world["qwen2.5vl-7b"].calls
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0)

    assert world["qwen2.5vl-7b"].calls == calls_before   # the current pipeline was served from its cache
    assert world["qwen3vl-8b"].calls == len(POOL)        # the candidate scored only the reviewed windows, once
    by = {r["id"]: r for r in rep["ranking"]}
    assert by["vlm:qwen3vl-8b"]["value"] == pytest.approx(1.0)
    assert by["vlm:qwen2.5vl-7b"]["value"] < 0.8
    assert by["vlm:qwen3vl-8b"]["support"] == 60 and by["vlm:qwen3vl-8b"]["eligible"]
    d = rep["decision"]
    assert d["switch"] and d["to"] == "vlm:qwen3vl-8b" and d["gain"] > 0.2 and d["lcb"] > 0
    assert rep["switched"] and rep["current_before"] == "vlm:qwen2.5vl-7b" and rep["current_after"] == "vlm:qwen3vl-8b"
    assert "switch vlm:qwen2.5vl-7b -> vlm:qwen3vl-8b" in d["reasons"][-1]

    cur = ctx.store.get_state(ctx.concept, "current_pipeline")
    assert cur["id"] == "vlm:qwen3vl-8b"
    assert cur["calibration"] is not None and cur["calibration"]["x"] == "logit"   # Platt refit on the reviews
    assert rep["calibration"]["source"].startswith("Platt refit on 60 reviewed windows")

    scores = {(r["model_id"], r["source"]): r for r in ctx.store.model_scores(ctx.concept)}
    assert scores[("vlm:qwen3vl-8b", "feedback_ranked")]["value"] == pytest.approx(1.0)
    assert scores[("vlm:qwen3vl-8b", "feedback_ranked")]["n"] == 60
    ev = ctx.store.events(ctx.concept, "rerank")
    assert len(ev) == 1 and ev[0]["payload"]["switched"] and ev[0]["payload"]["to"] == "vlm:qwen3vl-8b"
    hist = ctx.store.get_state(ctx.concept, "ranking_history")
    assert [h["run_id"] for h in hist] == [rid] and hist[0]["switched"]
    assert ctx.store.get_state(ctx.concept, f"ranking_shadow:{rid}")["scores"].keys() >= {"vlm:qwen3vl-8b"}

    # the planner's prior now trusts the review-ranked score first
    from autolabel.orchestrator.planner import enumerate_candidates, prior_rank
    assert prior_rank(ctx, enumerate_candidates(ctx, include=MODELS))[0].id == "vlm:qwen3vl-8b"


def test_does_not_switch_on_insufficient_support(ctx, world):
    rid = label_and_review(ctx, vids=POOL[:2], windows={0, 1, 2, 3, 4, 5})   # 12 windows on 2 videos
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0)
    assert not rep["switched"] and not rep["decision"]["switch"]
    by = {r["id"]: r for r in rep["ranking"]}
    assert by["vlm:qwen3vl-8b"]["value"] > by["vlm:qwen2.5vl-7b"]["value"]   # better, but on too little evidence
    assert not by["vlm:qwen3vl-8b"]["eligible"] and "min_support" in by["vlm:qwen3vl-8b"]["why_not"]
    assert "enough recent review support" in rep["decision"]["reasons"][0]
    assert ctx.store.get_state(ctx.concept, "current_pipeline")["id"] == CURRENT.id
    ev = ctx.store.events(ctx.concept, "rerank")
    assert len(ev) == 1 and ev[0]["payload"]["switched"] is False and ev[0]["payload"]["reasons"]


def test_does_not_switch_on_too_few_videos_even_with_support(ctx, world):
    rid = label_and_review(ctx, vids=POOL[:2])   # 20 windows, 2 videos
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0, min_support=10)
    assert not rep["switched"]
    assert any("min_videos" in r for r in rep["decision"]["reasons"])


def test_small_gain_below_margin_does_not_switch(ctx, world, fake_client):
    world["qwen3vl-8b"] = fake_client("qwen3vl-8b", slightly_better)
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0, margin=0.2)
    d = rep["decision"]
    assert d["top"] == "vlm:qwen3vl-8b" and 0 < d["gain"] < 0.2 and not d["switch"]
    assert any("below the margin" in r for r in d["reasons"])
    assert ctx.store.get_state(ctx.concept, "current_pipeline")["id"] == CURRENT.id


def test_uncertain_gain_does_not_switch_without_a_positive_lower_bound(ctx, world, fake_client):
    world["qwen3vl-8b"] = fake_client("qwen3vl-8b", mixed)
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0)   # default margin / confidence
    d = rep["decision"]
    assert d["top"] == "vlm:qwen3vl-8b" and d["gain"] > 0.1 and not d["switch"]   # big gain, but from one video
    assert d["lcb"] is not None and d["lcb"] <= 0 and any("lower bound" in r for r in d["reasons"])


def test_current_first_keeps_it(ctx, world, fake_client):
    world["qwen2.5vl-7b"] = fake_client("qwen2.5vl-7b", perfect)
    world["qwen3vl-8b"] = fake_client("qwen3vl-8b", noisy)
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0)
    assert not rep["switched"] and rep["ranking"][0]["id"] == CURRENT.id
    assert "ranks first" in rep["decision"]["reasons"][0]


def test_decay_factor():
    assert ranker.decay_factor(0, 0, 3, 14) == 1.0
    assert ranker.decay_factor(3, 0, 3, 14) == pytest.approx(0.5)
    assert ranker.decay_factor(0, 14, 3, 14) == pytest.approx(0.5)
    assert ranker.decay_factor(3, 14, 3, 14) == pytest.approx(0.25)
    assert ranker.decay_factor(6, 100, 3, None) == pytest.approx(0.25)   # time decay off
    assert ranker.decay_factor(6, 100, 0, 0) == 1.0


def test_older_rounds_are_pooled_with_decayed_weight(ctx, world):
    r1 = label_and_review(ctx, vids=POOL[:3])
    rep1 = ranker.rerank(ctx, r1, include=MODELS, executor=ex(ctx), now_ts=T0, margin=10)   # never switch
    assert [r["run_id"] for r in rep1["rounds"]] == [r1]
    r2 = label_and_review(ctx, vids=POOL[3:])
    rep2 = ranker.rerank(ctx, r2, include=MODELS, executor=ex(ctx), now_ts=T0 + 14 * DAY, margin=10)
    rounds = {r["run_id"]: r for r in rep2["rounds"]}
    expect = 0.5 ** (1 / 3) * 0.5   # one round ago (half-life 3 rounds) and 14 days ago (half-life 14 days)
    assert rounds[r1]["decay"] == pytest.approx(expect) and rounds[r2]["decay"] == 1.0
    by = {r["id"]: r for r in rep2["ranking"]}
    assert by[CURRENT.id]["support"] == pytest.approx(30 * expect + 30, abs=1e-3)
    assert by[CURRENT.id]["rounds"] == 2
    assert [h["run_id"] for h in ctx.store.get_state(ctx.concept, "ranking_history")] == [r1, r2]

    # a round far beyond the horizon no longer counts at all
    rep3 = ranker.rerank(ctx, r2, include=MODELS, executor=ex(ctx), now_ts=T0 + 400 * DAY, margin=10)
    assert [r["run_id"] for r in rep3["rounds"]] == [r2]


def test_rerun_on_the_same_run_is_idempotent(ctx, world):
    rid = label_and_review(ctx)
    ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0, margin=10)
    n = world["qwen3vl-8b"].calls
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0, margin=10)
    assert world["qwen3vl-8b"].calls == n   # scores kept from the first rerank
    assert len(ctx.store.get_state(ctx.concept, "ranking_history")) == 1
    assert len(rep["rounds"]) == 1


def test_gpu_budget_skips_expensive_candidates_but_scores_the_cached_current(ctx, world, monkeypatch):
    # memory off: with it on, the memory synced from these reviews may re-prompt every VLM window, and the estimate
    # rightly counts the current pipeline's windows too (tests/test_fix2_orchestrator.py)
    monkeypatch.setenv("AUTOLABEL_MEMORY", "0")
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0, max_new_windows=10)
    assert world["qwen3vl-8b"].calls == 0
    assert "over the GPU budget" in rep["skipped"]["vlm:qwen3vl-8b"]
    by = {r["id"]: r for r in rep["ranking"]}
    assert by[CURRENT.id]["value"] is not None and by["vlm:qwen3vl-8b"]["value"] is None
    assert not rep["switched"] and rep["budget"]["used_windows"] == 0

    # next time the budget allows it: the candidate is backfilled on the same reviewed windows and wins
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0)
    assert rep["switched"] and rep["budget"]["used_windows"] == 60


def test_dry_run_writes_nothing(ctx, world):
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0, dry_run=True)
    assert rep["decision"]["switch"] and not rep["switched"] and rep["current_after"] == "vlm:qwen3vl-8b"
    assert ctx.store.get_state(ctx.concept, "current_pipeline")["id"] == CURRENT.id
    assert ctx.store.events(ctx.concept, "rerank") == []
    assert ctx.store.get_state(ctx.concept, "ranking_history") is None
    assert not any(r["source"] == "feedback_ranked" for r in ctx.store.model_scores(ctx.concept))


def test_calibration_kept_when_too_few_reviewed_windows_per_class(ctx, world):
    rid = label_and_review(ctx)
    bake = {"a": 2.0, "b": -1.0, "x": "logit", "eps": 1e-4}
    cand = Pipeline("vlm:qwen3vl-8b", "temporal_segment", [Stage("qwen3vl-8b", "classify_windows", "classifier")],
                    calibration=bake)
    rep = ranker.rerank(ctx, rid, include=MODELS, candidates=[cand], executor=ex(ctx), now_ts=T0,
                        calib_min_per_class=1000)
    assert rep["switched"]
    assert ctx.store.get_state(ctx.concept, "current_pipeline")["calibration"] == bake
    assert rep["calibration"]["source"].startswith("kept bake-off calibration")


def test_disabled_ranking_does_nothing(ctx, world):
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), enabled=False)
    assert rep["switched"] is False and "disabled" in rep["skipped"]
    assert world["qwen3vl-8b"].calls == 0 and ctx.store.events(ctx.concept, "rerank") == []


def test_students_and_unfitted_cascades_are_skipped(ctx, world):
    rid = label_and_review(ctx)
    cascade = Pipeline("cascade:siglip-so400m>qwen3vl-8b@r0.95", "temporal_segment", [
        Stage("siglip-so400m", "zero_shot_windows", "prefilter", {"recall": 0.95}),
        Stage("qwen3vl-8b", "classify_windows", "classifier")])
    rep = ranker.rerank(ctx, rid, include=MODELS + ["siglip-so400m"], candidates=[cascade], executor=ex(ctx),
                        now_ts=T0, margin=10)
    assert "threshold not fitted" in rep["skipped"][cascade.id]

    from autolabel.models.registry import ModelEntry
    sid = "student-shaving_face-v1"
    ctx.registry.entries[sid] = ModelEntry(id=sid, kind="inprocess", adapter="student", version="v1",
                                           tasks=["classify_windows"], roles=["classifier", "prefilter"],
                                           label_types=["temporal_segment"], concept=ctx.concept,
                                           params={"feature_model": "siglip-so400m", "weights": "/x.npz"})
    rep = ranker.rerank(ctx, rid, include=MODELS + ["siglip-so400m"], executor=ex(ctx), now_ts=T0, margin=10)
    assert "in-sample" in rep["skipped"][f"student:{sid}"]


def test_format_ranking_lists_the_decision(ctx, world):
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=ex(ctx), now_ts=T0)
    txt = ranker.format_ranking(rep)
    assert "SWITCHED" in txt and "vlm:qwen3vl-8b" in txt and "eligible" in txt
