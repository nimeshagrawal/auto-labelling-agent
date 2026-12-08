"""Screening funnel: GT calibration, decisions, statuses, fail-safes (fake LLM + fake storyboard scores)."""
from __future__ import annotations

import json
import re

import pytest

from autolabel.netbudget import BudgetExceeded
from autolabel.screening import funnel
from autolabel.screening.funnel import positive_seconds, run_screen
from autolabel.sourcing.youtube import YouTube, YouTubeError


def write_info(ctx, vid, title):
    d = ctx.paths.media / vid
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{vid}.info.json").write_text(json.dumps({"id": vid, "title": title, "duration": 200}))


def gt_video(ctx, vid, segs, title):
    """GT video with local metadata and a (dummy) storyboard file."""
    ctx.store.upsert_video(vid, source="local", title=title, duration=120)
    ctx.store.add_gt(ctx.concept, vid, [{"t0": a, "t1": b, "label": lab} for a, b, lab in segs], "ann", "gt", [(0, 120)])
    write_info(ctx, vid, title)
    (ctx.paths.media / vid / f"{vid}.sb0.mhtml").write_bytes(b"x")


def candidate(ctx, vid, title, info=True):
    ctx.store.upsert_video(vid, source="youtube", title=title, duration=200)
    ctx.store.add_concept_video(ctx.concept, vid, origin="sourced", status="discovered")
    if info:
        write_info(ctx, vid, title)


@pytest.fixture
def models(ctx, fake_client, monkeypatch):
    """Fake LLM (p by title) and fake storyboard scores (by video id); records which videos got storyboards."""
    from autolabel.models.contract import InferResponse, WindowResult

    st = {"p": {}, "sb": {}, "sb_calls": [], "llm_up": True}

    class TextClient(fake_client):
        def infer(self, req):
            if not st["llm_up"]:
                raise RuntimeError("connection refused")
            titles = [re.search(r"Title: (.*)", t).group(1) for t in req.texts]
            return InferResponse(model_id="qwen3vl-8b", version="t", task=req.task,
                                 results=[WindowResult(score=st["p"].get(t)) for t in titles])

    monkeypatch.setattr(ctx, "client", lambda mid: TextClient(mid, lambda v, w: 0.0))

    def fake_sb(ctx_, vids, model_id):
        st["sb_calls"].extend(vids)
        return {v: {"score": st["sb"].get(v), "n_tiles": 10 if v in st["sb"] else 0} for v in vids}
    monkeypatch.setattr(funnel, "screen_storyboards", fake_sb)
    return st


def add_gt_set(ctx, models):
    pos_p, pos_sb = [0.95, 0.9, 0.8, 0.7, 0.35], [-5.0, -4.0, -3.0, -2.0, -1.0]
    for i, (p, s) in enumerate(zip(pos_p, pos_sb)):
        segs = [(10, 20, "shaving_face"), (15, 30, "shaving_face")] if i == 0 else [(10, 40, "shaving_face")]
        gt_video(ctx, f"g{i}", segs, f"gt shave {i}")
        models["p"][f"gt shave {i}"], models["sb"][f"g{i}"] = p, s
    gt_video(ctx, "n1", [(0, 10, "shaving_face"), (10, 50, "beard_trimmer")], "gt neg 1")   # 10 s < 16 s
    gt_video(ctx, "n2", [], "gt neg 2")
    models["p"].update({"gt neg 1": 0.6, "gt neg 2": 0.1})
    models["sb"].update({"n1": -4.5, "n2": -7.0})


def test_positive_seconds_merges_overlaps(ctx):
    ctx.store.add_gt(ctx.concept, "x", [{"t0": 10, "t1": 20, "label": "shaving_face"},
                                        {"t0": 15, "t1": 30, "label": "shaving_face"},
                                        {"t0": 40, "t1": 90, "label": "applying_lather"}], "a", "gt", [(0, 100)])
    assert positive_seconds(ctx, "x") == 20.0


def test_calibrated_thresholds_and_decisions(ctx, models):
    add_gt_set(ctx, models)
    for vid, title, p, s in [("c_low_text", "low", 0.45, -1.0), ("c_ok", "ok", 0.6, -2.0), ("c_sb_low", "sblow", 0.9, -6.0),
                             ("c_edge", "edge", 0.495, -3.0), ("c_nosb", "nosb", 0.7, None)]:
        candidate(ctx, vid, title)
        models["p"][title] = p
        if s is not None:
            models["sb"][vid] = s
    out = run_screen(ctx, fetch=False)
    thr = out["thresholds"]
    assert thr["text"] == pytest.approx(0.49) and thr["sb"] == pytest.approx(-4.6)   # P10 of the 5 positive GT videos
    assert thr["gt_videos"] == 7 and thr["gt_positive"] == 5
    d = {v: x["decision"] for v, x in out["decisions"].items()}
    assert d == {"c_low_text": "text_reject", "c_ok": "accept", "c_sb_low": "sb_reject", "c_edge": "accept",
                 "c_nosb": "accept"}
    assert "c_low_text" not in models["sb_calls"] and "g0" in models["sb_calls"]   # no storyboard for text rejects
    status = {r["video_id"]: r for r in ctx.store.concept_videos(ctx.concept)}
    assert {v for v, r in status.items() if r["status"] == "screened_in"} == {"c_ok", "c_edge", "c_nosb"}
    assert status["c_sb_low"]["status"] == "screened_out" and status["c_sb_low"]["info"]["sb"] == -6.0
    info = status["c_ok"]["info"]
    assert info["text"] == 0.6 and info["decision"] == "accept" and info["screen_run"] == out["run_id"]
    assert info["screen_score"] > status["c_edge"]["info"]["screen_score"]
    assert out["counts"] == {"text_reject": 1, "accept": 3, "sb_reject": 1}
    rep = json.loads(open(out["report"]).read())
    assert rep["thresholds"] == thr and set(rep["decisions"]) == set(d) and rep["gt"]["sb_auc"] == pytest.approx(0.9)
    assert rep["gt"]["text_auc"] == pytest.approx(0.9)   # 9 of 10 positive/negative pairs ordered right
    assert out["report"].startswith(str(ctx.paths.reports / "screen-"))
    assert ctx.store.latest_run(ctx.concept, "screen")["status"] == "done"


def test_without_gt_defaults_and_deferral(ctx, models):
    for vid, title, p, s in [("a", "a", 0.7, -50.0), ("b", "b", 0.45, 0.0), ("c", "c", None, 0.0)]:
        candidate(ctx, vid, title)
        models["p"][title] = p
        models["sb"][vid] = s
    out = run_screen(ctx, fetch=False)
    assert out["thresholds"]["text"] == 0.5 and out["thresholds"]["sb"] is None and out["thresholds"]["kw"] is None
    d = {v: x["decision"] for v, x in out["decisions"].items()}
    assert d == {"a": "accept", "b": "text_reject", "c": "deferred"}   # storyboards only rank without GT
    status = {r["video_id"]: r["status"] for r in ctx.store.concept_videos(ctx.concept)}
    assert status == {"a": "screened_in", "b": "screened_out", "c": "discovered"}


def test_llm_down_uses_gt_calibrated_keywords(ctx, models):
    add_gt_set(ctx, models)
    models["llm_up"] = False
    candidate(ctx, "kw_yes", "straight razor shave")
    candidate(ctx, "kw_no", "pasta night")
    out = run_screen(ctx, fetch=False)
    assert out["thresholds"]["text"] == 0.5 and out["thresholds"]["kw"] == pytest.approx(0.5)
    assert {v: x["decision"] for v, x in out["decisions"].items()} == {"kw_yes": "accept", "kw_no": "text_reject"}
    assert any("LLM" in w for w in out["warnings"])


def test_fetch_failures_retry_then_unavailable(ctx, models, monkeypatch):
    calls = {"meta": [], "sb": []}

    def fake_meta(self, vid, subs=True):
        calls["meta"].append(vid)
        if vid == "dead":
            raise YouTubeError("dead: Video unavailable")
        write_info(ctx, vid, vid)
        return ctx.paths.media / vid / f"{vid}.info.json"

    monkeypatch.setattr(YouTube, "fetch_metadata", fake_meta)
    monkeypatch.setattr(YouTube, "fetch_storyboard", lambda self, vid: calls["sb"].append(vid))
    for vid, p in [("good", 0.9), ("meh", 0.2), ("dead", 0.9)]:
        candidate(ctx, vid, vid, info=False)
        models["p"][vid] = p
    out = run_screen(ctx)
    assert sorted(calls["meta"]) == ["dead", "good", "meh"] and calls["sb"] == ["good"]   # storyboards: survivors only
    assert out["decisions"]["dead"]["decision"] == "deferred" and out["decisions"]["dead"]["screen_attempts"] == 1
    for attempt in (2, 3):
        out = run_screen(ctx)   # default ids: still 'discovered' -> only 'dead'
        assert list(out["decisions"]) == ["dead"]
    assert out["decisions"]["dead"]["decision"] == "unavailable"
    status = {r["video_id"]: r["status"] for r in ctx.store.concept_videos(ctx.concept)}
    assert status == {"good": "screened_in", "meh": "screened_out", "dead": "screened_out"}


def test_budget_halt_defers_the_rest(ctx, models, monkeypatch):
    ctx.cfg["network"]["max_workers"] = 1   # deterministic order

    def fake_meta(self, vid, subs=True):
        if vid == "b":
            raise BudgetExceeded("b: would exceed this run's cap")
        write_info(ctx, vid, vid)

    monkeypatch.setattr(YouTube, "fetch_metadata", fake_meta)
    monkeypatch.setattr(YouTube, "fetch_storyboard", lambda self, vid: None)
    for vid in "abc":
        candidate(ctx, vid, vid, info=False)
        models["p"][vid] = 0.9
    out = run_screen(ctx)
    assert {v: x["decision"] for v, x in out["decisions"].items()} == {"a": "accept", "b": "deferred", "c": "deferred"}
    assert any("budget" in w for w in out["warnings"])
    assert {r["video_id"] for r in ctx.store.concept_videos(ctx.concept, status="discovered")} == {"b", "c"}


def test_no_fetch_defers_videos_without_local_metadata(ctx, models):
    candidate(ctx, "local_meta", "local meta")
    candidate(ctx, "title_only", "barber shave", info=False)            # search title only: would pass the LLM
    models["p"].update({"local meta": 0.9, "barber shave": 0.9})
    out = run_screen(ctx, fetch=False)
    d = out["decisions"]
    assert d["local_meta"]["decision"] == "accept"
    assert d["title_only"]["decision"] == "deferred" and d["title_only"]["reason"] == "no local metadata"
    assert any("no local metadata" in w for w in out["warnings"])
    status = {r["video_id"]: r["status"] for r in ctx.store.concept_videos(ctx.concept)}
    assert status == {"local_meta": "screened_in", "title_only": "discovered"}

    write_info(ctx, "title_only", "barber shave")                       # metadata arrives: the next run decides it
    out = run_screen(ctx, fetch=False)
    assert list(out["decisions"]) == ["title_only"] and out["decisions"]["title_only"]["decision"] == "accept"
