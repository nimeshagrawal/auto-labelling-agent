"""autolabel.bridge (the engine side of docs/ENGINE_API.md) with fake downloads, a fake Executor and fake model
containers: no network, no GPU, no docker. The loop itself is real from splits to review (QC routing, review CSV,
import), so batch labelling, the review pause and the conflict rules are tested end to end."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from autolabel import bridge
from autolabel.netbudget import NetBudget, NetBusy, net_lock
from autolabel.orchestrator import agent
from autolabel.orchestrator.pipeline import Pipeline, Stage
from autolabel.sourcing import youtube as yt_mod

PIPE = Pipeline(id="vlm:fake", label_type="temporal_segment", stages=[Stage("qwen3vl-8b", "classify_windows",
                                                                            "classifier")])
SCORES = [0.95, 0.97, 0.5, 0.4, 0.05, 0.02]   # per video: auto_pos x2, uncertain x2, auto_neg x2 (band 0.1-0.9)
VIDS = ["aaaaaaaaaa1", "bbbbbbbbbb2", "cccccccccc3"]


class FakeExecutor:
    """Executor stand-in: prepare records, run writes a label (or infer) run with SCORES on every video."""
    prepared: list = []
    ran: list = []

    def __init__(self, ctx, manage_models: bool = True):
        self.ctx = ctx

    def prepare(self, vids):
        FakeExecutor.prepared.append(sorted(vids))
        return {}

    def run(self, pipe, vids, kind="label", write=True, params=None):
        c = self.ctx
        FakeExecutor.ran.append((kind, list(vids)))
        rows = [{"video_id": v, "t0": i * 4.0, "t1": (i + 1) * 4.0, "window_id": i, "score": s, "raw_score": s,
                 "label": None} for v in vids for i, s in enumerate(SCORES)]
        run_id = c.store.new_run(c.concept, kind, pipe.to_dict(), {"videos": list(vids)})
        c.store.add_predictions(run_id, c.concept, rows)
        c.store.finish_run(run_id, "done", {})
        return {"run_id": run_id, "rows": rows, "cost": {}, "stats": {}}


class FakeContainers:
    def __init__(self, ctx):
        pass

    def running_services(self):
        return set()

    def down(self, model_ids=None):
        return []


@pytest.fixture
def engine(ctx, monkeypatch):
    """Real loop steps splits..review on a fake Executor; feedback, rerank and report are recorders."""
    import autolabel.orchestrator.executor as ex

    FakeExecutor.prepared, FakeExecutor.ran = [], []
    monkeypatch.setattr(ex, "Executor", FakeExecutor)
    monkeypatch.setitem(sys.modules, "autolabel.models.manager", types.SimpleNamespace(ModelManager=FakeContainers))
    monkeypatch.setattr(agent.resources, "require_ram", lambda cfg, need_gb=None: 64.0)
    calls = []

    def recorder(name, result):
        def step(c, st):
            calls.append(name)
            return result
        return step

    monkeypatch.setitem(agent.STEPS, "feedback", recorder("feedback", {"ok": True}))
    monkeypatch.setitem(agent.STEPS, "rerank", recorder("rerank", {
        "current_before": PIPE.id, "current_after": PIPE.id, "switched": False, "reasons": ["keep vlm:fake"]}))
    monkeypatch.setitem(agent.STEPS, "report", recorder("report", {"path": None}))
    ctx.store.set_state(ctx.concept, "current_pipeline", PIPE.to_dict())
    for i, v in enumerate(VIDS):
        sourced(ctx, v, channel=f"ch{i}")
    return types.SimpleNamespace(calls=calls, ex=FakeExecutor)


def sourced(ctx, vid: str, channel: str = "ch", status: str = "downloaded") -> Path:
    """A sourced video with a local mp4 (what an ingest leaves behind)."""
    p = yt_mod.video_file(ctx, vid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\0" * 64)
    ctx.store.upsert_video(vid, source="youtube", uri=yt_mod.watch_url(vid), title=f"t {vid}", channel_id=channel,
                           duration=24.0, path=str(p))
    ctx.store.add_concept_video(ctx.concept, vid, origin="sourced", status=status)
    return p


def row(vid: str, **kw) -> dict:
    return {"video_id": vid, "url": f"https://www.youtube.com/watch?v={vid}", "title": f"shave {vid}",
            "channel": "Chan", "channel_id": f"UC{vid[:4]}", "duration_s": "120", "view_count": "1000",
            "query": "how to shave", "hits": "1", "relevant": "True", "confidence": "0.8", "reason": "on camera",
            "review_status": "approved", "description": "", **kw}


@pytest.fixture
def fake_download(monkeypatch):
    """YouTube.download_360p writes a small mp4 and records its bytes; no yt-dlp, no network."""
    calls = []

    def download(self, video_id, duration_s, budget, reserved=None):
        calls.append(video_id)
        out = yt_mod.video_file(self.ctx, video_id)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\0" * 1000)
        if reserved is None:
            budget.reserve(budget.estimate_video(duration_s), f"video {video_id}")
            reserved = budget.estimate_video(duration_s)
        budget.record(video_id, "video", 1000, reserved=reserved)
        return out

    monkeypatch.setattr(yt_mod.YouTube, "download_360p", download)
    monkeypatch.setattr(yt_mod, "probe_duration", lambda cfg, p: 121.0)
    monkeypatch.setattr("autolabel.sourcing.local.probe_duration", lambda cfg, p: 121.0)
    return calls


# ---- concepts, ids, estimate ------------------------------------------------------------------------------------
def test_concepts_and_load_ctx(ctx):
    names = {c["name"]: c for c in bridge.list_concepts()}
    assert names["shaving_face"]["label_type"] == "temporal_segment"
    assert names["shaving_face"]["positive_label"] == "shaving_face" and names["shaving_face"]["fps"] == 4
    assert "background" in names["shaving_face"]["labels"] and names["shaving_face"]["definition"]
    with pytest.raises(bridge.NotFound):
        bridge.load_ctx("no_such_concept")
    with pytest.raises(ValueError):
        bridge.load_ctx("../etc/passwd")


@pytest.mark.parametrize("text,vid", [
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s", "dQw4w9WgXcQ"),
    ("https://youtu.be/dQw4w9WgXcQ?si=x", "dQw4w9WgXcQ"),
    ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://example.com/video.mp4", None),
    ("", None),
])
def test_youtube_id(text, vid):
    assert bridge.youtube_id(text) == vid


def test_estimate_counts_without_writing(ctx):
    sourced(ctx, "aaaaaaaaaa1")
    res = bridge.estimate(ctx, [{"video_id": "aaaaaaaaaa1", "duration_s": 60}, {"video_id": "bbbbbbbbbb2",
                                                                                "duration_s": 600},
                                {"video_id": "cccccccccc3"}, {"url": "https://youtu.be/bbbbbbbbbb2"}])
    # cccccccccc3 has no duration anywhere: it still needs a download, so it counts (but has no size estimate)
    assert res["videos"] == 3 and res["to_download"] == 2 and res["already_downloaded"] == 1
    assert res["unknown_duration"] == ["cccccccccc3"]
    assert res["minutes"] == 10.0 and res["est_gb"] == round(10 * 1.8 / 1024, 4)
    assert res["cap_gb"] == 2.0 and res["day_cap_gb"] == 5.0 and res["fits"] is True
    assert res["run_fits"] is True and res["day_fits"] is True and res["blocked_by"] == []
    assert bridge.estimate(ctx, [{"video_id": "bbbbbbbbbb2", "duration_s": 24 * 3600}])["fits"] is False
    assert bridge.estimate(ctx, [{"video_id": "bbbbbbbbbb2", "duration_s": 3 * 3600}], approve_gb=1.0)["cap_gb"] == 1.0
    assert ctx.store.q("SELECT COUNT(*) AS n FROM runs")[0]["n"] == 0
    assert ctx.store.q("SELECT COUNT(*) AS n FROM net_ledger")[0]["n"] == 0
    with pytest.raises(ValueError):
        bridge.estimate(ctx, [{"title": "no id"}])


# ---- ingest -------------------------------------------------------------------------------------------------------
def test_ingest_registers_approved_rows_and_downloads_only_the_batch(ctx, fake_download):
    # another screened-in video from an earlier screen: not part of this batch, never downloaded by it
    ctx.store.upsert_video("zzzzzzzzzz9", source="youtube", duration=60.0)
    ctx.store.add_concept_video(ctx.concept, "zzzzzzzzzz9", origin="sourced", status="screened_in")
    # a known video keeps its channel; an already downloaded one is not fetched again
    ctx.store.upsert_video("aaaaaaaaaa1", source="youtube", channel_id="UCkeep", duration=50.0)
    sourced(ctx, "dddddddddd4", channel="UCd")
    rows = [row("aaaaaaaaaa1"), row("bbbbbbbbbb2", review_status="rejected"), row("dddddddddd4"),
            row("eeeeeeeeee5", channel_id=None, review_status=None), row("", url="https://example.com/x")]
    res = bridge.ingest_rows(ctx, rows)
    assert sorted(fake_download) == ["aaaaaaaaaa1", "eeeeeeeeee5"]
    assert res["registered"] == 3 and sorted(res["downloaded"]) == ["aaaaaaaaaa1", "eeeeeeeeee5"]
    assert res["already"] == ["dddddddddd4"] and res["skipped"] == ["bbbbbbbbbb2"] and res["halt"] is None
    assert res["failed"] == [{"video_id": "https://example.com/x", "error": "no YouTube video id in video_id or url"}]
    assert sorted(res["video_ids"]) == ["aaaaaaaaaa1", "dddddddddd4", "eeeeeeeeee5"] and res["gt"] == []
    assert res["splits"]["pool"] == 3
    a = ctx.store.get_video("aaaaaaaaaa1")
    assert a["channel_id"] == "UCkeep" and a["duration"] == 121.0 and a["path"].endswith("aaaaaaaaaa1.mp4")
    assert a["meta"]["via"] == "yt_scraper" and a["meta"]["scraper_confidence"] == 0.8
    assert ctx.store.get_video("eeeeeeeeee5")["channel_id"] is None
    cv = {r["video_id"]: r for r in ctx.store.concept_videos(ctx.concept)}
    assert cv["aaaaaaaaaa1"]["status"] == "downloaded" and cv["aaaaaaaaaa1"]["info"]["screen_score"] == 0.8
    assert cv["zzzzzzzzzz9"]["status"] == "screened_in" and "bbbbbbbbbb2" not in cv
    fetch = ctx.store.latest_run(ctx.concept, "fetch")
    assert fetch["params"]["video_ids"] == ["aaaaaaaaaa1", "dddddddddd4", "eeeeeeeeee5"]   # the batch only


def test_ingest_never_regresses_gt_videos(ctx, fake_download):
    p = sourced(ctx, "gggggggggg7", channel="UCgt")
    ctx.store.q("UPDATE concept_videos SET origin='gt' WHERE video_id='gggggggggg7'")
    ctx.store.db.commit()
    ctx.store.add_gt(ctx.concept, "gggggggggg7", [{"t0": 0, "t1": 4, "label": "shaving_face"}], "gt", "gt",
                     [(0.0, 24.0)])
    res = bridge.ingest_rows(ctx, [row("gggggggggg7")])
    assert fake_download == [] and res["already"] == ["gggggggggg7"]
    assert res["gt"] == ["gggggggggg7"] and res["video_ids"] == []   # seed GT is never labelled
    cv = ctx.store.concept_videos(ctx.concept)[0]
    assert cv["origin"] == "gt" and cv["status"] == "downloaded"
    assert ctx.store.get_video("gggggggggg7")["path"] == str(p)


def test_ingest_stops_admission_at_the_budget(ctx, fake_download):
    res = bridge.ingest_rows(ctx, [row("aaaaaaaaaa1", duration_s="600", confidence="0.9"),
                                   row("bbbbbbbbbb2", duration_s="600", confidence="0.1")],
                             approve_gb=600 / 60 * 1.8 / 1024 * 1.5)   # room for one 10-minute video
    assert res["downloaded"] == ["aaaaaaaaaa1"] and res["skipped"] == ["bbbbbbbbbb2"] and res["halt"] == "budget"
    assert ctx.store.events(ctx.concept, "net_approval")[-1]["payload"]["for"] == "ingest"


def test_estimate_uses_the_duration_lookup_of_the_download(ctx, fake_download):
    # only the media info.json knows this video's duration: the download budgets with it, so the estimate must too
    vid = "hhhhhhhhhh8"
    info = yt_mod.info_json(ctx, vid)
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps({"id": vid, "duration": 600}))
    est = bridge.estimate(ctx, [{"video_id": vid, "duration_s": None}])
    assert est["to_download"] == 1 and est["unknown_duration"] == [] and est["minutes"] == 10.0
    assert est["est_gb"] == round(10 * 1.8 / 1024, 4)
    # the stored duration wins over the row's, exactly as the ingest's download will budget it
    ctx.store.upsert_video("iiiiiiiiii9", duration=1200.0)
    assert bridge.estimate(ctx, [{"video_id": "iiiiiiiiii9", "duration_s": 60}])["minutes"] == 20.0
    # no duration anywhere: counted as a download, listed, never downloaded unbudgeted by the ingest
    est = bridge.estimate(ctx, [row("jjjjjjjjjj0", duration_s="")])
    assert est["to_download"] == 1 and est["unknown_duration"] == ["jjjjjjjjjj0"] and est["est_gb"] == 0
    res = bridge.ingest_rows(ctx, [row(vid, duration_s=""), row("jjjjjjjjjj0", duration_s="")])
    assert fake_download == [vid] and res["downloaded"] == [vid]
    assert res["no_duration"] == ["jjjjjjjjjj0"] and res["skipped"] == [] and res["video_ids"] == [vid]


def test_service_approval_raises_the_run_cap_never_the_day_cap(ctx, fake_download, monkeypatch):
    def download(self, video_id, duration_s, budget, reserved=None):   # lands as many bytes as estimated
        out = yt_mod.video_file(self.ctx, video_id)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\0" * 1000)
        budget.record(video_id, "video", budget.estimate_video(duration_s), reserved=reserved or 0)
        return out

    monkeypatch.setattr(yt_mod.YouTube, "download_360p", download)
    vids = [f"v{i:010d}" for i in range(4)]
    secs = 6 * 1024 / 1.8 / 4 * 60   # 1.5 GB each, 6 GB in all; the test day cap is 5 GB
    est = bridge.estimate(ctx, [{"video_id": v, "duration_s": secs} for v in vids], approve_gb=6.1)
    assert est["cap_gb"] == 6.1 and est["day_cap_gb"] == 5.0 and est["run_fits"] is True
    assert est["day_fits"] is False and est["fits"] is False and est["blocked_by"] == ["day_cap"]
    res = bridge.ingest_rows(ctx, [row(v, duration_s=str(secs)) for v in vids], approve_gb=6.1)
    assert len(res["downloaded"]) == 3 and res["halt"] == "budget" and "daily cap 5.0 GB" in res["reason"]
    # the CLI's documented --approve-gb keeps lifting the day cap; the service opts out
    assert NetBudget(ctx.store, "r", ctx.cfg, 8).day_cap == 8 * 2**30
    assert NetBudget(ctx.store, "r", ctx.cfg, 8, lift_day_cap=False).day_cap == 5 * 2**30


def test_downloads_never_run_beside_another_download_run(ctx, engine, fake_download):
    from autolabel.sourcing.youtube import fetch_accepted

    with net_lock(ctx.paths.data):   # e.g. a CLI `autolabel fetch` in another process
        with pytest.raises(bridge.Busy, match="another download is running"):
            bridge.ingest_rows(ctx, [row("hhhhhhhhhh8")])
        with pytest.raises(bridge.Busy, match="another download is running"):
            bridge.infer_url(ctx, "https://youtu.be/iiiiiiiiii9", duration_s=24)
        with pytest.raises(NetBusy):
            fetch_accepted(ctx)
        assert fake_download == [] and ctx.store.runs(ctx.concept, "fetch") == []
        assert bridge.ingest_rows(ctx, [row(VIDS[0])])["already"] == [VIDS[0]]   # nothing to download: no lock
    assert bridge.ingest_rows(ctx, [row("hhhhhhhhhh8")])["downloaded"] == ["hhhhhhhhhh8"]


@pytest.mark.parametrize("status", ["approved", " Approved ", "APPROVED", "", None, "missing"])
def test_ingest_review_status_rules(ctx, fake_download, status):
    r = {k: v for k, v in row("hhhhhhhhhh8", review_status=status).items()
         if not (k == "review_status" and v == "missing")}
    r.pop("video_id")   # the id comes from the url
    res = bridge.ingest_rows(ctx, [r, row("iiiiiiiiii9", review_status=" Rejected ")])
    assert res["downloaded"] == ["hhhhhhhhhh8"] and res["skipped"] == ["iiiiiiiiii9"]
    assert bridge.estimate(ctx, [r, row("iiiiiiiiii9", review_status="rejected")])["skipped"] == ["iiiiiiiiii9"]


def test_ingest_and_label_leave_out_test_channel_leaks(ctx, engine, fake_download):
    sourced(ctx, "tttttttttt1", channel="UCtest")
    ctx.store.q("UPDATE concept_videos SET origin='gt' WHERE video_id='tttttttttt1'")
    ctx.store.db.commit()
    ctx.store.add_gt(ctx.concept, "tttttttttt1", [{"t0": 0, "t1": 4, "label": "shaving_face"}], "gt", "gt",
                     [(0.0, 24.0)])
    ctx.store.set_splits(ctx.concept, {"tttttttttt1": "test"})
    res = bridge.ingest_rows(ctx, [row("hhhhhhhhhh8", channel_id="UCtest"), row("iiiiiiiiii9")])
    assert sorted(res["downloaded"]) == ["hhhhhhhhhh8", "iiiiiiiiii9"] and res["video_ids"] == ["iiiiiiiiii9"]
    assert res["leaked"] == [{"video_id": "hhhhhhhhhh8", "channel": "UCtest", "reason": bridge.LEAK_REASON}]
    assert "UCtest" in res["splits"]["leaked_channels"]
    with pytest.raises(ValueError, match="hhhhhhhhhh8: pool, but its channel UCtest has test GT"):
        bridge.check_label(ctx, ["hhhhhhhhhh8", "iiiiiiiiii9"])
    assert agent.loop_state(ctx) is None


# ---- run_loop(videos=...) + label + review --------------------------------------------------------------------------
def answer_all(ctx, run_id: str, label: str = "yes") -> dict:
    return {str(w["task_id"]): label for w in bridge.review_window_list(ctx, run_id, 1000)["windows"]}


def test_label_batch_waits_for_review_and_blocks_other_batches(ctx, engine):
    res = bridge.label(ctx, VIDS[:2])
    assert res["status"] == "waiting_for_review" and res["videos"] == sorted(VIDS[:2])
    assert engine.ex.ran == [("label", sorted(VIDS[:2]))]
    assert engine.ex.prepared == [sorted(VIDS[:2])]   # seed/test are empty here: only the batch is prepared
    run_id = res["label_run"]
    assert res["pipeline"] == PIPE.id and res["review"]["pending"] == 4 and res["review"]["answered"] == 0
    assert res["review"]["by_reason"] == {"uncertain": 2, "audit": 2}
    with pytest.raises(bridge.Conflict, match=run_id):
        bridge.label(ctx, [VIDS[2]])
    again = bridge.label(ctx, None)   # a plain resume keeps the batch and keeps waiting: nothing is re-labelled
    assert again["status"] == "waiting_for_review" and again["label_run"] == run_id
    assert len(engine.ex.ran) == 1 and agent.loop_state(ctx)["videos"] == sorted(VIDS[:2])

    lst = bridge.review_window_list(ctx, run_id, 2)
    assert lst["pending"] == 4 and lst["total"] == 4 and len(lst["windows"]) == 2 and lst["csv"].endswith(".csv")
    w = lst["windows"][0]
    assert set(w) >= {"task_id", "video_id", "t0", "t1", "score", "model_label", "reason", "verdict"}
    csv_text = bridge.review_csv_text(ctx, run_id)
    assert csv_text.splitlines()[0].startswith("task_id,video_id,t0,t1") and len(csv_text.splitlines()) == 5


def test_review_rejects_unknown_tasks_and_other_runs(ctx, engine):
    run_id = bridge.label(ctx, VIDS[:2])["label_run"]
    verdicts = answer_all(ctx, run_id)
    with pytest.raises(ValueError, match="task_id 999999"):
        bridge.submit_review(ctx, run_id, {**verdicts, "999999": "yes"})
    with pytest.raises(ValueError, match="not an allowed label"):
        bridge.submit_review(ctx, run_id, {next(iter(verdicts)): "maybe"})
    with pytest.raises(ValueError, match="exactly one"):
        bridge.submit_review(ctx, run_id)
    assert ctx.store.reviews(run_id) == []   # nothing imported
    other = ctx.store.new_run(ctx.concept, "label", PIPE.to_dict())
    with pytest.raises(bridge.Conflict, match="current round"):
        bridge.check_review(ctx, other, verdicts={"1": "yes"})
    with pytest.raises(bridge.NotFound):
        bridge.check_review(ctx, "label-nope", verdicts={"1": "yes"})


@pytest.mark.parametrize("tid", ["inf", "-inf", "1e400", "nan", "1.5", "x", ""])
def test_review_task_ids_must_be_integers(ctx, engine, tid):
    run_id = bridge.label(ctx, VIDS[:1])["label_run"]
    with pytest.raises(ValueError, match="not an integer window id"):
        bridge.check_review(ctx, run_id, {tid: "yes"})


def test_accept_partial_continues_with_the_verdicts_so_far(ctx, engine):
    run_id = bridge.label(ctx, VIDS[:1])["label_run"]
    with pytest.raises(ValueError, match="at least one verdict imported"):   # nothing answered yet
        bridge.submit_review(ctx, run_id, {}, accept_partial=True)
    with pytest.raises(ValueError, match="exactly one"):
        bridge.submit_review(ctx, run_id)
    first = next(iter(answer_all(ctx, run_id)))
    res = bridge.submit_review(ctx, run_id, {first: "yes"})
    assert res["status"] == "waiting_for_review" and res["imported"] == 1
    for body in ({"verdicts": {}}, {"csv_text": "task_id,verdict\n"}, {}):   # no new verdict: continue anyway
        assert bridge.check_review(ctx, run_id, **body, accept_partial=True) == []
    res = bridge.submit_review(ctx, run_id, accept_partial=True)
    assert res["status"] == "done" and res["imported"] == 0 and res["review_file"] is None
    assert engine.calls == ["feedback", "rerank", "report"]


def test_review_resumes_the_loop_and_labels_follow(ctx, engine):
    run_id = bridge.label(ctx, VIDS[:2])["label_run"]
    tasks = bridge.review_window_list(ctx, run_id, 1000)["windows"]
    by = {(w["video_id"], w["t0"]): str(w["task_id"]) for w in tasks}
    a, b = VIDS[:2]
    partial = {by[(a, 8.0)]: "yes"}   # a's uncertain window
    res = bridge.submit_review(ctx, run_id, partial, reviewer="ann")
    assert res["status"] == "waiting_for_review" and res["imported"] == 1 and res["rerank"] is None
    assert res["review"]["pending"] == 3 and Path(res["review_file"]).exists()

    rest = {t: "no" for t in by.values() if t not in partial}
    csv_text = "task_id;verdict\n" + "\n".join(f"{t};{v}" for t, v in rest.items())   # Excel-style separators
    res = bridge.submit_review(ctx, run_id, csv_text=csv_text, reviewer="bob")
    assert res["status"] == "done" and res["imported"] == 3 and res["resumed"] is True
    assert res["rerank"] == {"current_before": PIPE.id, "current_after": PIPE.id, "switched": False,
                             "reasons": ["keep vlm:fake"]}
    assert engine.calls == ["feedback", "rerank", "report"]
    assert {r["reviewer"] for r in ctx.store.reviews(run_id)} == {"ann", "bob"}

    out = bridge.run_labels(ctx, run_id)
    assert out["pipeline"] == PIPE.id and out["positive_label"] == "shaving_face"
    va = next(v for v in out["videos"] if v["video_id"] == a)
    assert va["url"].endswith(a) and va["positive"] is True and va["max_confidence"] == 1.0
    assert va["pending_review"] == 1   # a's second uncertain window was deferred (review budget): not silver
    segs = va["segments"]

    def at(t):
        return next((x for x in segs if x["t0"] <= t < x["t1"]), None)

    audited = {w["t0"] for w in tasks if w["video_id"] == a and w["reason"] == "audit"}
    assert at(8.0)["label"] == "shaving_face" and at(12.0) is None   # yes-verdict window; deferred window
    for t0 in audited:   # answered "no": background, whatever the model said
        assert at(t0)["label"] == "background"
    for t0 in {0.0, 4.0, 16.0, 20.0} - audited:   # QC decisions
        assert at(t0)["label"] == ("shaving_face" if t0 < 8 else "background")
    assert sum(x["reviewed"] for x in segs) == 1 + len(audited)
    assert all(x["confidence"] == 1.0 for x in segs if x["source"] == "review")
    assert va["positive_seconds"] == sum(x["t1"] - x["t0"] for x in segs if x["label"] == "shaving_face")
    assert all(x["t1"] <= y["t0"] and x["label"] != y["label"] for x, y in zip(segs, segs[1:]) if x["t1"] == y["t0"])

    # the round is done: verdicts arriving late are stored, and no new round starts from them
    late = bridge.submit_review(ctx, run_id, {by[(b, 8.0)]: "yes"}, reviewer="carl")
    assert late["resumed"] is False and late["status"] == "done" and len(engine.ex.ran) == 1

    nxt = bridge.label(ctx, [VIDS[2]])   # the next batch opens round 2
    assert nxt["round"] == 2 and engine.ex.ran[-1] == ("label", [VIDS[2]]) and nxt["label_run"] != run_id


def test_label_refuses_videos_outside_the_pool(ctx, engine):
    yt_mod.video_file(ctx, VIDS[1]).unlink()   # in the pool, but its file is gone
    sourced(ctx, "gggggggggg7", channel="UCg")
    ctx.store.set_splits(ctx.concept, {"gggggggggg7": "seed"})
    with pytest.raises(ValueError) as e:
        bridge.label(ctx, ["notinpool01", VIDS[0], VIDS[1], "gggggggggg7"])
    msg = str(e.value)
    assert "3 of 4 video(s)" in msg and "notinpool01: not a video of this concept" in msg
    assert f"{VIDS[1]}: pool, status downloaded, but no video file on disk" in msg
    assert "gggggggggg7: split seed, status downloaded (frozen GT)" in msg and f"{VIDS[0]}:" not in msg
    assert engine.ex.ran == [] and agent.loop_state(ctx) is None   # nothing saved in a round
    res = bridge.label(ctx, [VIDS[0]])
    assert res["status"] == "waiting_for_review" and engine.ex.ran == [("label", [VIDS[0]])]


def test_a_bad_batch_saved_by_the_cli_never_wedges_the_loop(ctx, engine):
    res = agent.run_loop(ctx, videos=["notinpool01"])   # the CLI does not pre-check the batch
    assert res["status"] == "failed" and res["failed_step"] == "prepare" and "not in the pool split" in res["error"]
    assert "batch was dropped" in res["error"] and agent.loop_state(ctx)["videos"] is None
    res = agent.run_loop(ctx)   # a plain resume works again: the whole pool
    assert res["status"] == "waiting_for_review" and res["videos"] is None and engine.ex.ran == [("label", VIDS)]


def test_run_loop_without_videos_labels_the_whole_pool(ctx, engine):
    res = agent.run_loop(ctx, simulate_review=False)
    assert res["videos"] is None and engine.ex.ran == [("label", VIDS)]


def test_concept_status(ctx, engine):
    st = bridge.concept_status(ctx)
    assert st["pipeline"] == {"id": PIPE.id, "models": ["qwen3vl-8b"], "label_type": "temporal_segment"}
    assert st["loop"] is None and st["ranking"] is None and st["memory"] is None
    run_id = bridge.label(ctx, VIDS[:1])["label_run"]
    st = bridge.concept_status(ctx)
    assert st["loop"]["label_run"] == run_id and st["loop"]["status"] == "waiting_for_review"
    assert st["loop"]["pending"] == 3 and st["videos"] == {"pool": 3}
    assert st["loop"]["videos"] == VIDS[:1] and st["loop"]["round"] == 1   # the round's batch (null = whole pool)


# ---- /infer -------------------------------------------------------------------------------------------------------
def test_infer_downloads_registers_and_labels_without_a_label_run(ctx, engine, fake_download):
    res = bridge.infer_url(ctx, "https://youtu.be/hhhhhhhhhh8", task="temporal_segment", window_s=4, fps=4,
                           duration_s=24)
    assert fake_download == ["hhhhhhhhhh8"] and engine.ex.ran == [("infer", ["hhhhhhhhhh8"])]
    assert res["labels"] == [{"t0": 0.0, "t1": 12.0, "label": "shaving_face", "confidence": 0.97}]
    assert res["video_id"] == "hhhhhhhhhh8" and res["pipeline"] == PIPE.id and res["windows"] == 6
    assert ctx.store.run(res["run_id"])["kind"] == "infer" and ctx.store.runs(ctx.concept, "label") == []
    fetch = ctx.store.latest_run(ctx.concept, "fetch")
    assert fetch["params"]["via"] == "infer" and ctx.store.net_bytes(run_id=fetch["run_id"]) == 1000
    cv = ctx.store.concept_videos(ctx.concept, origin="sourced")
    assert any(r["video_id"] == "hhhhhhhhhh8" and r["status"] == "downloaded" for r in cv)
    bridge.infer_url(ctx, "https://www.youtube.com/watch?v=hhhhhhhhhh8")   # cached media: no second download
    assert fake_download == ["hhhhhhhhhh8"]


@pytest.mark.parametrize("kw,msg", [({"task": "bbox_track"}, "does not match"), ({"window_s": 2}, "window_s"),
                                    ({"fps": 8}, "fps")])
def test_infer_rejects_mismatched_settings(ctx, engine, kw, msg):
    with pytest.raises(ValueError, match=msg):
        bridge.infer_url(ctx, "https://youtu.be/hhhhhhhhhh8", **kw)
    with pytest.raises(ValueError, match="no YouTube video id"):
        bridge.infer_url(ctx, "https://vimeo.com/123")


@pytest.mark.parametrize("split", ["seed", "test"])
def test_infer_refuses_frozen_gt_videos(ctx, engine, fake_download, split):
    sourced(ctx, "gggggggggg7", channel="UCg")
    ctx.store.set_splits(ctx.concept, {"gggggggggg7": split})
    with pytest.raises(ValueError, match="frozen GT video"):
        bridge.infer_url(ctx, "https://youtu.be/gggggggggg7", duration_s=24)
    assert engine.ex.ran == [] and ctx.store.runs(ctx.concept, "infer") == []


def test_infer_is_busy_while_a_loop_holds_the_gpu(ctx, engine, fake_download):
    with agent.loop_lock(ctx):
        with pytest.raises(bridge.Busy):
            bridge.infer_url(ctx, "https://youtu.be/hhhhhhhhhh8", duration_s=24)
    assert fake_download == []


def test_inline_verdict_can_name_a_lookalike(ctx, engine):
    run_id = bridge.label(ctx, VIDS[:1])["label_run"]
    tasks = list(answer_all(ctx, run_id))
    rows = bridge.check_review(ctx, run_id, {tasks[0]: "other:towel_hanging"})
    assert (rows[0]["verdict"], rows[0]["lookalike"]) == ("background", "towel_hanging")
    with pytest.raises(ValueError, match="other:<look_alike>"):
        bridge.check_review(ctx, run_id, {tasks[0]: "other:shaving_face"})
    res = bridge.submit_review(ctx, run_id, {tasks[0]: "Other: towel hanging"}, reviewer="ann")
    assert res["imported"] == 1 and "other:towel_hanging" in Path(res["review_file"]).read_text()
    (r,) = ctx.store.reviews(run_id)
    assert (r["verdict"], r["lookalike"], r["reviewer"]) == ("background", "towel_hanging", "ann")
    csv_res = bridge.submit_review(ctx, run_id, csv_text=f"task_id,verdict\n{tasks[1]},other:paper_roll\n")
    assert csv_res["imported"] == 1
    assert {x["lookalike"] for x in ctx.store.reviews(run_id)} == {"towel_hanging", "paper_roll"}
