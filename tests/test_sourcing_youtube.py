"""YouTube sourcing with yt-dlp fully mocked (fake subprocess.Popen): no network, no real yt-dlp."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from autolabel.netbudget import BudgetExceeded, NetBudget
from autolabel.resources import Stopped, request_stop
from autolabel.sourcing import youtube as yt_mod
from autolabel.sourcing.youtube import YouTube, discover, fetch_accepted, parse_json_output

HANG = object()


class _Proc:
    def __init__(self, cmd, res):
        self.args, self.returncode, self._res, self._killed = cmd, None, res, False

    def communicate(self, input=None, timeout=None):
        if self._res is HANG and not self._killed:
            raise subprocess.TimeoutExpired(self.args, timeout)
        rc, out, err = (-9, "", "") if self._res is HANG else self._res
        self.returncode = rc
        return out, err

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def terminate(self):
        self._killed = True

    kill = terminate

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakePopen:
    """subprocess.Popen stand-in: handler(cmd) -> (returncode, stdout, stderr) | HANG, and may write files."""

    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        return _Proc(cmd, self.handler(list(cmd)) if "yt-dlp" in cmd[0] else (1, "", ""))


def _arg(cmd, flag):
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


def _vid(cmd):
    if "--load-info-json" in cmd:
        return Path(_arg(cmd, "--load-info-json")).name.split(".")[0]
    return cmd[-1].split("v=")[-1]


def _out(cmd, ext, fmt="sb0"):
    p = _arg(cmd, "-o").replace("%(id)s", _vid(cmd)).replace("%(format_id)s", fmt).replace("%(ext)s", ext)
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def entry(vid, dur=300.0, shorts=False, title=None, channel="ch"):
    url = f"https://www.youtube.com/{'shorts/' + vid if shorts else 'watch?v=' + vid}"
    return {"_type": "url", "ie_key": "Youtube", "id": vid, "url": url, "title": title or f"shave {vid}",
            "duration": dur, "channel_id": f"UC{channel}", "channel": channel, "view_count": 1000}


def ytdlp(search=None, info=None, subs_rc=0, video_bytes=1000, sb_bytes=b"MIME"):
    """Handler that behaves like yt-dlp for each call type."""
    def handler(cmd):
        if "--flat-playlist" in cmd:
            q = cmd[-1].split(":", 1)[1]
            return 0, "WARNING: [youtube] {odd} warning line\n" + json.dumps({"entries": search[q]}), "WARNING: x"
        if "--write-info-json" in cmd:
            _out(cmd, "info.json").write_text(json.dumps(info or {"id": _vid(cmd), "title": "t", "formats": []}))
            return 0, "", ""
        if "--write-subs" in cmd:
            if subs_rc:
                return subs_rc, "", "ERROR: Unable to download video subtitles: HTTP Error 429: Too Many Requests"
            _out(cmd, "en-orig.vtt").write_text("WEBVTT\n\n00:00.000 --> 00:01.000\nhello\n")
            return 0, "", ""
        if "-f" in cmd and _arg(cmd, "-f").startswith("sb"):
            _out(cmd, "mhtml").write_bytes(sb_bytes)
            return 0, "", ""
        if "--remux-video" in cmd:
            _out(cmd, "mp4").write_bytes(b"\0" * video_bytes)
            return 0, "", ""
        return 1, "", "ERROR: unexpected call"
    return handler


@pytest.fixture
def run_id(ctx):
    return ctx.store.new_run(ctx.concept, "test")


def test_parse_json_output_tolerates_warning_prefix():
    obj = {"entries": [{"id": "a"}], "title": "x {y}"}
    assert parse_json_output("WARNING: [youtube] Falling back {bad json}\n" + json.dumps(obj) + "\n") == obj
    assert parse_json_output("noise " + json.dumps(obj)) == obj
    with pytest.raises(ValueError):
        parse_json_output("WARNING: nothing here")


def test_search_parses_dedupes_and_throttles(ctx, run_id, monkeypatch):
    search = {"q1": [entry("aaa"), entry("bbb", shorts=True)], "q2": [entry("aaa"), entry("ccc", dur=None)]}
    fake = FakePopen(ytdlp(search=search))
    monkeypatch.setattr(subprocess, "Popen", fake)
    res = YouTube(ctx, run_id).search(["q1", "q2"], 3)
    assert [e["id"] for e in res] == ["aaa", "bbb", "ccc"]
    assert res[0]["queries"] == ["q1", "q2"] and res[1]["is_short"] and res[2]["duration"] is None
    cmd = fake.calls[0]
    assert cmd[-1] == "ytsearch3:q1" and cmd[-2] == "--" and "--flat-playlist" in cmd and "-J" in cmd
    assert _arg(cmd, "--limit-rate") == "500K" and _arg(cmd, "--sleep-requests") == "2" and "--ignore-config" in cmd
    assert ctx.store.net_bytes(run_id=run_id) >= 2 * yt_mod.WIRE_SEARCH_BYTES   # every search is in the ledger


def test_discover_filters_and_writes_store(ctx, monkeypatch):
    src = ctx.spec.sources.youtube
    src.queries, src.max_results_per_query = ["q1", "q2"], 4
    ctx.store.add_gt(ctx.concept, "gtv", [{"t0": 0, "t1": 30, "label": "shaving_face"}], "ann", "gt", [(0, 60)])
    search = {"q1": [entry("ok1"), entry("sh1", shorts=True), entry("tiny", dur=20), entry("gtv")],
              "q2": [entry("ok1"), entry("long", dur=5000), entry("live", dur=None), entry("ok2", channel="other")]}
    monkeypatch.setattr(subprocess, "Popen", FakePopen(ytdlp(search=search)))
    assert discover(ctx) == 2
    rows = {r["video_id"]: r for r in ctx.store.concept_videos(ctx.concept)}
    assert set(rows) == {"ok1", "ok2"} and rows["ok1"]["status"] == "discovered" and rows["ok1"]["origin"] == "sourced"
    assert rows["ok1"]["info"]["queries"] == ["q1", "q2"]
    v = ctx.store.get_video("ok2")
    assert v["source"] == "youtube" and v["uri"].endswith("v=ok2") and v["channel_id"] == "UCother" and v["duration"] == 300
    assert v["meta"] == {"query": "q2", "channel": "other", "views": 1000}
    run = ctx.store.latest_run(ctx.concept, "discover")
    assert run["stats"]["short"] == 1 and run["stats"]["too_short"] == 1 and run["stats"]["too_long"] == 1
    assert run["stats"]["no_duration"] == 1 and run["stats"]["gt"] == 1
    assert discover(ctx) == 0   # re-discovery adds nothing and keeps statuses


def test_fetch_metadata_info_first_then_subtitles(ctx, run_id, monkeypatch):
    fake = FakePopen(ytdlp())
    monkeypatch.setattr(subprocess, "Popen", fake)
    yt = YouTube(ctx, run_id)
    info = yt.fetch_metadata("-dashid")   # ids may start with '-': always passed as a URL after '--'
    assert info == ctx.paths.media / "-dashid" / "-dashid.info.json" and info.exists()
    first, second = fake.calls
    assert "--write-info-json" in first and "--skip-download" in first
    assert not any(a.startswith("--write-subs") or a.startswith("--sub") for a in first)
    assert first[-2:] == ["--", "https://www.youtube.com/watch?v=-dashid"]
    assert _arg(second, "--load-info-json") == str(info) and "--write-subs" in second and "--write-auto-subs" in second
    assert _arg(second, "--sub-langs") == "en,en-orig" and _arg(second, "--sub-format") == "vtt" and "-i" in second
    assert (info.parent / "-dashid.en-orig.vtt").exists()
    kinds = {r["kind"]: r["bytes"] for r in ctx.store.q("SELECT kind, bytes FROM net_ledger WHERE run_id=?", (run_id,))}
    assert kinds["meta"] >= yt_mod.WIRE_META_BYTES and kinds["subs"] == len("WEBVTT\n\n00:00.000 --> 00:01.000\nhello\n")
    assert yt.fetch_metadata("-dashid") == info and len(fake.calls) == 2   # cached: no new call


def test_subtitle_failure_is_best_effort(ctx, run_id, monkeypatch):
    fake = FakePopen(ytdlp(subs_rc=1))
    monkeypatch.setattr(subprocess, "Popen", fake)
    info = YouTube(ctx, run_id).fetch_metadata("vid1")
    assert info.exists() and not list(info.parent.glob("*.vtt")) and len(fake.calls) == 2


def test_fetch_storyboard_from_info_json(ctx, run_id, monkeypatch):
    info = {"id": "v1", "formats": [{"format_id": "sb0", "columns": 3, "rows": 3, "width": 320, "height": 180,
                                     "fragments": [{"duration": 45.0}] * 4}]}
    fake = FakePopen(ytdlp(info=info, sb_bytes=b"x" * 5000))
    monkeypatch.setattr(subprocess, "Popen", fake)
    p = YouTube(ctx, run_id).fetch_storyboard("v1")
    assert p == ctx.paths.media / "v1" / "v1.sb0.mhtml"
    cmd = fake.calls[-1]
    assert _arg(cmd, "-f") == "sb0/sb1" and _arg(cmd, "--load-info-json").endswith("v1.info.json")
    assert ctx.store.q("SELECT bytes FROM net_ledger WHERE kind='storyboard'")[0]["bytes"] == 5000
    assert yt_mod.storyboard_estimate(info) == int(4 * 960 * 540 * yt_mod.SB_BYTES_PER_PX)


def test_download_360p_refuses_over_cap_without_subprocess(ctx, run_id, monkeypatch):
    fake = FakePopen(ytdlp())
    monkeypatch.setattr(subprocess, "Popen", fake)
    budget = NetBudget(ctx.store, run_id, ctx.cfg, approved_gb=0.001)   # ~1 MB cap; 10 min ~ 18 MB
    with pytest.raises(BudgetExceeded):
        YouTube(ctx, run_id).download_360p("big", 600, budget)
    assert fake.calls == [] and ctx.store.net_bytes(run_id=run_id) == 0 and budget.reserved == 0


def test_download_360p_records_actual_bytes(ctx, run_id, monkeypatch):
    fake = FakePopen(ytdlp(video_bytes=123_456))
    monkeypatch.setattr(subprocess, "Popen", fake)
    budget = NetBudget(ctx.store, run_id, ctx.cfg)
    out = YouTube(ctx, run_id).download_360p("v2", 120, budget)
    assert out == ctx.paths.media / "v2" / "v2.mp4" and out.stat().st_size == 123_456
    cmd = fake.calls[0]
    assert _arg(cmd, "-f") == yt_mod.FORMAT_360P and _arg(cmd, "--remux-video") == "mp4"
    assert "--download-sections" not in cmd and _arg(cmd, "--limit-rate") == "500K"
    assert ctx.store.net_bytes(run_id=run_id) == 123_456 and budget.reserved == 0


def test_stop_file_kills_running_download(ctx, run_id, monkeypatch):
    def handler(cmd):
        _out(cmd, "mp4.part").write_bytes(b"\0" * 777)   # bytes already on disk when STOP arrives
        request_stop(ctx.paths)
        return HANG
    monkeypatch.setattr(subprocess, "Popen", FakePopen(handler))
    budget = NetBudget(ctx.store, run_id, ctx.cfg)
    with pytest.raises(Stopped):
        YouTube(ctx, run_id).download_360p("v3", 60, budget)
    assert ctx.store.net_bytes(run_id=run_id) == 777 and budget.reserved == 0


def _screened(ctx, vid, score, dur=60.0):
    ctx.store.upsert_video(vid, source="youtube", title=vid, duration=dur)
    ctx.store.add_concept_video(ctx.concept, vid, origin="sourced", status="discovered")
    ctx.store.set_concept_video(ctx.concept, vid, "screened_in", info={"screen_score": score})


def test_fetch_accepted_ranks_and_stops_at_cap(ctx, monkeypatch):
    est = int(60 / 60 * 1.8 * 2**20)   # NetBudget.estimate_video(60 s)
    fake = FakePopen(ytdlp(video_bytes=est))
    monkeypatch.setattr(subprocess, "Popen", fake)
    monkeypatch.setattr(yt_mod, "probe_duration", lambda cfg, p: 61.0)
    for vid, score in [("low", 0.2), ("top", 0.9), ("mid", 0.6), ("bottom", 0.1)]:
        _screened(ctx, vid, score)
    s = fetch_accepted(ctx, approve_gb=2.5 * est / 2**30)   # room for two videos, not three
    assert s["downloaded"] == 2 and s["halt"] == "budget" and "exceed" in s["reason"]
    assert s["skipped"] == ["low", "bottom"] and s["bytes"] == 2 * est and s["plan"]["videos"] == 4
    assert not s["plan"]["fits"]
    status = {r["video_id"]: r["status"] for r in ctx.store.concept_videos(ctx.concept)}
    assert status == {"top": "downloaded", "mid": "downloaded", "low": "screened_in", "bottom": "screened_in"}
    v = ctx.store.get_video("top")
    assert v["path"].endswith("top/top.mp4") and v["duration"] == 61.0
    assert {Path(c[-1]).name for c in fake.calls} == {"watch?v=top", "watch?v=mid"}
    assert ctx.store.latest_run(ctx.concept, "fetch")["status"] == "done"
    s2 = fetch_accepted(ctx, approve_gb=10 * est / 2**30)   # a later run with more budget takes the rest
    assert s2["downloaded"] == 2 and s2["halt"] is None and s2["already_local"] == 0


def test_fetch_accepted_keeps_going_after_a_failure(ctx, monkeypatch):
    base = ytdlp(video_bytes=10)

    def handler(cmd):
        return (1, "", "ERROR: [youtube] bad: Video unavailable") if cmd[-1].endswith("bad") else base(cmd)
    monkeypatch.setattr(subprocess, "Popen", FakePopen(handler))
    monkeypatch.setattr(yt_mod, "probe_duration", lambda cfg, p: 0.0)
    _screened(ctx, "bad", 0.9)
    _screened(ctx, "good", 0.5)
    s = fetch_accepted(ctx)
    assert s["downloaded"] == 1 and s["failed"][0]["video_id"] == "bad" and "unavailable" in s["failed"][0]["error"]
    rows = {r["video_id"]: r for r in ctx.store.concept_videos(ctx.concept)}
    assert rows["bad"]["status"] == "screened_in" and "fetch_error" in rows["bad"]["info"]
    assert rows["good"]["status"] == "downloaded" and ctx.store.get_video("good")["duration"] == 60.0
