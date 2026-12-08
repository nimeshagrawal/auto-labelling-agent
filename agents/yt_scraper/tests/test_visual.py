"""Offline: the visual check's letter parsing, its fail-safe rules, and the graph path where it drops videos."""
import csv
import math
from types import SimpleNamespace as NS

from langgraph.checkpoint.memory import InMemorySaver

from agents.yt_scraper import agent as yt
from agents.yt_scraper import visual
from agents.yt_scraper.tests.test_yt_scraper import FakeLLM, fake_search


def choice(tops=None, text=""):
    lp = NS(content=[NS(top_logprobs=[NS(token=t, logprob=math.log(p)) for t, p in tops])]) if tops else None
    return NS(logprobs=lp, message=NS(content=text))


def test_letter_probs_from_logprobs_text_or_nothing():
    p = visual.letter_probs(choice([("A", 0.6), (" B", 0.3), ("Animation", 0.05), ("<think>", 0.05)]))
    assert math.isclose(p["A"], 0.6 / 0.9) and math.isclose(p["B"], 0.3 / 0.9)   # whole-letter tokens only
    assert visual.letter_probs(choice(text="c")) == {k: float(k == "C") for k in visual.LETTERS}   # no logprobs
    assert visual.letter_probs(choice([("<think>", 1.0)], text="<think>")) is None                 # no letter


FRAMES = {"good": ["B", "A", "C"], "talk": ["B", "B", "C"], "anim": ["D", "D", "D"]}


def fake_checker(monkeypatch, frames=FRAMES, broken=()):
    monkeypatch.setenv("SCRAPER_VISUAL", "1")
    monkeypatch.setattr(visual, "_client", lambda: (None, "m"))

    def fetch(video_id, name):
        if video_id in broken:
            raise OSError("vision endpoint down")
        return f"{video_id}|{name}".encode()

    def judge(client, model, image, definition):
        vid, name = image.decode().split("|")
        letter = frames[vid][visual.FRAMES.index(name)]
        return {k: 0.97 if k == letter else 0.006 for k in visual.LETTERS}

    monkeypatch.setattr(visual, "fetch_frame", fetch)
    monkeypatch.setattr(visual, "judge_frame", judge)


def test_screen_drops_videos_without_a_hands_on_frame(monkeypatch):
    fake_checker(monkeypatch, {**FRAMES, "down": ["A"] * 3}, broken={"down"})
    rows = [{"video_id": v, "relevant": True, "reason": "title"} for v in ("good", "talk", "anim", "down")]
    rows.append({"video_id": "text_no", "relevant": False, "reason": "ad"})            # text-rejected: not checked
    rows, st = visual.screen(rows, "a person wiping a counter")
    by = {r["video_id"]: r for r in rows}
    assert by["good"]["relevant"] and by["good"]["visual_score"] == 0.97
    assert by["good"]["visual_frames"] == "talking, hands-on 0.97, product/graphic"
    assert not by["talk"]["relevant"] and by["talk"]["reason"].startswith("visual: no hands-on frame (talking")
    assert not by["anim"]["relevant"] and "animation" in by["anim"]["reason"]
    # a video the check could not judge keeps its text verdict and says so
    assert by["down"]["relevant"] and by["down"]["visual_score"] == "" and "not checked" in by["down"]["reason"]
    assert "visual_score" not in by["text_no"]
    assert st == {"checked": 3, "dropped": 2, "unchecked": 1, "error": "OSError: vision endpoint down"}
    assert visual.screen(rows, "x")[1]["checked"] == 0                                 # never checked twice


def test_breaker_stops_calling_a_dead_endpoint(monkeypatch):
    calls = []
    fake_checker(monkeypatch)
    monkeypatch.setattr(visual, "fetch_frame", lambda v, n: calls.append(v) or (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(visual, "WORKERS", 1)
    rows, st = visual.screen([{"video_id": f"v{i}", "relevant": True} for i in range(10)], "x")
    assert len(calls) == visual.MAX_ERRORS and st["unchecked"] == 10 and all(r["relevant"] for r in rows)


def test_visual_drops_send_skipped_rows_back_to_the_text_screen(tmp_path, monkeypatch):
    """Text screen stops at 2 relevant (v2, v1) and skips v3, v4; the visual check drops v1, so v3 and v4 are
    screened after all (v4 relevant and visually fine), before any new search."""
    fake_checker(monkeypatch, {"v1": ["B", "B", "B"], "v2": ["A", "B", "B"], "v4": ["C", "A", "C"]})
    monkeypatch.setattr(yt, "get_llm", FakeLLM)
    monkeypatch.setattr(yt.tools, "search_youtube", fake_search)
    monkeypatch.setattr(yt, "SCREEN_BATCH", 1)
    monkeypatch.setattr(yt, "SCREEN_STOP", 0.5)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    app = yt.build(checkpointer=InMemorySaver())
    out = app.invoke({"messages": [{"role": "user", "content": "find 4 videos of men shaving"}]},
                     {"configurable": {"thread_id": "v"}})
    rows = {r["video_id"]: r for r in csv.DictReader(open(out["csv_path"]))}
    assert rows["v1"]["relevant"] == "False" and rows["v1"]["reason"].startswith("visual: no hands-on frame")
    assert rows["v4"]["relevant"] == "True" and rows["v4"]["visual_score"] == "0.97"
    assert rows["v3"]["relevant"] == "False" and rows["v3"]["reason"] == "title says shaving"   # text-rejected
    assert {r["video_id"] for r in out["candidates"] if r["relevant"]} == {"v2", "v4"}
    assert any("Visual check: 1 of 2" in m.content for m in out["messages"])
