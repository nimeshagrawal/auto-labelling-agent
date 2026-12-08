"""End to end, offline: main agent -> real yt_scraper (fake LLM/search) -> review -> real labeling (fake engine
behind httpx.MockTransport)."""
import csv

import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agents import labeling, yt_scraper
from agents.labeling.tests.test_labeling import FakeEngine
from agents.main import agent as main
from agents.main.tests.test_main_agent import ScriptedLLM, tool_call
from agents.yt_scraper.tests.test_yt_scraper import FakeLLM, fake_search


def test_reject_then_approve_through_main(tmp_path, monkeypatch):
    """Reject inside the sub-agent restarts it; the second review surfaces in the main chat too."""
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(yt_scraper.agent, "get_llm", FakeLLM)
    monkeypatch.setattr(yt_scraper.agent.tools, "search_youtube", fake_search)
    monkeypatch.setattr(main, "get_llm", lambda: ScriptedLLM(responses=[
        tool_call("yt_scraper", "find 4 shaving videos", 1), AIMessage("Done.")]))
    monkeypatch.setattr(main, "SUBAGENTS", [yt_scraper])
    app = main.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "p2"}}

    out = app.invoke({"messages": [{"role": "user", "content": "find shaving videos"}]}, cfg)
    assert out["__interrupt__"]
    out = app.invoke(Command(resume={"decisions": [{"type": "reject", "message": "no reviews"}]}), cfg)
    assert out["__interrupt__"]  # round 2 review, still inside the same sub-agent call
    out = app.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
    tool_results = [m.content for m in out["messages"] if m.type == "tool"]
    # round 2 only found v3 (rejected v1, v2, v4 are excluded), and the fake screen marks v3 not relevant
    assert tool_results[-1].startswith("Approved 0 videos")
    assert out["messages"][-1].content == "Done."


def test_pipeline_with_labeling(tmp_path, monkeypatch):
    """main -> yt_scraper -> scraper review -> labeling -> download gate -> labels review (inline verdicts) -> CSV."""
    engine = FakeEngine()
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("AUTOLABEL_URL", "http://engine")
    monkeypatch.setattr(labeling.agent.tools, "TRANSPORT", httpx.MockTransport(engine))
    monkeypatch.setattr(labeling.agent.tools, "SLEEP", lambda s: None)
    monkeypatch.setattr(yt_scraper.agent, "get_llm", FakeLLM)
    monkeypatch.setattr(yt_scraper.agent.tools, "search_youtube", fake_search)

    class Planner(ScriptedLLM):  # second call needs the CSV path the scraper returned
        def _generate(self, messages, *a, **kw):
            tools_done = [m for m in messages if m.type == "tool"]
            if len(tools_done) == 1:
                path = tools_done[0].content.split("Reviewed CSV: ")[1]
                self.responses = [tool_call("labeling", f"label {path}", 2), AIMessage("Dataset labelled.")]
                self.i = 0
            return super()._generate(messages, *a, **kw)

    monkeypatch.setattr(main, "get_llm", lambda: Planner(responses=[tool_call("yt_scraper", "find 4 shaving videos", 1)]))
    app = main.build(checkpointer=InMemorySaver())  # default SUBAGENTS: yt_scraper, labeling
    cfg = {"configurable": {"thread_id": "p3"}}
    gate = lambda out: out["__interrupt__"][0].value["action_requests"][0]

    out = app.invoke({"messages": [{"role": "user", "content": "find shaving videos and label them"}]}, cfg)
    assert gate(out)["name"] == "approve_csv"
    out = app.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
    assert gate(out)["name"] == "approve_download" and engine.paths() == ["/estimate"]
    scraped = next(tmp_path.glob("shaving_face_*[0-9].csv"))
    assert "channel_id" in next(csv.reader(open(scraped)))  # the engine groups videos by channel

    out = app.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
    assert gate(out)["name"] == "review_labels"
    ingested = next(b for m, p, b, _ in engine.calls if p == "/jobs/ingest")["rows"]
    assert sorted(r["video_id"] for r in ingested) == ["v1", "v2", "v4"]  # approved rows only (v3 was screened out)

    verdicts = {"type": "edit", "edited_action": {"name": "review_labels", "args": {"verdicts": {"11": "yes", "12": "no"}}}}
    out = app.invoke(Command(resume={"decisions": [verdicts]}), cfg)
    tool_results = [m.content for m in out["messages"] if m.type == "tool"]
    assert tool_results[1].startswith("Labelled 1 videos for `shaving_face` (run `r1`)")
    assert "switched from vlm_a to vlm_b" in tool_results[1]
    assert engine.paths() == ["/estimate", "/jobs/ingest", "/jobs/label", "/jobs/review"]  # each job once despite resumes
    assert out["messages"][-1].content == "Dataset labelled."
    labels = list(csv.DictReader(open(next(tmp_path.glob("*_labels.csv")))))
    assert [(r["video_id"], r["positive"], r["error"]) for r in labels] == [
        ("v1", "True", ""), ("v4", "False", "download failed: HTTP 403")]
