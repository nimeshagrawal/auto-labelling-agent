"""Offline: main agent with a scripted LLM and two stand-in sub-agents.

Checks the wiring, not the sub-agents: tasks reach the right sub-agent in order, a sub-agent's review pause
surfaces in the main thread, and the user's answer flows back into that sub-agent.
"""
from types import SimpleNamespace
from typing import Annotated, TypedDict

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from agents.main import agent as main
from common.messages import last_human_text, review_answer, review_request

calls = []


class S(TypedDict):
    messages: Annotated[list, add_messages]


def fake_scraper():
    def node(state):
        calls.append(("scraper", last_human_text(state["messages"])))
        kind, _, _ = review_answer(interrupt(review_request("approve_csv", "3 videos", {})))
        return {"messages": [AIMessage(f"{kind}: reviewed CSV outputs/x.csv")]}
    g = StateGraph(S)
    g.add_node(node)
    g.add_edge(START, "node")
    return g.compile()


def fake_detector():
    def node(state):
        calls.append(("detector", last_human_text(state["messages"])))
        return {"messages": [AIMessage("Labels CSV: outputs/x_labels.csv")]}
    g = StateGraph(S)
    g.add_node(node)
    g.add_edge(START, "node")
    return g.compile()


class ScriptedLLM(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kw):
        return self


def tool_call(name, task, i):
    return AIMessage("", tool_calls=[{"name": name, "args": {"task": task}, "id": f"c{i}", "type": "tool_call"}])


def test_main_delegates_and_passes_review_through(monkeypatch):
    calls.clear()
    llm = ScriptedLLM(responses=[
        tool_call("yt_scraper", "find 3 shaving videos", 1),
        tool_call("labeling", "label the reviewed videos", 2),  # model forgot the path
        AIMessage("Done: outputs/x_labels.csv"),
    ])
    monkeypatch.setattr(main, "get_llm", lambda: llm)
    monkeypatch.setattr(main, "SUBAGENTS", [
        SimpleNamespace(NAME="yt_scraper", DESCRIPTION="finds videos", build=fake_scraper),
        SimpleNamespace(NAME="labeling", DESCRIPTION="labels videos", build=fake_detector),
    ])
    app = main.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "m1"}}

    out = app.invoke({"messages": [{"role": "user", "content": "build a shaving dataset"}]}, cfg)
    assert out["__interrupt__"][0].value["action_requests"][0]["name"] == "approve_csv"  # sub-agent pause surfaced

    out = app.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
    assert calls == [("scraper", "find 3 shaving videos"), ("scraper", "find 3 shaving videos"),  # re-run on resume
                     ("detector", "label the reviewed videos\nInput file from the previous step: outputs/x.csv")]
    tool_results = [m.content for m in out["messages"] if m.type == "tool"]
    assert tool_results == ["approve: reviewed CSV outputs/x.csv", "Labels CSV: outputs/x_labels.csv"]
    assert out["messages"][-1].content == "Done: outputs/x_labels.csv"


def test_user_concept_reaches_the_sub_agent(monkeypatch):
    calls.clear()
    llm = ScriptedLLM(responses=[
        tool_call("labeling", "label the hand washing videos in outputs/x.csv", 1),  # model dropped the concept
        AIMessage("Done"),
    ])
    monkeypatch.setattr(main, "get_llm", lambda: llm)
    monkeypatch.setattr(main, "SUBAGENTS", [
        SimpleNamespace(NAME="labeling", DESCRIPTION="labels videos", build=fake_detector)])
    app = main.build(checkpointer=InMemorySaver())
    app.invoke({"messages": [{"role": "user", "content": "label outputs/x.csv. concept: hand_washing"}]},
               {"configurable": {"thread_id": "m-concept"}})
    assert calls == [("detector", "label the hand washing videos in outputs/x.csv\nconcept: hand_washing")]


def test_tool_loop_is_stopped(monkeypatch):
    calls.clear()
    llm = ScriptedLLM(responses=[tool_call("labeling", f"label outputs/x.csv try {i}", i) for i in range(10)])
    monkeypatch.setattr(main, "get_llm", lambda: llm)
    monkeypatch.setattr(main, "SUBAGENTS", [SimpleNamespace(NAME="labeling", DESCRIPTION="labels", build=fake_detector)])
    out = main.build(checkpointer=InMemorySaver()).invoke(
        {"messages": [{"role": "user", "content": "label"}]}, {"configurable": {"thread_id": "m2"}})
    assert len(calls) == 1  # repeats of an agent already called for this request are refused, not run
    refused = [m for m in out["messages"] if m.type == "tool" and "not needed for this request" in m.content]
    assert len(refused) == 3  # then ToolCallLimitMiddleware(run_limit=4) ends the run
    assert out["messages"][-1].type == "ai"


def test_hidden_agent_call_is_refused_and_history_is_not_shown(monkeypatch):
    calls.clear()
    seen = []

    class Recording(ScriptedLLM):
        def _generate(self, messages, *a, **kw):
            seen.append([m.type for m in messages])
            return super()._generate(messages, *a, **kw)

    llm = Recording(responses=[tool_call("labeling", "label outputs/x.csv", 1), AIMessage("done")])
    monkeypatch.setattr(main, "get_llm", lambda: llm)
    monkeypatch.setattr(main, "SUBAGENTS", [
        SimpleNamespace(NAME="labeling", DESCRIPTION="labels", USE_WHEN=r"\blabel", build=fake_detector)])
    old_turn = [{"role": "user", "content": "label outputs/old.csv"}, {"role": "assistant", "content": "old answer"}]
    out = main.build(checkpointer=InMemorySaver()).invoke(
        {"messages": old_turn + [{"role": "user", "content": "get 5 shaving videos"}]}, {"configurable": {"thread_id": "m3"}})
    assert calls == []  # model asked for it anyway; it wasn't run
    assert seen[0] == ["system", "ai", "human"]  # only the last answer is shown, not earlier turns


def test_only_matching_agents_are_offered(monkeypatch):
    offered = []

    class Recording(ScriptedLLM):
        def bind_tools(self, tools, **kw):
            offered.append(sorted(t.name for t in tools))
            return self

    monkeypatch.setattr(main, "SUBAGENTS", [
        SimpleNamespace(NAME="yt_scraper", DESCRIPTION="finds videos", build=fake_scraper),
        SimpleNamespace(NAME="labeling", DESCRIPTION="labels", USE_WHEN=r"\blabel", build=fake_detector),
    ])
    for i, text in enumerate(["get 5 shaving videos", "find 5 videos and label them"]):
        monkeypatch.setattr(main, "get_llm", lambda: Recording(responses=[AIMessage("ok")]))
        main.build(checkpointer=InMemorySaver()).invoke(
            {"messages": [{"role": "user", "content": text}]}, {"configurable": {"thread_id": f"o{i}"}})
    assert offered == [["yt_scraper"], ["labeling", "yt_scraper"]]


def test_yes_to_an_offered_step_allows_it(monkeypatch):
    calls.clear()
    llm = ScriptedLLM(responses=[tool_call("labeling", "label outputs/x.csv", 1), AIMessage("done")])
    monkeypatch.setattr(main, "get_llm", lambda: llm)
    monkeypatch.setattr(main, "SUBAGENTS", [
        SimpleNamespace(NAME="labeling", DESCRIPTION="labels", USE_WHEN=r"\blabel", build=fake_detector)])
    history = [{"role": "user", "content": "get 5 shaving videos"},
               {"role": "assistant", "content": "Saved outputs/x.csv. Shall I label them?"},
               {"role": "user", "content": "yes do it"}]
    main.build(checkpointer=InMemorySaver()).invoke({"messages": history}, {"configurable": {"thread_id": "m4"}})
    assert calls == [("detector", "label outputs/x.csv")]
