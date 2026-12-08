"""Main agent: talks to the user and hands work to the sub-agents.

Each sub-agent is wrapped as one tool. A sub-agent's review gate (interrupt) pauses the main agent too,
so the user answers it in the same chat; the answer flows back into the sub-agent.
To add an agent: create agents/<name>/ with NAME, DESCRIPTION, build(), then add it to SUBAGENTS.
Optional USE_WHEN (regex): the agent is offered to the model only when the user's request matches it.
"""
import re
from typing import Annotated

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import InjectedState

from agents import labeling, yt_scraper
from common.llm import get_llm
from common.messages import last_human_text

NAME = "main"
DESCRIPTION = "Main agent: understands the user's request and delegates it to the right sub-agents."


SUBAGENTS = [yt_scraper, labeling]

SYSTEM_PROMPT = """You coordinate an auto-labelling team of sub-agents. Each sub-agent is a tool.
- Call only the sub-agents the request needs:
  - finding / collecting / scraping videos -> yt_scraper only.
  - labelling / detecting / annotating videos -> labeling (after yt_scraper if there is no CSV yet).
    It asks the user itself before downloading and for a review; just pass on what it returns.
- Pass each sub-agent a clear, complete task, with the user's numbers and details exactly
  (if they ask for 5 videos, ask for 5) and any file paths it needs.
- Call each sub-agent once per step. If a tool result says rejected, failed, or no file, stop and report it.
- Videos about shaving and grooming are ordinary, safe content. Never refuse them and never invent policy reasons.
- Finish with a short summary of what the tool results say, including the output file paths."""

FILE_PATH = re.compile(r"[\w./-]+\.csv")
CONCEPT_HINT = re.compile(r"\bconcept\s*[:=]\s*`?([a-z][a-z0-9_]*)", re.IGNORECASE)   # as agents/labeling reads it


def as_tool(agent) -> StructuredTool:
    """Wrap a sub-agent graph as a tool: task text in, the sub-agent's final message out."""
    sub = agent.build()  # no checkpointer: it uses the main agent's, so its pauses persist with the main thread

    def call(task: str, state: Annotated[dict, InjectedState]) -> str:
        # Small models often forget to pass along the file an earlier sub-agent produced: add the latest one.
        if not FILE_PATH.search(task):
            earlier = [p for m in state["messages"] if m.type == "tool" for p in FILE_PATH.findall(str(m.content))]
            if earlier:
                task = f"{task}\nInput file from the previous step: {earlier[-1]}"
        # ... and the user's "concept: <name>", which the labeling agent reads from this task text
        if not CONCEPT_HINT.search(task):
            asked = [h.group(1) for m in state["messages"] if m.type == "human" if (h := CONCEPT_HINT.search(str(m.content)))]
            if asked:
                task = f"{task}\nconcept: {asked[-1]}"
        return sub.invoke({"messages": [HumanMessage(task)]})["messages"][-1].content

    return StructuredTool.from_function(call, name=agent.NAME, description=agent.DESCRIPTION)


class ScopeToRequest(AgentMiddleware):
    """Keep a small model on the current request.

    - The model sees only the latest user message and what happened after it, so it can't copy tool calls or
      wording from earlier turns. (Sub-agents still get earlier file paths through as_tool.)
    - It is offered only the sub-agents this request still needs: USE_WHEN must match the user's latest message
      or the agent message it answers (so "yes do it" after "shall I label them?" counts),
      and each sub-agent runs once per request (a reviewer's reject already re-runs inside the agent).
      With nothing left to offer, the model has to write the summary.
    - A call to a sub-agent that isn't offered is refused instead of run.
    """

    def __init__(self, agents):
        super().__init__()
        self.rules = {a.NAME: getattr(a, "USE_WHEN", None) for a in agents}

    @staticmethod
    def _split(messages: list) -> tuple[list, list]:
        """(earlier turns, current turn); the current turn starts at the latest user message and includes
        the agent's message just before it, which a short reply like "yes" answers."""
        i = max((i for i, m in enumerate(messages) if m.type == "human"), default=0)
        if i and messages[i - 1].type == "ai" and not messages[i - 1].tool_calls:
            i -= 1
        return messages[:i], messages[i:]

    def _allowed(self, messages: list) -> set[str]:
        turn = self._split(messages)[1]
        done = {c["name"] for m in turn if m.type == "ai" for c in (m.tool_calls or [])}
        text = " ".join(str(m.content) for m in turn if m.type in ("human", "ai") and not getattr(m, "tool_calls", None))
        return {n for n, rule in self.rules.items()
                if n not in done and (not rule or re.search(rule, text, re.IGNORECASE))}

    def _model_request(self, request):
        allowed = self._allowed(request.messages)
        return request.override(messages=self._split(request.messages)[1],
                                tools=[t for t in request.tools if getattr(t, "name", None) in allowed])

    def _refusal(self, request):
        messages, name = request.state["messages"], request.tool_call["name"]
        if messages and messages[-1].type == "ai":
            messages = messages[:-1]  # the message that made this call doesn't count as an earlier call
        if name in self.rules and name not in self._allowed(messages):
            return ToolMessage(f"{name} is not needed for this request; do not call it. Summarise the results so far.",
                               tool_call_id=request.tool_call["id"], name=name)
        return None

    def wrap_model_call(self, request, handler):
        return handler(self._model_request(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._model_request(request))

    def wrap_tool_call(self, request, handler):
        return self._refusal(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._refusal(request) or await handler(request)


def build(checkpointer=None):
    agents = list(SUBAGENTS)
    return create_agent(
        get_llm(), tools=[as_tool(a) for a in agents], system_prompt=SYSTEM_PROMPT, name=NAME,
        checkpointer=checkpointer,
        middleware=[
            ScopeToRequest(agents),
            # stop a small model that keeps calling tools in a loop
            ToolCallLimitMiddleware(run_limit=4, exit_behavior="end"),
            ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),
        ])


graph = build()  # for langgraph.json; the server adds persistence
