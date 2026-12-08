"""Terminal runner shared by every agent: python -m agents.<name> "request" | --thread <id>.

State lives in Postgres (docker compose up -d postgres), so a paused review can be answered later.
"""
import json
import os
import sys
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command


def db_url() -> str:
    e = os.environ.get
    return e("DATABASE_URL") or (
        f"postgresql://{e('POSTGRES_USER', 'autolabel')}:{e('POSTGRES_PASSWORD', 'change-me')}"
        f"@{e('POSTGRES_HOST', 'localhost')}:{e('POSTGRES_PORT', '5432')}/{e('POSTGRES_DB', 'autolabel')}")


def _ask(pause: dict) -> dict | None:
    """Answer a review gate. Returns the resume value, or None to stop and come back later."""
    req = pause["action_requests"][0]
    print(f"\n[review] {req['description']}\nargs: {json.dumps(req['args'])}")
    cmd, _, rest = input("approve / reject <feedback> / edit <json args> / later: ").strip().partition(" ")
    if cmd == "later":
        return None
    if cmd == "reject":
        return {"decisions": [{"type": "reject", "message": rest}]}
    if cmd == "edit":
        return {"decisions": [{"type": "edit", "edited_action": {"name": req["name"], "args": json.loads(rest)}}]}
    return {"decisions": [{"type": "approve"}]}


def run(build, argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv
    with PostgresSaver.from_conn_string(db_url()) as cp:
        cp.setup()  # idempotent
        app = build(checkpointer=cp)
        if argv[:1] == ["--thread"]:
            cfg = {"configurable": {"thread_id": argv[1]}}
            out = {"__interrupt__": app.get_state(cfg).interrupts}
        else:
            cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
            out = app.invoke({"messages": [HumanMessage(" ".join(argv))]}, cfg)
        tid = cfg["configurable"]["thread_id"]
        print(f"thread: {tid}")
        while True:
            if out.get("messages"):
                print(f"\n{out['messages'][-1].content}")
            if not out.get("__interrupt__"):
                return
            answer = _ask(out["__interrupt__"][0].value)
            if answer is None:
                print(f"Paused. Resume with: --thread {tid}")
                return
            out = app.invoke(Command(resume=answer), cfg)
