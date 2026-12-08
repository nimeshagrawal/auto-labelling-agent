"""Step 1: the YouTube scraper agent (agents/yt_scraper) on the prompt, with its review gate answered at the terminal.
Writes <run>/videos.csv (the reviewed list) and <run>/plan.json (concept, definition, hard negatives, queries)."""
import json
import os
import shutil
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

APPROVE = {"decisions": [{"type": "approve"}]}


def configure(cfg: dict, run_dir: Path) -> None:
    """The agent reads its settings from the environment (agents/README.md)."""
    ep, s = cfg["endpoints"], cfg["search"]
    os.environ.update({
        "LLM_BASE_URL": ep["search"]["url"], "LLM_MODEL": ep["search"]["model"],
        "LLM_REASONING_EFFORT": "",                       # vLLM: thinking is turned off through the chat template
        "VISION_LLM_BASE_URL": ep["thumbnails"]["url"], "VISION_LLM_MODEL": ep["thumbnails"]["model"],
        "SCRAPER_VISUAL": "1" if s.get("thumbnail_check", True) else "0",
        "SCRAPER_VISUAL_MIN": str(s.get("thumbnail_min", 0.9)),
        "OUTPUT_DIR": str(run_dir / "search"),            # one CSV per search round; the final one -> videos.csv
    })


def run(prompt: str, run_dir: Path, cfg: dict, auto_approve: bool) -> dict | None:
    """Returns {"prompt", "plan", "csv"} (also saved as plan.json), or None when the review was left for later."""
    configure(cfg, run_dir)
    from agents.yt_scraper import build   # after configure: the agent reads the environment
    from common.cli import _ask

    app = build(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": run_dir.name}}
    out = app.invoke({"messages": [HumanMessage(prompt)]}, thread)
    while True:
        if out.get("messages"):
            print(f"\n{out['messages'][-1].content}", flush=True)
        if not out.get("__interrupt__"):
            break
        answer = APPROVE if auto_approve else _ask(out["__interrupt__"][0].value)
        if answer is None:
            return None
        out = app.invoke(Command(resume=answer), thread)
    values = app.get_state(thread).values
    shutil.copy(values["csv_path"], run_dir / "videos.csv")
    info = {"prompt": prompt, "plan": values["plan"], "csv": str(run_dir / "videos.csv")}
    (run_dir / "plan.json").write_text(json.dumps(info, indent=2))
    return info
