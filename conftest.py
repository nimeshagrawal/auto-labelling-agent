"""The two halves run in different environments, so each test run collects only the half it can import.

agents/ (LangGraph) runs in the agent venv (requirements.txt), autolabel/ tests (tests/) need the engine's numpy
and yaml. `pytest` from either environment then runs every test that environment can run.
"""
import importlib.util

collect_ignore_glob = []
if importlib.util.find_spec("langgraph") is None:
    collect_ignore_glob.append("agents/*")
if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("yaml") is None:
    collect_ignore_glob.append("tests/*")
