"""Contract between the two halves over real HTTP: the agents' labeling graph (agent venv, no engine imports)
against autolabel.service (this venv) on the fake-backed engine of test_bridge. Both sides have their own unit
tests against stand-ins of each other; this one catches a field one side renames and the other still reads.
Skipped when the agent venv (.venv-agents, requirements.txt) is missing."""
from __future__ import annotations

import csv
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from test_bridge import VIDS, engine, fake_download, row  # noqa: F401 - engine, fake_download are fixtures

ROOT = Path(__file__).resolve().parents[1]
AGENT_PY = ROOT / ".venv-agents" / "bin" / "python"

DRIVER = r"""
import json, sys
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from agents.labeling import agent as lab, tools

csv_path = sys.argv[1]
app, cfg = lab.build(InMemorySaver()), {"configurable": {"thread_id": "contract"}}
gates = []

def gate(out):
    req = out["__interrupt__"][0].value["action_requests"][0]
    gates.append(req["name"])
    return req

out = app.invoke({"messages": [{"role": "user", "content": f"label {csv_path}"}]}, cfg)
while "__interrupt__" in out:
    req = gate(out)
    if req["name"] == "approve_download":
        out = app.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
    elif req["name"] == "review_labels":
        run = tools.get("/concepts/shaving_face/status")["loop"]["label_run"]
        wins = tools.get(f"/runs/{run}/review", concept="shaving_face", limit=500)["windows"]
        verdicts = {str(w["task_id"]): "yes" for w in wins if not w.get("verdict")}
        out = app.invoke(Command(resume={"decisions": [{"type": "edit", "edited_action": {
            "name": "review_labels", "args": {"verdicts": verdicts}}}]}), cfg)
    else:
        raise SystemExit(f"unexpected gate {req['name']}")
print(json.dumps({"gates": gates, "final": out["messages"][-1].content}))
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_service(ctx):
    import uvicorn

    from autolabel.service.app import create_app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(token=""), host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(timeout=10)


@pytest.mark.skipif(not AGENT_PY.exists(), reason="agent venv .venv-agents not installed")
def test_labeling_agent_drives_the_real_service(ctx, engine, fake_download, live_service, tmp_path):
    rows = [row(v) for v in VIDS[:2]] + [row("newvideo001")]   # two already on disk, one to download
    src = tmp_path / "shaving_face_20261013-120000.csv"
    with open(src, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    env = {**os.environ, "AUTOLABEL_URL": live_service, "AUTOLABEL_POLL_S": "0.05", "PYTHONPATH": str(ROOT),
           "AUTOLABEL_CONCEPT": "shaving_face"}
    env.pop("AUTOLABEL_TOKEN", None)
    p = subprocess.run([str(AGENT_PY), "-c", DRIVER, str(src)], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["gates"][0] == "approve_download" and "review_labels" in out["gates"], out
    assert fake_download == ["newvideo001"]
    labels = list(csv.DictReader(open(src.with_name(src.stem + "_labels.csv"))))
    assert {r["video_id"] for r in labels} == {*VIDS[:2], "newvideo001"}
    # every exported window was answered; band windows over the review budget were never exported (still pending)
    assert all(not r["error"] for r in labels), labels
    run = ctx.store.q("SELECT run_id FROM runs WHERE kind='label' ORDER BY run_id DESC LIMIT 1")[0]["run_id"]
    deferred = len(ctx.store.predictions(run, qc_status="deferred"))
    assert deferred and sum(int(r["pending_review"]) for r in labels) == deferred, labels
    assert any(r["positive"] == "True" for r in labels) and "_labels.csv" in out["final"]
