"""autolabel.service over HTTP (FastAPI TestClient): routes, error codes, auth, the job queue and the GPU lock.
The engine work is the fake-backed bridge of test_bridge (fake downloads, fake Executor, no docker, no GPU)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from autolabel.service.app import create_app
from autolabel.service.jobs import JobQueue
from test_bridge import PIPE, VIDS, engine, fake_download, row  # noqa: F401 - engine, fake_download are fixtures


@pytest.fixture
def client(ctx):
    app = create_app(token="")
    with TestClient(app) as c:
        c.app_state = app.state
        yield c


def wait(client, job_id: str, timeout: float = 20.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish: {job}")


def submit(client, path: str, body: dict) -> dict:
    r = client.post(path, json=body)
    assert r.status_code == 200, r.text
    return wait(client, r.json()["job_id"])


def test_health_concepts_and_errors(client):
    h = client.get("/health").json()
    assert h["ok"] is True and "shaving_face" in h["concepts"] and h["busy"] is None
    concepts = {c["name"]: c for c in client.get("/concepts").json()}
    assert concepts["shaving_face"]["window_s"] == 4.0 and concepts["razor_box"]["label_type"] == "bbox_track"
    r = client.get("/concepts/nope/status")
    assert r.status_code == 404 and "unknown concept" in r.json()["detail"]
    r = client.post("/estimate", json={"concept": "shaving_face"})
    assert r.status_code == 400 and "videos" in r.json()["detail"]
    assert client.get("/jobs/nope").status_code == 404
    assert client.get("/runs/label-nope/labels").status_code == 404


def test_token_guards_everything_but_health(ctx):
    with TestClient(create_app(token="s3cret")) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/concepts").status_code == 401
        assert c.get("/concepts", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.get("/concepts", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_estimate(client):
    r = client.post("/estimate", json={"concept": "shaving_face", "videos": [{"video_id": "aaaaaaaaaa1",
                                                                              "duration_s": 600}]})
    assert r.status_code == 200
    assert r.json()["to_download"] == 1 and r.json()["fits"] is True and r.json()["unknown_duration"] == []


def test_ingest_label_review_labels_over_http(ctx, client, engine, fake_download):
    job = submit(client, "/jobs/ingest", {"concept": "shaving_face", "rows": [row(v) for v in VIDS[:2]]})
    assert job["status"] == "done" and job["kind"] == "ingest", job
    assert sorted(job["result"]["video_ids"]) == sorted(VIDS[:2]) and job["params"] == {"rows": 2, "approve_gb": None}
    assert sorted(fake_download) == []   # engine's sourced videos already have their mp4: nothing to download

    job = submit(client, "/jobs/label", {"concept": "shaving_face", "video_ids": VIDS[:2]})
    res = job["result"]
    assert res["status"] == "waiting_for_review" and res["pipeline"] == PIPE.id and res["review"]["pending"] == 4
    run_id = res["label_run"]
    r = client.post("/jobs/label", json={"concept": "shaving_face", "video_ids": [VIDS[2]]})
    assert r.status_code == 409 and run_id in r.json()["detail"]

    rv = client.get(f"/runs/{run_id}/review", params={"limit": 10}).json()   # concept looked up from the run
    assert rv["pending"] == 4 and len(rv["windows"]) == 4
    csv_r = client.get(f"/runs/{run_id}/review.csv", params={"concept": "shaving_face"})
    assert csv_r.status_code == 200 and csv_r.headers["content-type"].startswith("text/csv")
    assert len(csv_r.text.strip().splitlines()) == 5

    verdicts = {str(w["task_id"]): "yes" for w in rv["windows"]}
    bad = client.post("/jobs/review", json={"concept": "shaving_face", "run_id": run_id,
                                            "verdicts": {**verdicts, "424242": "no"}})
    assert bad.status_code == 400 and "424242" in bad.json()["detail"] and ctx.store.reviews(run_id) == []
    r = client.post("/jobs/review", json={"concept": "shaving_face", "run_id": run_id, "verdicts": {"inf": "yes"}})
    assert r.status_code == 400 and "not an integer window id" in r.json()["detail"]
    r = client.post("/jobs/review", json={"concept": "shaving_face", "run_id": run_id, "accept_partial": True})
    assert r.status_code == 400 and "at least one verdict imported" in r.json()["detail"]
    st = client.get("/concepts/shaving_face/status").json()["loop"]
    assert st["videos"] == sorted(VIDS[:2]) and st["status"] == "waiting_for_review" and st["label_run"] == run_id
    pr = client.get("/concepts/shaving_face/progress").json()
    assert pr["videos"]["total"] >= 2 and pr["labelled_videos"] == 2 and pr["label_runs_total"] == 1
    lr = pr["label_runs"][0]
    assert lr["run_id"] == run_id and lr["videos"] == 2 and lr["review_pending"] == 4 and lr["review_answered"] == 0
    assert lr["windows"] == sum(lr["by_qc"].values()) and client.get("/concepts/nope/progress").status_code == 404
    first = dict([next(iter(verdicts.items()))])
    job = submit(client, "/jobs/review", {"concept": "shaving_face", "run_id": run_id, "verdicts": first})
    assert job["result"]["status"] == "waiting_for_review" and job["result"]["imported"] == 1
    job = submit(client, "/jobs/review", {"concept": "shaving_face", "run_id": run_id, "accept_partial": True,
                                          "verdicts": {}})   # no new verdict: continue with the one so far
    assert job["status"] == "done" and job["result"]["status"] == "done" and job["result"]["imported"] == 0
    job = submit(client, "/jobs/review", {"concept": "shaving_face", "run_id": run_id, "verdicts": verdicts,
                                          "reviewer": "ann"})
    assert job["status"] == "done", job
    assert job["result"]["status"] == "done" and job["result"]["resumed"] is False   # late verdicts are stored
    assert job["result"]["imported"] == 4

    labels = client.get(f"/runs/{run_id}/labels", params={"concept": "shaving_face"}).json()
    assert labels["run_id"] == run_id and len(labels["videos"]) == 2
    assert all(v["positive"] for v in labels["videos"])
    jobs = client.get("/jobs").json()
    assert [j["kind"] for j in jobs] == ["review", "review", "review", "label", "ingest"]


def test_label_of_videos_outside_the_pool_is_a_400(client, engine):
    r = client.post("/jobs/label", json={"concept": "shaving_face", "video_ids": ["notinpool01", VIDS[0]]})
    assert r.status_code == 400 and "notinpool01: not a video of this concept" in r.json()["detail"]
    assert client.get("/jobs").json() == [] and client.get("/concepts/shaving_face/status").json()["loop"] is None


def test_failed_job_keeps_error_and_status(ctx, client, fake_download):
    from autolabel.netbudget import net_lock

    with net_lock(ctx.paths.data):   # another process is downloading
        job = submit(client, "/jobs/ingest", {"concept": "shaving_face", "rows": [row("hhhhhhhhhh8")]})
    assert job["status"] == "failed" and job["error_status"] == 503
    assert "another download is running" in job["error"] and fake_download == []


def test_job_results_are_json_safe_and_encoder_errors_are_500(client):
    import numpy as np

    q = client.app_state.jobs
    for res in ({"x": float("nan")}, {"x": np.int64(3)}, {"x": np.float64("inf"), "p": Path("/tmp/x")}):
        job_id = q.submit("label", "shaving_face", {}, lambda res=res: res)["job_id"]
        job = wait(client, job_id)
        r = client.get(f"/jobs/{job_id}")
        assert r.status_code == 200 and job["status"] == "done", r.text
    assert r.json()["result"] == {"x": None, "p": "/tmp/x"}

    @client.app.get("/broken")
    def broken():
        return {"x": object()}   # a server bug: the response cannot be encoded

    r = client.get("/broken")
    assert r.status_code == 500 and r.json()["detail"].startswith("internal error")


def test_box_concept_labels_are_boxes(client):
    """A box run's labels are its boxes per keyframe (not window tags)."""
    from autolabel.bridge import load_ctx

    c = load_ctx("razor_box")
    run_id = c.store.new_run("razor_box", "label", {"id": "box:p"})
    frames = [{"frame": 0, "t": 0.0, "W": 64, "H": 48,
               "boxes": [{"label": "razor", "box": [1, 2, 30, 40], "score": 0.9, "det_score": 0.9},
                         {"label": "razor", "box": [40, 30, 60, 46], "score": 0.2, "det_score": 0.2}]}]
    c.store.add_predictions(run_id, "razor_box", [{"video_id": "v1", "t0": 0.0, "t1": 4.0, "window_id": 0,
                                                   "score": 0.9, "raw_score": 0.9, "label": "razor",
                                                   "attributes": {"frames": frames, "score_thr": 0.5}}])
    r = client.get(f"/runs/{run_id}/labels")
    assert r.status_code == 200, r.text
    v = r.json()["videos"][0]
    assert v["positive"] and v["n_boxes"] == 1
    assert v["frames"][0]["boxes"][0]["box"] == [1, 2, 30, 40] and v["frames"][0]["boxes"][0]["source"] == "auto"


def test_box_concept_review_over_http(client, monkeypatch):
    """A box run's review lists the keyframes' boxes to check; box_lines import as box verdicts and resume the loop."""
    from autolabel.bridge import load_ctx
    from autolabel.boxes.gt import box_reviews
    from autolabel.orchestrator import agent

    c = load_ctx("razor_box")
    run_id = c.store.new_run("razor_box", "label", {"id": "box:p"})
    frames = [{"frame": 4, "t": 1.0, "W": 64, "H": 48,
               "boxes": [{"label": "razor", "box": [1, 2, 30, 40], "score": 0.9, "det_score": 0.9},
                         {"label": "razor", "box": [40, 30, 60, 46], "score": 0.4, "det_score": 0.4}]}]
    c.store.add_predictions(run_id, "razor_box", [{"video_id": "v1", "t0": 0.0, "t1": 4.0, "window_id": 0,
                                                   "score": 0.9, "raw_score": 0.9, "label": "razor",
                                                   "attributes": {"frames": frames, "score_thr": 0.3}}])
    c.store.set_qc([(p["id"], "review", "uncertain") for p in c.store.predictions(run_id)])
    c.store.set_state("razor_box", agent.STATE_KEY, {"status": "waiting_for_review", "round": 1, "label_run": run_id})

    r = client.get(f"/runs/{run_id}/review", params={"concept": "razor_box"}).json()
    assert r["boxes"] and r["classes"] == ["razor"] and r["pending"] == 2 and r["windows"][0]["boxes_pending"] == 2
    k = r["keyframes"]["v1"][0]
    assert (k["frame"], k["t"], k["W"]) == (4, 1.0, 64) and [b["box"] for b in k["boxes"]] == [[1, 2, 30, 40],
                                                                                                 [40, 30, 60, 46]]
    base = {"video_id": "v1", "frame": 4, "t": 1.0, "label": "razor", "frame_complete": True}
    bad = client.post("/jobs/review", json={"concept": "razor_box", "run_id": run_id, "box_lines": [
        {**base, "pred_box": [1, 2, 30, 40], "verdict": "correct"}]})   # correct needs the new box
    assert bad.status_code == 400 and "box" in bad.json()["detail"]
    monkeypatch.setattr(agent, "run_loop", lambda ctx, **kw: {"status": "done", "round": 1, "steps": {}})
    job = submit(client, "/jobs/review", {"concept": "razor_box", "run_id": run_id, "reviewer": "dl", "box_lines": [
        {**base, "pred_box": [1, 2, 30, 40], "verdict": "accept"},
        {**base, "pred_box": [40, 30, 60, 46], "verdict": "reject"},
        {**base, "pred_box": None, "verdict": "missed", "box": [5, 5, 20, 20]}]})
    assert job["status"] == "done", job
    assert job["result"]["imported"] == 3 and job["result"]["review"]["pending"] == 0
    assert sorted(x["verdict"] for x in box_reviews(c, run_id=run_id)) == ["accept", "missed", "reject"]
    assert client.get(f"/runs/{run_id}/review", params={"concept": "razor_box"}).json()["keyframes"] == {}


def test_infer_and_busy(client, engine, fake_download):
    body = {"video_url": "https://www.youtube.com/watch?v=hhhhhhhhhh8", "task": "temporal_segment",
            "concept": "shaving_face", "definition": "x", "hard_negatives": {}, "window_s": 4, "fps": 4,
            "duration_s": 24}
    gpu = client.app_state.gpu
    assert gpu.acquire(blocking=False)
    try:
        r = client.post("/infer", json=body)
        assert r.status_code == 503
    finally:
        gpu.release()
    r = client.post("/infer", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["labels"][0]["label"] == "shaving_face" and r.json()["video_id"] == "hhhhhhhhhh8"
    r = client.post("/infer", json={**body, "window_s": 2})
    assert r.status_code == 400 and "window_s" in r.json()["detail"]
    from autolabel.bridge import load_ctx

    load_ctx("shaving_face").store.set_splits("shaving_face", {"hhhhhhhhhh8": "test"}, force=True)
    r = client.post("/infer", json=body)
    assert r.status_code == 400 and "frozen GT video" in r.json()["detail"]


# ---- the queue itself -------------------------------------------------------------------------------------------
def test_jobs_run_in_order_one_at_a_time_and_persist(tmp_path):
    q = JobQueue(tmp_path / "jobs")
    seen, active, peak = [], [0], [0]
    gate = threading.Event()

    def work(i):
        def fn():
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            gate.wait(5)
            seen.append(i)
            active[0] -= 1
            if i == 2:
                raise ValueError("bad input")
            return {"i": i}
        return fn

    ids = [q.submit("label", "shaving_face", {"i": i}, work(i))["job_id"] for i in range(3)]
    gate.set()
    t0 = time.time()
    while q.get(ids[-1])["status"] in ("queued", "running") and time.time() - t0 < 10:
        time.sleep(0.01)
    q.close()
    assert seen == [0, 1, 2] and peak[0] == 1
    assert [q.get(i)["status"] for i in ids] == ["done", "done", "failed"]
    failed = q.get(ids[2])
    assert failed["error"] == "ValueError: bad input" and failed["error_status"] == 400
    stored = json.loads((tmp_path / "jobs" / f"{ids[0]}.json").read_text())
    assert stored["result"] == {"i": 0} and stored["params"] == {"i": 0}


def test_restart_marks_running_and_queued_jobs_interrupted(tmp_path):
    d = tmp_path / "jobs"
    d.mkdir()
    for jid, st in (("label-1", "running"), ("ingest-2", "queued"), ("label-0", "done")):
        (d / f"{jid}.json").write_text(json.dumps({"job_id": jid, "kind": jid.split("-")[0], "concept": "c",
                                                   "status": st, "created": f"2026-10-13T10:00:0{jid[-1]}"}))
    q = JobQueue(d, start=False)
    assert q.get("label-1")["status"] == "interrupted" and "restarted" in q.get("label-1")["error"]
    assert q.get("ingest-2")["status"] == "interrupted" and q.get("label-0")["status"] == "done"
    assert json.loads((d / "label-1.json").read_text())["status"] == "interrupted"
    assert q.busy is None and [j["job_id"] for j in q.list()] == ["ingest-2", "label-1", "label-0"]
