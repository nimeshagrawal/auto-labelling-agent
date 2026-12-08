"""Offline: a fake engine behind httpx.MockTransport answers docs/ENGINE_API.md; run through both review gates."""
import csv
import json

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agents.labeling import agent as lab
from agents.labeling import tools

REVIEW_CSV = ("task_id,video_id,t0,t1,score,model_label,reason,clip,allowed_labels,verdict,reviewer\n"
              "11,v1,0,4,0.48,shaving_face,uncertain,/c/1.mp4,shaving_face|background,,\n"
              "12,v2,8,12,0.52,background,disagree,/c/2.mp4,shaving_face|background,,\n")


class FakeEngine:
    """Stand-in for autolabel.service. Jobs end on their second poll, so wait_job really polls."""

    def __init__(self, fits=False, to_download=2, conflict=None, needs_review=True, loop=None, unknown=(),
                 est=None, conflict_in_job=False, answers=None, labels=None, selection=None):
        self.calls, self.jobs, self.answers = [], {}, dict(answers or {})
        self.selection = selection
        self.fits, self.to_download, self.conflict, self.needs_review = fits, to_download, conflict, needs_review
        self.unknown, self.est, self.conflict_in_job, self.labels = list(unknown), est or {}, conflict_in_job, labels
        # the open round /concepts/{c}/status reports; a conflict defaults to a round waiting for review of v9
        self.loop = loop or ({"round": 1, "status": "waiting_for_review", "label_run": conflict, "pending": 2,
                              "videos": ["v9"]} if conflict else None)

    def _job(self, kind, result, error=None):
        if self.selection and result is not None and kind in ("label", "review"):
            result = {**result, "selection": self.selection}
        jid = f"j{len(self.jobs) + 1}"
        self.jobs[jid] = {"job_id": jid, "kind": kind, "concept": "shaving_face", "status": "queued", "polls": 0,
                          "result": result, "error": error, "end": "failed" if error else "done",
                          "error_status": 409 if error else None}
        return httpx.Response(200, json={"job_id": jid})

    def _waiting(self, run):
        pending = 2 - len(self.answers)
        return {"status": "waiting_for_review", "round": 1, "label_run": run, "pipeline": "vlm_a",
                "review": {"pending": pending, "answered": len(self.answers),
                           "by_reason": {"uncertain": 1, "disagree": 1}}}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        path, body = req.url.path, json.loads(req.content) if req.content else None
        self.calls.append((req.method, path, body, req.headers.get("authorization")))
        if path == "/health":
            return httpx.Response(200, json={"ok": True, "concepts": ["shaving_face"], "busy": None})
        if path == "/estimate":
            n = len(body["videos"])
            return httpx.Response(200, json={
                "videos": n, "to_download": self.to_download, "already_downloaded": n - self.to_download,
                "minutes": 3.0, "est_gb": 1.23, "cap_gb": 1.0, "day_used_gb": 0.5, "day_cap_gb": 20.0,
                "fits": self.fits, "unknown_duration": self.unknown, **self.est})
        if path == "/jobs/ingest":
            ids = [r["video_id"] for r in body["rows"]]
            return self._job("ingest", {"registered": len(ids), "downloaded": ids[:-1], "already": [], "skipped": [],
                                        "failed": [{"video_id": ids[-1], "error": "HTTP 403"}], "halt": None,
                                        "reason": None, "splits": {}, "video_ids": ids[:-1], "gt": [],
                                        **({"leaked": [{"video_id": "v9", "channel": "UC9"}], "no_duration": ["v8"]}
                                           if self.unknown else {})})
        if path.startswith("/concepts/") and path.endswith("/status"):
            return httpx.Response(200, json={"pipeline": {"id": "vlm_a"}, "loop": self.loop, "ranking": None,
                                             "memory": None, "videos": {}})
        if path == "/jobs/label":
            if self.conflict:
                self.conflict, run = None, self.conflict
                detail = f"round 1 is waiting for review of run {run}"
                if self.conflict_in_job:  # the race: accepted at submission, conflict found inside the job
                    return self._job("label", None, error=detail)
                return httpx.Response(409, json={"detail": detail})
            if body["video_ids"] is None:  # resume the open (stopped) round: it now waits for review
                self.loop = {**self.loop, "status": "waiting_for_review"}
                return self._job("label", self._waiting(self.loop["label_run"]))
            done = {"status": "done", "round": 2, "label_run": "r2", "pipeline": "vlm_a"}
            return self._job("label", self._waiting("r1") if self.needs_review else done)
        if path.startswith("/jobs/") and req.method == "GET":
            job = self.jobs[path.rsplit("/", 1)[1]]
            job["polls"] += 1
            job["status"] = job.get("end", "done") if job["polls"] > 1 else "running"
            return httpx.Response(200, json={k: v for k, v in job.items() if k not in ("polls", "end")})
        if path == "/jobs/review":
            if body["verdicts"] is not None and body["csv_text"] is not None:
                return httpx.Response(400, json={"detail": "give exactly one of verdicts or csv_text"})
            if body["verdicts"] is None and body["csv_text"] is None and not (body["accept_partial"] and self.answers):
                return httpx.Response(400, json={"detail": "no verdicts"})
            new = dict(body["verdicts"] or {})
            if body["csv_text"]:
                new.update({r["task_id"]: r["verdict"] for r in csv.DictReader(body["csv_text"].splitlines())
                            if r["verdict"]})
            if set(new) - {"11", "12"}:
                return httpx.Response(400, json={"detail": f"unknown task_id(s): {sorted(set(new) - {'11', '12'})}"})
            self.answers.update(new)
            self.needs_review = False
            if self.loop:
                self.loop = {**self.loop, "status": "done"}
            rerank = {"current_before": "vlm_a", "current_after": "vlm_b", "switched": True,
                      "reasons": ["vlm_b agrees with 2/2 reviewed windows"]}
            done = len(self.answers) == 2 or body["accept_partial"]
            return self._job("review", {**({"status": "done", "round": 1, "label_run": body["run_id"]} if done
                                           else self._waiting(body["run_id"])), "rerank": rerank})
        if path.endswith("/review.csv"):  # unanswered windows only, like the engine
            return httpx.Response(200, text="".join(line for line in REVIEW_CSV.splitlines(True)
                                                    if line.split(",")[0] not in self.answers))
        if path.endswith("/review"):
            run = path.split("/")[2]
            return httpx.Response(200, json={"run_id": run, "pending": 2 - len(self.answers), "answered": len(self.answers),
                                             "csv": "/engine/review.csv", "labelstudio": None, "windows": [
                {"task_id": "11", "video_id": "v1", "t0": 0, "t1": 4, "score": 0.48, "model_label": "shaving_face",
                 "reason": "uncertain", "verdict": self.answers.get("11")}]})
        if path.endswith("/labels"):
            run = path.split("/")[2]
            return httpx.Response(200, json={"run_id": run, "pipeline": "vlm_b",
                                             "positive_label": "shaving_face", "videos": [
                {"video_id": v, "url": "", "title": "", "positive": True, "max_confidence": 1.0,
                 "positive_seconds": 4.0, "pending_review": 0,
                 "segments": [{"t0": 0, "t1": 4, "label": "shaving_face", "confidence": 1.0, "source": "review"}]}
                for v in (self.labels or {}).get(run, ["v1"])]})
        return httpx.Response(404, json={"detail": f"no route {path}"})

    def paths(self):
        return [p for m, p, *_ in self.calls if m == "POST"]

    def sent(self, path):
        return [b for m, p, b, _ in self.calls if m == "POST" and p == path]


@pytest.fixture
def engine(monkeypatch):
    def use(**kw):
        fake = FakeEngine(**kw)
        monkeypatch.setenv("AUTOLABEL_URL", "http://engine")
        monkeypatch.setattr(tools, "TRANSPORT", httpx.MockTransport(fake))
        monkeypatch.setattr(tools, "SLEEP", lambda s: None)
        return fake
    return use


def videos_csv(tmp_path):
    src = tmp_path / "shaving_face_1.csv"
    src.write_text("video_id,url,title,channel,channel_id,duration_s,review_status\n"
                   "v1,u/v1,a,c,UC1,60,approved\nv2,u/v2,b,c,UC1,,approved\nv3,u/v3,c,d,UC2,90,approved\n"
                   "v4,u/v4,d,d,UC2,30,removed\n")
    return src


def edit(name, **args):
    return {"decisions": [{"type": "edit", "edited_action": {"name": name, "args": args}}]}


APPROVE = {"decisions": [{"type": "approve"}]}


def test_full_flow_through_both_gates(tmp_path, engine):
    fake = engine()
    src = videos_csv(tmp_path)
    app = lab.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "l1"}}

    out = app.invoke({"messages": [{"role": "user", "content": f"label {src}"}]}, cfg)
    req = out["__interrupt__"][0].value["action_requests"][0]
    assert req["name"] == "approve_download" and req["args"] == {"approve_gb": 1.3, "remove_ids": []}  # 1.23 rounded up
    assert "~1.23 GB" in req["description"] and "raises this run's cap to 1.3 GB" in req["description"]
    assert fake.paths() == ["/estimate"]  # asked before any download

    out = app.invoke(Command(resume=edit("approve_download", approve_gb="2", remove_ids="v2")), cfg)
    ingest = next(b for m, p, b, _ in fake.calls if p == "/jobs/ingest")
    assert ingest["approve_gb"] == 2.0 and [r["video_id"] for r in ingest["rows"]] == ["v1", "v3"]
    req = out["__interrupt__"][0].value["action_requests"][0]
    assert req["name"] == "review_labels" and "2 windows wait for review" in req["description"]
    review_csv = tmp_path / "shaving_face_1_review.csv"
    assert str(review_csv) in req["description"] and review_csv.exists()

    # approve with nothing filled -> asked again, nothing sent
    out = app.invoke(Command(resume=APPROVE), cfg)
    assert "Nothing was submitted" in out["__interrupt__"][0].value["action_requests"][0]["description"]
    assert "/jobs/review" not in fake.paths()

    # fill one row in the CSV and approve -> partial import; the CSV is fetched again with the open window only
    rows = list(csv.DictReader(open(review_csv)))
    rows[0]["verdict"] = "yes"
    with open(review_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = app.invoke(Command(resume=APPROVE), cfg)
    assert fake.answers == {"11": "yes"}
    assert "1 windows wait for review" in out["__interrupt__"][0].value["action_requests"][0]["description"]
    assert [(r["task_id"], r["verdict"]) for r in csv.DictReader(open(review_csv))] == [("12", "")]

    # unknown task id -> 400, nothing imported, asked again; then inline verdicts finish the review
    out = app.invoke(Command(resume=edit("review_labels", verdicts={"99": "no"})), cfg)
    assert "refused these verdicts" in out["__interrupt__"][0].value["action_requests"][0]["description"]
    out = app.invoke(Command(resume=edit("review_labels", verdicts='{"12": "no"}', use_csv=True)), cfg)
    assert "__interrupt__" not in out
    assert fake.answers == {"11": "yes", "12": "no"}

    final = out["messages"][-1].content
    assert final.startswith("Labelled 1 videos for `shaving_face` (run `r1`): 1 show shaving_face")
    assert "1 failed" in final and "switched from vlm_a to vlm_b" in final
    labels = {r["video_id"]: r for r in csv.DictReader(open(tmp_path / "shaving_face_1_labels.csv"))}
    assert list(next(iter(labels.values()))) == lab.COLUMNS
    assert labels["v1"]["positive"] == "True" and labels["v1"]["url"] == "u/v1"  # url/title filled from the input
    assert json.loads(labels["v1"]["segments"])[0]["source"] == "review"
    assert labels["v3"]["error"] == "download failed: HTTP 403"


def test_reject_download_downloads_nothing(tmp_path, engine):
    fake = engine()
    app = lab.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "l2"}}
    app.invoke({"messages": [{"role": "user", "content": f"label {videos_csv(tmp_path)}"}]}, cfg)
    out = app.invoke(Command(resume={"decisions": [{"type": "reject", "message": "not today"}]}), cfg)
    assert out["messages"][-1].content.startswith('Download rejected ("not today"). Nothing was downloaded')
    assert fake.paths() == ["/estimate"]


def test_zero_gt_choice_is_explained_at_review_and_in_final_labels(tmp_path, engine):
    selection = {"mode": "zero_shot", "pipeline": "vlm_a", "calibrated": False,
                 "reason": "No seed GT; selected from pretrained priors. Quality is unmeasured."}
    fake = engine(fits=True, to_download=0, selection=selection)
    src = videos_csv(tmp_path)
    app = lab.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "zero_gt"}}
    out = app.invoke({"messages": [{"role": "user", "content": f"label {src}"}]}, cfg)
    req = out["__interrupt__"][0].value["action_requests"][0]
    assert req["name"] == "review_labels"
    assert "zero_shot" in req["description"] and "uncalibrated" in req["description"]
    assert selection["reason"] in req["description"]
    out = app.invoke(Command(resume=edit("review_labels", verdicts={"11": "yes", "12": "no"})), cfg)
    assert "__interrupt__" not in out
    assert "Labels CSV:" in out["messages"][-1].content
    assert selection["reason"] in out["messages"][-1].content
    assert fake.paths() == ["/estimate", "/jobs/ingest", "/jobs/label", "/jobs/review"]


def test_nothing_to_download_skips_the_gate_and_conflict_reviews_the_other_run(tmp_path, engine):
    fake = engine(fits=True, to_download=0, conflict="r0", needs_review=False)
    app = lab.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "l3"}}
    src = videos_csv(tmp_path)
    (tmp_path / "shaving_face_1_review.csv").write_text(REVIEW_CSV.replace("background,,", "background,yes,ann", 1))
    out = app.invoke({"messages": [{"role": "user", "content": f"label {src}"}]}, cfg)
    req = out["__interrupt__"][0].value["action_requests"][0]
    assert req["name"] == "review_labels" and "Run `r0`" in req["description"]  # 409 named the blocking run
    assert next(b for m, p, b, _ in fake.calls if p == "/jobs/ingest")["approve_gb"] is None

    # a verdict typed into an earlier copy of the review CSV survives the re-download and is sent as the file
    out = app.invoke(Command(resume=edit("review_labels", verdicts={}, use_csv="true", accept_partial=True)), cfg)
    sent = next(b for m, p, b, _ in fake.calls if p == "/jobs/review")
    assert sent["verdicts"] is None and ",yes,ann" in sent["csv_text"] and fake.answers == {"11": "yes"}
    assert fake.paths() == ["/estimate", "/jobs/ingest", "/jobs/label", "/jobs/review", "/jobs/label"]  # labelled again
    assert "Labels CSV:" in out["messages"][-1].content and "(run `r2`)" in out["messages"][-1].content


def test_review_reject_leaves_it_pending(tmp_path, engine, monkeypatch):
    engine(fits=True)
    app = lab.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "l4"}}
    app.invoke({"messages": [{"role": "user", "content": f"label {videos_csv(tmp_path)}"}]}, cfg)
    out = app.invoke(Command(resume=APPROVE), cfg)  # download gate
    assert out["__interrupt__"][0].value["action_requests"][0]["name"] == "review_labels"
    out = app.invoke(Command(resume={"decisions": [{"type": "reject"}]}), cfg)
    assert out["messages"][-1].content.startswith("Review left pending for run `r1`")
    assert "thread `l4`" in out["messages"][-1].content


def test_empty_review_answers_are_bounded(tmp_path, engine, monkeypatch):
    engine(fits=True)
    monkeypatch.setattr(lab, "REVIEW_MAX_ROUNDS", 2)
    app = lab.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "l5"}}
    app.invoke({"messages": [{"role": "user", "content": f"label {videos_csv(tmp_path)}"}]}, cfg)
    app.invoke(Command(resume=APPROVE), cfg)
    out = app.invoke(Command(resume=APPROVE), cfg)
    assert out["__interrupt__"]
    out = app.invoke(Command(resume=APPROVE), cfg)
    assert "Gave up after 2 tries" in out["messages"][-1].content and "__interrupt__" not in out


def test_engine_missing_and_csv_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOLABEL_URL", raising=False)
    monkeypatch.delenv("MODEL_LIBRARY_URL", raising=False)
    out = lab.build().invoke({"messages": [{"role": "user", "content": f"label {videos_csv(tmp_path)}"}]})
    assert out["messages"][-1].content.startswith("Labelling engine is not available: AUTOLABEL_URL is not set")
    out = lab.build().invoke({"messages": [{"role": "user", "content": "label nothing.csv"}]})
    assert out["messages"][-1].content.startswith("No CSV found")


def test_concept_hint(tmp_path, engine):
    fake = engine()
    lab.build(checkpointer=InMemorySaver()).invoke(
        {"messages": [{"role": "user", "content": f"label {videos_csv(tmp_path)} concept: razor_box"}]},
        {"configurable": {"thread_id": "l6"}})
    assert fake.calls[-1][2]["concept"] == "razor_box"


def test_wait_job_polls_with_token_and_times_out(engine, monkeypatch):
    fake = engine()
    monkeypatch.setenv("AUTOLABEL_TOKEN", "s3cret")
    slept = []
    job = tools.wait_job(tools.post("/jobs/label", {"concept": "shaving_face", "video_ids": ["v1"]})["job_id"],
                         poll_s=5, sleep=slept.append)
    assert job["status"] == "done" and slept == [5]
    assert {auth for *_, auth in fake.calls} == {"Bearer s3cret"}

    fake.jobs["j9"] = {"job_id": "j9", "status": "running", "polls": -100}  # never ends
    job = tools.wait_job("j9", poll_s=10, timeout_s=30)
    assert job["status"] == "timeout" and "still running" in job["error"]
    with pytest.raises(tools.EngineError) as e:
        tools.get("/nowhere")
    assert e.value.status == 404


def gate(out):
    return out["__interrupt__"][0].value["action_requests"][0]


def start(engine_kw, tmp_path, engine, thread, **kw):
    fake = engine(**engine_kw)
    app = lab.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": thread}}
    return fake, app, cfg, app.invoke({"messages": [{"role": "user", "content": f"label {videos_csv(tmp_path)}"}]}, cfg)


def test_download_gate_unknown_duration_and_daily_cap(tmp_path, engine):
    # 0 GB to fetch by the estimate, but v2 has no duration: still asks, and lists it
    fake, app, cfg, out = start(dict(to_download=0, unknown=["v2"], est={"est_gb": 0.0}), tmp_path, engine, "g1")
    req = gate(out)
    assert req["name"] == "approve_download" and fake.paths() == ["/estimate"]
    assert "1 video(s) have no known duration" in req["description"] and "- `v2` b" in req["description"]
    assert req["args"]["approve_gb"] is None and "Fits the run cap and the daily cap" in req["description"]
    app.invoke(Command(resume=APPROVE), cfg)
    note = next(m.content for m in app.get_state(cfg).values["messages"] if m.content.startswith("Downloaded"))
    assert "1 not labelled because their channel also holds test GT" in note and "1 not downloaded" in note

    # the daily cap blocks, not the run cap: no approve_gb offered, and the card says it can't be lifted
    fake, app, cfg, out = start(dict(est={"est_gb": 0.8, "day_used_gb": 19.5}), tmp_path, engine, "g2")
    req = gate(out)
    assert req["args"]["approve_gb"] is None and "Over the run cap" not in req["description"]
    assert "approve_gb does **not** lift the daily cap" in req["description"] and "remove_ids" in req["description"]

    # the engine's own run_fits / day_fits win over the numbers
    fake, app, cfg, out = start(dict(est={"run_fits": False, "day_fits": True, "est_gb": 0.5}), tmp_path, engine, "g3")
    req = gate(out)
    assert req["args"]["approve_gb"] == 0.5 and "raises this run's cap to 0.5 GB" in req["description"]
    assert "daily cap)" not in req["description"]


def test_label_job_failing_with_409_takes_the_conflict_path(tmp_path, engine):
    fake, app, cfg, out = start(dict(fits=True, to_download=0, conflict="r0", conflict_in_job=True,
                                     needs_review=False), tmp_path, engine, "c1")
    req = gate(out)
    assert req["name"] == "review_labels" and "Run `r0`" in req["description"]


def test_conflict_resumes_a_stopped_round_then_labels_only_the_rest(tmp_path, engine):
    stopped = {"round": 3, "status": "stopped", "label_run": "r0", "videos": ["v1"]}
    fake, app, cfg, out = start(dict(fits=True, to_download=0, conflict="r0", loop=stopped, needs_review=False,
                                     labels={"r0": ["v1", "v9"], "r2": ["v2"]}), tmp_path, engine, "c2")
    assert [b["video_ids"] for b in fake.sent("/jobs/label")] == [["v1", "v2"], None]  # resumed with null first
    assert gate(out)["name"] == "review_labels" and "Run `r0`" in gate(out)["description"]
    out = app.invoke(Command(resume=edit("review_labels", verdicts={"11": "yes", "12": "no"})), cfg)
    assert [b["video_ids"] for b in fake.sent("/jobs/label")][-1] == ["v2"]  # v1 was in r0's batch
    final = out["messages"][-1].content
    assert "(run `r2`, 1 of them in run `r0`)" in final
    labels = list(csv.DictReader(open(tmp_path / "shaving_face_1_labels.csv")))
    assert sorted(r["video_id"] for r in labels if not r["error"]) == ["v1", "v2"]  # v1 from r0, v2 from r2; not v9


def test_conflict_round_already_labelled_all_ours_fetches_its_labels(tmp_path, engine):
    waiting = {"round": 1, "status": "waiting_for_review", "label_run": "r0", "videos": None}  # null = whole pool
    fake, app, cfg, out = start(dict(fits=True, to_download=0, conflict="r0", loop=waiting, needs_review=False,
                                     labels={"r0": ["v1", "v2", "v9"]}), tmp_path, engine, "c3")
    out = app.invoke(Command(resume=edit("review_labels", verdicts={"11": "yes", "12": "no"})), cfg)
    assert len(fake.sent("/jobs/label")) == 1  # nothing relabelled
    labels = list(csv.DictReader(open(tmp_path / "shaving_face_1_labels.csv")))
    assert sorted(r["video_id"] for r in labels) == ["v1", "v2", "v3"]  # v9 is not ours; v3 failed to download
    assert "(run `r0`)" in out["messages"][-1].content


def test_conflict_with_done_round_just_labels_again(tmp_path, engine):
    done = {"round": 1, "status": "done", "label_run": "r0", "videos": ["v9"]}
    fake, app, cfg, out = start(dict(fits=True, to_download=0, conflict="r0", loop=done, needs_review=False),
                                tmp_path, engine, "c4")
    assert fake.paths() == ["/estimate", "/jobs/ingest", "/jobs/label", "/jobs/label"]
    assert "(run `r2`)" in out["messages"][-1].content


def test_second_request_in_the_same_thread_starts_clean(tmp_path, engine):
    fake, app, cfg, out = start(dict(fits=True, to_download=0, conflict="r0", needs_review=False), tmp_path,
                                engine, "s1")
    out = app.invoke(Command(resume={"decisions": [{"type": "reject"}]}), cfg)  # leaves relabel / run r0 behind
    assert out["messages"][-1].content.startswith("Review left pending for run `r0`")
    other = tmp_path / "other.csv"
    other.write_text("video_id,url,title,review_status\nv7,u/v7,x,approved\nv8,u/v8,y,approved\n")
    n = len(fake.calls)
    out = app.invoke({"messages": [{"role": "user", "content": f"label {other}"}]}, cfg)
    assert [p for m, p, *_ in fake.calls[n:] if m == "POST"] == ["/estimate", "/jobs/ingest", "/jobs/label"]
    assert fake.sent("/jobs/label")[-1]["video_ids"] == ["v7"]
    final = out["messages"][-1].content
    assert "(run `r2`)" in final and str(tmp_path / "other_labels.csv") in final


def test_a_job_is_posted_once_when_its_wait_is_reentered(tmp_path, engine, monkeypatch):
    fake = engine(fits=True, to_download=0, needs_review=False)
    real, calls = tools.wait_job, []

    def flaky(job_id, **kw):  # the process dies while waiting on the first job
        calls.append(job_id)
        if len(calls) == 1:
            raise RuntimeError("worker restarted")
        return real(job_id, **kw)

    monkeypatch.setattr(tools, "wait_job", flaky)
    app = lab.build(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "d1"}}
    with pytest.raises(RuntimeError):
        app.invoke({"messages": [{"role": "user", "content": f"label {videos_csv(tmp_path)}"}]}, cfg)
    out = app.invoke(None, cfg)  # resume: the wait node runs again
    assert calls[:2] == ["j1", "j1"] and fake.paths() == ["/estimate", "/jobs/ingest", "/jobs/label"]
    assert "Labels CSV:" in out["messages"][-1].content
    # a submit node re-entered with its job_id still in state polls it instead of posting again
    assert lab.label({"jobs": {"label": "j7"}, "ingest": {"video_ids": ["v1"]}, "concept": "c"}) == \
        {"jobs": {"label": "j7"}, "waiting": "label", "next": "wait"}
    assert fake.paths().count("/jobs/label") == 1


def test_csv_status_and_ids_are_read_leniently(tmp_path, engine):
    fake = engine(fits=True, to_download=0, needs_review=False)
    src = tmp_path / "messy.csv"
    src.write_text("video_id,url,title,review_status\n"
                   "a1,u/a1,t, Approved \n"
                   ",https://www.youtube.com/watch?v=AAAAAAAAAAA&t=3,t,\n"
                   ",https://youtu.be/BBBBBBBBBBB?si=x,t,APPROVED\n"
                   ",https://youtube.com/shorts/CCCCCCCCCCC,t,approved\n"
                   ",https://example.com/clip,t,approved\n"
                   "r1,u/r1,t,REMOVED\n")
    out = lab.build(checkpointer=InMemorySaver()).invoke(
        {"messages": [{"role": "user", "content": f"label {src}"}]}, {"configurable": {"thread_id": "v1"}})
    assert [v["video_id"] for v in fake.sent("/estimate")[0]["videos"]] == \
        ["a1", "AAAAAAAAAAA", "BBBBBBBBBBB", "CCCCCCCCCCC"]
    assert any("Skipped 1 approved row(s) with neither a video_id nor a YouTube url (CSV line 6)" in m.content
               for m in out["messages"])


def test_accept_partial_without_new_verdicts(tmp_path, engine):
    fake, app, cfg, out = start(dict(fits=True, answers={"11": "yes"}), tmp_path, engine, "p1")
    out = app.invoke(Command(resume=APPROVE), cfg)  # download gate
    assert "1 answered" in gate(out)["description"]
    out = app.invoke(Command(resume=edit("review_labels", accept_partial=True)), cfg)
    assert fake.sent("/jobs/review") == [{"concept": "shaving_face", "run_id": "r1", "reviewer": "chat",
                                          "verdicts": None, "csv_text": None, "accept_partial": True}]
    assert "Labels CSV:" in out["messages"][-1].content

    # with nothing answered yet there is nothing to continue with: asked again, nothing sent
    fake, app, cfg, out = start(dict(fits=True), tmp_path, engine, "p2")
    out = app.invoke(Command(resume=APPROVE), cfg)
    out = app.invoke(Command(resume=edit("review_labels", accept_partial=True)), cfg)
    assert "needs at least one answered window" in gate(out)["description"] and not fake.sent("/jobs/review")
