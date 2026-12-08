"""Labeling agent: reviewed video CSV -> auto-labelling engine (autolabel.service, docs/ENGINE_API.md) -> labels CSV.

    load_videos -> estimate -> approve_download (person) -> ingest -> wait -> label -> wait --done--> write_labels
                       |                                    ^                         |  waiting for review
                       +--- nothing to download -----------+                         v
          prepare_review -> review_labels (person) -> submit_review -> wait --done--> write_labels (after a 409: label)
                ^             ^  nothing filled          |                |
                |             +--- bad verdicts (400) ---+                |
                +------------ partial: still waiting ---------------------+

A 409 from label (another round is open) reads the concept's loop: a round waiting for review goes to the review
gate, a stopped / failed one is resumed first; then only this CSV's videos that round did not label are labelled.
Every job is POSTed by one node and polled by `wait`, so a re-entered node polls the job it sent instead of sending
it twice.

The engine does the heavy work (download under the network budget, model choice, GPU labelling, QC routing,
feedback, re-ranking). This agent asks the person at the two points the engine must not decide alone:
spending the shared link on downloads, and the windows QC could not settle.

The person reviews the doubtful windows in a CSV saved next to the input CSV (`<input>_review.csv`), or answers
inline in the chat. Box / mask concepts are reviewed through the engine's box review file instead.
"""
import csv
import io
import json
import math
import os
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from agents.labeling import tools
from common.messages import last_human_text, review_answer, review_request

NAME = "labeling"
# The main agent offers this agent only when the user's request matches (small models otherwise call it uninvited).
USE_WHEN = r"\b(label|annotat|detect|classif|tag)"
DESCRIPTION = ("Labels videos with the auto-labelling engine. Give it the path of a reviewed video CSV (from "
               "yt_scraper). It asks before downloading (size estimate), downloads under the network budget, labels "
               "every approved video, has a person review the doubtful windows, feeds the answers back and re-ranks "
               "the models. Returns the path of a labels CSV.")

REVIEW_MAX_ROUNDS = int(os.getenv("REVIEW_MAX_ROUNDS", "3"))  # empty or refused review answers before giving up
PREVIEW = 20
# One layout for every concept (the positive label is a column, not the header), so downstream code never
# branches on the concept.
COLUMNS = ["video_id", "url", "title", "positive_label", "positive", "max_confidence", "positive_seconds",
           "pending_review", "segments", "n_boxes", "boxes", "error"]
# boxes: JSON list of keyframes [{"frame", "t", "W", "H", "boxes": [{"label", "box" [x1, y1, x2, y2] px, "score",
# "source" auto|review, "mask"?}]}]: a box concept's boxes, or an action concept's who / where boxes.
CONCEPT_HINT = re.compile(r"\bconcept\s*[:=]\s*`?([a-z][a-z0-9_]*)", re.IGNORECASE)
# Same URL forms as the engine (autolabel.bridge.YT_URL), for scraper rows that lost their video_id cell.
YT_URL = re.compile(r"(?:[?&]v=|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])")
WHAT = {"ingest": "download", "label": "labelling", "review": "review"}


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    csv_path: str
    concept: str
    videos: list[dict]     # approved rows of the input CSV
    estimate: dict
    approve_gb: float | None
    ingest: dict           # ingest job result
    run_id: str            # labelling run whose windows are reviewed and whose labels are written
    loop: dict             # latest run_loop result (label or review job)
    rerank: dict           # model choice before / after the review feedback
    relabel: bool          # a 409 sent us to finish another round first: label our videos afterwards
    detours: int           # 409 detours taken (one at most)
    blocking: dict         # the round a 409 named: {"run", "videos"} (videos null = the whole pool)
    resume_blocking: bool  # next label job resumes that round (video_ids null) instead of labelling ours
    label_ids: list[str]   # ids the next label job sends (our videos the blocking round did not label)
    prior_run: str         # the blocking run, when it labelled some of our videos
    prior_ids: list[str]   # ... those videos, whose labels come from prior_run
    jobs: dict             # kind -> job_id sent and not yet seen ending (re-entry polls it, never re-POSTs)
    waiting: str           # the kind the wait node polls
    review_csv: str
    review_preview: dict
    review_note: str       # why the review gate is asked again
    tries: int             # empty or refused review answers so far
    answer: dict           # the reviewer's answer, for submit_review
    next: str


# Everything one request leaves behind: a second request in the same thread starts from this.
RESET = {"csv_path": "", "videos": [], "estimate": {}, "approve_gb": None, "ingest": {}, "run_id": "", "loop": {},
         "rerank": {}, "relabel": False, "detours": 0, "blocking": {}, "resume_blocking": False, "label_ids": [],
         "prior_run": "", "prior_ids": [], "jobs": {}, "waiting": "", "review_csv": "", "review_preview": {},
         "review_note": "", "tries": 0, "answer": {}}


def _stop(text: str) -> dict:
    return {"next": END, "messages": [AIMessage(text)]}


def _route(state: State) -> str:
    return state.get("next") or END


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _ids(v) -> set[str]:
    return {i for i in re.split(r"[\s,]+", v) if i} if isinstance(v, str) else set(v or [])


def _flag(v) -> bool:
    return v is True or str(v).strip().lower() in ("true", "yes", "1")


def _name(p) -> str:  # pipelines come back as an id or as {"id", "models", ...}
    return str(p.get("id") or p) if isinstance(p, dict) else str(p or "-")


def _selection_note(result: dict) -> str:
    """Explain a concept's initial choice so uncalibrated confidence is not mistaken for measured accuracy."""
    selection = result.get("selection") or {}
    if not selection:
        return ""
    note = f"Starting pipeline: {_name(selection.get('pipeline'))} ({selection.get('mode')}). "
    note += selection.get("reason") or ""
    if selection.get("mode") == "zero_shot":
        note += " Initial scores are uncalibrated; the first review and audit sample is larger."
    return note + "\n\n"


def _thread_id() -> str:
    try:
        from langgraph.config import get_config
        return get_config()["configurable"]["thread_id"]
    except Exception:
        return ""


def _submit(state: State, kind: str, path: str, body: dict) -> dict:
    """POST a job once. A job_id already in state for this kind (the node ran again, e.g. after a restart) is polled
    instead: posting it again would queue the same download or labelling twice."""
    jobs = dict(state.get("jobs") or {})
    if not jobs.get(kind):
        jobs[kind] = tools.post(path, body)["job_id"]
    return {"jobs": jobs, "waiting": kind, "next": "wait"}


def _job_failed(job: dict, what: str) -> dict:
    return _stop(f"The {what} job `{job.get('job_id')}` ended {job.get('status')}: {job.get('error') or '-'}. "
                 "The engine keeps the loop state, so asking again resumes where it stopped.")


# ---- CSV helpers: the review file is a spreadsheet the labelling team edits, so read it leniently ----------------
def _parse_csv(text: str) -> list[dict]:
    text = text.lstrip("﻿")  # Excel's UTF-8 BOM
    head = text.split("\n", 1)[0]
    reader = csv.DictReader(io.StringIO(text), delimiter=max(",;\t", key=head.count))  # Excel may re-save with ; or tab
    reader.fieldnames = [h.strip().lower() for h in reader.fieldnames or []]
    return [{k: (v or "").strip() for k, v in r.items() if isinstance(k, str) and not isinstance(v, list)}
            for r in reader]


def _filled(path: str) -> dict[str, dict]:
    """task_id -> row, for rows of a local review CSV whose verdict is filled."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["task_id"]: r for r in _parse_csv(f.read()) if r.get("task_id") and r.get("verdict")}


def _save_review_csv(path: str, text: str):
    """Write the engine's review CSV, keeping verdicts already typed into an earlier copy of the same file."""
    typed, rows = _filled(path), _parse_csv(text)
    for r in rows:
        if not r.get("verdict") and r.get("task_id") in typed:
            r["verdict"] = typed[r["task_id"]]["verdict"]
            r["reviewer"] = r.get("reviewer") or typed[r["task_id"]].get("reviewer", "")
    fields = list(rows[0]) if rows else ["task_id", "video_id", "t0", "t1", "verdict"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---- nodes -------------------------------------------------------------------------------------------------------
def _video_id(row: dict) -> str:
    vid = (row.get("video_id") or "").strip()
    m = None if vid else YT_URL.search(row.get("url") or "")
    return vid or (m.group(1) if m else "")


def load_videos(state: State):
    text = last_human_text(state["messages"])
    path = next(iter(re.findall(r"[\w./-]+\.csv", text)), "")  # this request's CSV, never an earlier one's
    hint = CONCEPT_HINT.search(text)
    concept = hint.group(1).lower() if hint else os.getenv("AUTOLABEL_CONCEPT", "shaving_face")
    fresh = {**RESET, "csv_path": path, "concept": concept}
    if not os.path.exists(path):
        return {**fresh, **_stop(f"No CSV found at `{path}`. Give me the path of a reviewed CSV.")}
    with open(path, encoding="utf-8") as f:
        rows = _parse_csv(f.read())
    videos, no_id = [], []
    for n, r in enumerate(rows, start=2):  # line numbers as a spreadsheet shows them (1 = header)
        if (r.get("review_status") or "approved").lower() != "approved":  # blank counts as approved, like the engine
            continue
        if vid := _video_id(r):
            videos.append({**r, "video_id": vid})
        else:
            no_id.append(str(n))
    skipped = (f"Skipped {len(no_id)} approved row(s) with neither a video_id nor a YouTube url (CSV line "
               f"{', '.join(no_id[:10])}{', ...' if len(no_id) > 10 else ''})." if no_id else "")
    if not videos:
        return {**fresh, **_stop(f"No approved videos in `{path}`. {skipped}".strip())}
    return {**fresh, "videos": videos, "next": "estimate", "messages": [AIMessage(skipped)] if skipped else []}


def estimate(state: State):
    if problem := tools.available():
        return _stop(f"Labelling engine is not available: {problem}. Nothing was downloaded or labelled. "
                     "Start it on the GPU host (`python -m autolabel.service --port 9001`), "
                     f"then ask again with {state['csv_path']}.")
    try:
        est = tools.post("/estimate", {"concept": state["concept"], "videos": [
            {"video_id": v["video_id"], "duration_s": _num(v.get("duration_s"))} for v in state["videos"]]})
    except tools.EngineError as e:
        return _stop(f"The engine refused the size estimate for concept `{state['concept']}`: {e}")
    # The gate is skipped only when nothing is fetched. A video with no known duration adds 0 GB to the estimate
    # but is still downloaded, so it always asks (an estimate of 0 GB is not "nothing to download").
    asks = bool(est.get("to_download")) or bool(est.get("unknown_duration"))
    return {"estimate": est, "approve_gb": None, "next": "approve_download" if asks else "ingest"}


def _fits(est: dict) -> tuple[bool, bool]:
    """(run cap fits, daily cap fits): the engine's run_fits / day_fits, else worked out from the numbers."""
    gb, cap = _num(est.get("est_gb")) or 0.0, _num(est.get("cap_gb"))
    used, day_cap = _num(est.get("day_used_gb")) or 0.0, _num(est.get("day_cap_gb"))
    run = est["run_fits"] if "run_fits" in est else cap is None or gb <= cap
    day = est["day_fits"] if "day_fits" in est else day_cap is None or used + gb <= day_cap
    return bool(run), bool(day)


def approve_download(state: State):
    """Always ask: the servers share one 100 Mbps link, and a bulk download once took it down for everyone."""
    est, videos = state["estimate"], state["videos"]
    gb, used = _num(est.get("est_gb")) or 0.0, _num(est.get("day_used_gb")) or 0.0
    run_fits, day_fits = _fits(est)
    suggested = None if run_fits else math.ceil(gb * 10) / 10  # approve_gb only ever lifts the run cap
    unknown = [str(u) for u in est.get("unknown_duration") or []]
    title = {v["video_id"]: v.get("title", "")[:60] for v in videos}
    listing = "\n".join(f"- `{v['video_id']}` {v.get('title', '')[:60]} ({v.get('duration_s') or '?'} s)"
                        for v in videos[:10]) + (f"\n- ... and {len(videos) - 10} more" if len(videos) > 10 else "")
    caps = []
    if not run_fits:
        caps.append(f"Over the run cap ({est.get('cap_gb')} GB): approving raises this run's cap to {suggested} GB.")
    if not day_fits:
        caps.append(f"Over the daily cap ({used:.2f} of {est.get('day_cap_gb')} GB used in the last 24 h). "
                    "approve_gb does **not** lift the daily cap: the engine stops there and the rest is not "
                    "downloaded. Remove videos (remove_ids) or wait until today's downloads age out.")
    description = (
        f"**Download {est.get('to_download', 0)} of {est.get('videos', len(videos))} videos** for "
        f"`{state['concept']}`: ~{_num(est.get('minutes')) or 0:.0f} min of video, **~{gb:.2f} GB**"
        + (" for the videos with a known duration" if unknown else "")
        + f" ({est.get('already_downloaded', 0)} already on disk).\n\n{listing}\n\n"
        f"Caps: {est.get('cap_gb')} GB per run, {used:.2f} of {est.get('day_cap_gb')} GB used today. "
        + (" ".join(caps) if caps else "Fits the run cap and the daily cap.")
        + (f"\n\n**{len(unknown)} video(s) have no known duration**, so they are downloaded but not in the GB "
           "figure (the real size is larger):\n" + "\n".join(f"- `{u}` {title.get(u, '')}" for u in unknown[:10])
           + (f"\n- ... and {len(unknown) - 10} more" if len(unknown) > 10 else "") if unknown else "")
        + "\n\nThe servers share one 100 Mbps link, so nothing is downloaded until you approve. "
          "Approve downloads as shown. Edit: approve_gb (GB for this run; empty = run cap) and/or remove_ids "
          "(comma-separated) to skip videos. Reject downloads nothing.")
    kind, args, message = review_answer(
        interrupt(review_request("approve_download", description, {"approve_gb": suggested, "remove_ids": []})))
    if kind == "reject":
        note = f' ("{message}")' if message else ""
        return _stop(f"Download rejected{note}. Nothing was downloaded or labelled. Reviewed CSV: {state['csv_path']}")
    if kind == "edit":
        remove = _ids(args.get("remove_ids"))
        videos = [v for v in videos if v["video_id"] not in remove]
        suggested = _num(args.get("approve_gb", suggested))  # "" or null -> the run cap
    if not videos:
        return _stop(f"All videos were removed; nothing to download or label. Reviewed CSV: {state['csv_path']}")
    return {"videos": videos, "approve_gb": suggested, "next": "ingest"}


def ingest(state: State):
    try:
        return _submit(state, "ingest", "/jobs/ingest", {"concept": state["concept"], "rows": state["videos"],
                                                         "approve_gb": state.get("approve_gb")})
    except tools.EngineError as e:
        return _stop(f"The engine refused the download job: {e}")


def _after_ingest(job: dict, state: State) -> dict:
    if job["status"] != "done":
        return _job_failed(job, "download")
    res = job["result"]
    failed = res.get("failed") or []
    note = (f"Downloaded {len(res.get('downloaded') or [])}, {len(res.get('already') or [])} already on disk, "
            f"{len(failed)} failed, {len(res.get('skipped') or [])} skipped."
            + (f" {len(res['gt'])} held out as GT (seed/test split), so not auto-labelled." if res.get("gt") else "")
            + (f" {len(res['leaked'])} not labelled because their channel also holds test GT (labelling them "
               "would leak into the eval)." if res.get("leaked") else "")
            + (f" {len(res['no_duration'])} not downloaded: the engine could not learn their duration."
               if res.get("no_duration") else "")
            + "".join(f"\n- `{f['video_id']}`: {str(f.get('error'))[:120]}" for f in failed[:5])
            + (f"\nStopped early: {res['halt']}" + (f" ({res['reason']})" if res.get("reason") else "")
               if res.get("halt") else ""))
    if not res.get("video_ids"):
        return _stop(f"{note}\nNo video is on disk, so nothing was labelled.")
    return {"ingest": res, "detours": 0, "next": "label", "messages": [AIMessage(note)]}


def label(state: State):
    # resume_blocking: finish the round a 409 named (its batch is kept, so null re-labels nothing); label_ids: only
    # our videos that round did not already label.
    ids = None if state.get("resume_blocking") else (state.get("label_ids") or state["ingest"]["video_ids"])
    try:
        return _submit(state, "label", "/jobs/label", {"concept": state["concept"], "video_ids": ids,
                                                       "simulate_review": False})
    except tools.EngineError as e:
        if e.status == 409:
            return _blocked(state, e.detail)
        return _stop(f"The engine refused the labelling job: {e}")


def _after_label(job: dict, state: State) -> dict:
    if job.get("status") == "failed" and job.get("error_status") == 409:  # same conflict, found inside the job
        return {"resume_blocking": False, **_blocked(state, job.get("error"))}
    return {"resume_blocking": False, **_after_loop(job, state, "labelling")}


def _named_run(detail) -> str:
    if isinstance(detail, dict) and detail.get("run_id"):
        return str(detail["run_id"])
    m = re.search(r"\brun(?:_id)?[\s:=`'\"]+([\w.:-]*\d[\w.:-]*)", str(detail))
    return m.group(1).rstrip(".:") if m else ""


def _blocked(state: State, detail) -> dict:
    """Label hit 409: another round is open. The loop status says what that round needs: review (the gate), or a
    resume (stopped / failed / interrupted). A done round never blocks, so then it was a race: label again."""
    if state.get("detours", 0) >= 1:  # one detour at most
        return _stop(f"Labelling is blocked: {detail}. Finish that round first, then ask again "
                     f"with {state['csv_path']}.")
    try:
        loop = tools.get(f"/concepts/{state['concept']}/status").get("loop") or {}
    except tools.EngineError as e:
        return _stop(f"Labelling is blocked: {detail}. The loop status could not be read ({e}), so I don't know "
                     f"what that round needs. Ask again with {state['csv_path']} later.")
    run, status = loop.get("label_run") or _named_run(detail), loop.get("status")
    if status == "done" or not run:
        return {"detours": 1, "next": "label"}
    update = {"detours": 1, "run_id": run, "relabel": True, "loop": {},
              "blocking": {"run": run, "videos": loop.get("videos")}}
    if status == "waiting_for_review":
        return {**update, "next": "prepare_review", "messages": [AIMessage(
            f"Labelling is blocked: {detail}. Run `{run}` is waiting for review; review it first, then I label "
            "your videos.")]}
    return {**update, "resume_blocking": True, "next": "label", "messages": [AIMessage(
        f"Labelling is blocked: {detail}. Run `{run}` (round {loop.get('round')}) is {status or 'open'}; "
        "resuming it first, then I label your videos.")]}


def _after_blocking(state: State, run: str) -> dict:
    """The blocking round is done: label only our videos it did not label; if it labelled all, use its labels."""
    ours, batch = state["ingest"]["video_ids"], (state.get("blocking") or {}).get("videos")
    if batch is None:  # null = that round took the whole pool as it was then: its labels say which of ours it had
        try:
            batch = [v["video_id"] for v in tools.get(f"/runs/{run}/labels", concept=state["concept"]).get("videos")
                     or []]
        except tools.EngineError:
            batch = []  # unknown: label all of ours (costs GPU time, never loses labels)
    prior = [v for v in ours if v in set(batch)]
    rest = [v for v in ours if v not in set(prior)]
    update = {"relabel": False, "prior_run": run if prior else "", "prior_ids": prior}
    return {**update, "label_ids": rest, "next": "label"} if rest else {**update, "run_id": run, "next": "write_labels"}


def _after_loop(job: dict, state: State, what: str) -> dict:
    """Route on a label / review job's run_loop result."""
    if job["status"] != "done":
        return _job_failed(job, what)
    res = job["result"]
    update = {"loop": res, "run_id": res.get("label_run") or state.get("run_id")}
    if res.get("rerank"):
        update["rerank"] = res["rerank"]
    if res["status"] == "waiting_for_review":
        return {**update, "next": "prepare_review"}
    if res["status"] == "done":
        return {**update, **(_after_blocking(state, update["run_id"]) if state.get("relabel")
                             else {"next": "write_labels"})}
    why = (f"stopped before `{res.get('next_step')}`: {res.get('reason')}" if res["status"] == "stopped"
           else f"failed at `{res.get('failed_step')}`: {res.get('error')}")
    return {**update, **_stop(f"The labelling loop (round {res.get('round')}) {why}. "
                              "Asking again resumes where it stopped.")}


def wait(state: State):
    """Poll the job the previous node sent. Re-running this node polls the same job; it never re-sends it."""
    kind, jobs = state["waiting"], dict(state.get("jobs") or {})
    try:
        job = tools.wait_job(jobs[kind])
    except tools.EngineError as e:
        return _stop(f"Lost track of the {WHAT[kind]} job `{jobs[kind]}`: {e}. The engine keeps running it; "
                     f"ask again with {state['csv_path']} once it is reachable.")
    if job.get("status") != "timeout":  # ended: the next job of this kind is a new one
        jobs[kind] = None
    return {**AFTER[kind](job, state), "jobs": jobs}


def prepare_review(state: State):
    """Bring the review CSV next to the input CSV: the agent container can't see the engine host's paths."""
    concept, run = state["concept"], state["run_id"]
    path = re.sub(r"\.csv$", "_review.csv", state["csv_path"])
    try:
        preview = tools.get(f"/runs/{run}/review", concept=concept, limit=PREVIEW)
        text = None if preview.get("boxes") else tools.get_text(f"/runs/{run}/review.csv", concept=concept)
    except tools.EngineError as e:
        return _stop(f"Run `{run}` is waiting for review, but its review file could not be fetched: {e}")
    if text is None:   # box / mask concept: there is no window CSV; the engine's box review file is answered instead
        return _stop(f"Run `{run}` waits for review of {preview.get('pending')} boxes. Answer the engine's box review "
                     "file with `autolabel boxes review-import`, then ask again to finish labelling.")
    _save_review_csv(path, text)
    return {"review_csv": path, "review_preview": preview, "next": "review_labels"}


def review_labels(state: State):
    p, run, path = state["review_preview"], state["run_id"], state["review_csv"]
    counts = (state.get("loop") or {}).get("review") or {}  # empty after a 409 detour: the preview has the counts
    pending, answered = p.get("pending", counts.get("pending")), p.get("answered", counts.get("answered"))
    reasons = ", ".join(f"{k} {v}" for k, v in (counts.get("by_reason") or {}).items())
    table = "\n".join(f"| `{w['task_id']}` | `{w['video_id']}` | {w['t0']}-{w['t1']} s | {_num(w.get('score')) or 0:.2f} "
                      f"| {w.get('model_label') or '-'} | {w.get('reason') or '-'} | {w.get('verdict') or ''} |"
                      for w in p.get("windows", [])[:PREVIEW])
    description = (
        (f"**{state['review_note']}**\n\n" if state.get("review_note") else "")
        + _selection_note(state.get("loop") or {})
        + f"**Run `{run}`: {pending} windows wait for review**, {answered} answered"
        + (f" (why: {reasons})" if reasons else "")
        + f".\n\nReview CSV: `{path}`\n\n"
        + "| task | video | window | score | model says | why | verdict |\n|---|---|---|---|---|---|---|\n"
        f"{table}\n\n"
        "Answer each window with yes (it shows the concept), no (background), unsure, or one of the concept's "
        "labels. For background that is a look-alike the concept does not list yet, name it as "
        "`other:<snake_case_name>` (e.g. `other:towel_hanging`): it counts as background and teaches the "
        "prompt.\n- **Approve**: send the `verdict` column you filled in the CSV.\n"
        "- **Edit**: verdicts as {task_id: label}; use_csv true also sends the CSV; accept_partial true continues "
        "with the answers so far (at least one) instead of waiting for every window.\n"
        "- **Reject**: stop here; the review stays pending and this chat can be resumed later.")
    kind, args, _ = review_answer(interrupt(review_request(
        "review_labels", description, {"verdicts": {}, "use_csv": False, "accept_partial": False})))
    if kind == "reject":
        tid = _thread_id()
        return _stop(f"Review left pending for run `{run}` ({pending} windows). Fill `{path}` and resume "
                     + (f"thread `{tid}`" if tid else "this chat") + f" later, or ask again to label {state['csv_path']}.")
    verdicts = args.get("verdicts") if kind == "edit" else {}
    if isinstance(verdicts, str):  # a chat UI may send the dict as JSON text
        try:
            verdicts = json.loads(verdicts or "{}")
        except ValueError:
            verdicts = {}
    verdicts = {str(k): str(v) for k, v in (verdicts or {}).items() if str(v).strip()}
    filled = _filled(path) if kind == "approve" or _flag(args.get("use_csv")) else {}
    # The engine takes exactly one of verdicts / csv_text; with accept_partial both may be empty once the run has verdicts.
    if verdicts and filled:  # both: merge into one dict, the inline answer wins
        verdicts = {**{k: r["verdict"] for k, r in filled.items()}, **verdicts}
    csv_text = None
    if filled and not verdicts:  # send the file itself: it keeps each row's reviewer
        with open(path, encoding="utf-8") as f:
            csv_text = f.read()
    partial = _flag(args.get("accept_partial"))
    # accept_partial with nothing new is fine once the run has answered windows (e.g. imported earlier or by
    # another reviewer): the engine continues with those.
    if verdicts or csv_text or (partial and (_num(answered) or 0) > 0):
        return {"answer": {"verdicts": verdicts or None, "csv_text": csv_text, "accept_partial": partial},
                "review_note": "", "next": "submit_review"}
    return _ask_again(state, f"Nothing was submitted: no `verdict` cell is filled in `{path}` and no inline "
                             "verdicts were given" + (" (accept_partial needs at least one answered window)."
                                                      if partial else "."))


def _ask_again(state: State, why: str) -> dict:
    tries = state.get("tries", 0) + 1
    if tries >= REVIEW_MAX_ROUNDS:
        return _stop(f"{why} Gave up after {tries} tries; the review of run `{state['run_id']}` stays pending. "
                     f"Fill `{state['review_csv']}`, then ask again to label {state['csv_path']}.")
    return {"tries": tries, "review_note": why, "next": "review_labels", "messages": [AIMessage(why)]}


def submit_review(state: State):
    try:
        return _submit(state, "review", "/jobs/review", {"concept": state["concept"], "run_id": state["run_id"],
                                                         "reviewer": os.getenv("AUTOLABEL_REVIEWER", "chat"),
                                                         **state["answer"]})
    except tools.EngineError as e:
        if e.status == 400:  # bad verdict or unknown task_id: nothing was imported, so ask again
            return _ask_again(state, f"The engine refused these verdicts and imported nothing: {e.detail}")
        return _stop(f"The engine refused the review: {e}")


def _after_review(job: dict, state: State) -> dict:
    if job.get("status") == "failed" and job.get("error_status") == 400:
        return _ask_again(state, f"The engine refused these verdicts and imported nothing: {job.get('error')}")
    return {**_after_loop(job, state, "review"), "tries": 0}


AFTER = {"ingest": _after_ingest, "label": _after_label, "review": _after_review}


def write_labels(state: State):
    concept, run, prior = state["concept"], state["run_id"], state.get("prior_run")
    # After a 409 detour some of our videos may have been labelled in the blocking round: take theirs from that
    # run, and nothing else of it (it holds other requests' videos too).
    keep = set(state.get("prior_ids") or [])
    fetch = [(run, keep)] if prior == run else [(prior, keep), (run, None)] if prior else [(run, None)]
    got = []
    for r, only in fetch:
        try:
            res = tools.get(f"/runs/{r}/labels", concept=concept)
        except tools.EngineError as e:
            return _stop(f"Labelling finished but the labels of run `{r}` could not be fetched: {e}")
        got += [v for v in res.get("videos", []) if only is None or v["video_id"] in only]
    pos_label, src = res.get("positive_label") or concept, {v["video_id"]: v for v in state["videos"]}
    rows = [{"video_id": v["video_id"], "url": v.get("url") or src.get(v["video_id"], {}).get("url", ""),
             "title": v.get("title") or src.get(v["video_id"], {}).get("title", ""), "positive_label": pos_label,
             "positive": bool(v.get("positive")), "max_confidence": round(v.get("max_confidence") or 0.0, 3),
             "positive_seconds": v.get("positive_seconds", 0), "pending_review": v.get("pending_review", 0),
             "segments": json.dumps(v.get("segments") or []), "n_boxes": v.get("n_boxes", 0),
             "boxes": json.dumps(v.get("frames") or []), "error": ""} for v in got]
    done = {r["video_id"] for r in rows}
    rows += [{**{k: "" for k in COLUMNS}, "video_id": f["video_id"], "url": src.get(f["video_id"], {}).get("url", ""),
              "title": src.get(f["video_id"], {}).get("title", ""), "positive_label": pos_label, "positive": False,
              "segments": "[]", "error": f"download failed: {str(f.get('error'))[:200]}"}
             for f in (state.get("ingest") or {}).get("failed") or [] if f["video_id"] not in done]
    path = re.sub(r"\.csv$", "_labels.csv", state["csv_path"])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    rr = state.get("rerank") or {}
    model = (f"switched from {_name(rr.get('current_before'))} to {_name(rr.get('current_after'))} after your review"
             if rr.get("switched") else f"kept {_name(rr.get('current_after'))} after re-ranking on your review"
             if rr else f"{_name(res.get('pipeline'))} (no review this round, so no re-rank)")
    why = "; ".join(map(str, (rr.get("reasons") or [])[:2]))
    n_pos = sum(r["positive"] for r in rows)
    n_pend = sum(bool(r["pending_review"]) for r in rows)
    n_err = sum(bool(r["error"]) for r in rows)
    n_gt = len((state.get("ingest") or {}).get("gt") or [])
    n_leak = len((state.get("ingest") or {}).get("leaked") or [])
    also = f", {len(keep)} of them in run `{prior}`" if prior and prior != run else ""
    return {"next": END, "messages": [AIMessage(
        f"Labelled {len(rows) - n_err} videos for `{concept}` (run `{run}`{also}): {n_pos} show {pos_label}, "
        f"{n_pend} still have windows waiting for review, {n_err} failed"
        + (f", {n_gt} held out as GT" if n_gt else "")
        + (f", {n_leak} not labelled (their channel holds GT)" if n_leak else "") + f". Labels CSV: {path}\n"
        f"Model: {model}" + (f" ({why})" if why else "") + ".\n"
        + _selection_note(state.get("loop") or {}))]}


def build(checkpointer=None):
    g = StateGraph(State)
    nodes = (load_videos, estimate, approve_download, ingest, label, wait, prepare_review, review_labels,
             submit_review, write_labels)
    for node in nodes:
        g.add_node(node)
    g.add_edge(START, "load_videos")
    for node in nodes[:-1]:  # every node names its successor in state["next"]; END stops with a message
        g.add_conditional_edges(node.__name__, _route, [n.__name__ for n in nodes[1:]] + [END])
    g.add_edge("write_labels", END)
    return g.compile(checkpointer=checkpointer, name=NAME)


graph = build()  # for langgraph.json; the server adds persistence
