"""FastAPI app of the engine service: thin HTTP wrappers over autolabel.bridge (contract: docs/ENGINE_API.md).

Why thin: the agents' container has no engine code, so this is their only door, and everything it does is a call
into bridge (tested without HTTP). The app adds what HTTP needs: request models, error codes, the optional bearer
token (AUTOLABEL_TOKEN, every route but /health), the job queue for long work, and the GPU lock that keeps /infer
from running beside a job. A Ctx is loaded per request / per job, so no store connection is shared across threads.
"""
from __future__ import annotations

import hmac
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

import autolabel
from autolabel import bridge
from autolabel.service.jobs import JobQueue, _jsonable

log = logging.getLogger(__name__)
ENGINE_DIR = Path(autolabel.__file__).resolve().parent


class EstimateReq(BaseModel):
    concept: str
    videos: list[dict]
    approve_gb: float | None = Field(default=None, ge=0)


class IngestReq(BaseModel):
    concept: str
    rows: list[dict]
    approve_gb: float | None = Field(default=None, ge=0)


class LabelReq(BaseModel):
    concept: str
    video_ids: list[str] | None = None
    simulate_review: bool = False


class ReviewBoxesReq(BaseModel):
    concept: str
    run_id: str
    task_ids: list[str] | None = None   # default: every window routed to review


class ReviewReq(BaseModel):
    concept: str
    run_id: str
    verdicts: dict[str, str] | None = None
    csv_text: str | None = None
    reviewer: str = "agent"
    accept_partial: bool = False
    box_lines: list[dict] | None = None   # box / mask concepts: boxes.review lines with their verdicts


class InferReq(BaseModel):
    model_config = ConfigDict(extra="allow")   # /infer callers may also send definition, hard_negatives
    video_url: str
    concept: str
    task: str | None = None
    window_s: float | None = None
    fps: int | None = None
    duration_s: float | None = None
    approve_gb: float | None = Field(default=None, ge=0)


ERRORS = ((bridge.NotFound, 404), (bridge.Conflict, 409), (bridge.Busy, 503), (ValueError, 400))


class SafeJSONResponse(JSONResponse):
    """JSONResponse that never fails on NaN / inf (-> null), numpy values or Paths."""

    def render(self, content) -> bytes:
        return super().render(_jsonable(content))


def _engine_raised(e: BaseException) -> bool:
    """The error was raised in engine code (a bad-input ValueError of bridge & co), not by FastAPI / the JSON
    encoder after the route returned: those are server bugs (500), never the client's 400."""
    tb, files = e.__traceback__, []
    while tb is not None:
        files.append(tb.tb_frame.f_code.co_filename)
        tb = tb.tb_next
    for f in files:
        try:
            if Path(f).resolve().is_relative_to(ENGINE_DIR):
                return True
        except (OSError, ValueError):
            continue
    return False


def _error_response(e: Exception, code: int) -> JSONResponse:
    if code == 400 and not _engine_raised(e):
        log.exception("internal error", exc_info=e)
        return JSONResponse({"detail": f"internal error: {type(e).__name__}: {e}"}, status_code=500)
    return JSONResponse({"detail": str(e)}, status_code=code)


def _jobs_dir(data_root: str | Path | None) -> Path:
    if data_root is None:
        from autolabel.config import get_paths, load_runtime

        data_root = get_paths(load_runtime()).data
    return Path(data_root) / "service" / "jobs"


def _run_ctx(run_id: str, concept: str | None):
    """Ctx of a run's concept (given, else looked up in the store)."""
    if concept:
        return bridge.load_ctx(concept)
    from autolabel.context import Ctx

    run = Ctx.load().store.run(run_id)
    if run is None:
        raise bridge.NotFound(f"unknown run {run_id!r}")
    return bridge.load_ctx(run["concept"])


def create_app(data_root: str | Path | None = None, token: str | None = None, start_worker: bool = True) -> FastAPI:
    token = os.environ.get("AUTOLABEL_TOKEN") if token is None else token
    gpu = threading.Lock()
    jobs = JobQueue(_jobs_dir(data_root), gpu_lock=gpu, start=start_worker)

    @asynccontextmanager
    async def lifespan(app):
        yield
        jobs.close()

    def auth(request: Request) -> None:
        if not token or request.url.path == "/health":
            return
        if not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
            raise HTTPException(401, "missing or wrong bearer token (AUTOLABEL_TOKEN)")

    app = FastAPI(title="autolabel engine", version="1", lifespan=lifespan, dependencies=[Depends(auth)],
                  default_response_class=SafeJSONResponse)
    app.state.jobs, app.state.gpu = jobs, gpu

    for cls, code in ERRORS:
        app.add_exception_handler(cls, lambda req, e, code=code: _error_response(e, code))

    @app.exception_handler(RequestValidationError)
    def bad_request(req, e: RequestValidationError):
        msg = "; ".join(f"{'.'.join(str(x) for x in err.get('loc', ()))}: {err.get('msg')}" for err in e.errors())
        return JSONResponse({"detail": msg or "invalid request"}, status_code=400)

    # ---- read-only --------------------------------------------------------------------------------------------
    @app.get("/health")
    def health():
        return {"ok": True, "concepts": [c["name"] for c in bridge.list_concepts()], "busy": jobs.busy,
                "queued": jobs.pending()}

    @app.get("/concepts")
    def concepts():
        return bridge.list_concepts()

    @app.get("/concepts/{concept}/status")
    def status(concept: str):
        return bridge.concept_status(bridge.load_ctx(concept))

    @app.get("/concepts/{concept}/progress")
    def progress(concept: str):
        return bridge.concept_progress(bridge.load_ctx(concept))

    @app.post("/estimate")
    def estimate(req: EstimateReq):
        return bridge.estimate(bridge.load_ctx(req.concept), req.videos, req.approve_gb)

    @app.get("/runs/{run_id}/review")
    def review(run_id: str, concept: str | None = None, limit: int = Query(50, ge=0, le=5000)):
        return bridge.review_window_list(_run_ctx(run_id, concept), run_id, limit)

    @app.get("/runs/{run_id}/review.csv")
    def review_csv(run_id: str, concept: str | None = None):
        text = bridge.review_csv_text(_run_ctx(run_id, concept), run_id)
        return Response(text, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}-review.csv"'})

    @app.get("/runs/{run_id}/labels")
    def labels(run_id: str, concept: str | None = None):
        return bridge.run_labels(_run_ctx(run_id, concept), run_id)

    # ---- jobs -------------------------------------------------------------------------------------------------
    @app.get("/jobs")
    def list_jobs(limit: int = Query(50, ge=0, le=1000), concept: str | None = None):
        return jobs.list(limit, concept)

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise bridge.NotFound(f"unknown job {job_id!r}")
        return job

    @app.post("/jobs/ingest")
    def ingest(req: IngestReq):
        bridge.load_ctx(req.concept)   # 404 now, not in the job
        c, rows, gb = req.concept, req.rows, req.approve_gb
        job = jobs.submit("ingest", c, {"rows": len(rows), "approve_gb": gb},
                          lambda: bridge.ingest_rows(bridge.load_ctx(c), rows, gb))
        return {"job_id": job["job_id"], "status": job["status"]}

    @app.post("/jobs/label")
    def label(req: LabelReq):
        vids = bridge.check_label(bridge.load_ctx(req.concept), req.video_ids)   # 409 while another batch waits
        c, sim = req.concept, req.simulate_review
        job = jobs.submit("label", c, {"video_ids": vids, "simulate_review": sim},
                          lambda: bridge.label(bridge.load_ctx(c), vids, sim))
        return {"job_id": job["job_id"], "status": job["status"]}

    @app.post("/jobs/review")
    def submit_review(req: ReviewReq):
        rows = bridge.check_review(bridge.load_ctx(req.concept), req.run_id, req.verdicts, req.csv_text,
                                   req.reviewer, req.accept_partial, req.box_lines)   # 400 on any bad verdict
        r = req.model_copy()
        job = jobs.submit("review", r.concept, {"run_id": r.run_id, "verdicts": len(rows), "reviewer": r.reviewer,
                                                "accept_partial": r.accept_partial},
                          lambda: bridge.submit_review(bridge.load_ctx(r.concept), r.run_id, r.verdicts, r.csv_text,
                                                       r.reviewer, r.accept_partial, r.box_lines))
        return {"job_id": job["job_id"], "status": job["status"]}

    @app.post("/jobs/review-boxes")
    def review_boxes(req: ReviewBoxesReq):
        bridge.load_ctx(req.concept)
        c, run, ids = req.concept, req.run_id, req.task_ids
        job = jobs.submit("review-boxes", c, {"run_id": run, "task_ids": len(ids) if ids is not None else None},
                          lambda: bridge.review_boxes(bridge.load_ctx(c), run, ids))
        return {"job_id": job["job_id"], "status": job["status"]}

    # ---- one video, synchronous -----------------------------------------------------------------------------------
    @app.post("/infer")
    def infer(req: InferReq):
        ctx = bridge.load_ctx(req.concept)
        if not gpu.acquire(blocking=False):
            raise bridge.Busy(f"job {jobs.busy or '?'} holds GPU1: retry when it is done (GET /jobs)")
        try:
            return bridge.infer_url(ctx, req.video_url, req.task, req.window_s, req.fps, req.duration_s,
                                    req.approve_gb)
        finally:
            gpu.release()

    return app
