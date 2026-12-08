"""Engine tool: HTTP client for the auto-labelling engine (`python -m autolabel.service` on the GPU host).

The contract is docs/ENGINE_API.md. Plain HTTP on purpose: the agent container has no torch/numpy, so this agent
never imports autolabel. Long work (download, labelling, review import) runs as engine jobs; wait_job polls one.
"""
import os
import time

import httpx

TIMEOUT_S = 60  # one request; anything slow is a job, so no single call should take long
TRANSPORT = None  # tests put an httpx.MockTransport here
SLEEP = time.sleep  # tests replace it so polling never waits
ENDED = {"done", "failed", "interrupted"}


class EngineError(RuntimeError):
    """The engine answered with an error ({"detail": ...}), or could not be reached (status 0)."""

    def __init__(self, status: int, detail):
        super().__init__(f"HTTP {status}: {detail}" if status else str(detail))
        self.status, self.detail = status, detail


def base_url() -> str:
    return (os.getenv("AUTOLABEL_URL") or "").rstrip("/")


def _client() -> httpx.Client:
    token = os.getenv("AUTOLABEL_TOKEN")
    return httpx.Client(base_url=base_url(), timeout=TIMEOUT_S, transport=TRANSPORT,
                        headers={"Authorization": f"Bearer {token}"} if token else {})


def available() -> str:
    """Return "" if the engine answers /health, else the reason it can't be used."""
    base = base_url()
    if not base:
        return "AUTOLABEL_URL is not set"
    try:
        with _client() as c:
            c.get("/health", timeout=5).raise_for_status()
        return ""
    except httpx.HTTPError as e:
        return f"no labelling engine answering at {base} ({type(e).__name__})"


def _send(method: str, path: str, **kw) -> httpx.Response:
    if not base_url():
        raise EngineError(0, "AUTOLABEL_URL is not set")
    try:
        with _client() as c:
            r = c.request(method, path, **kw)
    except httpx.HTTPError as e:  # one error type for callers: they report it and stop
        raise EngineError(0, f"engine unreachable at {base_url()} ({type(e).__name__})") from e
    if r.is_error:
        try:
            detail = r.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = r.text[:500]
        raise EngineError(r.status_code, detail)
    return r


def get(path: str, **params) -> dict:
    return _send("GET", path, params={k: v for k, v in params.items() if v is not None}).json()


def get_text(path: str, **params) -> str:
    return _send("GET", path, params={k: v for k, v in params.items() if v is not None}).text


def post(path: str, body: dict) -> dict:
    return _send("POST", path, json=body).json()


def _progress(job: dict, waited_s: float):
    """Live progress for the chat UI (stream_mode="custom"); a no-op outside a running graph."""
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()({"job_id": job.get("job_id"), "kind": job.get("kind"), "status": job.get("status"),
                             "waited_s": round(waited_s)})
    except Exception:
        pass


def wait_job(job_id: str, poll_s: float | None = None, timeout_s: float | None = None, sleep=None) -> dict:
    """Poll GET /jobs/{id} until the job ends; returns the job. Past the timeout it returns status "timeout"
    (the engine keeps running it; the agent just stops waiting). Time is counted in polls, so a fake sleep works."""
    poll = float(os.getenv("AUTOLABEL_POLL_S", "10") if poll_s is None else poll_s)
    limit = float(os.getenv("AUTOLABEL_JOB_TIMEOUT_S", str(6 * 3600)) if timeout_s is None else timeout_s)
    waited = 0.0
    while True:
        job = get(f"/jobs/{job_id}")
        _progress(job, waited)
        if job.get("status") in ENDED:
            return job
        if waited >= limit:
            return {**job, "status": "timeout",
                    "error": f"still {job.get('status')} after {waited / 3600:.1f} h; the engine keeps running it"}
        (sleep or SLEEP)(poll)
        waited += poll
