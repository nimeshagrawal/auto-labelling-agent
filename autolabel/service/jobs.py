"""Job queue of the engine service: one worker thread, FIFO, every job persisted as JSON.

Why one worker: GPU1 and the shared 100 Mbps uplink are single resources, so ingests (downloads), label rounds and
review imports (which resume the loop on GPU1) run one at a time in submission order. The worker holds the
service's GPU lock while a job runs; /infer takes the same lock without waiting and answers 503 when it is held.

Why JSON files (<data_root>/service/jobs/<id>.json): a job outlives the HTTP request that submitted it, and the
agents poll it, possibly after the service restarted. The loop's own progress lives in the store, so a job is only
the record of one call: a restart marks jobs that were running (or still queued) as `interrupted`, and
submitting the same job again resumes the loop where it stopped.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import secrets
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from autolabel.store import now

log = logging.getLogger(__name__)

QUEUED, RUNNING, DONE, FAILED, INTERRUPTED = "queued", "running", "done", "failed", "interrupted"
FIELDS = ("job_id", "kind", "concept", "status", "created", "started", "finished", "params", "result", "error",
          "error_status")


def _jsonable(x: Any) -> Any:
    from autolabel.orchestrator.agent import _jsonable as j

    return j(x)


class JobQueue:
    def __init__(self, root: str | Path, gpu_lock: threading.Lock | None = None, start: bool = True):
        self.dir = Path(root)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.gpu_lock = gpu_lock or threading.Lock()
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._fns: dict[str, Callable[[], Any]] = {}
        self._q: queue.Queue = queue.Queue()
        self._running: str | None = None
        self._recover()
        self._thread = threading.Thread(target=self._work, name="autolabel-jobs", daemon=True)
        if start:
            self._thread.start()

    # ---- persistence -------------------------------------------------------------------------------------------
    def _path(self, job_id: str) -> Path:
        return self.dir / f"{job_id}.json"

    def _save(self, job: dict) -> None:
        p = self._path(job["job_id"])
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(_jsonable(job), indent=1, sort_keys=True))
        os.replace(tmp, p)   # readers never see a half-written job

    def _recover(self) -> None:
        """Load the stored jobs; a job that was running or queued when the service stopped is 'interrupted'."""
        for p in sorted(self.dir.glob("*.json")):
            try:
                job = json.loads(p.read_text())
            except (OSError, ValueError) as e:
                log.warning("unreadable job file %s: %s", p, e)
                continue
            if job.get("status") in (QUEUED, RUNNING):
                job.update(status=INTERRUPTED, finished=now(),
                           error=f"the service restarted while the job was {job['status']}: submit it again "
                                 "(the loop resumes where it stopped)")
                self._save(job)
            self._jobs[job["job_id"]] = job

    # ---- API ---------------------------------------------------------------------------------------------------
    def submit(self, kind: str, concept: str | None, params: dict, fn: Callable[[], Any]) -> dict:
        job_id = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        job = {"job_id": job_id, "kind": kind, "concept": concept, "status": QUEUED, "created": now(),
               "started": None, "finished": None, "params": params, "result": None, "error": None}
        with self._lock:
            self._jobs[job_id] = job
            self._fns[job_id] = fn
            self._save(job)
        self._q.put(job_id)
        return self.get(job_id)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else {k: job.get(k) for k in FIELDS}

    def list(self, limit: int = 50, concept: str | None = None) -> list[dict]:
        """Newest first."""
        with self._lock:
            jobs = [j for j in self._jobs.values() if concept is None or j.get("concept") == concept]
        jobs.sort(key=lambda j: (j.get("created") or "", j["job_id"]), reverse=True)
        return [self.get(j["job_id"]) for j in jobs[:max(0, int(limit))]]

    @property
    def busy(self) -> str | None:
        """The running job's id (None when idle)."""
        return self._running

    def pending(self) -> int:
        with self._lock:
            return sum(j["status"] == QUEUED for j in self._jobs.values())

    def close(self, timeout: float | None = 5.0) -> None:
        self._q.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout)

    # ---- worker ------------------------------------------------------------------------------------------------
    def _work(self) -> None:
        while True:
            job_id = self._q.get()
            if job_id is None:
                return
            self.run_one(job_id)

    def run_one(self, job_id: str) -> None:
        with self._lock:
            job, fn = self._jobs[job_id], self._fns.pop(job_id, None)
        if fn is None:
            return
        with self.gpu_lock:
            with self._lock:
                self._running = job_id
                job.update(status=RUNNING, started=now())
                self._save(job)
            try:
                result = fn()
            except BaseException as e:  # noqa: BLE001 - the worker survives any job
                log.warning("job %s failed: %s", job_id, e)
                status, result, error = FAILED, None, f"{type(e).__name__}: {e}"
                job["error_status"] = _http_status(e)
                job["traceback"] = traceback.format_exc(limit=-6)[-3000:]
            else:
                status, error = DONE, None
            try:   # JSON-safe in memory too (NaN, numpy, Paths): GET /jobs/{id} serves this dict as is
                result = _jsonable(result)
            except Exception as e:  # noqa: BLE001 - a result that cannot be converted must not kill the worker
                status, result, error = FAILED, None, f"result is not JSON-serialisable: {type(e).__name__}: {e}"
                job["error_status"] = 500
            with self._lock:
                job.update(status=status, finished=now(), result=result, error=error)
                self._running = None
                self._save(job)


def _http_status(e: BaseException) -> int:
    """The status a synchronous call would have answered (kept with a failed job for the client)."""
    from autolabel import bridge

    for cls, code in ((bridge.NotFound, 404), (bridge.Conflict, 409), (bridge.Busy, 503), (ValueError, 400)):
        if isinstance(e, cls):
            return code
    return 500
