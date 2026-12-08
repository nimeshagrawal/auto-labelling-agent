"""ModelManager: start/stop this project's model containers on GPU1 with a memory plan.

Why a manager instead of bare `docker compose up`: GPU1 (46 GB) holds qwen3vl + siglip + gdino together but
not two 8B VLMs, so every start is planned from the registry's gpu_mem_gb against nvidia-smi's free memory.
When short, only THIS compose project's services that were not requested are stopped, largest first and only
as many as needed (never other containers on the box); a clear error is raised if it still does not fit.
Starts are staged: small http servers first, then each vLLM container alone, because vLLM measures free GPU
memory while it profiles at start-up and a neighbour loading at the same time corrupts that measurement.

Every compose call passes `--profile '*'`: services in a profile (clip, internvl, qwen25vl) are otherwise
invisible to `down`, which would leave them holding GPU memory. `--pull never` keeps the shared 100 Mbps link
untouched. AUTOLABEL_DATA / AUTOLABEL_RUNTIME are forwarded so containers see the same data root and config.
Every wait (health, GPU memory release) checks the STOP file on each poll, so a STOP never waits out a timeout.
"""
from __future__ import annotations

import logging
import os
import subprocess
import time

from autolabel.config import DEFAULT_RUNTIME, ROOT
from autolabel.models.registry import health
from autolabel.resources import ResourceError, check_stop, gpu_status

log = logging.getLogger(__name__)


class ModelStartError(ResourceError):
    """A container exited or did not become healthy in time (message carries its last log lines)."""


class ModelManager:
    def __init__(self, ctx, poll_s: float = 10.0, release_wait_s: float = 60.0):
        self.ctx, self.cfg, self.registry = ctx, ctx.cfg, ctx.registry
        d = self.cfg["docker"]
        self.compose_file = ROOT / d["compose_file"]
        self.project = d["project"]
        self.health_timeout_s = float(d.get("health_timeout_s", 900))
        self.gpu = int(self.cfg["resources"]["gpu"])
        self.reserve_mb = float(self.cfg["resources"].get("gpu_reserve_mb", 0))
        self.poll_s = poll_s                    # health polling interval
        self.release_wait_s = release_wait_s    # how long to wait for GPU memory after evicting

    # ---- docker compose -----------------------------------------------------------------------------
    def compose_cmd(self, *args: str) -> list[str]:
        return ["docker", "compose", "-f", str(self.compose_file), "-p", self.project, "--profile", "*", *args]

    def _env(self) -> dict:
        env = dict(os.environ)
        env["AUTOLABEL_DATA"] = str(self.ctx.paths.data)
        # load_runtime stores _path absolute against OUR cwd; abspath again for hand-built cfg dicts
        env["AUTOLABEL_RUNTIME"] = os.path.abspath(self.cfg.get("_path") or DEFAULT_RUNTIME)
        env["AUTOLABEL_GPU"] = str(self.gpu)   # containers start on the GPU whose memory this manager plans
        return env

    def _compose(self, *args: str, check: bool = True, timeout: float | None = 600) -> subprocess.CompletedProcess:
        cmd = self.compose_cmd(*args)
        log.debug("run %s", " ".join(cmd))
        p = subprocess.run(cmd, capture_output=True, text=True, env=self._env(), timeout=timeout)
        if check and p.returncode != 0:
            raise RuntimeError(f"`docker compose {' '.join(args)}` failed ({p.returncode}): "
                               f"{(p.stderr or p.stdout).strip()[-2000:]}")
        return p

    def running_services(self) -> set[str]:
        p = self._compose("ps", "--services", "--status", "running", check=False)
        return set(p.stdout.split()) if p.returncode == 0 else set()

    def logs(self, service: str, tail: int = 30) -> str:
        p = self._compose("logs", "--no-color", "--no-log-prefix", "--tail", str(tail), service, check=False)
        return ((p.stdout or "") + (p.stderr or "")).strip()

    # ---- registry helpers -----------------------------------------------------------------------------
    def _entries(self, model_ids) -> list:
        if isinstance(model_ids, str):
            model_ids = [model_ids]
        return [self.registry[m] for m in dict.fromkeys(model_ids)]

    def need_mb(self, entries) -> float:
        """GPU memory to start `entries` (one per compose service) plus the configured headroom."""
        per_service = {e.docker_service: float(e.gpu_mem_gb) for e in entries}
        return sum(per_service.values()) * 1024 + self.reserve_mb

    def _service_mb(self, service: str) -> float:
        """Planned GPU memory of a compose service (largest registry entry that runs in it)."""
        return max((float(e.gpu_mem_gb) * 1024 for e in self.registry.entries.values() if e.docker_service == service),
                   default=0.0)

    def _gpu(self) -> dict:
        return gpu_status(self.gpu)

    # ---- public API -------------------------------------------------------------------------------------
    def status(self) -> dict:
        """{"gpu": gpu_status(GPU1), "models": [{id, kind, service, endpoint, running, healthy, gpu_mem_gb}]}."""
        running = self.running_services()
        models = [{"id": e.id, "kind": e.kind, "service": e.docker_service, "endpoint": e.endpoint,
                   "running": e.docker_service in running, "healthy": health(e), "gpu_mem_gb": e.gpu_mem_gb}
                  for e in sorted(self.registry.entries.values(), key=lambda e: e.id) if e.docker_service]
        try:
            gpu = self._gpu()
        except Exception as ex:  # nvidia-smi missing or failing should not hide the container status
            gpu = {"index": self.gpu, "error": str(ex)}
        return {"gpu": gpu, "models": models}

    def up(self, model_ids, evict: bool = True, wait: bool = True) -> list[str]:
        """Start the containers of `model_ids` that are not healthy yet; returns those ids.

        Entries without docker_service (inprocess students) are skipped. If GPU1 lacks memory and evict=True,
        this project's running services that were not requested are stopped first; still short -> ResourceError.
        """
        managed = [e for e in self._entries(model_ids) if e.docker_service]
        pending = [e for e in managed if not health(e)]
        if not pending:
            return []
        self._check_stop()   # STOP: start nothing new
        running = self.running_services()
        loading = [e for e in pending if e.docker_service in running]       # started earlier, still loading
        to_start = list({e.docker_service: e for e in pending if e.docker_service not in running}.values())
        if to_start:
            if loading:   # let them finish allocating first: their memory is not yet visible to nvidia-smi
                self._wait_healthy(loading)
            self._plan_memory(to_start, keep={e.docker_service for e in managed}, evict=evict)
            # small servers first, then each vLLM alone (vLLM profiles free memory while it starts)
            groups = [g for g in ([e for e in to_start if e.kind != "openai_vlm"],
                                  *([e] for e in to_start if e.kind == "openai_vlm")) if g]
            for k, g in enumerate(groups):
                services = sorted({e.docker_service for e in g})
                log.info("starting %s on GPU%d", ", ".join(services), self.gpu)
                self._compose("up", "-d", "--pull", "never", *services)
                if wait or k < len(groups) - 1:
                    self._wait_healthy(g)
        if wait:
            self._wait_healthy(pending)
        return [e.id for e in pending]

    def ensure(self, model_ids) -> list[str]:
        return self.up(model_ids, evict=True)

    def down(self, model_ids=None) -> list[str]:
        """Stop and remove the given models' containers, or the whole project when model_ids is None.
        Returns the compose services that were stopped (for None: the ones running before)."""
        if model_ids is None:
            running = self.running_services()
            self._compose("down", "--remove-orphans")
            return sorted(running)
        services = sorted({e.docker_service for e in self._entries(model_ids) if e.docker_service})
        if services:
            self._compose("stop", *services)
            self._compose("rm", "-f", *services)
        return services

    # ---- internals ----------------------------------------------------------------------------------------
    def _service_used_mb(self, service: str, st: dict) -> float | None:
        """GPU memory the service's container processes hold now (nvidia-smi pids matched to `docker top`), or
        None when that cannot be measured (no GPU process listed, docker unavailable)."""
        procs = st.get("processes") or []
        if not procs:
            return None
        try:
            cids = self._compose("ps", "-q", service, check=False, timeout=30).stdout.split()
            pids: set[int] = set()
            for cid in cids:
                out = subprocess.run(["docker", "top", cid, "-eo", "pid"], capture_output=True, text=True,
                                     timeout=30).stdout.split()
                pids |= {int(x) for x in out[1:] if x.isdigit()}
        except (OSError, subprocess.SubprocessError):
            return None
        used = sum(p["used_mb"] for p in procs if p["pid"] in pids)
        return float(used) if used else None

    def _headroom_mb(self, st: dict, exclude: set[str] = frozenset()) -> float:
        """Memory running project services may still grow into: budget (gpu_mem_gb) minus what they hold now.
        Why: a vLLM server measured idle holds less than it needs while it encodes video (Qwen3-VL: 20.4 GB idle,
        CUDA out of memory with 4 GB left beside it), so free memory alone would let a new model take its room."""
        owed = 0.0
        for s in self.running_services() - set(exclude):
            used = self._service_used_mb(s, st)
            if used is not None:
                owed += max(0.0, self._service_mb(s) - used)
        return owed

    def _free_mb(self, st: dict, exclude: set[str] = frozenset()) -> float:
        return st["free_mb"] - self._headroom_mb(st, exclude)

    def _plan_memory(self, to_start: list, keep: set[str], evict: bool) -> dict:
        need = self.need_mb(to_start)
        st = self._gpu()
        if self._free_mb(st) >= need:
            return st
        ids = ", ".join(e.id for e in to_start)
        if need > st.get("total_mb", float("inf")):
            raise self._short(st, need, ids, f"the request alone exceeds GPU{self.gpu}'s {st['total_mb']} MB: "
                                             "start fewer models at once")
        if not evict:
            raise self._short(st, need, ids, "retry with evict=True or stop models with `autolabel models down <id>`")
        # largest first, only as many as the registry estimates say are needed; a second round takes the rest
        # if the measured memory is still short (estimates are approximate)
        victims = sorted((s for s in self.running_services() if s not in keep), key=lambda s: (-self._service_mb(s), s))
        first, est = [], self._free_mb(st)
        for s in victims:
            if est >= need:
                break
            first.append(s)
            est += self._service_mb(s)
        for batch in (first, [s for s in victims if s not in first]):
            if not batch:
                continue
            log.warning("GPU%d: %d MB free, need %.0f MB for %s; stopping idle project services %s",
                        self.gpu, st["free_mb"], need, ids, ", ".join(batch))
            self._compose("stop", *batch)
            st = self._wait_gpu_free(need)
            if self._free_mb(st) >= need:
                return st
        raise self._short(st, need, ids, "no other project service is left to evict (requested models never are)")

    def _short(self, st: dict, need: float, ids: str, hint: str) -> ResourceError:
        running = ", ".join(sorted(self.running_services())) or "none"
        return ResourceError(
            f"GPU{self.gpu}: {st['free_mb']} MB free ({self._free_mb(st):.0f} MB after the headroom running project "
            f"services may still grow into), need {need:.0f} MB to start {ids} "
            f"(sum of gpu_mem_gb x 1024 + {self.reserve_mb:.0f} MB reserve). Running project services: {running}; "
            f"GPU processes: {st.get('processes') or 'none'}; {hint}.")

    def _check_stop(self) -> None:
        check_stop(self.ctx.paths)   # raises resources.Stopped

    def _wait_gpu_free(self, need: float) -> dict:
        """After a stop: poll until `need` is free, or free memory stops changing (release finished), or timeout."""
        deadline = time.time() + self.release_wait_s
        st, prev = self._gpu(), None
        while st["free_mb"] < need and st["free_mb"] != prev and time.time() < deadline:
            self._check_stop()
            prev = st["free_mb"]
            time.sleep(min(3.0, self.poll_s))
            st = self._gpu()
        return st

    def _wait_healthy(self, entries: list) -> None:
        """Poll until every entry answers /health; a dead container, the timeout or the STOP file ends the wait
        (the containers stay up: the loop's exit, or `autolabel models down`, stops them)."""
        left = {e.id: e for e in entries}
        deadline = time.time() + self.health_timeout_s
        while True:
            self._check_stop()
            for mid, e in list(left.items()):
                if health(e):
                    del left[mid]
            if not left:
                return
            running = self.running_services()
            dead = [e for e in left.values() if e.docker_service not in running]
            if dead:
                e = dead[0]
                raise ModelStartError(f"{e.id}: container {e.docker_service} exited before becoming healthy. "
                                      f"Last log lines:\n{self.logs(e.docker_service)}")
            if time.time() >= deadline:
                e = next(iter(left.values()))
                raise ModelStartError(f"{e.id}: {e.docker_service} not healthy at {e.endpoint} after "
                                      f"{self.health_timeout_s:.0f} s. Last log lines:\n{self.logs(e.docker_service)}")
            time.sleep(self.poll_s)
