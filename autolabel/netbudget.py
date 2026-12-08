"""Bandwidth budget for the shared 100 Mbps uplink.

Every byte downloaded is recorded in the store's ledger. A download is refused *before* it starts when
its estimated size would push the run past its cap (default 2 GB) or the day past the daily cap. Raising
the cap is an explicit, logged decision (`--approve-gb`).

`approved_gb` replaces the run cap. With `lift_day_cap` (the CLI's documented `--approve-gb` semantics) it also
lifts the daily cap to at least that much; the engine service passes lift_day_cap=False, so an approval there
never goes past `network.max_gb_per_day`.

net_lock: one download run per data dir at a time, across processes (CLI fetch, service ingest, /infer), since
they all share the one uplink.
"""
from __future__ import annotations

import fcntl
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


class NetBusy(RuntimeError):
    """Another download run holds the data dir's network lock."""


LOCK_NAME = ".net.lock"


def _seconds(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and 0 < v < float("inf") else None


def known_duration(ctx, video_id: str, hint=None) -> float | None:
    """The duration (s) a download of `video_id` is budgeted with: the store's, else `hint` (e.g. a scraper row's
    duration_s), else data/media/<id>/<id>.info.json's; None when none is known (such a video cannot be budgeted).
    One lookup for fetch_accepted, its CLI plan and the service's /estimate, so an estimate never misses what a
    fetch takes."""
    import json

    d = _seconds((ctx.store.get_video(video_id) or {}).get("duration")) or _seconds(hint)
    info = ctx.paths.media / video_id / f"{video_id}.info.json"   # sourcing.youtube.info_json
    if d is None and info.is_file():
        try:
            d = _seconds(json.loads(info.read_text()).get("duration"))
        except (OSError, ValueError, AttributeError):
            d = None
    return d


@contextmanager
def net_lock(data_dir, wait_s: float = 0.0):
    """Exclusive lock on <data_dir>/.net.lock (fcntl.flock: per open file, so it also excludes another thread of
    this process). NetBusy, naming the holder, when it is still held after `wait_s` seconds."""
    path = Path(data_dir) / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    deadline = time.monotonic() + max(0.0, float(wait_s or 0.0))
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                f.seek(0)
                holder = f.read().strip() or "pid ?"
                f.close()
                raise NetBusy(f"another download is running on {data_dir} ({holder}): the shared uplink takes one "
                              "download run at a time; retry when it is done") from None
            time.sleep(0.2)
    try:
        f.seek(0)
        f.truncate()
        f.write(f"pid {os.getpid()}")
        f.flush()
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


class NetBudget:
    def __init__(self, store, run_id: str, cfg: dict, approved_gb: float | None = None, lift_day_cap: bool = True):
        n = cfg["network"]
        self.store, self.run_id = store, run_id
        self.cap = float(approved_gb if approved_gb is not None else n["max_gb_per_run"]) * 2**30
        lift = float(approved_gb or 0) if lift_day_cap else 0.0
        self.day_cap = max(float(n["max_gb_per_day"]), lift) * 2**30
        self.mb_per_min = float(n["est_mb_per_min_360p"])
        self.reserved = 0
        self._lock = threading.RLock()   # downloads run on several threads

    @property
    def used(self) -> int:
        return self.store.net_bytes(run_id=self.run_id)

    def estimate_video(self, duration_s: float) -> int:
        return int(max(duration_s, 1.0) / 60.0 * self.mb_per_min * 2**20)

    def plan(self, durations_s: list[float]) -> dict:
        est = sum(self.estimate_video(d) for d in durations_s)
        return {"videos": len(durations_s), "minutes": sum(durations_s) / 60, "est_gb": est / 2**30,
                "cap_gb": self.cap / 2**30, "fits": self.used + est <= self.cap}

    def reserve(self, nbytes: int, what: str) -> None:
        with self._lock:
            self._reserve(nbytes, what)

    def _reserve(self, nbytes: int, what: str) -> None:
        day = self.store.net_bytes(since_hours=24)
        if self.used + self.reserved + nbytes > self.cap:
            raise BudgetExceeded(
                f"{what}: ~{nbytes / 2**20:.0f} MB would exceed this run's cap of {self.cap / 2**30:.2f} GB "
                f"(used {self.used / 2**30:.2f} GB). Re-run with --approve-gb <GB> after checking the estimate.")
        if day + self.reserved + nbytes > self.day_cap:
            raise BudgetExceeded(f"{what}: daily cap {self.day_cap / 2**30:.1f} GB reached (used {day / 2**30:.2f} GB)")
        self.reserved += nbytes

    def record(self, video_id: str | None, kind: str, nbytes: int, reserved: int = 0) -> None:
        with self._lock:
            self.reserved = max(0, self.reserved - reserved)
            self.store.add_net(self.run_id, video_id, kind, nbytes)
