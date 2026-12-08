"""Import videos from a GCS prefix inside the bandwidth budget.

`gsutil du` sizes the prefix first (one listing call, no data) and the total is reserved in NetBudget before a
byte moves: over the run/day cap -> BudgetExceeded, re-run with --approve-gb after checking the size. Objects are
then copied one at a time over a single stream (no -m, no sliced downloads) with `gsutil cat` read at
network.rate_limit, because gsutil has no rate limit of its own and one unthrottled stream can fill the shared
100 Mbps link. Bytes are recorded per object as they land (also on failure), the STOP file aborts between chunks,
and a truncated object leaves no file. Only videos (.mp4) and their yt-dlp sidecars are copied, into
data/media/<prefix name>-<prefix digest>/ (relative paths kept; one dir per full prefix, see local_root); the
videos are then registered like a local import.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
import time
from pathlib import Path

from autolabel.netbudget import NetBudget
from autolabel.resources import Stopped, stop_requested
from autolabel.sourcing.local import SIDECARS, file_index, register_file, safe_id
from autolabel.sourcing.youtube import NET_LOCK, rate_bps

WANTED = (".mp4", *SIDECARS)
CHUNK = 256 << 10
_DU = re.compile(r"^\s*(\d+)\s+(gs://\S.*?)\s*$")


def _gsutil(cfg: dict) -> str:
    return (cfg.get("tools") or {}).get("gsutil", "gsutil")


def list_prefix(cfg: dict, prefix: str) -> list[tuple[str, int]]:
    """[(object url, bytes)] under `prefix` (folder placeholders dropped)."""
    r = subprocess.run([_gsutil(cfg), "du", prefix], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"gsutil du {prefix} failed: {r.stderr.strip()[-300:]}")
    out = []
    for line in r.stdout.splitlines():
        m = _DU.match(line)
        if m and not m.group(2).endswith("/"):
            out.append((m.group(2), int(m.group(1))))
    return out


def _split(prefix: str) -> tuple[str, str]:
    """(literal part of the prefix that object paths are made relative to, local dir name)."""
    p = prefix.rstrip("/")
    cut = min((i for i in (p.find(c) for c in "*?[") if i >= 0), default=-1)
    base = p if cut < 0 else p[:cut].rsplit("/", 1)[0]
    return base, safe_id(re.sub(r"\.mp4$", "", base.rsplit("/", 1)[-1], flags=re.I))


def _rel(url: str, base: str) -> str:
    return url[len(base):].lstrip("/") or url.rsplit("/", 1)[-1]


def local_root(ctx, prefix: str) -> Path:
    """data/media/<last folder>-<digest of bucket + path>: gs://a/videos and gs://b/videos never share a dir.
    A prefix imported into the old data/media/<last folder>/ keeps that dir (nothing is fetched twice) as long as
    every GCS video registered there came from this prefix; a dir two prefixes already share is left behind."""
    base, name = _split(prefix)
    root = ctx.paths.media / f"{name}-{hashlib.sha1(base.encode()).hexdigest()[:8]}"
    legacy = ctx.paths.media / name
    if root.exists() or not legacy.is_dir():
        return root
    held = legacy.resolve()   # registered paths are resolved
    uris = [r["uri"] or "" for r in ctx.store.q("SELECT uri, path FROM videos WHERE source='gcs' AND path IS NOT NULL")
            if Path(r["path"]).is_relative_to(held)]
    return legacy if uris and all(u == base or u.startswith(base + "/") for u in uris) else root


def _copy(cfg: dict, url: str, dest: Path, size: int, bps: float, paths, budget: NetBudget) -> int:
    """One object at <= bps bytes/s; its bytes are recorded (releasing its reservation) even if it fails."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    n, ok, t0 = 0, False, time.monotonic()
    try:
        with tempfile.TemporaryFile() as err, open(tmp, "wb") as fh:
            p = subprocess.Popen([_gsutil(cfg), "cat", url], stdout=subprocess.PIPE, stderr=err)
            try:
                while True:
                    if stop_requested(paths):
                        raise Stopped(f"STOP file present ({paths.stop_file}); GCS copy aborted at {url}")
                    buf = p.stdout.read(CHUNK)
                    if not buf:
                        break
                    fh.write(buf)
                    n += len(buf)
                    ahead = n / bps - (time.monotonic() - t0)
                    if ahead > 0:
                        time.sleep(ahead)
                rc = p.wait()
            except BaseException:
                p.kill()
                p.wait()
                raise
            finally:
                p.stdout.close()
            if rc != 0 or n != size:
                err.seek(0)
                raise RuntimeError(f"gsutil cat {url}: exit {rc}, {n}/{size} bytes "
                                   f"{err.read().decode(errors='replace').strip()[-300:]}")
        tmp.replace(dest)
        ok = True
    finally:
        if not ok:
            tmp.unlink(missing_ok=True)
        with NET_LOCK:
            budget.record(None, "gcs", n, reserved=size)
    return n


def import_gcs(ctx, prefix: str, approve_gb: float | None = None, run_id: str | None = None) -> int:
    """Copy the videos under a gs:// prefix (budgeted, single throttled stream) and register them for the
    concept; returns the number of videos registered. Objects already copied (same size) are not re-fetched."""
    if not prefix.startswith("gs://"):
        raise ValueError(f"not a gs:// prefix: {prefix}")
    store, concept, cfg = ctx.store, ctx.concept, ctx.cfg
    own = run_id is None
    run_id = run_id or store.new_run(concept, "import_gcs", params={"prefix": prefix, "approve_gb": approve_gb})
    stats: dict = {"prefix": prefix}
    try:
        base, root = _split(prefix)[0], local_root(ctx, prefix)
        stats["dir"] = str(root)
        objs = []
        for url, size in list_prefix(cfg, prefix):
            if url.lower().endswith(WANTED):
                objs.append((url, size, root / _rel(url, base)))
        todo = [o for o in objs if not (o[2].exists() and o[2].stat().st_size == o[1])]
        total = sum(size for _, size, _ in todo)
        stats.update(objects=len(objs), to_copy=len(todo), est_bytes=total)
        budget = NetBudget(store, run_id, cfg, approve_gb)
        with NET_LOCK:   # refuses before any byte moves
            budget.reserve(total, f"gcs {prefix} ({len(todo)} objects)")
        bps = rate_bps(cfg["network"].get("rate_limit", "500K"))
        for url, size, dest in sorted(todo, key=lambda o: not str(o[2]).endswith(SIDECARS)):   # small sidecars first
            ctx.check_stop()
            _copy(cfg, url, dest, size, bps, ctx.paths, budget)
        videos = [(url, dest) for url, _, dest in objs if dest.suffix.lower() == ".mp4"]
        index = file_index(store)
        new = sum(register_file(ctx, dest, origin="gcs", uri=url, root=root, index=index)[1] for url, dest in videos)
        stats.update(videos=len(videos), new=new, bytes=budget.used)
    except BaseException as ex:
        if own:
            store.finish_run(run_id, "stopped" if isinstance(ex, Stopped) else "failed", {**stats, "error": str(ex)[:500]})
        raise
    store.log(concept, "import_gcs", {"run_id": run_id, **stats})
    if own:
        store.finish_run(run_id, "done", stats)
    return stats["videos"]
