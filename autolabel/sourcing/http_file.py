"""Bounded downloads for explicitly approved sample files, accounted for even when interrupted.

Public sample clips do not always live on YouTube or GCS. This single-stream path uses the same network lock,
runtime throttle, STOP flag and byte ledger; a failed or oversized response never becomes a finished file.
The caller supplies the reviewed URL, destination, byte limit and a NetBudget for the approved batch.
"""
from __future__ import annotations

import time
from pathlib import Path
from urllib.request import Request, urlopen

from autolabel.netbudget import net_lock
from autolabel.sourcing.youtube import rate_bps


def download_file(ctx, url: str, dest: Path, max_bytes: int, budget) -> int:
    """Download one approved HTTP(S) file atomically; reserve before connecting and record partial bytes."""
    if not url.startswith(("https://", "http://")) or max_bytes <= 0:
        raise ValueError("an HTTP(S) URL and a positive byte limit are required")
    dest = Path(dest)
    if not dest.resolve().is_relative_to(ctx.paths.data.resolve()):
        raise ValueError("sample downloads must stay under data/")
    if dest.exists() or dest.with_suffix(dest.suffix + ".part").exists():
        raise FileExistsError(dest)
    ctx.check_stop()
    bps = rate_bps(ctx.cfg["network"]["rate_limit"])
    if bps <= 0:
        raise ValueError("network.rate_limit must be positive")
    with net_lock(ctx.paths.data):
        budget.reserve(max_bytes, url)
        part = dest.with_suffix(dest.suffix + ".part")
        n, ok = 0, False
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            request = Request(url, headers={"User-Agent": "AutoLabel-sample-review/1.0"})
            with urlopen(request, timeout=30) as response, part.open("xb") as f:
                length = response.headers.get("Content-Length")
                if length is not None and int(length) > max_bytes:
                    raise ValueError(f"response is {length} bytes, above the approved {max_bytes}-byte bound")
                start = time.monotonic()
                while True:
                    ctx.check_stop()
                    buf = response.read(min(64 << 10, max_bytes - n + 1))
                    if not buf:
                        break
                    n += len(buf)
                    if n > max_bytes:
                        raise ValueError("response exceeded the approved byte bound")
                    f.write(buf)
                    while n / bps > time.monotonic() - start:
                        ctx.check_stop()
                        time.sleep(max(0, min(.2, n / bps - (time.monotonic() - start))))
                if n == 0 or (length is not None and n != int(length)):
                    raise ValueError(f"empty or truncated response: received {n}, expected {length} bytes")
            part.replace(dest)
            ok = True
        finally:
            if not ok:
                part.unlink(missing_ok=True)
            budget.record(None, "http_sample", n, reserved=max_bytes)
    return n
