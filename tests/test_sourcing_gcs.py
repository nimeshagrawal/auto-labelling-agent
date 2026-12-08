"""GCS import with gsutil mocked: du sizing -> reservation -> single throttled stream -> registration."""
from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

from autolabel.netbudget import BudgetExceeded
from autolabel.resources import Stopped, request_stop
from autolabel.sourcing import gcs, local
from autolabel.sourcing.gcs import import_gcs

P = "gs://bkt/gt/batch1"
INFO = json.dumps({"id": "a", "title": "A shave"}).ljust(60).encode()
OBJECTS = {f"{P}/a.mp4": b"A" * 1000, f"{P}/sub/b.mp4": b"B" * 500, f"{P}/a.info.json": INFO,
           f"{P}/results.csv": b"x" * 9999}


class Reader:
    def __init__(self, data, on_read=None):
        self.data, self.pos, self.on_read = data, 0, on_read

    def read(self, n):
        if self.on_read:
            self.on_read()
        chunk = self.data[self.pos:self.pos + n]
        self.pos += len(chunk)
        return chunk

    def close(self):
        pass


class CatProc:
    def __init__(self, data, rc=0, on_read=None):
        self.stdout, self.returncode, self._rc = Reader(data, on_read), None, rc

    def wait(self, timeout=None):
        self.returncode = self._rc
        return self._rc

    def kill(self):
        self._rc = -9


@pytest.fixture
def gsutil(ctx, monkeypatch):
    st = {"cat": [], "objects": dict(OBJECTS), "truncate": set(), "on_read": None, "sleeps": []}

    def fake_run(cmd, **kw):
        assert cmd[:2] == ["gsutil", "du"] and "-m" not in cmd
        lines = [f"         0  {P}/"] + [f"{len(v):>10}  {k}" for k, v in st["objects"].items()]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(lines) + "\n", "")

    def fake_popen(cmd, **kw):
        assert cmd[:2] == ["gsutil", "cat"] and "-m" not in cmd
        st["cat"].append(cmd[2])
        data = st["objects"][cmd[2]]
        return CatProc(data[: len(data) // 2] if cmd[2] in st["truncate"] else data, on_read=st["on_read"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local, "probe_duration", lambda cfg, p: 30.0)
    monkeypatch.setattr(gcs.time, "sleep", lambda s: st["sleeps"].append(s))
    return st


def test_import_copies_videos_and_sidecars_throttled(ctx, gsutil):
    ctx.cfg["network"]["rate_limit"] = "1K"
    assert import_gcs(ctx, P + "/") == 2
    root = gcs.local_root(ctx, P)
    assert root.name == f"batch1-{hashlib.sha1(P.encode()).hexdigest()[:8]}"
    assert (root / "a.mp4").read_bytes() == OBJECTS[f"{P}/a.mp4"] and (root / "sub" / "b.mp4").stat().st_size == 500
    assert not (root / "results.csv").exists() and not list(root.rglob("*.part"))
    assert gsutil["cat"][0].endswith("a.info.json")                      # sidecars first
    assert sum(gsutil["sleeps"]) == pytest.approx((1000 + 500 + len(INFO)) / 1024, abs=0.05)   # ~1 KiB/s
    assert ctx.store.net_bytes() == 1000 + 500 + len(INFO)
    a = ctx.store.get_video("a")
    assert a["source"] == "gcs" and a["uri"] == f"{P}/a.mp4" and a["title"] == "A shave" and a["duration"] == 30.0
    assert (ctx.paths.media / "a" / "a.info.json").exists()              # metadata available to the funnel
    rows = {r["video_id"]: r["status"] for r in ctx.store.concept_videos(ctx.concept)}
    assert rows == {"a": "downloaded", "b": "downloaded"}
    assert ctx.store.latest_run(ctx.concept, "import_gcs")["stats"]["bytes"] == 1500 + len(INFO)
    gsutil["cat"].clear()
    assert import_gcs(ctx, P) == 2 and gsutil["cat"] == []               # already copied: nothing re-fetched


def test_over_cap_refuses_before_any_copy(ctx, gsutil):
    with pytest.raises(BudgetExceeded):
        import_gcs(ctx, P, approve_gb=1000 / 2**30)
    assert gsutil["cat"] == [] and ctx.store.net_bytes() == 0
    assert ctx.store.runs(ctx.concept, "import_gcs")[-1]["status"] == "failed"


def test_truncated_object_leaves_no_file(ctx, gsutil):
    gsutil["truncate"].add(f"{P}/sub/b.mp4")
    with pytest.raises(RuntimeError, match="250/500"):
        import_gcs(ctx, P)
    root = gcs.local_root(ctx, P)
    assert not (root / "sub" / "b.mp4").exists() and not list(root.rglob("*.part"))
    assert ctx.store.net_bytes() == len(INFO) + 1000 + 250   # partial bytes still count


def test_stop_file_aborts_mid_copy(ctx, gsutil):
    gsutil["objects"] = {f"{P}/big.mp4": b"Z" * (3 * gcs.CHUNK)}
    gsutil["on_read"] = lambda: request_stop(ctx.paths)
    with pytest.raises(Stopped):
        import_gcs(ctx, P)
    assert not list(gcs.local_root(ctx, P).rglob("big.mp4*")) and ctx.store.net_bytes() == gcs.CHUNK
    assert ctx.store.runs(ctx.concept, "import_gcs")[-1]["status"] == "stopped"


def test_rejects_non_gcs_prefix(ctx):
    with pytest.raises(ValueError):
        import_gcs(ctx, "/local/path")
