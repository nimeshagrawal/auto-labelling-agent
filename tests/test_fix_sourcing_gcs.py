"""Regression: GCS prefixes ending in the same folder name get separate local dirs; an old single-prefix dir is reused."""
from __future__ import annotations

import subprocess

import pytest

from autolabel.sourcing import gcs, local
from autolabel.sourcing.gcs import import_gcs, local_root

A, B = "gs://bucket-a/videos", "gs://bucket-b/shaves/videos"
OBJECTS = {f"{A}/x.mp4": b"A" * 100, f"{B}/x.mp4": b"B" * 100}   # same relative path, same size


class Proc:
    def __init__(self, data):
        self.data, self.returncode = data, None
        self.stdout = self

    def read(self, n):
        chunk, self.data = self.data[:n], self.data[n:]
        return chunk

    def close(self):
        pass

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


@pytest.fixture
def gsutil(ctx, monkeypatch):
    cats: list[str] = []

    def fake_run(cmd, **kw):
        pre = cmd[2].rstrip("/") + "/"
        out = "".join(f"{len(v):>10}  {k}\n" for k, v in OBJECTS.items() if k.startswith(pre))
        return subprocess.CompletedProcess(cmd, 0, out, "")

    def fake_popen(cmd, **kw):
        cats.append(cmd[2])
        return Proc(OBJECTS[cmd[2]])

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local, "probe_duration", lambda cfg, p: 30.0)
    monkeypatch.setattr(gcs.time, "sleep", lambda s: None)
    return cats


def test_same_folder_name_in_two_buckets_does_not_share_a_dir(ctx, gsutil):
    assert import_gcs(ctx, A) == 1 and import_gcs(ctx, B + "/") == 1
    ra, rb = local_root(ctx, A), local_root(ctx, B)
    assert ra != rb and ra.name.startswith("videos-") and rb.name.startswith("videos-")
    assert gsutil == [f"{A}/x.mp4", f"{B}/x.mp4"]                       # B's object was fetched, not taken for A's
    assert (ra / "x.mp4").read_bytes() == OBJECTS[f"{A}/x.mp4"] and (rb / "x.mp4").read_bytes() == OBJECTS[f"{B}/x.mp4"]
    paths = {ctx.store.get_video(r["video_id"])["path"] for r in ctx.store.concept_videos(ctx.concept)}
    assert paths == {str(ra / "x.mp4"), str(rb / "x.mp4")}
    gsutil.clear()
    assert import_gcs(ctx, A) == 1 and gsutil == []                     # re-import: same dir, nothing re-fetched


def test_legacy_dir_reused_only_when_one_prefix_owns_it(ctx, gsutil):
    legacy = ctx.paths.media / "videos"
    legacy.mkdir(parents=True)
    (legacy / "x.mp4").write_bytes(OBJECTS[f"{A}/x.mp4"])               # imported before the digest was added
    ctx.store.upsert_video("x", source="gcs", uri=f"{A}/x.mp4", path=str((legacy / "x.mp4").resolve()))
    assert local_root(ctx, A) == legacy
    assert import_gcs(ctx, A) == 1 and gsutil == []                     # nothing fetched twice
    assert local_root(ctx, B) != legacy                                 # another prefix never joins it
    ctx.store.upsert_video("y", source="gcs", uri=f"{B}/y.mp4", path=str((legacy / "y.mp4").resolve()))
    assert local_root(ctx, A) != legacy                                 # already shared: left behind
