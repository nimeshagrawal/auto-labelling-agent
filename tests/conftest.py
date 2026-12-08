"""Shared fixtures: an isolated data dir per test, fake media, and a fake model client (no GPU, no network)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _no_real_docker(monkeypatch):
    """Tests never start real containers on the shared GPU host: a `docker` command no test faked fails loudly.
    Why: a test that called label_run without a fake executor started mm-Grounding-DINO on GPU1 on every run.
    Tests that simulate docker (FakeHost) replace subprocess.run themselves, after this guard."""
    import subprocess

    real = subprocess.run

    def guard(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == "docker":
            raise RuntimeError(f"a test tried to run a real docker command: {' '.join(map(str, cmd[:5]))}")
        return real(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", guard)
    monkeypatch.delenv("AUTOLABEL_GPU", raising=False)   # the shipped runtime.yaml GPU, whatever the shell exports


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / "data"))
    from autolabel.context import Ctx
    from autolabel.models.client import reset_clients

    reset_clients()
    return Ctx.load("shaving_face")


def make_media(ctx, video_id: str, n_windows: int, channel: str = "ch0", duration: float | None = None) -> str:
    """Tiny fake frames (4 fps) + one placeholder clip per window, registered in the store."""
    from PIL import Image

    fd = ctx.frames_dir(video_id)
    fd.mkdir(parents=True, exist_ok=True)
    n = int(n_windows * ctx.window_s * ctx.fps)
    for k in range(1, n + 1):
        Image.new("RGB", (32, 18), (k % 255, 0, 0)).save(fd / f"{k:06d}.jpg")
    (fd / ".done").touch()
    cd = ctx.clips_dir(video_id)
    cd.mkdir(parents=True, exist_ok=True)
    for i in range(n_windows):
        (cd / f"{i:05d}.mp4").write_bytes(b"")
    (cd / ".done").touch()
    ctx.store.upsert_video(video_id, source="test", title=video_id, channel_id=channel,
                           duration=duration or n_windows * ctx.window_s, path=str(fd))
    return video_id


@pytest.fixture
def media(ctx):
    return lambda vid, n, channel="ch0": make_media(ctx, vid, n, channel)


class FakeClient:
    """Deterministic stand-in for any library model: score = fn(video_id, window_id)."""

    def __init__(self, model_id: str, fn, label_fn=None):
        from autolabel.models.registry import ModelEntry

        self.entry = ModelEntry(id=model_id, kind="inprocess", adapter="fake", version="test",
                                tasks=["zero_shot_windows", "classify_windows", "detect_boxes", "embed_windows"],
                                roles=["prefilter", "classifier", "crops"], label_types=["temporal_segment"])
        self.fn, self.label_fn, self.calls = fn, label_fn, 0

    def infer(self, req):
        from autolabel.models.contract import InferResponse, WindowResult

        self.calls += 1
        res = []
        for (t0, t1), wid in zip(req.windows, req.window_ids or range(len(req.windows))):
            lab = self.label_fn(req.video_id, wid) if self.label_fn else None
            attrs = {"crop": [0, 0, 16]} if req.task == "detect_boxes" else {}
            res.append(WindowResult(t0=t0, t1=t1, score=self.fn(req.video_id, wid), label=lab, attributes=attrs))
        return InferResponse(model_id=self.entry.id, version="test", task=req.task, results=res, timing_s=0.01 * len(res),
                             n_items=len(res))


@pytest.fixture
def fake_client():
    return FakeClient
