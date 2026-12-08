"""Regression tests (spec, config, ModelManager, VLM and dual-encoder adapters): snake_case look-alike and
attribute names, spec_path vs a same-named directory, an absolute runtime path for containers, STOP inside the
ModelManager's waits, the 4 fps rule in VLM images mode, and a geometry-keyed embedding cache. No GPU, no docker."""
from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from autolabel.config import CONCEPTS_DIR, DEFAULT_RUNTIME, load_runtime
from autolabel.models import manager as mm
from autolabel.models.adapters import dual_encoder as de
from autolabel.models.adapters import vlm
from autolabel.models.contract import InferRequest
from autolabel.models.manager import ModelManager
from autolabel.models.registry import ModelEntry
from autolabel.resources import Stopped, clear_stop, request_stop
from autolabel.spec import ConceptSpec, load_spec, spec_path


def make(**over) -> ConceptSpec:
    return ConceptSpec.model_validate({**yaml.safe_load((CONCEPTS_DIR / "shaving_face.yaml").read_text()), **over})


# ---- [4] spec names ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["beard trimmer", "Beard_Trimmer", "beard-trimmer", "1trimmer"])
def test_hard_negative_names_must_be_snake_case(name):
    with pytest.raises(ValidationError, match="snake_case"):
        make(hard_negatives={name: "trimming a beard with clippers"})


def test_other_is_never_a_label():
    with pytest.raises(ValidationError, match="other"):
        make(hard_negatives={"other": "anything else"})
    with pytest.raises(ValidationError, match="other"):
        make(positive_label="other")


@pytest.mark.parametrize("attrs", [{"Tool": ["razor"]}, {"tool kind": ["razor"]}, {"tool": ["safety razor"]},
                                   {"tool": ["Razor"]}, {"tool": ["razor", "electric-shaver"]}])
def test_attribute_names_and_values_must_be_snake_case(attrs):
    with pytest.raises(ValidationError, match="snake_case"):
        make(attributes=attrs)


def test_valid_names_still_match_the_vlm_answer():
    s = make(hard_negatives={"beard_trimmer": "trimming a beard"}, attributes={"blades": ["3_blade", "single"]})
    assert s.parse_vlm_answer("no; beard trimmer; 3 blade") == (False, "beard_trimmer", {"blades": "3_blade"})


# ---- [8] spec_path --------------------------------------------------------------------------------------------------
def test_spec_path_ignores_a_same_named_directory_in_the_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shaving_face").mkdir()
    assert spec_path("shaving_face") == CONCEPTS_DIR / "shaving_face.yaml"
    assert load_spec("shaving_face").concept == "shaving_face"
    shutil.copy(CONCEPTS_DIR / "shaving_face.yaml", tmp_path / "my_spec")   # any existing file is used as given
    assert spec_path("my_spec") == Path("my_spec") and load_spec("my_spec").concept == "shaving_face"


# ---- [6] runtime path forwarded to containers ------------------------------------------------------------------------
def test_relative_runtime_path_is_absolute_against_the_cwd_for_containers(ctx, tmp_path, monkeypatch):
    conf = tmp_path / "conf"
    conf.mkdir()
    shutil.copy(DEFAULT_RUNTIME, conf / "runtime.yaml")
    want = (conf / "runtime.yaml").resolve()
    monkeypatch.chdir(tmp_path)
    cfg = load_runtime("conf/runtime.yaml")
    assert Path(cfg["_path"]).is_absolute() and Path(cfg["_path"]).resolve() == want
    monkeypatch.setenv("AUTOLABEL_RUNTIME", "conf/runtime.yaml")
    assert Path(load_runtime()["_path"]).resolve() == want
    monkeypatch.chdir("/")   # ModelManager runs later, from anywhere: containers still get the file that was read
    m = ModelManager(SimpleNamespace(cfg=cfg, registry=ctx.registry, paths=ctx.paths))
    assert Path(m._env()["AUTOLABEL_RUNTIME"]).resolve() == want


# ---- [7] STOP inside ModelManager's waits -------------------------------------------------------------------------------
def _ps(running: str = "siglip\n"):
    return lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, running, "")


def test_health_wait_ends_at_the_stop_file(ctx, monkeypatch):
    m = ModelManager(ctx, poll_s=0.01)
    m.health_timeout_s = 3.0   # before the fix: ModelStartError after the timeout instead of Stopped
    probes = []

    def health(entry):
        probes.append(entry.id)
        if len(probes) == 3:
            request_stop(ctx.paths)   # `autolabel stop` while the container is still loading
        return False

    monkeypatch.setattr(mm, "health", health)
    monkeypatch.setattr(mm.subprocess, "run", _ps())
    t0 = time.time()
    with pytest.raises(Stopped):
        m._wait_healthy([ctx.registry["siglip-so400m"]])
    assert time.time() - t0 < 2.0 and len(probes) == 3


def test_gpu_release_wait_ends_at_the_stop_file(ctx, monkeypatch):
    m = ModelManager(ctx, poll_s=0.01, release_wait_s=3.0)
    polls = []

    def gpu(i):   # memory keeps being released, never enough
        polls.append(i)
        if len(polls) == 3:
            request_stop(ctx.paths)
        return {"index": i, "free_mb": 1000 + 10 * len(polls), "total_mb": 46068, "used_mb": 0, "processes": []}

    monkeypatch.setattr(mm, "gpu_status", gpu)
    t0 = time.time()
    with pytest.raises(Stopped):
        m._wait_gpu_free(10 ** 9)
    assert time.time() - t0 < 2.0 and len(polls) == 3


def test_up_starts_nothing_once_stop_is_requested(ctx, monkeypatch):
    calls = []
    monkeypatch.setattr(mm, "health", lambda e: False)
    monkeypatch.setattr(mm.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or _ps("")(cmd))
    request_stop(ctx.paths)
    with pytest.raises(Stopped):
        ModelManager(ctx, poll_s=0).up(["siglip-so400m"])
    assert calls == []
    clear_stop(ctx.paths)


# ---- [5] VLM images mode keeps >= 4 fps ----------------------------------------------------------------------------
class FakeOpenAI:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def __call__(self, **kw):
        return self

    async def _create(self, **kw):
        self.calls.append(kw)
        msg = SimpleNamespace(content="yes; shaving_face; none")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, logprobs=None)], usage=None)

    async def close(self):
        pass


def _images(ctx, tmp_path, monkeypatch, n_frames: int, n_files: int, windows: list):
    fd = ctx.frames_dir("v1")
    fd.mkdir(parents=True, exist_ok=True)
    for k in range(1, n_files + 1):
        (fd / f"{k:06d}.jpg").write_bytes(b"jpg")
    fake = FakeOpenAI()
    monkeypatch.setattr(vlm, "AsyncOpenAI", fake)
    e = ModelEntry(id="internvl3.5-8b", kind="openai_vlm", adapter="vlm", version="test", tasks=["classify_windows"],
                   roles=["classifier"], label_types=["temporal_segment"], endpoint="http://localhost:8022/v1",
                   params={"served_name": "internvl", "mode": "images", "n_frames": n_frames,
                           "media_root": str(tmp_path), "retry_wait_s": 0})
    req = InferRequest(task="classify_windows", video_id="v1", frames_dir=str(fd), fps=4, windows=windows,
                       window_ids=list(range(len(windows))), params={"prompt": "PROMPT", "vocab": ctx.vlm_vocab()})
    return vlm.VLMAdapter(e, ctx.cfg, ctx.paths, ctx.registry), req, fake


def test_images_mode_refuses_an_n_frames_that_samples_below_4_fps(ctx, tmp_path, monkeypatch):
    a, req, fake = _images(ctx, tmp_path, monkeypatch, n_frames=16, n_files=32, windows=[(0.0, 8.0)])
    with pytest.raises(ValueError, match=r"2 fps < 4.*n_frames >= 32"):   # 8 s window, 16 frames = 2 fps
        a.infer(req)
    assert fake.calls == []
    for n in (32, 0):   # enough frames, or 0 = every frame
        a, req, fake = _images(ctx, tmp_path, monkeypatch, n_frames=n, n_files=32, windows=[(0.0, 8.0)])
        r = a.infer(req).results[0]
        assert r.score == 1.0 and len(fake.calls) == 1
        assert sum(x["type"] == "image_url" for x in fake.calls[0]["messages"][0]["content"]) == 32


def test_images_mode_sparse_window_is_an_err_not_a_guess(ctx, tmp_path, monkeypatch):
    # 26 frames at 4 fps: window 0 has its 16 frames, window 1 only 10 (2.5 fps)
    a, req, fake = _images(ctx, tmp_path, monkeypatch, n_frames=16, n_files=26, windows=[(0.0, 4.0), (4.0, 8.0)])
    ok, sparse = a.infer(req).results
    assert ok.score == 1.0 and ok.label == "shaving_face"
    assert sparse.score is None and sparse.text.startswith("ERR") and "2.5 fps (< 4)" in sparse.text
    assert len(fake.calls) == 1


# ---- dual-encoder embedding cache keyed by geometry -------------------------------------------------------------------
def _dual(ctx, entry: ModelEntry, encoded: list):
    a = object.__new__(de.DualEncoderAdapter)   # no torch / GPU: only the cache logic runs
    a.entry = entry
    a.emb_dir = de.emb_dir(ctx.paths.emb, entry)
    a.emb_dir.mkdir(parents=True, exist_ok=True)
    a.legacy_dir = de.legacy_emb_dir(ctx.paths.emb, entry)
    a._encode_files = lambda files: encoded.append(len(files)) or np.ones((len(files), 4), dtype=np.float16)
    return a


def test_embedding_cache_path_includes_family_and_resolution(ctx, media):
    media("v1", 2)   # 32 frames
    frames = str(ctx.frames_dir("v1"))
    shipped = ctx.registry["siglip-so400m"]
    legacy = ctx.paths.emb / "siglip-so400m" / "v1.npy"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    np.save(legacy, np.zeros((32, 4), dtype=np.float16))

    encoded: list = []
    E, path = _dual(ctx, shipped, encoded).frame_embeddings("v1", frames)
    assert path == legacy and encoded == [] and not E.any()   # shipped geometry: the old file is still valid

    hi = dataclasses.replace(shipped, params={**shipped.params, "resolution": 512})
    assert de.emb_dir(ctx.paths.emb, hi) == ctx.paths.emb / "siglip-so400m" / "siglip-r512"
    assert de.legacy_emb_dir(ctx.paths.emb, hi) is None
    E, path = _dual(ctx, hi, encoded).frame_embeddings("v1", frames)
    assert encoded == [32] and E.all() and path == ctx.paths.emb / "siglip-so400m" / "siglip-r512" / "v1.npy"
    assert path.is_file() and not legacy.samefile(path)

    np.save(legacy, np.zeros((7, 4), dtype=np.float16))   # frames re-extracted since: length mismatch
    E, path = _dual(ctx, shipped, encoded).frame_embeddings("v1", frames)
    assert encoded == [32, 32] and path == ctx.paths.emb / "siglip-so400m" / "siglip-r384" / "v1.npy"
    assert os.path.exists(path)
