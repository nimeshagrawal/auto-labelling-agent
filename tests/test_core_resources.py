"""Shared-machine guards: GPU1 only, capped CPU pools, RAM headroom and the STOP file. No GPU is touched."""
from __future__ import annotations

import os

import pytest

from autolabel import resources

ENV = ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
       "TOKENIZERS_PARALLELISM", "AUTOLABEL_IN_CONTAINER")


@pytest.fixture
def clean_env(monkeypatch):
    """Unset the variables pin_process writes; monkeypatch restores the originals afterwards."""
    for k in ENV:
        monkeypatch.setenv(k, "x")   # records the original value (or its absence) for teardown
        monkeypatch.delenv(k)
    return monkeypatch


def test_runtime_config_limits(ctx):
    r, n = ctx.cfg["resources"], ctx.cfg["network"]
    assert (r["gpu"], r["cpu_workers"], r["ffmpeg_threads"]) == (1, 8, 2)
    assert (n["max_workers"], n["rate_limit"], n["max_gb_per_run"]) == (2, "500K", 2.0)


def test_cpu_workers_capped(ctx):
    assert resources.cpu_workers(ctx.cfg, 64) == 8
    assert resources.cpu_workers(ctx.cfg, 3) == 3
    assert resources.cpu_workers(ctx.cfg) == 8
    assert resources.cpu_workers({"resources": {"cpu_workers": 0}}, 4) == 1      # never zero workers


def test_cpu_pool_never_exceeds_the_cap(ctx):
    with resources.cpu_pool(ctx.cfg, 100) as pool:
        assert pool._max_workers == 8
        assert sorted(pool.map(lambda x: x * x, range(5))) == [0, 1, 4, 9, 16]


def test_stop_file(ctx):
    ctx.check_stop()
    resources.request_stop(ctx.paths)
    assert resources.stop_requested(ctx.paths) and ctx.paths.stop_file.exists()
    with pytest.raises(resources.Stopped, match="STOP"):
        ctx.check_stop()
    resources.clear_stop(ctx.paths)
    resources.clear_stop(ctx.paths)                                               # idempotent
    ctx.check_stop()


def test_pin_process_exposes_only_gpu1(ctx, clean_env):
    resources.pin_process(ctx.cfg)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    assert os.environ["OMP_NUM_THREADS"] == str(ctx.cfg["resources"]["torch_threads"])
    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"


def test_pin_process_inside_a_container_keeps_the_docker_mapping(ctx, clean_env):
    clean_env.setenv("AUTOLABEL_IN_CONTAINER", "1")   # docker already maps GPU1 to cuda:0
    resources.pin_process(ctx.cfg)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_require_ram(ctx):
    assert resources.require_ram(ctx.cfg, need_gb=0) >= 0
    with pytest.raises(resources.ResourceError, match="RAM"):
        resources.require_ram(ctx.cfg, need_gb=10**6)


def test_require_gpu_free_only_checks_gpu1(ctx, monkeypatch):
    seen = []

    def fake_status(i):   # no nvidia-smi call
        seen.append(i)
        return {"index": i, "used_mb": 40000, "total_mb": 46068, "free_mb": 6068, "util": 0, "processes": []}

    monkeypatch.setattr(resources, "gpu_status", fake_status)
    assert resources.require_gpu_free(ctx.cfg, 4000)["free_mb"] == 6068
    with pytest.raises(resources.ResourceError, match="models down"):
        resources.require_gpu_free(ctx.cfg, 26 * 1024)
    assert seen == [1, 1]


def test_ultralytics_device_is_the_physical_gpu(monkeypatch):
    """Ultralytics writes its device argument into CUDA_VISIBLE_DEVICES: a pinned process must pass the physical id
    (2026-11-13: device=0 under CUDA_VISIBLE_DEVICES=1 trained on GPU0)."""
    import autolabel.resources as res
    cfg = {"resources": {"gpu": 1}}
    monkeypatch.setattr(res, "in_container", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert res.ultralytics_device(cfg) == "1"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert res.ultralytics_device(cfg) == "1"
    monkeypatch.setattr(res, "in_container", lambda: True)
    assert res.ultralytics_device(cfg) == "0"
