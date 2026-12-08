"""External trainer: dry run until training.external.command is set, then a real subprocess (no shell)."""
from __future__ import annotations

import os
import shlex
import sys
import threading
import time

import pytest

from autolabel.resources import Stopped, clear_stop, request_stop
from autolabel.training import ExternalTrainer, run_training

C = "shaving_face"
PY = shlex.quote(sys.executable)


@pytest.fixture
def config(tmp_path):
    out = tmp_path / "run dir"          # a space in the path: substitution must keep it one argument
    out.mkdir()
    path = out / "train_config.yaml"
    path.write_text("trainer: external\n")
    return path


def set_command(ctx, command: str) -> None:
    ctx.cfg["training"]["external"]["command"] = command


def test_dry_run_without_command(ctx, config):
    set_command(ctx, "")
    res = ExternalTrainer().train(ctx, None, config)
    assert res["status"] == "dry_run" and res["config"] == str(config.absolute())
    assert "training.external.command" in res["message"] and "configs/runtime.yaml" in res["message"]
    assert not (config.parent / "train.log").exists()


def test_dry_run_through_run_training(ctx, media):
    media("seed1", 2, "c1")
    ctx.store.add_gt(C, "seed1", [{"t0": 0, "t1": 4, "label": C}], "ann", "gt", [(0, 8)])
    ctx.store.set_splits(C, {"seed1": "seed"})
    from autolabel.datasets.build import build_dataset

    build_dataset(ctx)
    set_command(ctx, "")
    res = run_training(ctx, "external")
    assert res["status"] == "dry_run" and res["trainer"] == "external"
    assert res["config"].endswith("train_config.yaml") and (ctx.paths.models / C / "runs").is_dir()


def test_real_command_gets_config_path_and_gpu1_only(ctx, config):
    # the style used in runtime.yaml: a quoted -c program, then {config}
    set_command(ctx, f"{PY} -c 'import os, sys; print(\"cfg=\" + sys.argv[1]); "
                     f"print(\"gpu=\" + os.environ[\"CUDA_VISIBLE_DEVICES\"])' {{config}}")
    res = ExternalTrainer().train(ctx, None, config)
    assert (res["status"], res["returncode"]) == ("done", 0)
    log = (config.parent / "train.log").read_text()
    assert f"cfg={config.absolute()}\n" in log and f"gpu={ctx.cfg['resources']['gpu']}\n" in log
    assert res["log"] == str(config.parent / "train.log") and res["command"][-1] == str(config.absolute())
    assert ctx.store.events(C, "train")[-1]["payload"]["status"] == "done"


def test_failing_and_missing_commands(ctx, config):
    set_command(ctx, f"{PY} -c 'import sys; print(\"boom\"); sys.exit(3)'")
    res = ExternalTrainer().train(ctx, None, config)
    assert (res["status"], res["returncode"]) == ("failed", 3) and "boom" in (config.parent / "train.log").read_text()
    set_command(ctx, "/nonexistent/bin/external-train --config {config}")
    res = ExternalTrainer().train(ctx, None, config)
    assert res["status"] == "failed" and res["returncode"] is None and "message" in res


def test_stop_file_kills_the_run_and_raises_stopped(ctx, config):
    pid_file = config.parent / "child.pid"
    set_command(ctx, f"{PY} -c 'import os, sys, time; open(sys.argv[1], \"w\").write(str(os.getpid())); "
                     f"time.sleep(60)' {{out_dir}}/child.pid")
    trainer = ExternalTrainer()
    trainer.poll_s = 0.05
    timer = threading.Timer(0.5, request_stop, args=(ctx.paths,))
    t = time.time()
    timer.start()
    try:
        with pytest.raises(Stopped):
            trainer.train(ctx, None, config)
    finally:
        timer.cancel()
        clear_stop(ctx.paths)
    assert time.time() - t < 30
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):      # the child (its whole process group) is gone
        os.kill(pid, 0)
    assert ctx.store.events(C, "train")[-1]["payload"]["status"] == "stopped"


def test_stop_file_present_means_no_launch(ctx, config):
    set_command(ctx, f"{PY} -c 'print(1)'")
    request_stop(ctx.paths)
    try:
        with pytest.raises(Stopped):
            ExternalTrainer().train(ctx, None, config)
    finally:
        clear_stop(ctx.paths)
    assert not (config.parent / "train.log").exists()
