"""External trainer: hands the generated config to The external training framework.

The framework is not known yet, so the engine only promises the config (train_config.yaml + data files) and
runs `training.external.command` from configs/runtime.yaml. Placeholders {config}, {manifest} and {out_dir}
are substituted per argument after shlex splitting (no shell, so paths with spaces stay one argument).
An empty command is a dry run that says what to set.

The child runs on this machine's shared GPUs, so it only sees GPU1 (CUDA_VISIBLE_DEVICES) with capped BLAS
threads. When the STOP file appears its whole process group is killed and resources.Stopped is raised, like any
other long step (the agent then marks the step stopped instead of done). A failed run returns status 'failed'.
"""
from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

from autolabel import resources
from autolabel.training.base import Trainer

DRY_RUN_MESSAGE = ("set training.external.command in configs/runtime.yaml to the external training framework's entry point "
                   "({config} is replaced by the generated train_config.yaml path)")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def child_env(cfg: dict) -> dict:
    """Environment for the training process: GPU1 only, capped threads (the parent's env is left untouched)."""
    env = dict(os.environ)
    r = cfg["resources"]
    if not resources.in_container():
        env["CUDA_VISIBLE_DEVICES"] = str(r["gpu"])
    for k in THREAD_VARS:
        env.setdefault(k, str(r["torch_threads"]))
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env["PYTHONUNBUFFERED"] = "1"   # so train.log fills while it runs
    return env


def build_command(template: str, subs: dict[str, str]) -> list[str]:
    argv = []
    for tok in shlex.split(template):
        for k, v in subs.items():
            tok = tok.replace("{" + k + "}", v)
        argv.append(tok)
    return argv


def _kill_group(proc: subprocess.Popen, grace_s: float = 30.0) -> None:
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, None)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


class ExternalTrainer(Trainer):
    name = "external"
    poll_s = 2.0   # how often the STOP file is checked while the framework runs

    def train(self, ctx, manifest_path, config_path) -> dict:
        config_path = Path(config_path).absolute()
        ext = (ctx.cfg.get("training") or {}).get("external") or {}
        template = (ext.get("command") or "").strip()
        if not template:
            return {"status": "dry_run", "config": str(config_path), "message": DRY_RUN_MESSAGE}
        ctx.check_stop()   # never start a GPU job while STOP is set
        out_dir = config_path.parent
        argv = build_command(template, {"config": str(config_path), "out_dir": str(out_dir),
                                        "manifest": str(Path(manifest_path).absolute()) if manifest_path else ""})
        log = out_dir / "train.log"
        res = {"config": str(config_path), "command": argv, "log": str(log)}
        t0 = time.time()
        with open(log, "w") as f:
            f.write(f"# {shlex.join(argv)}\n")
            f.flush()
            try:
                proc = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=child_env(ctx.cfg),
                                        start_new_session=True)
            except OSError as e:   # executable missing / not runnable
                f.write(f"{type(e).__name__}: {e}\n")
                res.update(status="failed", returncode=None, message=str(e), duration_s=0.0)
                self._log(ctx, res)
                return res
            try:
                rc = self._wait(ctx, proc)
            except resources.Stopped:
                res.update(status="stopped", returncode=None, duration_s=round(time.time() - t0, 3))
                self._log(ctx, res)
                raise
        res.update(status="done" if rc == 0 else "failed", returncode=rc, duration_s=round(time.time() - t0, 3))
        self._log(ctx, res)
        return res

    def _wait(self, ctx, proc: subprocess.Popen) -> int:
        """Exit code; kills the process group and raises resources.Stopped when the STOP file appears."""
        try:
            while True:
                try:
                    return proc.wait(timeout=self.poll_s)
                except subprocess.TimeoutExpired:
                    ctx.check_stop()
        except BaseException:   # STOP, Ctrl-C, ...: never leave the framework running on the GPU
            _kill_group(proc)
            raise

    def _log(self, ctx, res: dict) -> None:
        ctx.store.log(ctx.concept, "train", {"trainer": self.name, **{k: res.get(k) for k in
                                                                       ("status", "returncode", "config", "log")}})
