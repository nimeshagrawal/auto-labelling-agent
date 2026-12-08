#!/usr/bin/env python3
"""One command from a prompt to labelled clips. All settings: pipeline.yaml (GPUs, model weights, docker images).

    python3 run_pipeline.py "find 40 videos of dosing: a person squeezing a bottle of dish soap onto a sponge. \
Not: pressing a pump dispenser, spraying from a trigger sprayer"
    python3 run_pipeline.py --resume outputs/runs/<run>    # finish a run (e.g. after adding YouTube cookies)
    python3 run_pipeline.py --stop-models                  # stop the model containers

What it does (host side: only python3 and docker are needed):
  1. builds the pipeline image (first run only, ~1 min) and starts the model containers of pipeline.yaml `models`
     that the run uses, each on its own GPU, then waits until they answer;
  2. runs the pipeline in that image (python -m pipeline): search + screening + your review, download, labelling;
  3. stops the model containers (stop_models_when_done).
Results: <output_dir>/<run>/ (README.md in pipeline/ lists the files).
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCKERFILE = ROOT / "docker" / "pipeline.Dockerfile"
HEALTH_TIMEOUT_S = 1800   # Reviso needs ~5-6 min, Qwen3-VL ~3 min; a cold disk can take much longer


def say(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def expand(v):
    if isinstance(v, str):
        return os.path.expandvars(v)
    if isinstance(v, list):
        return [expand(x) for x in v]
    if isinstance(v, dict):
        return {k: expand(x) for k, x in v.items()}
    return v


# ---- pipeline image ------------------------------------------------------------------------------------------
def image_tag(cfg: dict) -> str:
    """The tag changes whenever the Dockerfile or requirements.txt change, so a stale image is never used."""
    h = hashlib.sha256(DOCKERFILE.read_bytes() + (ROOT / "requirements.txt").read_bytes()).hexdigest()[:10]
    return f"{cfg['docker']['pipeline_image']}:{h}"


def ensure_image(tag: str) -> None:
    if sh(["docker", "image", "inspect", tag]).returncode == 0:
        return
    say(f"building {tag} (first run only) ...")
    with tempfile.TemporaryDirectory() as ctx:   # only requirements.txt: never send outputs/ (videos) to docker
        shutil.copy(ROOT / "requirements.txt", ctx)
        r = subprocess.run(["docker", "build", "-q", "-f", str(DOCKERFILE), "-t", tag, ctx])
    if r.returncode:
        sys.exit("docker build failed (see above)")


def load_config(path: Path) -> dict:
    """pipeline.yaml -> dict. Uses PyYAML when the host has it, else the YAML parser inside the pipeline image."""
    os.environ.setdefault("USER", getpass.getuser())   # ${USER} in container names, also under cron / sudo -u
    try:
        import yaml
        return expand(yaml.safe_load(path.read_text()))
    except ImportError:
        pass
    m = re.search(r"pipeline_image:\s*(\S+)", path.read_text())
    tag = image_tag({"docker": {"pipeline_image": m.group(1) if m else "autolabel-pipeline"}})
    ensure_image(tag)
    r = subprocess.run(["docker", "run", "--rm", "-i", tag, "python", "-c",
                        "import sys, json, yaml; print(json.dumps(yaml.safe_load(sys.stdin)))"],
                       input=path.read_text(), text=True, capture_output=True)
    if r.returncode:
        sys.exit(f"cannot read {path}: {r.stderr.strip()}")
    return expand(json.loads(r.stdout))


# ---- model containers ----------------------------------------------------------------------------------------
def container(cfg: dict, name: str) -> str:
    return f"{cfg['docker']['name_prefix']}-{name}"


def state(cname: str) -> str:
    r = sh(["docker", "inspect", "-f", "{{.State.Status}}", cname])
    return r.stdout.strip() if r.returncode == 0 else ""


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 -- not up yet
        return False


def gpu_free(gpu: int, util: float = 0.85) -> tuple[bool, str]:
    """True when the GPU has room for vLLM's share (util * total memory), even if other processes use it too."""
    if not shutil.which("nvidia-smi"):
        return True, "nvidia-smi not found: not checked"
    r = sh(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"])
    if r.returncode:
        return False, r.stderr.strip() or r.stdout.strip()
    used, total = (int(x) for x in r.stdout.split(","))
    need = int(util * total)
    return total - used >= need, f"{used} of {total} MiB in use, {total - used} MiB free, needs {need} MiB"


def weights_mount(path: str) -> str:
    """A Hugging Face snapshot holds symlinks to ../../blobs: mount the whole models--org--name directory."""
    p = Path(path)
    return str(p.parents[1]) if p.parent.name == "snapshots" else str(p)


def is_repo_id(weights: str) -> bool:
    """`org/name` that is not a directory on this machine: a Hugging Face repo id."""
    return not Path(weights).exists() and re.fullmatch(r"[\w.-]+/[\w.-]+", weights) is not None


def hf_home(cfg: dict) -> Path:
    return Path(cfg.get("hf_home") or os.environ.get("HF_HOME") or "~/.cache/huggingface").expanduser().resolve()


def resolve_weights(cfg: dict, weights: str) -> str:
    """A Hugging Face repo id already in the cache `hf_home` -> its snapshot directory (refs/main, else the newest
    snapshot), so vLLM loads it from disk without any hub lookup. Anything else is returned unchanged."""
    if not is_repo_id(weights):
        return weights
    repo = hf_home(cfg) / "hub" / ("models--" + weights.replace("/", "--"))
    ref = repo / "refs" / "main"
    if ref.is_file() and (repo / "snapshots" / ref.read_text().strip()).is_dir():
        return str(repo / "snapshots" / ref.read_text().strip())
    snaps = sorted((repo / "snapshots").glob("*/"), key=lambda d: d.stat().st_mtime) if (repo / "snapshots").is_dir() else []
    return str(snaps[-1]) if snaps else weights


def weights_args(cfg: dict, weights: str) -> list[str]:
    """docker run options that make `weights` (after resolve_weights) readable in the container.
    A local directory is mounted read-only, offline. A Hugging Face repo id not yet cached is downloaded by vLLM
    into `hf_home` (pipeline.yaml, else $HF_HOME, else ~/.cache/huggingface) on the first start."""
    if not is_repo_id(weights):
        mount = weights_mount(weights)
        return ["-v", f"{mount}:{mount}:ro", "-e", "HF_HUB_OFFLINE=1"]
    hf = hf_home(cfg)
    hf.mkdir(parents=True, exist_ok=True)
    args = ["-v", f"{hf}:/hf", "-e", "HF_HOME=/hf", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    return args + (["-e", f"HF_TOKEN={os.environ['HF_TOKEN']}"] if os.environ.get("HF_TOKEN") else [])


def start_model(cfg: dict, name: str) -> None:
    m, cname = cfg["models"][name], container(cfg, name)
    st = state(cname)
    if st == "running":
        say(f"{name}: reusing running container {cname} (127.0.0.1:{m['port']})")
        return
    if st:   # exited / created: our own leftover, replace it
        sh(["docker", "rm", "-f", cname])
    if not Path(m["weights"]).exists() and not is_repo_id(m["weights"]):
        sys.exit(f"{name}: weights not found: {m['weights']} (set models.{name}.weights in pipeline.yaml: "
                 "a model directory or a Hugging Face repo id)")
    ok, why = gpu_free(m["gpu"], float(m.get("gpu_memory_utilization", 0.85)))
    if not ok:
        sys.exit(f"{name}: GPU {m['gpu']} lacks memory ({why}); pick another GPU or lower gpu_memory_utilization in pipeline.yaml (models.{name})")
    weights = resolve_weights(cfg, m["weights"])
    cmd = ["docker", "run", "-d", "--name", cname, "--gpus", f"device={m['gpu']}", "--ipc", "host",
           "-p", f"127.0.0.1:{m['port']}:8000", *weights_args(cfg, weights),
           "-e", "VLLM_NO_USAGE_STATS=1", "-e", "DO_NOT_TRACK=1"]
    args = ["--model", weights, "--served-model-name", name,
            "--gpu-memory-utilization", str(m.get("gpu_memory_utilization", 0.85))]
    if m.get("chat_template"):
        tpl = (ROOT / m["chat_template"]).resolve()
        cmd += ["-v", f"{tpl}:/templates/{tpl.name}:ro"]
        args += ["--chat-template", f"/templates/{tpl.name}"]
    r = sh(cmd + [m["image"]] + args + [str(a) for a in m.get("args", [])])
    if r.returncode:
        sys.exit(f"{name}: docker run failed: {r.stderr.strip()}")
    say(f"{name}: started {cname} on GPU {m['gpu']} (127.0.0.1:{m['port']}), loading {weights}")


def wait_models(cfg: dict, names: list[str]) -> None:
    t0, left = time.time(), list(names)
    while left:
        for name in list(left):
            if healthy(cfg["models"][name]["port"]):
                say(f"{name}: ready after {time.time() - t0:.0f} s")
                left.remove(name)
            elif state(container(cfg, name)) != "running":
                logs = sh(["docker", "logs", "--tail", "25", container(cfg, name)])
                sys.exit(f"{name}: container stopped while loading:\n{logs.stdout}{logs.stderr}")
        if left and time.time() - t0 > HEALTH_TIMEOUT_S:
            sys.exit(f"not ready after {HEALTH_TIMEOUT_S} s: {left} (docker logs {container(cfg, left[0])})")
        if left:
            time.sleep(10)


def stop_models(cfg: dict, names: list[str]) -> None:
    for name in names:
        if state(container(cfg, name)):
            sh(["docker", "rm", "-f", container(cfg, name)])
            say(f"{name}: stopped {container(cfg, name)}")


# ---- run -----------------------------------------------------------------------------------------------------
def endpoints(cfg: dict) -> dict:
    """{job: {"url", "model"}} for the pipeline container (it shares the host network)."""
    out = {}
    for job, name in cfg["use"].items():
        if name not in cfg["models"]:
            sys.exit(f"use.{job}: {name!r} is not in models (pipeline.yaml)")
        out[job] = {"url": f"http://127.0.0.1:{cfg['models'][name]['port']}/v1", "model": name}
    return out


def slug(text: str) -> str:
    m = re.search(r"videos? of\s+(.+)", text, re.I)
    words = re.findall(r"[a-z0-9]+", (m.group(1) if m else text).lower())[:4]
    return "_".join(words) or "run"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="*", help='e.g. "find 40 videos of <action>: <definition>. Not: <look-alikes>"')
    ap.add_argument("--resume", metavar="RUN_DIR", help="continue an earlier run (skips finished steps)")
    ap.add_argument("--yes", action="store_true", help="approve the video list without asking")
    ap.add_argument("--config", default=str(ROOT / "pipeline.yaml"))
    ap.add_argument("--stop-models", action="store_true", help="stop the model containers and exit")
    a = ap.parse_args()

    cfg = load_config(Path(a.config))
    if a.stop_models:
        stop_models(cfg, list(cfg["models"]))
        return
    prompt = " ".join(a.prompt).strip()
    if not prompt and not a.resume:
        ap.error("give a prompt, or --resume <run dir>")

    out_root = (ROOT / cfg["output_dir"]).resolve()
    if a.resume:
        run_dir = Path(a.resume).resolve()
        if not (run_dir / "plan.json").exists():
            sys.exit(f"{run_dir}/plan.json not found: not a finished search (start again with a prompt)")
    else:
        run_dir = out_root / f"{datetime.now():%Y%m%d-%H%M%S}_{slug(prompt)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    tag = image_tag(cfg)
    ensure_image(tag)
    names = sorted(set(cfg["use"].values()))
    if a.resume and (run_dir / "videos.csv").exists():   # search already done: only the labeller is needed
        names = [cfg["use"]["labeller"]]
    for name in names:
        start_model(cfg, name)
    wait_models(cfg, names)

    dl = cfg["download"]
    cookies = str(Path(dl["cookies"]).expanduser().resolve()) if dl.get("cookies") else ""
    if cookies and not Path(cookies).is_file():
        sys.exit(f"download.cookies: {cookies} not found")
    job = {**cfg, "endpoints": endpoints(cfg), "download": {**dl, "cookies": cookies}}
    cmd = ["docker", "run", "--rm", "--network", "host", "--user", f"{os.getuid()}:{os.getgid()}",
           "-e", "HOME=/tmp", "-e", "XDG_CACHE_HOME=/tmp/.cache", "-e", "PYTHONPATH=/app",
           "-e", "PIPELINE_CONFIG=" + json.dumps(job), "-v", f"{ROOT}:/app:ro", "-w", "/app",
           "-v", f"{run_dir}:{run_dir}"]
    if cookies:
        cmd += ["-v", f"{cookies}:{cookies}:ro"]
    if sys.stdin.isatty():
        cmd += ["-it"]
    cmd += [tag, "python", "-m", "pipeline", "--run-dir", str(run_dir)]
    cmd += ["--yes"] if a.yes or not cfg["search"].get("review", True) or not sys.stdin.isatty() else []
    cmd += ["--prompt", prompt] if prompt and not a.resume else []
    code = 1
    try:
        code = subprocess.run(cmd).returncode
    finally:
        if cfg.get("stop_models_when_done", True):
            stop_models(cfg, names)
        else:
            say(f"models left running: {', '.join(container(cfg, n) for n in names)} (--stop-models to stop)")
    say(f"results: {run_dir}")
    sys.exit(code)


if __name__ == "__main__":
    main()
