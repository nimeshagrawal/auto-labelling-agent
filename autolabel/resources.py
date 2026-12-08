"""Guards for a shared machine: GPU1 only, capped CPU pools, RAM headroom, and a STOP file.

Nothing here ever touches other users' processes: `clear_project_gpu` stops only this project's
compose containers.
"""
from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import psutil


class ResourceError(RuntimeError):
    pass


class Stopped(RuntimeError):
    pass


def in_container() -> bool:
    return os.environ.get("AUTOLABEL_IN_CONTAINER") == "1"


def pin_process(cfg: dict) -> None:
    """Pin this process to the configured GPU and cap BLAS/torch threads. Call before importing torch."""
    r = cfg["resources"]
    if not in_container():  # inside a container docker already maps GPU1 to cuda:0
        os.environ["CUDA_VISIBLE_DEVICES"] = str(r["gpu"])
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, str(r["torch_threads"]))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def torch_device(cfg: dict) -> int:
    """The CUDA device index for in-process torch models: 0 when the process is pinned (CUDA_VISIBLE_DEVICES set:
    pin_process, or a container mapping GPU1 to cuda:0), else the configured GPU itself (resources.gpu) so an
    unpinned process never lands on another GPU."""
    return 0 if os.environ.get("CUDA_VISIBLE_DEVICES") or in_container() else int(cfg["resources"]["gpu"])


def ultralytics_device(cfg: dict) -> str:
    """The `device` for Ultralytics train / predict. Ultralytics' select_device WRITES its device argument into
    CUDA_VISIBLE_DEVICES (before CUDA starts), so the torch_device() index 0 of a pinned process became physical GPU0
    (seen 2026-11-13: YOLO training under CUDA_VISIBLE_DEVICES=1 ran on GPU0). Pass the physical id instead: the
    pinned CUDA_VISIBLE_DEVICES value, "0" inside a container (docker maps GPU1 to its only device), else
    resources.gpu."""
    pinned = os.environ.get("CUDA_VISIBLE_DEVICES")
    if pinned:
        return pinned
    return "0" if in_container() else str(cfg["resources"]["gpu"])


def gpu_status(index: int) -> dict:
    q = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.strip()
    i, uuid, used, total, util = [x.strip() for x in q.split(",")]
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip().splitlines()
    procs = []
    for line in apps:
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 4 and parts[0] == uuid:
            procs.append({"pid": int(parts[1]), "used_mb": int(parts[2]), "name": parts[3]})
    return {"index": int(i), "used_mb": int(used), "total_mb": int(total), "free_mb": int(total) - int(used),
            "util": int(util), "processes": procs}


def require_gpu_free(cfg: dict, need_mb: float) -> dict:
    st = gpu_status(cfg["resources"]["gpu"])
    if st["free_mb"] < need_mb:
        raise ResourceError(
            f"GPU{st['index']} has {st['free_mb']} MB free, need {need_mb:.0f} MB. "
            "Free it with `autolabel models down` (stops only this project's containers).")
    return st


def ram_available_gb() -> float:
    return psutil.virtual_memory().available / 2**30


def require_ram(cfg: dict, need_gb: float | None = None) -> float:
    free = ram_available_gb()
    need = cfg["resources"]["ram_min_free_gb"] if need_gb is None else need_gb
    if free < need:
        raise ResourceError(f"only {free:.0f} GB RAM available, need {need:.0f} GB headroom")
    return free


def cpu_workers(cfg: dict, want: int | None = None) -> int:
    cap = int(cfg["resources"]["cpu_workers"])
    return max(1, min(cap, want if want else cap))


def cpu_pool(cfg: dict, want: int | None = None) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=cpu_workers(cfg, want))


def stop_requested(paths) -> bool:
    return paths.stop_file.exists()


def check_stop(paths) -> None:
    if stop_requested(paths):
        raise Stopped(f"STOP file present ({paths.stop_file}); remove it with `autolabel resume`")


def request_stop(paths) -> None:
    paths.stop_file.parent.mkdir(parents=True, exist_ok=True)
    paths.stop_file.touch()


def clear_stop(paths) -> None:
    paths.stop_file.unlink(missing_ok=True)
