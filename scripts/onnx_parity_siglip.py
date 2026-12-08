"""Parity + speed check: SigLIP so400m through the production torch adapter vs ONNX Runtime (prototype).

Both sides go through the real adapter code (DualEncoderAdapter / OnnxDualEncoderAdapter), on the same frames.
Measured per backend: load time, end-to-end images/s (JPEG decode + resize + model, the adapter's _encode_files)
at batch 1 and 32, model-only images/s on a preprocessed batch, and GPU memory (per new GPU process, sampled
from nvidia-smi on the host by the `sample` command). Outputs go under data/serving/bench/ (git-ignored).

  # host, torch (GPU1 via pin_process)
  /usr/bin/python3 scripts/onnx_parity_siglip.py run --backend torch --out data/serving/bench/torch.npz
  # container with onnxruntime-gpu
  python scripts/onnx_parity_siglip.py run --backend onnx --onnx-dir data/serving/siglip-so400m/onnx-fp16 ...
  /usr/bin/python3 scripts/onnx_parity_siglip.py compare data/serving/bench/torch.npz data/serving/bench/onnx.npz
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIDEOS = ("velVn9vgR0Q", "CLZ4ip-gIOU")       # two shaving_face videos with 4 fps frames on disk
PER_VIDEO = 256
POSITIVE = ["a photo of a man shaving his face with a razor", "a person shaving their cheek with a razor blade",
            "a barber shaving a man's face with a straight razor",
            "a man shaving his beard with an electric shaver on his face",
            "a close-up of a razor gliding over shaving cream on a face", "a woman shaving her face with a small razor"]
NEGATIVE = ["a man applying shaving cream to his face", "a man trimming his beard with a trimmer",
            "a man holding a razor and talking to the camera", "a person shaving their legs",
            "a person shaving their head"]


def frame_files(data_root: Path) -> list[str]:
    files = []
    for v in VIDEOS:
        fs = sorted(str(p) for p in (data_root / "cache/frames/fps4" / v).glob("*.jpg"))
        idx = np.linspace(0, len(fs) - 1, PER_VIDEO).round().astype(int)
        files += [fs[i] for i in idx]
    return files


def _sync(backend):
    if backend == "torch":
        import torch

        torch.cuda.synchronize()


def run(a) -> None:
    from autolabel.config import get_paths, load_runtime
    from autolabel.models.registry import ModelEntry, Registry
    from autolabel.resources import pin_process

    cfg = load_runtime()
    pin_process(cfg)
    marks = {"pid": os.getpid()}
    mark = lambda k: marks.__setitem__(k, time.time())   # noqa: E731
    files = frame_files(Path(a.frames_root))
    mark("start")
    t = time.time()
    if a.backend == "torch":
        from autolabel.models.adapters.dual_encoder import DualEncoderAdapter

        entry = Registry.load()["siglip-so400m"]
        ad = DualEncoderAdapter(entry, cfg, get_paths(cfg))
    else:
        from autolabel.models.adapters.onnx_dual_encoder import OnnxDualEncoderAdapter

        entry = ModelEntry(id="siglip-so400m-onnx", kind="http", adapter="onnx_dual_encoder",
                           version="google/siglip-so400m-patch14-384+onnx", tasks=["embed_windows", "zero_shot_windows",
                                                                                   "zero_shot_images"],
                           roles=["features"], label_types=["temporal_segment"],
                           params={"onnx_dir": a.onnx_dir, "family": "siglip", "resolution": 384, "batch": 32,
                                   "providers": a.providers.split(","), "allow_fallback": False})
        ad = OnnxDualEncoderAdapter(entry, cfg, get_paths(cfg))
        marks["providers"] = ad.providers
    load_s = time.time() - t
    mark("loaded")
    n1 = min(a.n_b1, len(files))
    ad.batch = 32
    ad._encode_files(files[:32])                  # warm-up (cuDNN / ORT kernel selection)
    mark("warm")
    t = time.time()
    E = ad._encode_files(files)
    _sync(a.backend)
    e2e32 = len(files) / (time.time() - t)
    mark("b32_done")
    ad.batch = 1
    ad._encode_files(files[:2])
    t = time.time()
    E1 = ad._encode_files(files[:n1])
    _sync(a.backend)
    e2e1 = n1 / (time.time() - t)
    mark("b1_done")
    # model only: preprocessed batch, host -> device copy included on both sides
    x = np.stack([ad._load(f) for f in files[:32]]) if hasattr(ad, "_load") else None
    if a.backend == "torch":
        import torch
        from PIL import Image

        from autolabel.models.adapters.dual_encoder import NORM

        mean, std = NORM["siglip"]

        def prep(f):
            im = np.asarray(Image.open(f).convert("RGB").resize((384, 384), Image.BICUBIC), np.float32) / 255.0
            return ((im - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)).transpose(2, 0, 1)

        x = np.stack([prep(f) for f in files[:32]])

        def fwd(b):
            with torch.no_grad():
                return ad.model.get_image_features(pixel_values=torch.from_numpy(b).cuda().half()).float().cpu()
    else:
        name = ad.vision.get_inputs()[0].name

        def fwd(b):
            return ad.vision.run(None, {name: b})[0]
    fwd(x)
    _sync(a.backend)
    t = time.time()
    for _ in range(a.reps):
        fwd(x)
    _sync(a.backend)
    m32 = 32 * a.reps / (time.time() - t)
    t = time.time()
    for i in range(32):
        fwd(x[i:i + 1])
    _sync(a.backend)
    m1 = 32 / (time.time() - t)
    mark("model_done")
    T, scale, bias = ad._text_emb(POSITIVE + NEGATIVE)
    t = time.time()
    ad._text.clear()
    ad._text_emb(POSITIVE + NEGATIVE)
    text_s = time.time() - t
    mark("end")
    extra = {}
    if a.backend == "torch":
        import torch

        extra = {"torch_max_allocated_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
                 "torch_max_reserved_mb": torch.cuda.max_memory_reserved() / 2 ** 20}
    stats = {"backend": a.backend, "n": len(files), "n_b1": n1, "load_s": load_s, "e2e_b32_ips": e2e32,
             "e2e_b1_ips": e2e1, "model_b32_ips": m32, "model_b1_ips": m1, "text_11_prompts_s": text_s, **extra,
             "marks": marks}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, E=E, E1=E1, T=T, scale=scale, bias=bias, files=np.array(files))
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps({k: v for k, v in stats.items() if k != "marks"}, indent=2, default=str))


def sample(a) -> None:
    """Poll GPU1 compute processes until the stop file appears; record per-pid peaks of pids new since start."""
    q = lambda: subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",   # noqa: E731
                                "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    uuid = subprocess.run(["nvidia-smi", f"--id={a.gpu}", "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()

    def procs():
        out = {}
        for line in q().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 3 and p[0] == uuid and p[2].isdigit():
                out[int(p[1])] = int(p[2])
        return out

    base = set(procs())
    timeline, cmds = [], {}
    while not Path(a.stop).exists():
        now = time.time()
        for pid, mb in procs().items():
            if pid not in base:
                timeline.append((now, pid, mb))
                if pid not in cmds:   # container processes show up on the host with their host pid and cmdline
                    cmds[pid] = subprocess.run(["ps", "-o", "args=", "-p", str(pid)], capture_output=True,
                                               text=True).stdout.strip()
        time.sleep(a.every)
    Path(a.out).write_text(json.dumps({"baseline_pids": sorted(base), "cmds": cmds, "timeline": timeline}))


def phase_memory(timeline: list, marks: dict, pids: set | None = None) -> dict:
    """Peak MB (summed over the run's pids at each sample) inside each phase of the run."""
    by_t: dict[float, int] = {}
    for t, pid, mb in timeline:
        if pids is None or pid in pids:
            by_t[t] = by_t.get(t, 0) + mb
    order = ["start", "loaded", "warm", "b32_done", "b1_done", "model_done", "end"]
    out = {}
    for a, b in zip(order, order[1:]):
        v = [mb for t, mb in by_t.items() if marks[a] <= t <= marks[b]]
        out[f"{a}->{b}"] = max(v) if v else None
    out["overall_peak"] = max(by_t.values()) if by_t else None
    return out


def compare(a) -> None:
    from scipy.stats import spearmanr

    A, B = np.load(a.a), np.load(a.b)
    assert list(A["files"]) == list(B["files"]), "different frames"
    Ea, Eb = A["E"].astype(np.float32), B["E"].astype(np.float32)
    cos = (Ea * Eb).sum(1) / np.linalg.norm(Ea, axis=1) / np.linalg.norm(Eb, axis=1)
    k1 = min(len(A["E1"]), len(B["E1"]))
    cos1 = (A["E1"][:k1].astype(np.float32) * B["E1"][:k1].astype(np.float32)).sum(1)
    Ta, Tb = A["T"], B["T"]
    tcos = (Ta * Tb).sum(1) / np.linalg.norm(Ta, axis=1) / np.linalg.norm(Tb, axis=1)
    Sa = Ea @ Ta.T * float(A["scale"]) + float(A["bias"])
    Sb = Eb @ Tb.T * float(B["scale"]) + float(B["bias"])
    npos = len(POSITIVE)
    pa, pb = Sa[:, :npos].max(1), Sb[:, :npos].max(1)        # the adapter's zero-shot score (positive max)
    k = 25
    top_a, top_b = set(np.argsort(-pa)[:k]), set(np.argsort(-pb)[:k])
    sig = lambda z: 1 / (1 + np.exp(-z))   # noqa: E731
    res = {
        "frames": int(len(cos)),
        "image_cos_min": float(cos.min()), "image_cos_mean": float(cos.mean()),
        "image_cos_b1_min": float(cos1.min()),
        "text_cos_min": float(tcos.min()),
        "logit_scale": [float(A["scale"]), float(B["scale"])], "logit_bias": [float(A["bias"]), float(B["bias"])],
        "zero_shot_logit_max_abs_diff": float(np.abs(pa - pb).max()),
        "zero_shot_prob_max_abs_diff": float(np.abs(sig(pa) - sig(pb)).max()),
        "zero_shot_spearman": float(spearmanr(pa, pb).statistic),
        f"top{k}_frame_overlap": len(top_a & top_b) / k,
        "argmax_prompt_agreement_11": float((Sa.argmax(1) == Sb.argmax(1)).mean()),
        "per_prompt_spearman_min": float(min(spearmanr(Sa[:, j], Sb[:, j]).statistic for j in range(Sa.shape[1]))),
        "threshold_flips_at_0.5": int(((sig(pa) >= 0.5) != (sig(pb) >= 0.5)).sum()),
    }
    if a.timeline_a and a.timeline_b:
        for tag, tl, st in (("a", a.timeline_a, a.a), ("b", a.timeline_b, a.b)):
            marks = json.loads(Path(st).with_suffix(".json").read_text())["marks"]
            d = json.loads(Path(tl).read_text())
            # only this script's own process: other jobs may start on GPU1 during the run
            mine = {int(p) for p, c in d.get("cmds", {}).items() if "onnx_parity_siglip" in c} or None
            res[f"gpu_mb_{tag}"] = phase_memory(d["timeline"], marks, mine)
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=["torch", "onnx"], required=True)
    r.add_argument("--onnx-dir", default="data/serving/siglip-so400m/onnx-fp16")
    r.add_argument("--providers", default="CUDAExecutionProvider,CPUExecutionProvider")
    r.add_argument("--frames-root", default=str(ROOT / "data"))
    r.add_argument("--n-b1", type=int, default=64)
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--out", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--gpu", type=int, default=1)
    s.add_argument("--every", type=float, default=0.2)
    s.add_argument("--stop", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--timeline-a")
    c.add_argument("--timeline-b")
    c.add_argument("--out")
    a = ap.parse_args()
    {"run": run, "sample": sample, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
