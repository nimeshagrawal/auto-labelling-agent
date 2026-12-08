"""Training config + data export, generated from the concept spec and a frozen dataset manifest.

The external training framework is not known yet, so the engine owns the contract: one train_config.yaml
naming the dataset (manifest path + sha256), the label vocabulary and window geometry, and framework-ready data
files next to it:
  sft.jsonl          LLaMA-Factory / ShareGPT style video SFT (prompt = the spec's VLM prompt, answer in the
                     '<yes|no>; <activity>' format the VLM adapter parses)
  train_windows.csv  one row per train window (weights included: silver windows count less)
  test_windows.csv   the frozen GT test windows
The in-repo student reads the same config, so both trainers see the same data.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import yaml

from autolabel.datasets.build import load_manifest
from autolabel.schema import BACKGROUND

TASK = "temporal_window_classification"
STUDENT_DEFAULTS = {"features": "siglip-so400m", "pooling": "mean", "head": "logistic", "C": 0.5,
                    "class_weight": "balanced"}
# temporal_head trainer (autolabel.training.temporal_trainer); runtime.yaml training.temporal overrides
TEMPORAL_DEFAULTS = {
    "features": "siglip-so400m",
    "context": 0,                 # windows on each side; 0 = MLP on the window alone. shaving_face seed
                                  # out-of-fold AP (3 seeds): context 0 0.930, 2 0.924, linear 0.845
    "context_mode": "concat",     # concat: each neighbour + delta; pool: neighbour mean + difference
    "stats": ["mean"],            # per-window features: mean, optionally std (motion inside the window)
    "proj": 64,                   # shared per-window projection
    "hidden": 64,
    "dropout": 0.3,
    "input_dropout": 0.1,
    "lr": 1e-3,
    "weight_decay": 1e-2,
    "batch": 256,
    "max_epochs": 80,
    "patience": 12,
    "members": 5,                 # ensemble members = seed validation folds used
    "val_folds": 5,
    "class_weight": "balanced",
    "hard_negative_weight": 2.0,  # GT windows of a spec.hard_negatives class count this much more ...
    "hard_negative_weights": {},  # ... or per class, e.g. {beard_trimmer: 3}
    "seed": 0,
}
EXTERNAL_BASE_MODEL = "Qwen3-VL-8B-Instruct"
EXTERNAL_BASE_MODEL_PATH = "Qwen/Qwen3-VL-8B-Instruct"
CSV_COLUMNS = ("video_id", "window_id", "t0", "t1", "label", "target", "weight", "source", "clip")


def sft_answer(spec, label: str) -> str:
    """Target answer for one window: 'yes; <positive>' or 'no; <hard negative | other>'."""
    if label == spec.positive_label:
        return f"yes; {spec.positive_label}"
    return f"no; {label if label in spec.hard_negatives else 'other'}"


def write_sft(path: Path, items: list[dict], spec, prompt: str) -> int:
    with open(path, "w") as f:
        for it in items:
            rec = {"messages": [{"role": "user", "content": "<video>" + prompt},
                                {"role": "assistant", "content": sft_answer(spec, it["label"])}],
                   "videos": [it["clip"]]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(items)


def write_windows_csv(path: Path, items: list[dict]) -> int:
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(items)
    return len(items)


def generate_config(ctx, manifest_path: str | os.PathLike, trainer, out_dir: str | os.PathLike) -> Path:
    """Write train_config.yaml (+ sft.jsonl, train/test window CSVs) into out_dir; returns the config path.

    `trainer` is a trainer name ("student" | "external") or a Trainer instance.
    """
    m = load_manifest(manifest_path)
    spec = ctx.spec
    if m["concept"] != spec.concept:
        raise ValueError(f"manifest is for concept {m['concept']!r}, context is {spec.concept!r}")
    out = Path(out_dir).absolute()
    out.mkdir(parents=True, exist_ok=True)
    # prompt notes frozen with the dataset (fallback: current notes) so the SFT prompt is reproducible
    notes = (m.get("lineage") or {}).get("prompt_notes", ctx.prompt_notes())
    prompt = spec.vlm_prompt(notes)
    files = {"sft_jsonl": out / "sft.jsonl", "windows_csv": out / "train_windows.csv",
             "test_windows_csv": out / "test_windows.csv"}
    train, test = m["items"]["train"], m["items"]["test"]
    write_sft(files["sft_jsonl"], train, spec, prompt)
    write_windows_csv(files["windows_csv"], train)
    write_windows_csv(files["test_windows_csv"], test)

    training = ctx.cfg.get("training") or {}
    ext = training.get("external") or {}
    cfg = {
        "trainer": getattr(trainer, "name", trainer),
        "concept": spec.concept,
        "spec_version": spec.version,
        "out_dir": str(out),
        "dataset": {"manifest": m["_path"], "dataset_id": m["dataset_id"], "sha256": m["sha256"],
                    "version": m["version"], "n_train": len(train), "n_test": len(test)},
        "task": TASK,
        "labels": {"positive": spec.positive_label, "negatives": list(spec.hard_negatives), "background": BACKGROUND},
        "window_s": m.get("window_s", spec.window_s),
        "fps": m.get("fps", spec.fps),
        "student": {**STUDENT_DEFAULTS, **(training.get("student") or {})},
        "temporal": {**TEMPORAL_DEFAULTS, **(training.get("temporal") or {})},
        "external": {
            "framework": ext.get("name"),
            "base_model": ext.get("base_model", EXTERNAL_BASE_MODEL),
            "base_model_path": ext.get("base_model_path", EXTERNAL_BASE_MODEL_PATH),
            "method": ext.get("method", "lora"),
            "fps": spec.fps,
            "prompt": prompt,
            "data": {"sft_jsonl": str(files["sft_jsonl"]), "windows_csv": str(files["windows_csv"])},
            "eval": {"test_windows_csv": str(files["test_windows_csv"])},
        },
    }
    path = out / "train_config.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True, width=110)
    return path
