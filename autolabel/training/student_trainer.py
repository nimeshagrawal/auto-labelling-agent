"""In-repo student: a logistic head on mean-pooled per-frame embeddings of a library feature model.

Why: once the engine has seed GT + reviewed + silver windows, a linear head on SigLIP features reuses the
embeddings the dual-encoder server already cached, so it costs nothing to run and becomes the cheap
prefilter/classifier of the next labelling round. The output is a registry entry (model.yaml) that the
student adapter serves in-process; promotion into the registry happens in eval.benchmark, not here.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from autolabel import resources
from autolabel.datasets.build import load_manifest
from autolabel.eval.metrics import segment_metrics, window_metrics
from autolabel.models.contract import InferRequest
from autolabel.models.features import frame_range, sigmoid, window_means
from autolabel.models.registry import artifact_sha256
from autolabel.training.base import Trainer
from autolabel.training.config_gen import STUDENT_DEFAULTS

SPLIT_NAMES = ("train", "test")


def _plain(x):
    """numpy scalars -> Python, so metrics dump cleanly to YAML/JSON."""
    return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def window_features(ctx, model_id: str, items: dict[str, list[dict]],
                    fps: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Mean-pooled features per item + a mask of items that have frames, one embed_windows call per video
    (only one video's frame embeddings in RAM at a time)."""
    resources.require_ram(ctx.cfg)
    client = ctx.client(model_id)
    refs: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for split, its in items.items():
        for k, it in enumerate(its):
            refs[it["video_id"]].append((split, k))
    X: dict[str, np.ndarray | None] = {split: None for split in items}
    ok = {split: np.zeros(len(its), dtype=bool) for split, its in items.items()}
    for vid in sorted(refs):
        ctx.check_stop()
        its = [items[s][k] for s, k in refs[vid]]
        wins = [(float(it["t0"]), float(it["t1"])) for it in its]
        resp = client.infer(InferRequest(task="embed_windows", video_id=vid, frames_dir=its[0]["frames_dir"], fps=fps,
                                         windows=wins, window_ids=[int(it["window_id"]) for it in its]))
        if "frame_emb" not in resp.artifacts:
            raise RuntimeError(f"{model_id} returned no frame_emb artifact for {vid}")
        E = np.load(resp.artifacts["frame_emb"])
        F = window_means(E, wins, fps)
        for (split, k), f, (t0, t1) in zip(refs[vid], F, wins):
            if X[split] is None:
                X[split] = np.zeros((len(items[split]), F.shape[1]), dtype=np.float32)
            X[split][k] = f
            # a window past the last frame has no features (the student adapter gives it no score either)
            ok[split][k] = frame_range(t0, t1, fps, len(E))[0] < len(E)
    dim = next((x.shape[1] for x in X.values() if x is not None), 0)
    return {s: x if x is not None else np.zeros((0, dim), dtype=np.float32) for s, x in X.items()}, ok


def evaluate(items: list[dict], scores: np.ndarray, positive: str, window_s: float, thr: float = 0.5) -> dict:
    """Window metrics + event-level segment metrics on the frozen test windows."""
    labels = [it["label"] for it in items]
    out = {"windows": window_metrics(labels, scores.tolist(), positive, thr=thr)}
    gt_by_video: dict[str, list] = {}
    sc_by_video: dict[str, list] = {}
    for it, s in zip(items, scores.tolist()):
        vid, i = it["video_id"], int(it["window_id"])
        g, p = gt_by_video.setdefault(vid, []), sc_by_video.setdefault(vid, [])
        if len(g) <= i:   # windows not in the test items (no GT / unsure) stay None
            g.extend([None] * (i + 1 - len(g)))
            p.extend([None] * (i + 1 - len(p)))
        g[i], p[i] = it["label"], s
    out["segments"] = segment_metrics(gt_by_video, sc_by_video, positive, window_s, thr=thr)
    return out


class StudentTrainer(Trainer):
    name = "student"

    def train(self, ctx, manifest_path, config_path=None) -> dict:
        cfg = self.load_config(config_path)
        m = load_manifest(manifest_path)
        if m["concept"] != ctx.concept or m.get("spec_version") != ctx.spec.version:
            raise ValueError("training manifest concept/spec version does not match the current concept")
        if m["positive_label"] != ctx.spec.positive_label:
            raise ValueError("training manifest positive label does not match the current concept")
        if cfg.get("dataset", {}).get("sha256", m["sha256"]) != m["sha256"]:
            raise ValueError("training config and manifest refer to different dataset hashes")
        st = {**STUDENT_DEFAULTS, **(cfg.get("student") or {})}
        if st["pooling"] != "mean" or st["head"] != "logistic":
            raise ValueError(f"student supports pooling=mean, head=logistic (got {st['pooling']}, {st['head']})")
        feature_entry = ctx.registry[st["features"]]
        if not feature_entry.can("embed_windows"):
            raise ValueError(f"{feature_entry.id} does not support embed_windows for student training")
        concept, positive = m["concept"], m["positive_label"]
        fps = int(cfg.get("fps") or m.get("fps") or ctx.fps)
        window_s = float(cfg.get("window_s") or m.get("window_s") or ctx.window_s)
        if fps != m.get("fps", fps) or window_s != m.get("window_s", window_s):
            raise ValueError("training geometry differs from the frozen manifest; rebuild the dataset first")
        # shared box: BLAS / OpenMP would otherwise use every core (64 OpenBLAS, 96 OpenMP threads here), and the
        # env caps of resources.pin_process do not reach libraries that are already loaded
        with threadpool_limits(limits=int(ctx.cfg["resources"]["torch_threads"])):
            X, ok = window_features(ctx, st["features"], {s: m["items"][s] for s in SPLIT_NAMES}, fps)
            no_frames = {s: int((~ok[s]).sum()) for s in SPLIT_NAMES}
            items = {s: [it for it, keep in zip(m["items"][s], ok[s]) if keep] for s in SPLIT_NAMES}
            X = {s: X[s][ok[s]] for s in SPLIT_NAMES}

            y = np.array([it["target"] for it in items["train"]], dtype=int)
            w = np.array([it["weight"] for it in items["train"]], dtype=np.float64)
            if len(set(y.tolist())) < 2:
                raise ValueError(f"{m['dataset_id']}: training needs positive and negative windows "
                                 f"(got {int(y.sum())} positives of {len(y)})")
            clf = LogisticRegression(C=float(st["C"]), class_weight=st.get("class_weight") or None, max_iter=3000)
            clf.fit(X["train"], y, sample_weight=w)
            coef = clf.coef_[0].astype(np.float32)          # [D]
            intercept = clf.intercept_.astype(np.float32)   # [1]

            test_scores = sigmoid(X["test"] @ coef + intercept[0]) if len(items["test"]) else np.zeros(0)
            ev = evaluate(items["test"], test_scores, positive, window_s)
        wm, sm = ev["windows"], ev["segments"]
        summary = {k: wm[k] for k in ("ap", "auc", "f1", "best_f1", "best_thr") if k in wm}
        summary.update(seg_f1=sm["seg_f1"], n_train=len(y), n_test=len(items["test"]), dataset_id=m["dataset_id"])

        mdir, n = self._new_dir(ctx.paths.models / concept)
        model_id = f"student-{concept}-v{n}"
        weights = (mdir / "head.npz").absolute()
        np.savez(weights, coef=coef, intercept=intercept)
        metrics = _plain({"model_id": model_id, "dataset_id": m["dataset_id"], "dataset_sha256": m["sha256"],
                          "feature_model": st["features"], "C": float(st["C"]), "fps": fps, "window_s": window_s,
                          "n_train": len(y), "train_pos": int(y.sum()), "n_test": len(items["test"]),
                          "test_pos": int(sum(it["target"] for it in items["test"])),
                          "train_by_source": dict(Counter(it["source"] for it in items["train"])),
                          "dropped_no_frames": no_frames, "test": wm, "segments": sm, "summary": summary})
        entry = {"id": model_id, "kind": "inprocess", "adapter": "student", "version": m["dataset_id"],
                 "tasks": ["classify_windows"], "roles": ["classifier", "prefilter"],
                 "label_types": ["temporal_segment"], "gpu_mem_gb": 0.0, "concept": concept,
                 "params": {"weights": str(weights), "weights_sha256": artifact_sha256(weights),
                            "feature_model": st["features"], "feature_fingerprint": feature_entry.fingerprint(),
                            "pooling": "mean"},
                 "metrics": _plain(summary)}
        model_yaml = mdir / "model.yaml"
        with open(model_yaml, "w") as f:
            yaml.safe_dump(entry, f, sort_keys=False)
        with open(mdir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=1)
        ctx.store.log(concept, "train", {"trainer": self.name, "model_id": model_id, "model_yaml": str(model_yaml),
                                         "dataset_id": m["dataset_id"], "metrics": entry["metrics"]})
        return {"model_id": model_id, "model_yaml": str(model_yaml), "entry": entry, "metrics": metrics,
                "n_train": len(y), "n_test": len(items["test"])}

    @staticmethod
    def _new_dir(base: Path) -> tuple[Path, int]:
        """student-v{N}: N = number of existing student dirs + 1 (bumped past any gap so nothing is overwritten)."""
        base.mkdir(parents=True, exist_ok=True)
        n = sum(1 for p in base.iterdir() if p.is_dir() and re.fullmatch(r"student-v\d+", p.name)) + 1
        while True:
            d = base / f"student-v{n}"
            try:
                d.mkdir()
                return d, n
            except FileExistsError:
                n += 1

