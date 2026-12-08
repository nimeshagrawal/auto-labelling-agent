"""Out-of-fold student scores on the seed GT the student was trained on.

Why: a promoted student is a bake-off candidate (classifier, or cascade prefilter), and the bake-off scores, picks
and thresholds its candidates on seed GT, which datasets.build also puts in every student's training set. Scored
in-sample, a student looks better than it is (it can outrank a VLM it only ties on the test split) and a prefilter
threshold taken from its own training positives keeps fewer test positives than the target recall. So wherever
seed GT judges a student (bake-off selection and calibration, cascade thresholds in the bake-off and in
eval.benchmark), it is judged on out-of-fold scores instead: the student's logistic head is re-fitted on its own
training manifest k times, each time without one fold of seed channels (every train window of those channels,
pool ones included, so a channel cannot leak back through silver or reviewed windows), and each seed video is
scored by the head that never saw its channel.

A temporal head (params.head = temporal) is re-fitted with its own recipe instead (crossfit_temporal).

Same recipe as training.student_trainer: its C and class_weight (metrics.json, else STUDENT_DEFAULTS), and
mean-pooled features of the same feature model through the same embed_windows path (window_features), so the
feature model's embedding cache answers and the fit is CPU only. A fold whose training part has a single class
leaves its videos unscored (None: uncertain in evaluation, never passes a prefilter).
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from autolabel.config import resolve
from autolabel.datasets.build import load_manifest
from autolabel.datasets.splits import group_key
from autolabel.models.features import sigmoid
from autolabel.orchestrator.executor import ensure_model

log = logging.getLogger(__name__)

DEFAULT_K = 5


class NoTrainingManifest(LookupError):
    """The student's training manifest is gone or modified: which seed windows it saw is unknown."""


def is_concept_student(ctx, model_id: str) -> bool:
    if model_id not in ctx.registry:
        return False
    e = ctx.registry[model_id]
    return e.adapter == "student" and e.concept == ctx.concept


def _trainer_meta(entry) -> dict:
    """metrics.json the student trainer wrote next to the head (dataset id + sha256, C, ...); {} if absent."""
    w = (entry.params or {}).get("weights")
    if not w:
        return {}
    try:
        d = json.loads((resolve(w).parent / "metrics.json").read_text())
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def training_manifest(ctx, entry) -> tuple[dict, dict]:
    """(manifest, trainer metrics.json) of the dataset the student was trained on: its dataset id (metrics.json,
    else the entry version, which the trainer sets to the dataset id) looked up in the store."""
    meta = _trainer_meta(entry)
    ids = list(dict.fromkeys(d for d in (meta.get("dataset_id"), entry.version) if d))
    rows = {r["dataset_id"]: r for r in ctx.store.datasets(ctx.concept)}
    for did in ids:
        path = (rows.get(did) or {}).get("manifest")
        if not path or not Path(path).is_file():
            continue
        try:
            m = load_manifest(path)
        except (OSError, ValueError) as e:
            raise NoTrainingManifest(f"student {entry.id}: training manifest {path} is unusable ({e})") from e
        sha = meta.get("dataset_sha256")
        if sha and m.get("sha256") != sha:
            raise NoTrainingManifest(f"student {entry.id}: {path} has sha256 {m.get('sha256')}, the student was "
                                     f"trained on {sha}")
        return m, meta
    raise NoTrainingManifest(f"student {entry.id}: no training manifest for dataset {' / '.join(ids) or '(unknown)'} "
                             f"in the {ctx.concept} datasets, so its seed scores cannot be made out-of-fold")


def channel_folds(ctx, videos, k: int = DEFAULT_K) -> list[list[str]]:
    """Seed groups (channels; group_key) in min(k, n groups) folds, largest group first into the smallest fold
    (by video count), ties by name: deterministic."""
    groups: dict[str, list[str]] = defaultdict(list)
    for v in dict.fromkeys(videos):
        groups[group_key(ctx, v)].append(v)
    n = max(1, min(int(k), len(groups)))
    folds: list[list[str]] = [[] for _ in range(n)]
    size = [0] * n
    for g in sorted(groups, key=lambda g: (-len(groups[g]), g)):
        j = min(range(n), key=lambda j: (size[j], j))
        folds[j].append(g)
        size[j] += len(groups[g])
    return [f for f in folds if f]


def crossfit(ctx, entry, seed_videos, k: int = DEFAULT_K, manage_models: bool = True) -> dict:
    """Out-of-fold scores of a student on `seed_videos` (every window of each; frames must exist).

    Returns {"scores": {video: {window: score | None}}, "k", "folds": [{groups, videos, n_train, train_pos,
    unscored}], "dataset_id", "manifest", "feature_model", "C", "class_weight", "n_seed_in_train"}."""
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    from autolabel.training.config_gen import STUDENT_DEFAULTS
    from autolabel.training.student_trainer import window_features

    entry = ctx.registry[entry] if isinstance(entry, str) else entry
    m, meta = training_manifest(ctx, entry)
    if (entry.params or {}).get("head") == "temporal":
        return crossfit_temporal(ctx, entry, m, meta, seed_videos, k, manage_models)
    fm = (entry.params or {}).get("feature_model") or meta.get("feature_model") or STUDENT_DEFAULTS["features"]
    C = float(meta.get("C", STUDENT_DEFAULTS["C"]))
    cw = meta.get("class_weight", STUDENT_DEFAULTS["class_weight"]) or None
    vids = list(dict.fromkeys(seed_videos))
    train = list(m["items"]["train"])
    score = [{"video_id": v, "window_id": i, "t0": t0, "t1": t1, "frames_dir": str(ctx.frames_dir(v))}
             for v in vids for i, (t0, t1) in enumerate(ctx.windows(v))]
    gk = {v: group_key(ctx, v) for v in {it["video_id"] for it in train} | set(vids)}
    folds = channel_folds(ctx, vids, k)
    fold_of = {g: j for j, gs in enumerate(folds) for g in gs}

    ensure_model(ctx, fm, manage_models)
    fps_train = int(m.get("fps") or ctx.fps)   # as the trainer: the manifest's fps; scoring: the executor's
    with threadpool_limits(limits=int(ctx.cfg["resources"]["torch_threads"])):
        if fps_train == ctx.fps:
            X, ok = window_features(ctx, fm, {"train": train, "score": score}, ctx.fps)
        else:
            X, ok = window_features(ctx, fm, {"train": train}, fps_train)
            Xs, oks = window_features(ctx, fm, {"score": score}, ctx.fps)
            X, ok = {**X, **Xs}, {**ok, **oks}
        y = np.array([int(it["target"]) for it in train], dtype=int)
        w = np.array([float(it["weight"]) for it in train], dtype=np.float64)
        train_fold = np.array([fold_of.get(gk[it["video_id"]], -1) for it in train], dtype=int)
        score_fold = np.array([fold_of[gk[it["video_id"]]] for it in score], dtype=int)
        out = np.full(len(score), np.nan)
        info = []
        for j, gs in enumerate(folds):
            fit = ok["train"] & (train_fold != j)   # windows without frames are dropped, as in training
            held = score_fold == j
            row = {"groups": gs, "videos": sorted({it["video_id"] for it, h in zip(score, held) if h}),
                   "n_train": int(fit.sum()), "train_pos": int(y[fit].sum()), "unscored": False}
            info.append(row)
            if len(set(y[fit].tolist())) < 2:
                row["unscored"] = True
                log.warning("crossfit %s: fold %d (%s) leaves %d training windows of one class; its seed videos "
                            "stay unscored", entry.id, j, ", ".join(gs), int(fit.sum()))
                continue
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=3000)
            clf.fit(X["train"][fit], y[fit], sample_weight=w[fit])
            coef = clf.coef_[0].astype(np.float32).astype(np.float64)   # the trainer saves float32 weights
            b = float(clf.intercept_.astype(np.float32)[0])
            sel = held & ok["score"]   # a window past the last frame gets no score, as in the student adapter
            if sel.any():
                out[sel] = sigmoid(X["score"][sel].astype(np.float64) @ coef + b)
    scores: dict[str, dict[int, float | None]] = {v: {} for v in vids}
    for it, s in zip(score, out.tolist()):
        scores[it["video_id"]][int(it["window_id"])] = None if np.isnan(s) else float(s)
    in_train = {it["video_id"] for it in train}
    return {"scores": scores, "k": len(folds), "folds": info, "dataset_id": m["dataset_id"], "manifest": m["_path"],
            "feature_model": fm, "C": C, "class_weight": cw, "n_seed_in_train": sum(v in in_train for v in vids)}


def crossfit_temporal(ctx, entry, m: dict, meta: dict, seed_videos, k: int = DEFAULT_K,
                      manage_models: bool = True) -> dict:
    """crossfit for a temporal head (training.temporal_trainer): the same recipe (metrics.json "temporal") re-run
    k times without one fold of seed channels, its own seed validation folds carved from the remaining seed
    channels, each seed video scored by the ensemble that never saw its channel. Same return shape as crossfit."""
    import torch
    from threadpoolctl import threadpool_limits

    from autolabel.models.temporal_head import predict
    from autolabel.training.temporal_trainer import (context_window_features, fit_ensemble, sample_weights,
                                                     seed_val_candidates, temporal_config)

    p = entry.params or {}
    t = temporal_config({**(meta.get("temporal") or {}), "context": p.get("context", 0),
                         "stats": p.get("stats") or ["mean"], "context_mode": p.get("context_mode", "concat")})
    fm = p.get("feature_model") or meta.get("feature_model") or t["features"]
    window_s = float(p.get("window_s") or m.get("window_s") or ctx.window_s)
    vids = list(dict.fromkeys(seed_videos))
    train = list(m["items"]["train"])
    score = [{"video_id": v, "window_id": i, "t0": t0, "t1": t1, "frames_dir": str(ctx.frames_dir(v))}
             for v in vids for i, (t0, t1) in enumerate(ctx.windows(v))]
    gk = {v: group_key(ctx, v) for v in {it["video_id"] for it in train} | set(vids)}
    folds = channel_folds(ctx, vids, k)
    fold_of = {g: j for j, gs in enumerate(folds) for g in gs}
    ensure_model(ctx, fm, manage_models)
    fps_train = int(m.get("fps") or ctx.fps)
    threads = int(ctx.cfg["resources"]["torch_threads"])
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        X, ok = context_window_features(ctx, fm, {"train": train}, fps_train, window_s, t["context"], t["stats"])
        Xs, oks = context_window_features(ctx, fm, {"score": score}, ctx.fps, window_s, t["context"], t["stats"])
        y = np.array([int(it["target"]) for it in train], dtype=int)
        w = sample_weights(train, m["positive_label"], ctx.spec.hard_negatives, t)
        cand = seed_val_candidates(ctx, train)
        groups = [gk[it["video_id"]] for it in train]
        train_fold = np.array([fold_of.get(g, -1) for g in groups], dtype=int)
        score_fold = np.array([fold_of[gk[it["video_id"]]] for it in score], dtype=int)
        out = np.full(len(score), np.nan)
        info = []
        for j, gs in enumerate(folds):
            fit = ok["train"] & (train_fold != j)
            held = score_fold == j
            row = {"groups": gs, "videos": sorted({it["video_id"] for it, h in zip(score, held) if h}),
                   "n_train": int(fit.sum()), "train_pos": int(y[fit].sum()), "unscored": False}
            info.append(row)
            rest = sorted({it["video_id"] for it, c, f in zip(train, cand, fit) if c and f})
            if len(set(y[fit].tolist())) < 2 or not rest:
                row["unscored"] = True
                log.warning("crossfit %s: fold %d (%s) leaves no usable training/validation part; its seed videos "
                            "stay unscored", entry.id, j, ", ".join(gs))
                continue
            weights, _ = fit_ensemble(X["train"], y, w, groups, cand, channel_folds(ctx, rest, t["val_folds"]), t,
                                      fit_mask=fit)
            sel = held & oks["score"]
            if sel.any():
                out[sel] = predict(Xs["score"][sel], weights, t["context_mode"])
    scores: dict[str, dict[int, float | None]] = {v: {} for v in vids}
    for it, s in zip(score, out.tolist()):
        scores[it["video_id"]][int(it["window_id"])] = None if np.isnan(s) else float(s)
    in_train = {it["video_id"] for it in train}
    return {"scores": scores, "k": len(folds), "folds": info, "dataset_id": m["dataset_id"], "manifest": m["_path"],
            "feature_model": fm, "head": "temporal", "temporal": {k2: v for k2, v in t.items() if k2 != "features"},
            "n_seed_in_train": sum(v in in_train for v in vids)}


def student_oof_scores(ctx, student_entry, seed_videos, k: int = DEFAULT_K,
                       manage_models: bool = True) -> dict[str, dict[int, float | None]]:
    """{video: {window: out-of-fold score}} (see crossfit)."""
    return crossfit(ctx, student_entry, seed_videos, k, manage_models)["scores"]
