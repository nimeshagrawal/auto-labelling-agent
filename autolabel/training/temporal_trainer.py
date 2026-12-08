"""Temporal student: a small MLP over neighbour-window context of cached feature-model embeddings.

Why a second in-repo trainer: on the frozen test split the expensive VLM keeps confident look-alikes (applying
lather, holding a razor, a beard trimmer, shaving another body part), and the linear student reads one window's
mean embedding only. This head (autolabel.models.temporal_head) reads windows i-c..i+c, is trained with a
class-balanced loss in which GT look-alike windows count more (spec.hard_negatives; the GT carries them as
classes), and early-stops on SEED channels it does not train on. It reuses the embedding cache, trains on CPU in
about a minute, and writes the same kind of registry entry as the linear student (adapter student, params.head =
temporal), so `autolabel benchmark`, the student -> VLM cascade, crossfit and the promotion gate treat it alike.

Recipe (training.temporal in runtime.yaml overrides TEMPORAL_DEFAULTS):
  * validation = seed channels only (source gt, split seed): channel_folds of the seed videos in the dataset;
    member m of the ensemble trains on every train window outside fold m (pool review/silver included) and
    early-stops on fold m's seed GT windows (AP, patience). `members` members, one per fold: the score is the
    mean member probability, so every seed channel was used for training by most members.
  * sample weight = dataset weight (silver 0.5) x hard-negative factor (GT look-alike classes) x class balance
    (positive and negative weight sums equal), normalised to mean 1.
  * the reported validation AP is out-of-fold: each seed window scored by the member that held its fold out.
The frozen test split is scored once after training for metrics.json (diagnostic, like the linear student);
nothing is selected on it.
"""
from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from autolabel import resources
from autolabel.datasets.build import load_manifest
from autolabel.models.contract import InferRequest
from autolabel.models.registry import artifact_sha256
from autolabel.models.temporal_head import MODES, STATS, context_features, predict
from autolabel.training.base import Trainer
from autolabel.training.config_gen import TEMPORAL_DEFAULTS
from autolabel.training.student_trainer import SPLIT_NAMES, StudentTrainer, _plain, evaluate


def temporal_config(cfg: dict | None) -> dict:
    t = {**TEMPORAL_DEFAULTS, **(cfg or {})}
    t["stats"] = list(t["stats"])
    if t["context_mode"] not in MODES:
        raise ValueError(f"temporal head context_mode must be one of {MODES}, got {t['context_mode']!r}")
    bad = [s for s in t["stats"] if s not in STATS]
    if bad or not t["stats"]:
        raise ValueError(f"temporal head stats must be a non-empty subset of {STATS}, got {t['stats']}")
    for k in ("context", "proj", "hidden", "batch", "max_epochs", "patience", "members", "val_folds"):
        t[k] = int(t[k])
    if t["context"] < 0 or t["members"] < 1 or t["val_folds"] < 2:
        raise ValueError("temporal head needs context >= 0, members >= 1 and val_folds >= 2")
    return t


# ---- features --------------------------------------------------------------------------------------------------
def context_window_features(ctx, model_id: str, items: dict[str, list[dict]], fps: int, window_s: float,
                            context: int, stats) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Context features [N, 2c+1, F] per item list + mask of items with frames; one embed_windows call per video
    (the feature server's cache answers), one video's frame embeddings in RAM at a time."""
    resources.require_ram(ctx.cfg)
    client = ctx.client(model_id)
    refs: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for split, its in items.items():
        for k, it in enumerate(its):
            refs[it["video_id"]].append((split, k))
    X: dict[str, np.ndarray | None] = {s: None for s in items}
    ok = {s: np.zeros(len(its), dtype=bool) for s, its in items.items()}
    for vid in sorted(refs):
        ctx.check_stop()
        its = [items[s][k] for s, k in refs[vid]]
        wins = [(float(it["t0"]), float(it["t1"])) for it in its]
        resp = client.infer(InferRequest(task="embed_windows", video_id=vid, frames_dir=its[0]["frames_dir"],
                                         fps=fps, windows=wins, window_ids=[int(it["window_id"]) for it in its]))
        if "frame_emb" not in resp.artifacts:
            raise RuntimeError(f"{model_id} returned no frame_emb artifact for {vid}")
        E = np.load(resp.artifacts["frame_emb"])
        F, has = context_features(E, wins, fps, window_s, context, stats)
        for (split, k), f, h in zip(refs[vid], F, has):
            if X[split] is None:
                X[split] = np.zeros((len(items[split]),) + F.shape[1:], dtype=np.float32)
            X[split][k] = f
            ok[split][k] = h
    shape = next((x.shape[1:] for x in X.values() if x is not None), (2 * context + 1, 0))
    return {s: x if x is not None else np.zeros((0,) + tuple(shape), dtype=np.float32) for s, x in X.items()}, ok


def sample_weights(items: list[dict], positive: str, hard_negatives, t: dict) -> np.ndarray:
    """dataset weight x look-alike factor x class balance, mean 1."""
    hn = set(hard_negatives or ())
    per = t.get("hard_negative_weights") or {}
    w = np.array([float(it["weight"]) for it in items], dtype=np.float64)
    for n, it in enumerate(items):
        if it["label"] in hn:
            w[n] *= float(per.get(it["label"], t["hard_negative_weight"]))
    y = np.array([it["label"] == positive for it in items], dtype=bool)
    if t.get("class_weight") == "balanced" and y.any() and (~y).any():
        tot = w.sum()
        w[y] *= tot / (2 * w[y].sum())
        w[~y] *= tot / (2 * w[~y].sum())
    return w / w.mean() if len(w) else w


# ---- fitting -----------------------------------------------------------------------------------------------------
def _fit_member(X: np.ndarray, y: np.ndarray, w: np.ndarray, fit_idx: np.ndarray, val_idx: np.ndarray,
                x_mean: np.ndarray, x_scale: np.ndarray, t: dict, seed: int) -> tuple[dict, dict]:
    """One member: AdamW on the weighted BCE, the epoch with the best validation AP is kept."""
    import torch
    from sklearn.metrics import average_precision_score

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_pos, dim = X.shape[1], X.shape[2]
    c = n_pos // 2
    xm = torch.tensor(x_mean, dtype=torch.float32)
    xs = torch.tensor(np.where(x_scale == 0, 1.0, x_scale), dtype=torch.float32)

    def prep(idx):
        return (torch.tensor(X[idx], dtype=torch.float32) - xm) / xs

    proj = torch.nn.Linear(dim, t["proj"])
    mode = t["context_mode"]
    width = (2 * n_pos - 1) if mode == "concat" else (3 if n_pos > 1 else 1)
    hid = torch.nn.Linear(t["proj"] * width, t["hidden"])
    out = torch.nn.Linear(t["hidden"], 1)
    drop_in, drop = torch.nn.Dropout(t["input_dropout"]), torch.nn.Dropout(t["dropout"])
    params = [*proj.parameters(), *hid.parameters(), *out.parameters()]
    opt = torch.optim.AdamW(params, lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))

    def forward(Z, train: bool):
        for mod in (drop_in, drop):
            mod.train(train)
        h = torch.relu(proj(drop_in(Z)))   # same combination as temporal_head.combine
        if mode == "concat":
            d = torch.cat([h[:, :c], h[:, c + 1:]], dim=1) - h[:, c:c + 1]
            z = torch.cat([h.flatten(1), d.flatten(1)], dim=1)
        elif n_pos == 1:
            z = h[:, 0]
        else:
            m = torch.cat([h[:, :c], h[:, c + 1:]], dim=1).mean(1)
            z = torch.cat([h[:, c], m, h[:, c] - m], dim=1)
        return out(drop(torch.relu(hid(drop(z))))).squeeze(-1)

    Zf, yf, wf = prep(fit_idx), torch.tensor(y[fit_idx], dtype=torch.float32), torch.tensor(w[fit_idx],
                                                                                           dtype=torch.float32)
    Zv, yv = prep(val_idx), y[val_idx]
    can_validate = len(val_idx) and 0 < yv.sum() < len(yv)

    def snapshot():
        return [p.detach().clone() for p in params]

    best, best_state, best_epoch, bad, history = -1.0, snapshot(), 0, 0, []
    for epoch in range(1, t["max_epochs"] + 1):
        order = rng.permutation(len(fit_idx))
        for a in range(0, len(order), t["batch"]):
            b = torch.from_numpy(order[a:a + t["batch"]])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(forward(Zf[b], True), yf[b],
                                                                        weight=wf[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if not can_validate:
            best_state, best_epoch = snapshot(), epoch
            continue
        with torch.no_grad():
            ap = float(average_precision_score(yv, forward(Zv, False).numpy()))
        history.append(round(ap, 5))
        if ap > best + 1e-6:
            best, best_state, best_epoch, bad = ap, snapshot(), epoch, 0
        else:
            bad += 1
            if bad >= t["patience"]:
                break
    with torch.no_grad():
        for p, s in zip(params, best_state):
            p.copy_(s)
    weights = {"w_proj": proj.weight.detach().numpy().T.copy(), "b_proj": proj.bias.detach().numpy().copy(),
               "w_hid": hid.weight.detach().numpy().T.copy(), "b_hid": hid.bias.detach().numpy().copy(),
               "w_out": out.weight.detach().numpy()[0].copy(), "b_out": out.bias.detach().numpy().copy()[0]}
    return weights, {"best_epoch": best_epoch, "val_ap": best if can_validate else None,
                     "n_fit": int(len(fit_idx)), "n_val": int(len(val_idx)), "val_pos": int(yv.sum()),
                     "history": history}


def fit_ensemble(X: np.ndarray, y: np.ndarray, w: np.ndarray, groups: list[str], is_val_candidate: np.ndarray,
                 val_folds: list[list[str]], t: dict, fit_mask: np.ndarray | None = None) -> tuple[dict, dict]:
    """Members m = 0..members-1: validation = fold m % len(val_folds) (rows with is_val_candidate in its groups),
    training = fit_mask rows outside that fold's groups. Returns (stacked weights, info with OOF validation AP).

    X [N, 2c+1, F], y {0,1} [N], w [N]; groups [N] (channel of each row); is_val_candidate: seed GT rows."""
    from sklearn.metrics import average_precision_score

    fit_mask = np.ones(len(y), dtype=bool) if fit_mask is None else fit_mask
    if not val_folds:
        raise ValueError("temporal head needs at least one seed validation fold")
    g = np.array(groups, dtype=object)
    centre = X[fit_mask][:, X.shape[1] // 2]
    x_mean = centre.mean(0).astype(np.float32)
    x_scale = centre.std(0).astype(np.float32)
    members, info = [], []
    oof = np.full(len(y), np.nan)
    for m in range(t["members"]):
        fold = set(val_folds[m % len(val_folds)])
        in_fold = np.array([gg in fold for gg in g], dtype=bool)
        fit_idx = np.flatnonzero(fit_mask & ~in_fold)
        val_idx = np.flatnonzero(fit_mask & in_fold & is_val_candidate)
        if len(set(y[fit_idx].tolist())) < 2:
            raise ValueError(f"temporal head member {m}: training part has a single class")
        wts, row = _fit_member(X, y, w, fit_idx, val_idx, x_mean, x_scale, t, int(t["seed"]) + m)
        row["groups"] = sorted(fold)
        members.append(wts)
        info.append(row)
        if m < len(val_folds) and len(val_idx):
            oof[val_idx] = predict(X[val_idx], {"x_mean": x_mean, "x_scale": x_scale,
                                                **{k: v[None] for k, v in wts.items()}}, t["context_mode"])
    stacked = {"x_mean": x_mean, "x_scale": x_scale,
               **{k: np.stack([np.asarray(mm[k], dtype=np.float32) for mm in members]) for k in members[0]}}
    has = ~np.isnan(oof)
    oof_ap = (float(average_precision_score(y[has], oof[has])) if has.any() and 0 < y[has].sum() < has.sum()
              else None)
    return stacked, {"members": info, "val_oof_ap": oof_ap, "val_oof_n": int(has.sum()),
                     "val_oof_pos": int(y[has].sum()) if has.any() else 0}


def seed_val_candidates(ctx, items: list[dict]) -> np.ndarray:
    """Train rows that may validate: seed-split GT windows (never pool review/silver)."""
    splits = ctx.store.splits(ctx.concept)
    return np.array([it["source"] == "gt" and splits.get(it["video_id"]) == "seed" for it in items], dtype=bool)


def val_folds_for(ctx, items: list[dict], cand: np.ndarray, k: int) -> list[list[str]]:
    from autolabel.orchestrator.crossfit import channel_folds

    vids = sorted({it["video_id"] for it, c in zip(items, cand) if c})
    if not vids:
        raise ValueError("temporal head: no seed GT windows to validate on")
    return [[*f] for f in channel_folds(ctx, vids, k)]


# ---- trainer -----------------------------------------------------------------------------------------------------
class TemporalHeadTrainer(Trainer):
    name = "temporal_head"

    def train(self, ctx, manifest_path, config_path=None) -> dict:
        from autolabel.datasets.splits import group_key

        cfg = self.load_config(config_path)
        m = load_manifest(manifest_path)
        if m["concept"] != ctx.concept or m.get("spec_version") != ctx.spec.version:
            raise ValueError("training manifest concept/spec version does not match the current concept")
        if m["positive_label"] != ctx.spec.positive_label:
            raise ValueError("training manifest positive label does not match the current concept")
        if cfg.get("dataset", {}).get("sha256", m["sha256"]) != m["sha256"]:
            raise ValueError("training config and manifest refer to different dataset hashes")
        # the generated config carries TEMPORAL_DEFAULTS + runtime.yaml training.temporal; a hand-written one may not
        t = temporal_config({**((ctx.cfg.get("training") or {}).get("temporal") or {}), **(cfg.get("temporal") or {})})
        feature_entry = ctx.registry[t["features"]]
        if not feature_entry.can("embed_windows"):
            raise ValueError(f"{feature_entry.id} does not support embed_windows for student training")
        concept, positive = m["concept"], m["positive_label"]
        fps = int(cfg.get("fps") or m.get("fps") or ctx.fps)
        window_s = float(cfg.get("window_s") or m.get("window_s") or ctx.window_s)
        if fps != m.get("fps", fps) or window_s != m.get("window_s", window_s):
            raise ValueError("training geometry differs from the frozen manifest; rebuild the dataset first")
        import torch

        threads = int(ctx.cfg["resources"]["torch_threads"])
        torch.set_num_threads(threads)
        with threadpool_limits(limits=threads):
            X, ok = context_window_features(ctx, t["features"], {s: m["items"][s] for s in SPLIT_NAMES}, fps,
                                            window_s, t["context"], t["stats"])
            no_frames = {s: int((~ok[s]).sum()) for s in SPLIT_NAMES}
            items = {s: [it for it, keep in zip(m["items"][s], ok[s]) if keep] for s in SPLIT_NAMES}
            X = {s: X[s][ok[s]] for s in SPLIT_NAMES}
            tr = items["train"]
            y = np.array([it["target"] for it in tr], dtype=int)
            if len(set(y.tolist())) < 2:
                raise ValueError(f"{m['dataset_id']}: training needs positive and negative windows "
                                 f"(got {int(y.sum())} positives of {len(y)})")
            w = sample_weights(tr, positive, ctx.spec.hard_negatives, t)
            cand = seed_val_candidates(ctx, tr)
            folds = val_folds_for(ctx, tr, cand, t["val_folds"])
            groups = [group_key(ctx, it["video_id"]) for it in tr]
            weights, fit_info = fit_ensemble(X["train"], y, w, groups, cand, folds, t)
            test_scores = predict(X["test"], weights, t["context_mode"]) if len(items["test"]) else np.zeros(0)
            ev = evaluate(items["test"], test_scores, positive, window_s)
        wm, sm = ev["windows"], ev["segments"]
        summary = {k: wm[k] for k in ("ap", "auc", "f1", "best_f1", "best_thr") if k in wm}
        summary.update(seg_f1=sm["seg_f1"], val_oof_ap=fit_info["val_oof_ap"], n_train=len(y),
                       n_test=len(items["test"]), dataset_id=m["dataset_id"])

        mdir, n = StudentTrainer._new_dir(ctx.paths.models / concept)
        model_id = f"temporal-{concept}-v{n}"
        path = (mdir / "head.npz").absolute()
        np.savez(path, **weights)
        recipe = {k: v for k, v in t.items() if k != "features"}
        metrics = _plain({"model_id": model_id, "trainer": self.name, "head": "temporal",
                          "dataset_id": m["dataset_id"], "dataset_sha256": m["sha256"], "feature_model": t["features"],
                          "temporal": recipe, "fps": fps, "window_s": window_s, "n_train": len(y),
                          "train_pos": int(y.sum()), "n_test": len(items["test"]),
                          "test_pos": int(sum(it["target"] for it in items["test"])),
                          "train_by_source": dict(Counter(it["source"] for it in tr)),
                          "hard_negative_windows": dict(Counter(it["label"] for it in tr
                                                                if it["label"] in ctx.spec.hard_negatives)),
                          "dropped_no_frames": no_frames, "validation": fit_info, "test": wm, "segments": sm,
                          "summary": summary})
        entry = {"id": model_id, "kind": "inprocess", "adapter": "student", "version": m["dataset_id"],
                 "tasks": ["classify_windows"], "roles": ["classifier", "prefilter"],
                 "label_types": ["temporal_segment"], "gpu_mem_gb": 0.0, "concept": concept,
                 "params": {"weights": str(path), "weights_sha256": artifact_sha256(path),
                            "feature_model": t["features"], "feature_fingerprint": feature_entry.fingerprint(),
                            "pooling": "mean", "head": "temporal", "context": t["context"],
                            "context_mode": t["context_mode"],
                            "stats": list(t["stats"]), "window_s": window_s},
                 "metrics": _plain(summary)}
        model_yaml = mdir / "model.yaml"
        with open(model_yaml, "w") as f:
            yaml.safe_dump(entry, f, sort_keys=False)
        with open(mdir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=1)
        ctx.store.log(concept, "train", {"trainer": self.name, "model_id": model_id, "model_yaml": str(model_yaml),
                                         "dataset_id": m["dataset_id"], "metrics": entry["metrics"]})
        return {"model_id": model_id, "model_yaml": str(model_yaml), "entry": copy.deepcopy(entry),
                "metrics": metrics, "n_train": len(y), "n_test": len(items["test"])}
