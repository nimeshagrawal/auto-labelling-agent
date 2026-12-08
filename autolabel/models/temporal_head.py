"""Temporal student head: neighbour-window context over per-frame embeddings, numpy only (no torch to serve).

Why: the linear student sees one 4 s window as the mean of its frame embeddings. Look-alikes (applying lather,
holding a razor, a beard trimmer) look like shaving in a single window but differ in what happens around it, and
a mean also hides motion inside the window. This head reads windows i-c..i+c (mean, optionally the per-dimension
standard deviation over the window's frames as a motion cue), projects each with one shared layer, combines them
(concat: every window plus its delta to the centre; pool: centre, neighbour mean and their difference) and
classifies with a small MLP. Trained by autolabel.training.temporal_trainer;
served by the student adapter (params.head = temporal), so it is benchmarked, cascaded and promoted exactly like
the linear student.

Neighbours come from the same per-frame embeddings by shifting the window by k * window_s seconds, so a request
for any subset of windows scores the same as the whole video. A neighbour before the start or past the last frame
repeats the nearest valid window towards the centre (edge padding).

Weights (.npz): x_mean [F], x_scale [F] (standardisation of one window's features), and per ensemble member m
(stacked on axis 0): w_proj [M, F, P], b_proj [M, P], w_hid [M, H_in, H], b_hid [M, H], w_out [M, H], b_out [M].
The score is the mean of the members' probabilities.
"""
from __future__ import annotations

import numpy as np

from autolabel.models.features import frame_range, sigmoid

STATS = ("mean", "std")
MODES = ("concat", "pool")
WEIGHT_KEYS = ("x_mean", "x_scale", "w_proj", "b_proj", "w_hid", "b_hid", "w_out", "b_out")


def window_stats(E: np.ndarray, t0: float, t1: float, fps: int, stats=("mean",)) -> np.ndarray | None:
    """Features of one window [len(stats) * D], or None when it has no frame (before 0 or past the last frame)."""
    if t0 < -1e-9:
        return None
    a, b = frame_range(t0, t1, fps, len(E))
    if a >= len(E):
        return None
    x = E[a:b].astype(np.float32)
    parts = []
    for s in stats:
        if s == "mean":
            parts.append(x.mean(0))
        elif s == "std":
            parts.append(x.std(0))
        else:
            raise ValueError(f"unknown window stat {s!r} (known: {', '.join(STATS)})")
    return np.concatenate(parts)


def context_features(E: np.ndarray, windows, fps: int, window_s: float, context: int,
                     stats=("mean",)) -> tuple[np.ndarray, np.ndarray]:
    """[N, 2c+1, F] features of windows i-c..i+c (edge-padded) + a mask of windows that have frames themselves."""
    stats = tuple(stats)
    dim = len(stats) * E.shape[1]
    n_pos = 2 * int(context) + 1
    X = np.zeros((len(windows), n_pos, dim), dtype=np.float32)
    ok = np.zeros(len(windows), dtype=bool)
    for n, (t0, t1) in enumerate(windows):
        t0, t1 = float(t0), float(t1)
        centre = window_stats(E, t0, t1, fps, stats)
        if centre is None:
            continue
        ok[n] = True
        X[n, context] = centre
        for sign in (-1, 1):
            prev = centre
            for k in range(1, context + 1):
                f = window_stats(E, t0 + sign * k * window_s, t1 + sign * k * window_s, fps, stats)
                prev = prev if f is None else f
                X[n, context + sign * k] = prev
    return X, ok


def check_weights(w: dict) -> None:
    missing = [k for k in WEIGHT_KEYS if k not in w]
    if missing:
        raise ValueError(f"temporal head weights miss {', '.join(missing)}")
    m = w["w_proj"].shape[0]
    if any(w[k].shape[0] != m for k in WEIGHT_KEYS[2:]):
        raise ValueError("temporal head weights: ensemble members disagree in number")
    if w["w_proj"].shape[1] != w["x_mean"].shape[0]:
        raise ValueError("temporal head weights: projection input differs from the standardisation size")


def combine(h: np.ndarray, mode: str = "concat") -> np.ndarray:
    """Projected windows h [N, 2c+1, Hp] -> MLP input. concat: every window + its delta to the centre
    [N, (4c+1) Hp]; pool: centre, mean of the neighbours and their difference [N, 3 Hp] (centre only when c = 0)."""
    n, p, _ = h.shape
    c = p // 2
    if mode == "concat":
        d = np.delete(h - h[:, c:c + 1], c, axis=1)
        return np.concatenate([h.reshape(n, -1), d.reshape(n, -1)], axis=1)
    if mode == "pool":
        if p == 1:
            return h[:, 0]
        m = np.delete(h, c, axis=1).mean(1)
        return np.concatenate([h[:, c], m, h[:, c] - m], axis=1)
    raise ValueError(f"unknown context mode {mode!r} (known: {', '.join(MODES)})")


def member_logits(X: np.ndarray, w: dict, mode: str = "concat") -> np.ndarray:
    """Logits [M, N] of every ensemble member for context features X [N, 2c+1, F] (float64 forward)."""
    X = np.asarray(X, dtype=np.float64)
    scale = np.where(w["x_scale"] == 0, 1.0, w["x_scale"]).astype(np.float64)
    Z = (X - w["x_mean"].astype(np.float64)) / scale                      # [N, P, F]
    n = Z.shape[0]
    out = []
    for m in range(w["w_proj"].shape[0]):
        h = np.maximum(Z @ w["w_proj"][m].astype(np.float64) + w["b_proj"][m], 0.0)   # [N, P, Hp]
        z = combine(h, mode)
        g = np.maximum(z @ w["w_hid"][m].astype(np.float64) + w["b_hid"][m], 0.0)
        out.append(g @ w["w_out"][m].astype(np.float64) + float(w["b_out"][m]))
    return np.stack(out) if out else np.zeros((0, n))


def predict(X: np.ndarray, w: dict, mode: str = "concat") -> np.ndarray:
    """Mean member probability [N]."""
    if len(X) == 0:
        return np.zeros(0)
    return sigmoid(member_logits(X, w, mode)).mean(0)


def load_weights(path) -> dict:
    with np.load(path) as f:
        w = {k: np.asarray(f[k]) for k in f.files}
    check_weights(w)
    return w
