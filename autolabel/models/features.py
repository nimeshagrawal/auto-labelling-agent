"""Window features from per-frame embeddings (shared by students, trainers and zero-shot scoring)."""
from __future__ import annotations

import numpy as np


def frame_range(t0: float, t1: float, fps: int, n: int) -> tuple[int, int]:
    a = max(0, int(round(t0 * fps)))
    b = min(n, max(a + 1, int(round(t1 * fps))))
    return a, b


def window_means(E: np.ndarray, windows: list[tuple[float, float]], fps: int) -> np.ndarray:
    out = np.zeros((len(windows), E.shape[1]), dtype=np.float32)
    for i, (t0, t1) in enumerate(windows):
        a, b = frame_range(t0, t1, fps, len(E))
        if a < len(E):
            out[i] = E[a:b].astype(np.float32).mean(0)
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))
