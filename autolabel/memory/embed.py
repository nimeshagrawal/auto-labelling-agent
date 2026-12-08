"""Window embeddings for the feedback memory: the mean of a dual encoder's per-frame embeddings, L2-normalised.

Reuses the dual encoder's cache (data/cache/emb/<model>/<family>-r<res>/<video>.npy, or the legacy
data/cache/emb/<model>/<video>.npy while valid) and pools exactly like students do (models.features.window_means).
Only when no cached file matches the video's frames is the model asked (embed_windows), which writes that cache.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from autolabel.media.video import n_frames
from autolabel.models.contract import InferRequest
from autolabel.models.features import window_means

log = logging.getLogger(__name__)


def cached_frame_embeddings(ctx, video_id: str, model_id: str) -> np.ndarray | None:
    """Per-frame embeddings from the cache, or None (missing, or frames re-extracted since)."""
    from autolabel.models.adapters.dual_encoder import emb_dir, legacy_emb_dir

    if model_id not in ctx.registry:
        return None
    entry = ctx.registry[model_id]
    cands = [emb_dir(ctx.paths.emb, entry) / f"{video_id}.npy"]
    legacy = legacy_emb_dir(ctx.paths.emb, entry)
    if legacy is not None:
        cands.append(legacy / f"{video_id}.npy")
    nf = n_frames(ctx.frames_dir(video_id))
    for p in cands:
        if p.exists():
            try:
                E = np.load(p)
            except (OSError, ValueError) as e:
                log.warning("unreadable embedding cache %s (%s)", p, e)
                continue
            if E.ndim == 2 and (nf == 0 or len(E) == nf):   # no frames on disk: trust the cache
                return E
    return None


def frame_embeddings(ctx, video_id: str, model_id: str, compute: bool = True, ensure=None) -> np.ndarray | None:
    E = cached_frame_embeddings(ctx, video_id, model_id)
    if E is not None or not compute:
        return E
    if ensure is not None:
        ensure(model_id)
    resp = ctx.client(model_id).infer(InferRequest(
        task="embed_windows", video_id=video_id, frames_dir=str(ctx.frames_dir(video_id)), fps=ctx.fps,
        windows=ctx.windows(video_id)))
    path = (resp.artifacts or {}).get("frame_emb")
    if not path or not Path(path).exists():
        raise RuntimeError(f"{model_id} embed_windows returned no frame_emb artifact for {video_id}")
    E = np.load(path)
    if E.ndim != 2:
        raise RuntimeError(f"{model_id} embeddings of {video_id} have shape {E.shape}")
    return E


def normalise(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.where(n > 0, n, 1.0)


def window_embeddings(ctx, video_id: str, windows: list[tuple[float, float]], model_id: str,
                      compute: bool = True, ensure=None) -> np.ndarray | None:
    """[len(windows), D] L2-normalised mean frame embeddings (zero rows for windows past the last frame)."""
    E = frame_embeddings(ctx, video_id, model_id, compute=compute, ensure=ensure)
    if E is None:
        return None
    return normalise(window_means(E, list(windows), ctx.fps))
