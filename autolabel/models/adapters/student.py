"""Student adapter: a promoted linear head over another library model's frame embeddings.

Why in-process: a student is a few thousand floats. It needs no GPU of its own, only the feature model's
per-frame embeddings, which the feature server already caches on disk (data/cache/emb/<model>/<video>.npy).
So a student costs one embed_windows call (usually a cache hit) plus a dot product, and stays bit-identical
to training as long as both sides pool with autolabel.models.features.window_means.

Registry entry (kind inprocess, adapter student), params:
  weights        .npz with coef [D] (or sklearn's [1, D]) and intercept [1]; optional x_mean [D] and x_scale [D]
                 (a StandardScaler applied before the head)
  feature_model  registry id of the embedding model, e.g. siglip-so400m
  pooling        mean (the only pooling the trainers use)
  head           logistic (default: the weights above) or temporal: a small MLP over windows i-c..i+c
                 (autolabel.models.temporal_head; weights are that module's .npz) with
  context        windows on each side, context_mode (concat / pool), stats (mean / std per window) and
                 window_s (the training window grid)
"""
from __future__ import annotations

import numpy as np

from autolabel.config import resolve
from autolabel.models import temporal_head
from autolabel.models.adapters.base import Adapter
from autolabel.models.client import client_for
from autolabel.models.contract import InferRequest, WindowResult
from autolabel.models.features import frame_range, sigmoid, window_means
from autolabel.models.registry import artifact_sha256

POOLINGS = ("mean",)
HEADS = ("logistic", "temporal")


class StudentAdapter(Adapter):
    def __init__(self, entry, cfg, paths, registry=None):
        super().__init__(entry, cfg, paths, registry)
        p = entry.params
        for k in ("weights", "feature_model"):
            if not p.get(k):
                raise ValueError(f"student {entry.id}: params.{k} is required")
        if registry is None:
            raise ValueError(f"student {entry.id} needs the registry to reach its feature model")
        self.feature_model = p["feature_model"]
        if p.get("feature_fingerprint") and registry[self.feature_model].fingerprint() != p["feature_fingerprint"]:
            raise ValueError(f"student {entry.id}: feature model changed since training; restore it or retrain")
        self.pooling = p.get("pooling", "mean")
        if self.pooling not in POOLINGS:
            raise ValueError(f"student {entry.id}: pooling {self.pooling!r} not supported (only {POOLINGS})")
        self.weights = str(resolve(p["weights"]))
        if p.get("weights_sha256") and artifact_sha256(self.weights) != p["weights_sha256"]:
            raise ValueError(f"student {entry.id}: weights checksum mismatch")
        self.head = p.get("head", "logistic")
        if self.head not in HEADS:
            raise ValueError(f"student {entry.id}: head {self.head!r} not supported (only {HEADS})")
        if self.head == "temporal":
            self.temporal = temporal_head.load_weights(self.weights)
            self.context = int(p.get("context", 0))
            self.stats = tuple(p.get("stats") or ("mean",))
            self.context_mode = p.get("context_mode", "concat")
            if self.context_mode not in temporal_head.MODES:
                raise ValueError(f"student {entry.id}: context_mode {self.context_mode!r} not supported")
            if not p.get("window_s"):
                raise ValueError(f"student {entry.id}: a temporal head needs params.window_s (its window grid)")
            self.window_s = float(p["window_s"])
            n_feat = self.temporal["x_mean"].shape[0]
            if n_feat % len(self.stats):
                raise ValueError(f"student {entry.id}: {n_feat} input features do not split into {self.stats}")
            self.dim = n_feat // len(self.stats)
            return
        with np.load(self.weights) as w:
            self.coef = np.asarray(w["coef"], dtype=np.float64).reshape(-1)
            self.intercept = float(np.asarray(w["intercept"], dtype=np.float64).reshape(-1)[0])
            self.x_mean = np.asarray(w["x_mean"], dtype=np.float64).reshape(-1) if "x_mean" in w.files else None
            self.x_scale = np.asarray(w["x_scale"], dtype=np.float64).reshape(-1) if "x_scale" in w.files else None

    def _frame_embeddings(self, req) -> tuple[np.ndarray, str]:
        fe = self.registry[self.feature_model]
        # The adapter may already be cached when the library's backbone is updated.
        expected = self.entry.params.get("feature_fingerprint")
        if expected and fe.fingerprint() != expected:
            raise ValueError(f"student {self.entry.id}: feature model changed since training; restore it or retrain")
        resp = client_for(fe, self.cfg, self.paths, self.registry).infer(InferRequest(
            task="embed_windows", video_id=req.video_id, frames_dir=req.frames_dir, fps=req.fps,
            windows=req.windows, window_ids=req.window_ids))
        path = resp.artifacts.get("frame_emb")
        if not path:
            raise RuntimeError(f"{self.feature_model} embed_windows returned no frame_emb artifact")
        return np.load(path), path

    def classify_windows(self, req):
        E, path = self._frame_embeddings(req)
        if self.head == "temporal":
            return self._classify_temporal(req, E, path)
        if E.ndim != 2 or E.shape[1] != len(self.coef):
            raise ValueError(f"student {self.entry.id}: {self.feature_model} embeddings have shape {E.shape}, "
                             f"head expects dim {len(self.coef)}")
        X = window_means(E, req.windows, req.fps).astype(np.float64)
        if self.x_mean is not None:
            X = X - self.x_mean
        if self.x_scale is not None:
            X = X / np.where(self.x_scale == 0, 1.0, self.x_scale)
        s = sigmoid(X @ self.coef + self.intercept)
        res = []
        for (t0, t1), v in zip(req.windows, s):
            a, _ = frame_range(t0, t1, req.fps, len(E))
            # windows past the last frame have no features: no score rather than sigmoid(intercept)
            res.append(WindowResult(t0=t0, t1=t1, score=float(v) if a < len(E) else None))
        return res, {"feature_model": self.feature_model, "frame_emb": path, "n_frames": int(len(E))}

    def _classify_temporal(self, req, E, path):
        if E.ndim != 2 or E.shape[1] != self.dim:
            raise ValueError(f"student {self.entry.id}: {self.feature_model} embeddings have shape {E.shape}, "
                             f"head expects dim {self.dim}")
        X, ok = temporal_head.context_features(E, req.windows, req.fps, self.window_s, self.context, self.stats)
        s = np.zeros(len(req.windows))
        if ok.any():
            s[ok] = temporal_head.predict(X[ok], self.temporal, self.context_mode)
        res = [WindowResult(t0=t0, t1=t1, score=float(v) if k else None)   # no frames: no score, as above
               for (t0, t1), v, k in zip(req.windows, s, ok)]
        return res, {"feature_model": self.feature_model, "frame_emb": path, "n_frames": int(len(E)),
                     "head": "temporal"}
