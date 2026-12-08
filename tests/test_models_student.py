"""Student adapter: linear head over a feature model's cached frame embeddings (fake feature client, no GPU)."""
from __future__ import annotations

import numpy as np
import pytest

from autolabel.models.adapters import student
from autolabel.models.client import client_for
from autolabel.models.contract import InferRequest, InferResponse
from autolabel.models.features import sigmoid, window_means
from autolabel.models.registry import ModelEntry

D = 8


class FakeFeatureClient:
    """Plays the siglip server: writes the per-frame embeddings to an .npy and returns its path."""

    def __init__(self, E: np.ndarray, path):
        self.E, self.path, self.requests, self.entries = E, path, [], []

    def __call__(self, entry, cfg, paths, registry):          # stands in for student.client_for
        self.entries.append(entry)
        return self

    def infer(self, req):
        self.requests.append(req)
        np.save(self.path, self.E)
        return InferResponse(model_id="siglip-so400m", version="test", task=req.task,
                             artifacts={"frame_emb": str(self.path), "fps": req.fps, "n_frames": len(self.E)})


def student_entry(weights, **params) -> ModelEntry:
    return ModelEntry(id="shaving_face-student-v1", kind="inprocess", adapter="student", version="v1",
                      tasks=["classify_windows"], roles=["classifier"], label_types=["temporal_segment"],
                      concept="shaving_face",
                      params={"weights": str(weights), "feature_model": "siglip-so400m", "pooling": "mean", **params})


@pytest.fixture
def setup(ctx, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    E = rng.normal(size=(40, D)).astype(np.float16)            # 10 s of frames at 4 fps
    fake = FakeFeatureClient(E, ctx.paths.emb / "siglip-so400m" / "v1.npy")
    fake.path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(student, "client_for", fake)
    return rng, E, fake


def req(windows, ids):
    return InferRequest(task="classify_windows", video_id="v1", frames_dir="/data/frames/v1", fps=4,
                        windows=windows, window_ids=ids)


def test_student_scores_match_window_means_head(ctx, tmp_path, setup):
    rng, E, fake = setup
    coef, b = rng.normal(size=D), 0.3
    np.savez(tmp_path / "w.npz", coef=coef, intercept=np.array([b]))
    c = client_for(student_entry(tmp_path / "w.npz"), ctx.cfg, ctx.paths, ctx.registry)   # LocalClient(StudentAdapter)
    windows = [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0)]                       # last one is past the end
    resp = c.infer(req(windows, [0, 1, 2, 3]))

    expected = sigmoid(window_means(E, windows[:3], 4).astype(np.float64) @ coef + b)
    assert [r.score for r in resp.results[:3]] == pytest.approx(expected.tolist())
    assert resp.results[3].score is None                       # no frames, no score
    assert [(r.t0, r.t1) for r in resp.results] == windows
    assert resp.artifacts["frame_emb"] == str(fake.path) and resp.artifacts["feature_model"] == "siglip-so400m"
    fr = fake.requests[0]
    assert (fr.task, fr.video_id, fr.frames_dir, fr.fps, fr.window_ids) == ("embed_windows", "v1",
                                                                         "/data/frames/v1", 4, [0, 1, 2, 3])
    assert fake.entries[0] is ctx.registry["siglip-so400m"]


def test_sklearn_shapes_and_optional_scaler(ctx, tmp_path, setup):
    rng, E, _ = setup
    coef, b = rng.normal(size=(1, D)), np.array([-0.2])      # LogisticRegression.coef_ / intercept_ shapes
    mu, sd = rng.normal(size=D), rng.uniform(0.5, 2.0, size=D)
    np.savez(tmp_path / "w.npz", coef=coef, intercept=b, x_mean=mu, x_scale=sd)
    a = student.StudentAdapter(student_entry(tmp_path / "w.npz"), ctx.cfg, ctx.paths, ctx.registry)
    res, _ = a.classify_windows(req([(0.0, 4.0), (4.0, 8.0)], [0, 1]))
    X = (window_means(E, [(0.0, 4.0), (4.0, 8.0)], 4).astype(np.float64) - mu) / sd
    assert [r.score for r in res] == pytest.approx(sigmoid(X @ coef[0] + b[0]).tolist())


def test_dimension_mismatch_and_bad_params(ctx, tmp_path, setup):
    np.savez(tmp_path / "w.npz", coef=np.zeros(D + 1), intercept=np.zeros(1))
    a = student.StudentAdapter(student_entry(tmp_path / "w.npz"), ctx.cfg, ctx.paths, ctx.registry)
    with pytest.raises(ValueError, match="dim"):
        a.classify_windows(req([(0.0, 4.0)], [0]))
    with pytest.raises(ValueError, match="pooling"):
        student.StudentAdapter(student_entry(tmp_path / "w.npz", pooling="attention"), ctx.cfg, ctx.paths, ctx.registry)
    e = student_entry(tmp_path / "w.npz")
    e.params.pop("feature_model")
    with pytest.raises(ValueError, match="feature_model"):
        student.StudentAdapter(e, ctx.cfg, ctx.paths, ctx.registry)
