"""Student trainer: logistic head on cached frame embeddings -> head.npz + registry entry + test metrics."""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from autolabel.datasets.build import build_dataset
from autolabel.media.video import n_frames
from autolabel.models.contract import InferRequest, InferResponse, WindowResult
from autolabel.models.features import sigmoid, window_means
from autolabel.models.registry import ModelEntry, Registry
from autolabel.resources import ResourceError
from autolabel.training import StudentTrainer, generate_config, run_training

C = "shaving_face"
D = 8
N_WIN = 9


def is_pos(vid: str, wid: int) -> bool:
    return wid % 3 == 0


class FakeEmbedClient:
    """embed_windows like the dual-encoder server: float16 per-frame embeddings written to a real .npy."""

    def __init__(self, out_dir: Path, frames_per_window: int):
        self.dir, self.fpw, self.calls = out_dir, frames_per_window, []
        self.truncate: dict[str, int] = {}     # video -> frames embedded (a stale/short embedding cache)
        self.dir.mkdir(parents=True, exist_ok=True)

    def frames(self, vid: str, n: int) -> np.ndarray:
        rng = np.random.default_rng(zlib.crc32(vid.encode()))
        E = rng.normal(0.0, 0.3, (n, D))
        E[:, 0] += [1.0 if is_pos(vid, f // self.fpw) else -1.0 for f in range(n)]   # separable along dim 0
        return E.astype(np.float16)

    def infer(self, req):
        assert req.task == "embed_windows" and req.fps == 4 and len(req.windows) == len(req.window_ids)
        self.calls.append(req.video_id)
        n = n_frames(req.frames_dir)
        E = self.frames(req.video_id, min(n, self.truncate.get(req.video_id, n)))
        path = self.dir / f"{req.video_id}.npy"
        np.save(path, E)
        return InferResponse(model_id="siglip-so400m", version="test", task=req.task,
                             results=[WindowResult(t0=a, t1=b) for a, b in req.windows], n_items=len(req.windows),
                             artifacts={"frame_emb": str(path), "fps": req.fps, "n_frames": len(E), "dim": D})


def gt_segments(vid: str) -> list[dict]:
    return [{"t0": i * 4.0, "t1": (i + 1) * 4.0, "label": C} for i in range(N_WIN) if is_pos(vid, i)]


@pytest.fixture
def setup(ctx, media, tmp_path, monkeypatch):
    """3 seed + 1 pool (silver) + 2 test videos; ctx.client returns the fake feature model."""
    st = ctx.store
    splits = {"s0": "seed", "s1": "seed", "s2": "seed", "p0": "pool", "t0": "test", "t1": "test"}
    for vid, sp in splits.items():
        media(vid, N_WIN, f"ch_{vid}")
        if sp != "pool":
            st.add_gt(C, vid, gt_segments(vid), "ann", "gt", [(0.0, N_WIN * 4.0)])
    st.set_splits(C, splits)
    rid = st.new_run(C, "label", pipeline={"id": "p", "label_type": "temporal_segment", "stages": []})
    st.add_predictions(rid, C, [{"video_id": "p0", "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": 0.5,
                                 "qc_status": "auto_pos" if is_pos("p0", i) else "auto_neg"} for i in range(N_WIN)])
    st.finish_run(rid)
    fake = FakeEmbedClient(tmp_path / "emb", int(ctx.fps * ctx.window_s))
    asked = []
    monkeypatch.setattr(ctx, "client", lambda mid: asked.append(mid) or fake)
    ctx.cfg["resources"]["ram_min_free_gb"] = 0
    info = build_dataset(ctx)
    return info, fake, asked


def test_student_trains_and_writes_a_registry_entry(ctx, setup, tmp_path):
    info, fake, asked = setup
    cfg = generate_config(ctx, info["manifest"], "student", tmp_path / "run")
    res = StudentTrainer().train(ctx, info["manifest"], cfg)

    assert asked == ["siglip-so400m"] and sorted(fake.calls) == ["p0", "s0", "s1", "s2", "t0", "t1"]  # once per video
    assert (res["n_train"], res["n_test"]) == (4 * N_WIN, 2 * N_WIN)
    assert res["model_id"] == f"student-{C}-v1"
    mdir = ctx.paths.models / C / "student-v1"
    assert Path(res["model_yaml"]) == mdir / "model.yaml"

    d = yaml.safe_load(Path(res["model_yaml"]).read_text())
    entry = ModelEntry(id=d.pop("id"), **d)
    assert (entry.id, entry.kind, entry.adapter, entry.version) == (res["model_id"], "inprocess", "student",
                                                                   info["dataset_id"])
    assert (entry.tasks, entry.roles, entry.label_types) == (["classify_windows"], ["classifier", "prefilter"],
                                                             ["temporal_segment"])
    assert entry.gpu_mem_gb == 0 and entry.concept == C
    assert entry.params["feature_model"] == "siglip-so400m" and entry.params["pooling"] == "mean"
    weights = Path(entry.params["weights"])
    assert weights.is_absolute() and weights == mdir / "head.npz"
    assert entry.metrics["ap"] == pytest.approx(1.0) and entry.metrics["seg_f1"] == pytest.approx(1.0)
    assert entry.metrics["n_test"] == 2 * N_WIN and entry.metrics["dataset_id"] == info["dataset_id"]

    head = np.load(weights)
    coef, b = head["coef"], head["intercept"]
    assert coef.shape == (D,) and b.shape == (1,)
    # the saved head reproduces the scores: what the student adapter computes from the same features
    F = window_means(fake.frames("t0", N_WIN * 16), [(i * 4.0, (i + 1) * 4.0) for i in range(N_WIN)], 4)
    p = sigmoid(F @ coef + b[0])
    assert all((p[i] > 0.5) == is_pos("t0", i) for i in range(N_WIN))

    metrics = json.loads((mdir / "metrics.json").read_text())
    assert metrics["test"]["ap"] == pytest.approx(1.0) and metrics["segments"]["n_gt_segments"] == 6
    assert metrics["train_by_source"] == {"gt": 3 * N_WIN, "silver": N_WIN}
    assert metrics["dataset_sha256"] == info["sha256"]

    # promotable as is: the registry overlay round-trips the entry
    ctx.registry.add_overlay(entry)
    assert Registry.load(overlay=ctx.paths.registry_overlay)[entry.id].params["weights"] == str(weights)
    # the next student gets the next version
    assert StudentTrainer().train(ctx, info["manifest"], cfg)["model_id"] == f"student-{C}-v2"
    assert ctx.store.events(C, "train")[-1]["payload"]["model_id"] == f"student-{C}-v2"


def test_trained_head_is_served_identically_by_the_student_adapter(ctx, setup, monkeypatch):
    from autolabel.models.adapters import student as student_adapter
    from autolabel.models.client import client_for

    info, fake, _ = setup
    entry = ModelEntry(**StudentTrainer().train(ctx, info["manifest"], None)["entry"])
    monkeypatch.setattr(student_adapter, "client_for", lambda e, cfg, paths, registry: fake)
    wins = [(i * 4.0, (i + 1) * 4.0) for i in range(N_WIN)]
    resp = client_for(entry, ctx.cfg, ctx.paths, ctx.registry).infer(InferRequest(
        task="classify_windows", video_id="t0", frames_dir=str(ctx.frames_dir("t0")), fps=4, windows=wins,
        window_ids=list(range(N_WIN))))
    head = np.load(entry.params["weights"])
    F = window_means(fake.frames("t0", N_WIN * 16), wins, 4).astype(np.float64)
    expected = sigmoid(F @ head["coef"].astype(np.float64) + float(head["intercept"][0]))
    assert [r.score for r in resp.results] == pytest.approx(expected.tolist())
    assert [r.score > 0.5 for r in resp.results] == [is_pos("t0", i) for i in range(N_WIN)]


def test_new_student_rejects_changed_weights_and_backbone(ctx, setup):
    from autolabel.models.adapters.student import StudentAdapter

    info, _, _ = setup
    entry = ModelEntry(**StudentTrainer().train(ctx, info["manifest"])["entry"])
    assert len(entry.params["weights_sha256"]) == 64
    assert entry.params["feature_fingerprint"] == ctx.registry["siglip-so400m"].fingerprint()
    feature = ctx.registry["siglip-so400m"]
    loaded = StudentAdapter(entry, ctx.cfg, ctx.paths, ctx.registry)
    version = feature.version
    feature.version = "other-backbone"
    with pytest.raises(ValueError, match="feature model changed"):
        StudentAdapter(entry, ctx.cfg, ctx.paths, ctx.registry)
    with pytest.raises(ValueError, match="feature model changed"):
        loaded.infer(InferRequest(task="classify_windows"))
    feature.version = version
    Path(entry.params["weights"]).write_bytes(b"replaced checkpoint")
    with pytest.raises(ValueError, match="checksum mismatch"):
        StudentAdapter(entry, ctx.cfg, ctx.paths, ctx.registry)


def test_student_rejects_mismatched_training_config_before_inference(ctx, setup, tmp_path):
    info, fake, _ = setup
    path = generate_config(ctx, info["manifest"], "student", tmp_path / "run")
    cfg = yaml.safe_load(path.read_text())
    cfg["dataset"]["sha256"] = "another-dataset"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="different dataset hashes"):
        StudentTrainer().train(ctx, info["manifest"], path)
    assert not fake.calls


def test_student_rejects_geometry_override_of_frozen_frames(ctx, setup, tmp_path):
    info, fake, _ = setup
    path = generate_config(ctx, info["manifest"], "student", tmp_path / "run")
    cfg = yaml.safe_load(path.read_text())
    cfg["fps"] = 8
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="geometry differs"):
        StudentTrainer().train(ctx, info["manifest"], path)
    assert not fake.calls


def test_windows_past_the_last_embedded_frame_are_dropped(ctx, setup):
    info, fake, _ = setup
    fake.truncate = {"t1": 5 * 16}      # only t1's first 5 windows have frame embeddings
    res = StudentTrainer().train(ctx, info["manifest"], None)
    assert res["n_test"] == N_WIN + 5 and res["metrics"]["dropped_no_frames"] == {"train": 0, "test": N_WIN - 5}
    assert res["metrics"]["test"]["n"] == N_WIN + 5


def test_run_training_one_call(ctx, setup):
    info, _, _ = setup
    res = run_training(ctx, "student")
    assert res["trainer"] == "student" and Path(res["config"]).parent.name == f"{info['dataset_id']}-student"
    assert res["metrics"]["summary"]["ap"] == pytest.approx(1.0)


def test_student_checks_ram_before_loading_features(ctx, setup):
    info, fake, _ = setup
    ctx.cfg["resources"]["ram_min_free_gb"] = 10**9
    with pytest.raises(ResourceError):
        StudentTrainer().train(ctx, info["manifest"], None)
    assert fake.calls == []
