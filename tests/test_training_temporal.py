"""Temporal student head: neighbour-window features, look-alike weighting, seed-only early stopping, and the same
registry / adapter / crossfit path as the linear student. Fakes only (no GPU, network or containers)."""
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
from autolabel.models.registry import ModelEntry, artifact_sha256
from autolabel.models.temporal_head import context_features, load_weights, member_logits, predict
from autolabel.training import TRAINERS, TemporalHeadTrainer, generate_config, get_trainer
from autolabel.training.temporal_trainer import sample_weights, temporal_config

C = "shaving_face"
D = 6
N_WIN = 12
# seed channels s0..s3, a pool video (silver) on its own channel, two test videos
SPLITS = {"s0": "seed", "s1": "seed", "s2": "seed", "s3": "seed", "p0": "pool", "t0": "test", "t1": "test"}
SMALL = {"members": 2, "val_folds": 2, "max_epochs": 40, "patience": 40, "proj": 8, "hidden": 8, "batch": 32,
         "lr": 1e-2, "dropout": 0.0, "input_dropout": 0.0, "context": 1}


def is_pos(vid: str, wid: int) -> bool:
    return wid % 4 in (1, 2)


def lookalike(vid: str, wid: int) -> bool:   # GT look-alike windows (holding_razor) right before shaving
    return wid % 4 == 0


class FakeEmbed:
    """embed_windows like the dual-encoder server: float16 per-frame embeddings in a real .npy."""

    def __init__(self, out_dir: Path, fpw: int):
        self.dir, self.fpw, self.calls = out_dir, fpw, []
        self.dir.mkdir(parents=True, exist_ok=True)

    def frames(self, vid: str, n: int) -> np.ndarray:
        rng = np.random.default_rng(zlib.crc32(vid.encode()))
        E = rng.normal(0.0, 0.2, (n, D))
        E[:, 0] += [1.0 if is_pos(vid, f // self.fpw) else -1.0 for f in range(n)]
        return E.astype(np.float16)

    def infer(self, req):
        assert req.task == "embed_windows"
        self.calls.append(req.video_id)
        E = self.frames(req.video_id, n_frames(req.frames_dir))
        path = self.dir / f"{req.video_id}.npy"
        np.save(path, E)
        return InferResponse(model_id="siglip-so400m", version="t", task=req.task,
                             results=[WindowResult(t0=a, t1=b) for a, b in req.windows], n_items=len(req.windows),
                             artifacts={"frame_emb": str(path), "fps": req.fps, "n_frames": len(E), "dim": D})


def segments(vid: str) -> list[dict]:
    out = []
    for i in range(N_WIN):
        if is_pos(vid, i):
            out.append({"t0": i * 4.0, "t1": i * 4.0 + 4.0, "label": C})
        elif lookalike(vid, i):
            out.append({"t0": i * 4.0, "t1": i * 4.0 + 4.0, "label": "holding_razor"})
    return out


@pytest.fixture
def setup(ctx, media, tmp_path, monkeypatch):
    st = ctx.store
    for vid, sp in SPLITS.items():
        media(vid, N_WIN, f"ch_{vid}")
        if sp != "pool":
            st.add_gt(C, vid, segments(vid), "ann", "gt", [(0.0, N_WIN * 4.0)])
    st.set_splits(C, SPLITS)
    rid = st.new_run(C, "label", pipeline={"id": "p", "label_type": "temporal_segment", "stages": []})
    st.add_predictions(rid, C, [{"video_id": "p0", "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": 0.5,
                                 "qc_status": "auto_pos" if is_pos("p0", i) else "auto_neg"} for i in range(N_WIN)])
    st.finish_run(rid)
    fake = FakeEmbed(tmp_path / "emb", int(ctx.fps * ctx.window_s))
    monkeypatch.setattr(ctx, "client", lambda mid: fake)
    ctx.cfg["resources"]["ram_min_free_gb"] = 0
    ctx.cfg.setdefault("training", {})["temporal"] = dict(SMALL)
    return build_dataset(ctx), fake


# ---- features + weights -------------------------------------------------------------------------------------------
def test_context_features_shift_by_whole_windows_and_pad_at_the_edges():
    E = np.repeat(np.arange(5, dtype=np.float32), 16)[:, None] * np.ones((1, 2), np.float32)   # frame value = window
    wins = [(i * 4.0, i * 4.0 + 4.0) for i in range(6)]                                       # window 5 has no frames
    X, ok = context_features(E, wins, 4, 4.0, 2, ("mean",))
    assert X.shape == (6, 5, 2) and ok.tolist() == [True] * 5 + [False]
    assert X[2, :, 0].tolist() == [0, 1, 2, 3, 4]
    assert X[0, :, 0].tolist() == [0, 0, 0, 1, 2]          # left edge repeats window 0
    assert X[4, :, 0].tolist() == [2, 3, 4, 4, 4]          # right edge repeats the last window with frames
    assert not X[5].any()
    # a request for one window scores like the whole video: context comes from the frames, not the request
    X1, _ = context_features(E, [wins[3]], 4, 4.0, 2, ("mean",))
    assert np.array_equal(X1[0], X[3])
    Xs, _ = context_features(E, wins[:1], 4, 4.0, 0, ("mean", "std"))
    assert Xs.shape == (1, 1, 4) and Xs[0, 0, 2:].tolist() == [0.0, 0.0]


def test_sample_weights_balance_classes_and_upweight_lookalikes():
    items = [{"label": C, "weight": 1.0}] * 2 + [{"label": "holding_razor", "weight": 1.0},
                                                 {"label": "background", "weight": 1.0},
                                                 {"label": "background", "weight": 0.5}]
    w = sample_weights(items, C, {"holding_razor": "x"}, temporal_config({"hard_negative_weight": 3.0}))
    assert w.mean() == pytest.approx(1.0)
    assert w[:2].sum() == pytest.approx(w[2:].sum())                 # positives and negatives weigh the same
    assert w[2] == pytest.approx(3 * w[3]) and w[3] == pytest.approx(2 * w[4])
    w2 = sample_weights(items, C, {"holding_razor": "x"},
                        temporal_config({"hard_negative_weights": {"holding_razor": 1.0}}))
    assert w2[2] == pytest.approx(w2[3])                               # per-class override
    with pytest.raises(ValueError, match="stats"):
        temporal_config({"stats": ["max"]})


# ---- trainer -----------------------------------------------------------------------------------------------------
def test_temporal_trainer_is_registered_and_configured():
    assert TRAINERS["temporal_head"] is TemporalHeadTrainer and get_trainer("temporal_head").name == "temporal_head"


def test_temporal_head_trains_a_student_entry_with_provenance(ctx, setup, tmp_path):
    info, fake = setup
    cfg_path = generate_config(ctx, info["manifest"], "temporal_head", tmp_path / "run")
    cfg = yaml.safe_load(cfg_path.read_text())
    assert cfg["trainer"] == "temporal_head" and cfg["temporal"]["context"] == 1 and cfg["temporal"]["members"] == 2
    res = TemporalHeadTrainer().train(ctx, info["manifest"], cfg_path)

    assert res["model_id"] == f"temporal-{C}-v1"
    mdir = ctx.paths.models / C / "student-v1"           # shares the student-v<N> numbering and discovery
    assert Path(res["model_yaml"]) == mdir / "model.yaml"
    d = yaml.safe_load(Path(res["model_yaml"]).read_text())
    entry = ModelEntry(id=d.pop("id"), **d)
    assert (entry.kind, entry.adapter, entry.concept, entry.version) == ("inprocess", "student", C,
                                                                         info["dataset_id"])
    assert entry.roles == ["classifier", "prefilter"] and entry.label_types == ["temporal_segment"]
    p = entry.params
    assert (p["head"], p["context"], p["stats"], p["window_s"], p["feature_model"]) == \
        ("temporal", 1, ["mean"], 4.0, "siglip-so400m")
    assert p["weights_sha256"] == artifact_sha256(p["weights"]) and len(p["weights_sha256"]) == 64
    assert p["feature_fingerprint"] == ctx.registry["siglip-so400m"].fingerprint()
    w = load_weights(p["weights"])
    assert w["w_proj"].shape == (2, D, 8) and w["w_hid"].shape == (2, 8 * 5, 8)   # 3 windows + 2 deltas

    metrics = json.loads((mdir / "metrics.json").read_text())
    assert metrics["trainer"] == "temporal_head" and metrics["dataset_sha256"] == info["sha256"]
    assert metrics["temporal"]["members"] == 2 and metrics["hard_negative_windows"]["holding_razor"] > 0
    assert metrics["train_by_source"] == {"gt": 4 * N_WIN, "silver": N_WIN}
    val = metrics["validation"]
    seed_channels = {f"ch_s{k}" for k in range(4)}
    for m in val["members"]:   # validation is carved from seed channels only, never pool or test
        assert set(m["groups"]) <= seed_channels and m["n_val"] > 0 and m["best_epoch"] >= 1
    assert sorted(g for m in val["members"] for g in m["groups"]) == sorted(seed_channels)
    assert val["val_oof_n"] == 4 * N_WIN and val["val_oof_ap"] > 0.9
    assert entry.metrics["ap"] > 0.9 and entry.metrics["n_test"] == 2 * N_WIN
    assert ctx.store.events(C, "train")[-1]["payload"]["model_id"] == entry.id


def test_temporal_head_is_served_identically_by_the_student_adapter(ctx, setup, monkeypatch):
    from autolabel.models.adapters import student as student_adapter
    from autolabel.models.client import client_for

    info, fake = setup
    entry = ModelEntry(**TemporalHeadTrainer().train(ctx, info["manifest"], None)["entry"])
    monkeypatch.setattr(student_adapter, "client_for", lambda e, cfg, paths, registry: fake)
    wins = [(i * 4.0, (i + 1) * 4.0) for i in range(N_WIN)]
    resp = client_for(entry, ctx.cfg, ctx.paths, ctx.registry).infer(InferRequest(
        task="classify_windows", video_id="t0", frames_dir=str(ctx.frames_dir("t0")), fps=4, windows=wins,
        window_ids=list(range(N_WIN))))
    X, _ = context_features(fake.frames("t0", N_WIN * 16), wins, 4, 4.0, 1, ("mean",))
    w = load_weights(entry.params["weights"])
    assert [r.score for r in resp.results] == pytest.approx(predict(X, w).tolist())
    assert member_logits(X, w).shape == (2, N_WIN)
    assert [r.score > 0.5 for r in resp.results] == [is_pos("t0", i) for i in range(N_WIN)]
    # windows past the last frame get no score, like the linear student
    past = client_for(entry, ctx.cfg, ctx.paths, ctx.registry).infer(InferRequest(
        task="classify_windows", video_id="t0", frames_dir=str(ctx.frames_dir("t0")), fps=4,
        windows=[(N_WIN * 4.0, N_WIN * 4.0 + 4.0)], window_ids=[N_WIN]))
    assert past.results[0].score is None


def test_temporal_head_rejects_changed_weights_backbone_and_missing_grid(ctx, setup):
    from autolabel.models.adapters.student import StudentAdapter

    info, _ = setup
    entry = ModelEntry(**TemporalHeadTrainer().train(ctx, info["manifest"], None)["entry"])
    feature = ctx.registry["siglip-so400m"]
    version, feature.version = feature.version, "other-backbone"
    with pytest.raises(ValueError, match="feature model changed"):
        StudentAdapter(entry, ctx.cfg, ctx.paths, ctx.registry)
    feature.version = version
    no_grid = ModelEntry(**{**entry.__dict__, "params": {k: v for k, v in entry.params.items() if k != "window_s"}})
    with pytest.raises(ValueError, match="window_s"):
        StudentAdapter(no_grid, ctx.cfg, ctx.paths, ctx.registry)
    Path(entry.params["weights"]).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="checksum mismatch"):
        StudentAdapter(entry, ctx.cfg, ctx.paths, ctx.registry)


def test_temporal_head_needs_seed_gt_to_validate(ctx, setup):
    info, _ = setup
    ctx.store.set_splits(C, {**SPLITS, **{f"s{k}": "pool" for k in range(4)}}, force=True)   # no seed left
    with pytest.raises(ValueError, match="no seed GT"):
        TemporalHeadTrainer().train(ctx, info["manifest"], None)


def test_crossfit_refits_the_temporal_recipe_without_each_seed_channel(ctx, setup, monkeypatch):
    from autolabel.orchestrator import crossfit as cf
    from autolabel.training import temporal_trainer

    info, _ = setup
    res = TemporalHeadTrainer().train(ctx, info["manifest"], None)
    entry = ModelEntry(**res["entry"])
    ctx.registry.entries[entry.id] = entry
    fits = []
    real = temporal_trainer.fit_ensemble

    def spy(X, y, w, groups, cand, folds, t, fit_mask=None):
        held = {g for g, f in zip(groups, fit_mask) if not f}
        fits.append((held, [list(f) for f in folds], t["members"], t["context"]))
        return real(X, y, w, groups, cand, folds, t, fit_mask=fit_mask)

    monkeypatch.setattr(temporal_trainer, "fit_ensemble", spy)
    seeds = [f"s{k}" for k in range(4)]
    out = cf.crossfit(ctx, entry, seeds, k=4, manage_models=False)
    assert out["head"] == "temporal" and out["k"] == 4 and out["dataset_id"] == info["dataset_id"]
    assert len(fits) == 4
    for held, folds, members, context in fits:
        assert len(held) == 1 and members == 2 and context == 1
        assert not held & {g for f in folds for g in f}          # inner validation never uses the held-out fold
    assert sorted(h for held, *_ in fits for h in held) == [f"ch_s{k}" for k in range(4)]
    assert all(out["scores"][v][i] is not None for v in seeds for i in range(N_WIN))
    hits = [(out["scores"][v][i] > 0.5) == is_pos(v, i) for v in seeds for i in range(N_WIN)]
    assert sum(hits) / len(hits) > 0.8


def test_cli_train_accepts_the_temporal_trainer():
    from autolabel import cli

    args = cli.build_parser().parse_args(["train", "--trainer", "temporal_head"])
    assert args.trainer == "temporal_head"
    args = cli.build_parser().parse_args(["benchmark", "--student", "student-v2,student-v3"])
    assert cli._csv(args.student) == ["student-v2", "student-v3"]


def test_loop_trains_the_configured_in_repo_trainer(ctx, monkeypatch):
    from autolabel.orchestrator import agent

    class St:
        loop = {}

        def need(self, key, step):
            return {"dataset_id": "d", "manifest": "m"}

    used = []

    class Fake:
        name = "temporal_head"

        def train(self, c, manifest, config):
            used.append(manifest)
            return {"entry": {"id": "temporal-x", "kind": "inprocess", "adapter": "student", "version": "d",
                              "tasks": ["classify_windows"], "roles": ["classifier"],
                              "label_types": ["temporal_segment"], "concept": C}}

    import autolabel.training as training

    monkeypatch.setattr(training, "get_trainer", lambda name: used.append(name) or Fake())
    monkeypatch.setattr(training, "generate_config", lambda *a, **k: "cfg.yaml")
    ctx.cfg.setdefault("training", {})["trainer"] = "temporal_head"
    out = agent.step_train(ctx, St())
    assert used == ["temporal_head", "m"] and out["model_id"] == "temporal-x"
    ctx.cfg["training"]["trainer"] = "external"
    with pytest.raises(ValueError, match="in-repo student"):
        agent.step_train(ctx, St())


def test_pool_context_mode_trains_and_serves_the_same_scores(ctx, setup, monkeypatch):
    from autolabel.models.adapters import student as student_adapter
    from autolabel.models.client import client_for

    info, fake = setup
    ctx.cfg["training"]["temporal"]["context_mode"] = "pool"
    res = TemporalHeadTrainer().train(ctx, info["manifest"], None)
    entry = ModelEntry(**res["entry"])
    assert entry.params["context_mode"] == "pool"
    w = load_weights(entry.params["weights"])
    assert w["w_hid"].shape == (2, 8 * 3, 8)          # centre, neighbour mean, difference
    monkeypatch.setattr(student_adapter, "client_for", lambda e, cfg, paths, registry: fake)
    wins = [(i * 4.0, (i + 1) * 4.0) for i in range(N_WIN)]
    resp = client_for(entry, ctx.cfg, ctx.paths, ctx.registry).infer(InferRequest(
        task="classify_windows", video_id="t1", frames_dir=str(ctx.frames_dir("t1")), fps=4, windows=wins,
        window_ids=list(range(N_WIN))))
    X, _ = context_features(fake.frames("t1", N_WIN * 16), wins, 4, 4.0, 1, ("mean",))
    assert [r.score for r in resp.results] == pytest.approx(predict(X, w, "pool").tolist())
    # the saved weights reproduce the trainer's own test scores (torch forward == numpy forward)
    assert res["metrics"]["test"]["ap"] == pytest.approx(entry.metrics["ap"])
    with pytest.raises(ValueError, match="context_mode"):
        temporal_config({"context_mode": "attention"})
