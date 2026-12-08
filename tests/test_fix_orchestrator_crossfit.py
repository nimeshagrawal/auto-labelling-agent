"""Students are judged on seed GT out-of-fold (crossfit), bake-offs run on seed only, --models keeps students.

The world: 4 seed channels whose positive windows each point along their own embedding dimension, so a head
trained on all of them is perfect in-sample, while a head that never saw a channel cannot recognise its positives.
That is the memorisation a student's in-sample seed score hides."""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from autolabel.datasets.build import build_dataset
from autolabel.eval.benchmark import benchmark
from autolabel.eval.metrics import window_metrics
from autolabel.media.video import n_frames
from autolabel.models.contract import InferResponse, WindowResult
from autolabel.models.features import sigmoid, window_means
from autolabel.models.registry import ModelEntry
from autolabel.orchestrator.bakeoff import run_bakeoff
from autolabel.orchestrator.crossfit import channel_folds, crossfit, student_oof_scores
from autolabel.orchestrator.executor import Executor
from autolabel.orchestrator.pipeline import Pipeline, Stage
from autolabel.orchestrator.planner import enumerate_candidates
from autolabel.training import StudentTrainer

C = "shaving_face"
LT = "temporal_segment"
D = 8
N = 10
SEED = {"s0": {1, 2, 3}, "s1": {4, 5, 6}, "s2": {0, 1, 7}, "s3": {2, 8, 9}}
CHAN = {"s0": 0, "s1": 1, "s2": 2, "s3": 3, "p0": 0, "t0": 4, "t1": 5}   # p0 is a pool video of s0's channel
POS = {**SEED, "p0": {0, 5}, "t0": {1, 2}, "t1": {6, 7}}
TEST = ("t0", "t1")


def is_pos(v: str, i: int) -> bool:
    return i in POS.get(v, ())


class FakeEmbed:
    """embed_windows like the dual-encoder server: per-frame float16 embeddings in a real .npy."""

    def __init__(self, out: Path, fpw: int):
        self.dir, self.fpw, self.calls = out, fpw, []
        out.mkdir(parents=True, exist_ok=True)

    def frames(self, vid: str, n: int) -> np.ndarray:
        rng = np.random.default_rng(zlib.crc32(vid.encode()))
        E = rng.normal(0.0, 0.3, (n, D))
        for f in range(n):
            if is_pos(vid, f // self.fpw):
                E[f, CHAN[vid]] += 2.0   # each channel's positives along its own dimension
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


class Counted:
    def __init__(self, inner):
        self.inner, self.requests = inner, []

    def infer(self, req):
        self.requests.append(req)
        return self.inner.infer(req)


def vlm_fn(v, i):   # AP 0.95-ish on seed: one look-alike above one positive
    if (v, i) == ("s1", 0):
        return 0.85
    if (v, i) == ("s1", 4):
        return 0.8
    return 0.9 if is_pos(v, i) else 0.1


@pytest.fixture
def world(ctx, media, fake_client, monkeypatch, tmp_path):
    st = ctx.store
    splits = {v: "seed" for v in SEED} | {"p0": "pool"} | {v: "test" for v in TEST}
    for v, sp in splits.items():
        media(v, N, f"ch{CHAN[v]}")
        if sp != "pool":
            st.add_gt(C, v, [{"t0": i * 4.0, "t1": i * 4.0 + 4.0, "label": C} for i in sorted(POS[v])], "ann", "gt",
                      [(0.0, N * 4.0)])
    st.set_splits(C, splits)
    rid = st.new_run(C, "label", pipeline={"id": "p", "label_type": LT, "stages": []})   # silver for p0
    st.add_predictions(rid, C, [{"video_id": "p0", "t0": i * 4.0, "t1": i * 4.0 + 4.0, "score": 0.5,
                                 "qc_status": "auto_pos" if is_pos("p0", i) else "auto_neg"} for i in range(N)])
    st.finish_run(rid)
    ctx.cfg["resources"]["ram_min_free_gb"] = 0
    emb = FakeEmbed(tmp_path / "emb", int(ctx.fps * ctx.window_s))
    clients = {"siglip-so400m": emb}
    monkeypatch.setattr(ctx, "client", lambda mid: clients[mid])
    info = build_dataset(ctx)
    res = StudentTrainer().train(ctx, info["manifest"], None)
    entry = ModelEntry(**res["entry"])
    ctx.registry.entries[entry.id] = entry
    student = Counted(fake_client(entry.id, lambda v, i: 0.95 if is_pos(v, i) else 0.05))   # in-sample stand-in
    clients.update({entry.id: student, "qwen3vl-8b": Counted(fake_client("qwen3vl-8b", vlm_fn))})
    return {"entry": entry, "emb": emb, "student": student, "clients": clients, "dataset": info}


def head_scores(entry, emb, vid: str) -> list[float]:
    """What the trained student itself scores on a video (its in-sample seed scores)."""
    head = np.load(entry.params["weights"])
    F = window_means(emb.frames(vid, N * 16), [(i * 4.0, i * 4.0 + 4.0) for i in range(N)], 4).astype(np.float64)
    return sigmoid(F @ head["coef"].astype(np.float64) + float(head["intercept"][0])).tolist()


def ap(scores: dict) -> float:
    labels = [C if is_pos(v, i) else "background" for v in SEED for i in range(N)]
    return window_metrics(labels, [scores[v][i] for v in SEED for i in range(N)], C)["ap"]


def test_fix_crossfit_holds_out_whole_channels_with_the_trainers_recipe(ctx, world, monkeypatch):
    from sklearn import linear_model

    fits = []
    real = linear_model.LogisticRegression

    class Spy(real):
        def fit(self, X, y, sample_weight=None):
            fits.append((len(X), self.C, self.class_weight))
            return super().fit(X, y, sample_weight=sample_weight)

    monkeypatch.setattr(linear_model, "LogisticRegression", Spy)
    entry, emb = world["entry"], world["emb"]
    out = crossfit(ctx, entry, list(SEED), k=5, manage_models=False)
    assert out["k"] == 4 and out["dataset_id"] == world["dataset"]["dataset_id"] and out["n_seed_in_train"] == 4
    assert sorted(g for f in out["folds"] for g in f["groups"]) == ["ch0", "ch1", "ch2", "ch3"]
    # 50 train windows (4 seed + 1 silver pool video); holding out ch0 also drops p0, the pool video of ch0
    n_train = {f["groups"][0]: f["n_train"] for f in out["folds"]}
    assert n_train == {"ch0": 30, "ch1": 40, "ch2": 40, "ch3": 40}
    assert sorted(n for n, _, _ in fits) == [30, 40, 40, 40]
    assert {(c, cw) for _, c, cw in fits} == {(0.5, "balanced")}   # the trainer's C and class_weight

    # the ch0 fold equals a head fitted by hand on everything but ch0, applied to s0
    def feats(v):
        return window_means(emb.frames(v, N * 16), [(i * 4.0, i * 4.0 + 4.0) for i in range(N)], 4)
    X = np.concatenate([feats(v) for v in ("s1", "s2", "s3")])
    y = np.array([int(is_pos(v, i)) for v in ("s1", "s2", "s3") for i in range(N)])
    clf = real(C=0.5, class_weight="balanced", max_iter=3000).fit(X, y)
    want = sigmoid(feats("s0").astype(np.float64) @ clf.coef_[0].astype(np.float32).astype(np.float64)
                   + float(clf.intercept_.astype(np.float32)[0]))
    assert [out["scores"]["s0"][i] for i in range(N)] == pytest.approx(want.tolist(), abs=1e-6)

    # in-sample the trained head is perfect on seed; out-of-fold it cannot tell an unseen channel's positives
    in_sample = {v: head_scores(entry, emb, v) for v in SEED}
    assert ap(in_sample) == pytest.approx(1.0) and ap(out["scores"]) < 0.8
    assert student_oof_scores(ctx, entry, list(SEED), manage_models=False) == out["scores"]


def test_fix_channel_folds_are_deterministic_and_grouped(ctx, media):
    for v, ch in (("a", "x"), ("b", "x"), ("c", "y"), ("d", "z")):
        media(v, 1, ch)
    assert channel_folds(ctx, ["d", "c", "b", "a"], k=2) == [["x"], ["y", "z"]]
    assert channel_folds(ctx, ["a", "b"], k=5) == [["x"]]


def test_fix_bakeoff_scores_and_thresholds_students_out_of_fold(ctx, world):
    entry, student = world["entry"], world["student"]
    sid = entry.id
    ids = ["vlm:qwen3vl-8b", f"student:{sid}", f"cascade:{sid}>qwen3vl-8b@r0.95"]
    cands = [c for c in enumerate_candidates(ctx) if c.id in ids]
    assert sorted(c.id for c in cands) == sorted(ids)
    ex = Executor(ctx, manage_models=False)
    rep = run_bakeoff(ctx, candidates=cands, executor=ex)
    by = {r["id"]: r for r in rep["candidates"]}
    oof = student_oof_scores(ctx, entry, list(SEED), manage_models=False)

    assert student.requests == []                                # never scored on its own training videos
    assert rep["oof"][sid]["k"] == 4 and rep["oof"][sid]["dataset_id"] == world["dataset"]["dataset_id"]
    assert by[f"student:{sid}"]["value"] == pytest.approx(ap(oof))
    vlm_ap = by["vlm:qwen3vl-8b"]["value"]
    assert ap(oof) < vlm_ap < 1.0 == pytest.approx(ap({v: head_scores(entry, world["emb"], v) for v in SEED}))
    assert rep["chosen"] == "vlm:qwen3vl-8b"                     # in-sample, the free student would have won
    pos = [oof[v][i] for v in SEED for i in sorted(SEED[v])]
    assert by[f"cascade:{sid}>qwen3vl-8b@r0.95"]["thr"] == pytest.approx(float(np.quantile(pos, 0.05)))
    assert "out-of-fold" in open(rep["paths"]["md"]).read()

    # the out-of-fold scores were for this bake-off only: the executor serves the student's own outputs again
    ex.stage_outputs(Stage(sid, "classify_windows", "classifier", {}), "s0")
    assert len(student.requests) == 1


def test_fix_bakeoff_drops_a_student_whose_training_manifest_is_gone(ctx, world, tmp_path):
    d = tmp_path / "ghost"
    d.mkdir()
    ghost = ModelEntry(id="student-shaving_face-v9", kind="inprocess", adapter="student", version="shaving_face-v9",
                       tasks=["classify_windows"], roles=["classifier", "prefilter"], label_types=[LT], concept=C,
                       params={"weights": str(d / "head.npz"), "feature_model": "siglip-so400m"})
    ctx.registry.entries[ghost.id] = ghost
    cands = [c for c in enumerate_candidates(ctx)
             if c.id in ("vlm:qwen3vl-8b", f"student:{ghost.id}", f"cascade:{ghost.id}>qwen3vl-8b@r0.95")]
    rep = run_bakeoff(ctx, candidates=cands, executor=Executor(ctx, manage_models=False))
    assert [r["id"] for r in rep["candidates"]] == ["vlm:qwen3vl-8b"]
    assert set(rep["dropped"]) == {f"student:{ghost.id}", f"cascade:{ghost.id}>qwen3vl-8b@r0.95"}
    assert "no training manifest" in rep["dropped"][f"student:{ghost.id}"]
    with pytest.raises(ValueError, match="no candidate pipelines left"):
        run_bakeoff(ctx, candidates=[c for c in cands if ghost.id in c.id], executor=Executor(ctx, manage_models=False))


def test_fix_benchmark_student_cascade_threshold_from_out_of_fold_seed_scores(ctx, world):
    entry = world["entry"]
    sid = entry.id
    cascade = next(c for c in enumerate_candidates(ctx) if c.id == f"cascade:{sid}>qwen3vl-8b@r0.95")
    rep = benchmark(ctx, [cascade], executor=Executor(ctx, manage_models=False))
    r = rep["pipelines"][0]
    oof = student_oof_scores(ctx, entry, list(SEED), manage_models=False)
    pos_oof = [oof[v][i] for v in SEED for i in sorted(SEED[v])]
    pos_in = [head_scores(entry, world["emb"], v)[i] for v in SEED for i in sorted(SEED[v])]
    assert r["thr"] == pytest.approx(float(np.quantile(pos_oof, 0.05)))
    assert r["thr"] < float(np.quantile(pos_in, 0.05))         # in-sample positives would set it too high
    assert any("out-of-fold" in n for n in r["notes"]) and rep["oof"][sid]["k"] == 4
    assert {q.video_id for q in world["student"].requests} == set(TEST)   # the split itself: the real student


def test_fix_bakeoff_refuses_non_seed_videos_unless_allowed(ctx, world):
    cands = [c for c in enumerate_candidates(ctx) if c.id == "vlm:qwen3vl-8b"]
    ex = Executor(ctx, manage_models=False)
    with pytest.raises(ValueError, match=r"frozen test split \(2 test video\(s\): t0, t1\)"):
        run_bakeoff(ctx, video_ids=list(TEST), candidates=cands, executor=ex)
    with pytest.raises(ValueError, match=r"p0 \(pool\)"):
        run_bakeoff(ctx, video_ids=["s0", "p0"], candidates=cands, executor=ex)
    # the frozen test split is refused even with allow_non_seed (F1gap)
    with pytest.raises(ValueError, match="allow_non_seed does not override"):
        run_bakeoff(ctx, video_ids=["s0", "t0"], candidates=cands, executor=ex, allow_non_seed=True)
    assert ctx.store.runs(C, "bakeoff") == [] and ctx.store.get_state(C, "current_pipeline") is None

    ctx.store.add_gt(C, "p0", [{"t0": i * 4.0, "t1": i * 4.0 + 4.0, "label": C} for i in sorted(POS["p0"])], "ann",
                     "gt", [(0.0, N * 4.0)])   # hidden pool GT, admitted only with allow_non_seed
    rep = run_bakeoff(ctx, video_ids=["s0", "s1", "p0"], candidates=cands, executor=ex, allow_non_seed=True)
    run = ctx.store.run(rep["run_id"])
    assert run["params"]["allow_non_seed"] is True and run["params"]["non_seed_videos"] == ["p0"]
    assert rep["non_seed_videos"] == ["p0"] and "WARNING: allow_non_seed" in open(rep["paths"]["md"]).read()
    rep = run_bakeoff(ctx, candidates=cands, executor=ex)       # default: the seed split
    assert ctx.store.run(rep["run_id"])["params"]["allow_non_seed"] is False and rep["non_seed_videos"] == []


def test_fix_models_include_keeps_students_of_allowed_feature_models(ctx, tmp_path):
    def student(mid: str) -> ModelEntry:
        return ModelEntry(id=mid, kind="inprocess", adapter="student", version="ds-v1", tasks=["classify_windows"],
                          roles=["classifier", "prefilter"], label_types=[LT], concept=C,
                          params={"weights": "head.npz", "feature_model": "siglip-so400m"})

    sid = "student-shaving_face-v1"
    ctx.registry.entries[sid] = student(sid)
    ids = {c.id for c in enumerate_candidates(ctx, include=["siglip-so400m", "gdino-base", "qwen3vl-8b"])}
    fused = {f"fuse:{sid}+qwen3vl-8b", f"fuse:{sid}>qwen3vl-8b@r0.95"}   # student and VLM scores combined
    assert {f"student:{sid}", f"cascade:{sid}>qwen3vl-8b@r0.95", "zs:siglip-so400m",
            "cascade:siglip-so400m>qwen3vl-8b@r0.95", "vlm:qwen3vl-8b", "crops:gdino-base>qwen3vl-8b"} | fused == ids
    # the student's feature model not allowed -> no student candidates; the student named itself -> kept
    assert not [i for i in (c.id for c in enumerate_candidates(ctx, include=["clip-vit-l14", "qwen3vl-8b"]))
                if sid in i]
    ids = {c.id for c in enumerate_candidates(ctx, include=[sid, "qwen3vl-8b"])}
    assert ids == {f"student:{sid}", f"cascade:{sid}>qwen3vl-8b@r0.95", "vlm:qwen3vl-8b"} | fused
    # other stages still filtered: the internvl cascade needs internvl
    assert f"cascade:{sid}>internvl3.5-8b@r0.95" not in ids
    yaml.safe_dump({}, open(tmp_path / "x.yaml", "w"))   # (no registry files written by enumeration)
    assert not ctx.paths.registry_overlay.exists()
