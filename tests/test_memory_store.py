"""Feedback memory store: reviews -> items (consensus, embeddings from the emb cache, test split never memory)."""
from __future__ import annotations

import numpy as np
import pytest

from autolabel.memory.store import MemoryItem, MemoryStore, consolidate, memory_path, sync_from_reviews
from autolabel.models.adapters.dual_encoder import emb_dir

DIM = 8
EMB = "siglip-so400m"


# ---- helpers shared by the memory tests (imported by test_memory_*.py) -----------------------------------------
def unit(k: int, dim: int = DIM, eps: float = 0.0) -> np.ndarray:
    v = np.full(dim, eps, dtype=np.float32)
    v[k % dim] = 1.0
    return v / np.linalg.norm(v)


def write_emb(ctx, vid: str, window_vecs: list[np.ndarray]) -> None:
    """Per-frame SigLIP cache for a video whose window i frames all equal window_vecs[i] (16 frames / window)."""
    per = int(ctx.fps * ctx.window_s)
    E = np.concatenate([np.repeat(np.asarray(v, np.float32)[None], per, 0) for v in window_vecs]).astype(np.float16)
    d = emb_dir(ctx.paths.emb, ctx.registry[EMB])
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{vid}.npy", E)


def label_run(ctx, rows: list[dict]) -> tuple[str, dict]:
    """A label run with predictions; rows: {video_id, window_id, score, label}. Returns (run_id, {(vid, wid): id})."""
    run = ctx.store.new_run(ctx.concept, "label", {"id": "vlm:qwen3vl-8b"}, {})
    ctx.store.add_predictions(run, ctx.concept, [
        {"video_id": r["video_id"], "t0": 4.0 * r["window_id"], "t1": 4.0 * r["window_id"] + 4,
         "window_id": r["window_id"], "score": r["score"], "raw_score": r["score"], "label": r.get("label")}
        for r in rows])
    ctx.store.finish_run(run, "done", {})
    ids = {(p["video_id"], p["window_id"]): p["id"] for p in ctx.store.predictions(run)}
    return run, ids


def review(ctx, run: str, ids: dict, verdicts: dict, reviewer: str = "alice") -> None:
    ctx.store.add_reviews([{"prediction_id": ids[k], "run_id": run, "reviewer": reviewer, "verdict": v}
                           for k, v in verdicts.items()])


# ---- tests ------------------------------------------------------------------------------------------------------
def test_consolidate_majority_unsure_abstains_ties_dropped():
    base = {"video_id": "v", "t0": 0.0, "t1": 4.0}
    rows = [{**base, "id": 1, "reviewer": "a", "verdict": "shaving_face", "reviewed_at": "2026-01-01T00:00:00"},
            {**base, "id": 1, "reviewer": "b", "verdict": "shaving_face", "reviewed_at": "2026-01-02T00:00:00"},
            {**base, "id": 1, "reviewer": "c", "verdict": "beard_trimmer", "reviewed_at": "2026-01-01T00:00:00"},
            {**base, "id": 2, "reviewer": "a", "verdict": "unsure", "reviewed_at": ""},
            {**base, "id": 3, "reviewer": "a", "verdict": "background", "reviewed_at": ""},
            {**base, "id": 3, "reviewer": "b", "verdict": "beard_trimmer", "reviewed_at": ""},
            {**base, "id": 4, "reviewer": "a", "verdict": "unsure", "reviewed_at": ""},
            {**base, "id": 4, "reviewer": "b", "verdict": "background", "reviewed_at": ""}]
    out = {w["id"]: w for w in consolidate(rows)}
    assert set(out) == {1, 4}
    assert out[1]["verdict"] == "shaving_face" and out[1]["reviewers"] == ["a", "b", "c"]
    assert out[1]["reviewed_at"] == "2026-01-02T00:00:00"
    assert out[4]["verdict"] == "background"


def test_store_roundtrip_float16_vectors(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    it = MemoryItem(concept="c", video_id="v", t0=4.0, t1=8.0, verdict="background", window_id=1, model_score=0.7,
                    model_label="shaving_face", reviewers=["b", "a"], reviewed_at="t", emb_model=EMB, vec=unit(2))
    mem.upsert([it, MemoryItem(concept="c", video_id="w", t0=0.0, t1=4.0, verdict="background")])
    items, X = mem.matrix("c", EMB)
    assert [i.id for i in items] == ["v:1"] and X.shape == (1, DIM) and X.dtype == np.float32
    assert X[0] == pytest.approx(unit(2), abs=1e-3)
    assert items[0].reviewers == ["a", "b"] and items[0].model_yes is True and items[0].confusable("shaving_face")
    assert mem.count("c") == 2 and mem.stats("c")["with_vector"] == 1
    sig = mem.signature("c")
    mem.delete("c", [("w", 0.0, 4.0)])
    assert mem.count("c") == 1 and mem.signature("c") != sig


def test_sync_from_reviews(ctx, media):
    for v, ch in (("p1", "a"), ("p2", "b"), ("t1", "c")):
        media(v, 3, channel=ch)
        write_emb(ctx, v, [unit(0), unit(1), unit(2)])
    ctx.store.set_splits(ctx.concept, {"p1": "pool", "p2": "pool", "t1": "test"})
    run, ids = label_run(ctx, [{"video_id": v, "window_id": i, "score": s, "label": lab}
                               for v in ("p1", "p2", "t1")
                               for i, s, lab in ((0, 0.9, "shaving_face"), (1, 0.2, "other"), (2, 0.6, "shaving_face"))])
    review(ctx, run, ids, {("p1", 0): "beard_trimmer", ("p1", 1): "background", ("p2", 2): "shaving_face",
                           ("t1", 0): "shaving_face", ("p2", 0): "unsure"})
    review(ctx, run, ids, {("p1", 1): "shaving_face"}, reviewer="bob")   # 1-1 tie -> no item

    out = sync_from_reviews(ctx)
    assert out["upserted"] == 2 and out["removed"] == 0 and out["no_vector"] == 0
    assert out["test_split_reviews_skipped"] == 1
    mem = MemoryStore(memory_path(ctx))
    items = {i.id: i for i in mem.items(ctx.concept)}
    assert set(items) == {"p1:0", "p2:2"}                         # tie, unsure-only and test-split dropped
    it = items["p1:0"]
    assert it.verdict == "beard_trimmer" and it.model_label == "shaving_face" and it.model_score == pytest.approx(0.9)
    assert it.confusable(ctx.spec.positive_label) and it.pipeline_id == "vlm:qwen3vl-8b"
    assert it.vec == pytest.approx(unit(0), abs=1e-3) and it.emb_model == EMB
    assert it.keyframe and it.keyframe.endswith("000009.jpg")      # middle frame of window 0 (frames 1..16)

    assert sync_from_reviews(ctx)["upserted"] == 0                 # idempotent
    review(ctx, run, ids, {("p1", 0): "shaving_face"})             # alice changes her verdict
    review(ctx, run, ids, {("p2", 2): "background"}, reviewer="bob")   # 1-1 tie now: item removed
    out = sync_from_reviews(ctx)
    assert out["upserted"] == 1 and out["removed"] == 1
    items = {i.id: i for i in mem.items(ctx.concept)}
    assert set(items) == {"p1:0"} and items["p1:0"].verdict == "shaving_face"


def test_sync_computes_missing_embeddings_and_retries_failures(ctx, media, monkeypatch, tmp_path):
    media("p1", 2)
    ctx.store.set_splits(ctx.concept, {"p1": "pool"})
    run, ids = label_run(ctx, [{"video_id": "p1", "window_id": 0, "score": 0.8, "label": "shaving_face"}])
    review(ctx, run, ids, {("p1", 0): "applying_lather"})

    def broken(mid):
        raise ConnectionError("siglip down")
    monkeypatch.setattr(ctx, "client", broken)
    assert sync_from_reviews(ctx)["no_vector"] == 1               # kept without a vector
    assert MemoryStore(memory_path(ctx)).matrix(ctx.concept, EMB)[0] == []

    from autolabel.models.contract import InferResponse

    class Embedder:
        calls = 0

        def infer(self, req):
            Embedder.calls += 1
            assert req.task == "embed_windows" and req.video_id == "p1"
            write_emb(ctx, "p1", [unit(3), unit(4)])
            path = emb_dir(ctx.paths.emb, ctx.registry[EMB]) / "p1.npy"
            return InferResponse(model_id=EMB, version="t", task=req.task, artifacts={"frame_emb": str(path)})
    started = []
    monkeypatch.setattr(ctx, "client", lambda mid: Embedder())
    out = sync_from_reviews(ctx, ensure=started.append)
    assert out["upserted"] == 1 and out["no_vector"] == 0 and Embedder.calls == 1 and started == [EMB]
    items, X = MemoryStore(memory_path(ctx)).matrix(ctx.concept, EMB)
    assert [i.id for i in items] == ["p1:0"] and X[0] == pytest.approx(unit(3), abs=1e-3)
