"""Feedback memory store: every reviewed window (consolidated verdict) as a retrievable few-shot item.

Why a separate SQLite file (data/memory.sqlite) instead of a table in the label store: the memory is derived data
(rebuilt from store.reviews + predictions by sync_from_reviews at any time), it holds binary vectors, and keeping
it apart leaves the label store's schema and lineage untouched.

Item = one window of one video for one concept (newest consolidated review wins when a window was reviewed in
several runs): verdict, the model's answer at review time (label, score), reviewers, review time, the middle
4 fps frame as keyframe, and the window embedding (mean of the feature model's frame embeddings, L2-normalised,
float16 blob). Consolidation follows the feedback loop's rule: majority over reviewers, 'unsure' abstains, ties and
unsure-only windows give no item. Test-split videos never become memory (the test split is frozen GT).
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autolabel.media.video import window_frames
from autolabel.schema import UNSURE
from autolabel.store import now

log = logging.getLogger(__name__)

DEFAULT_EMB_MODEL = "siglip-so400m"

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_items(concept TEXT, video_id TEXT, t0 REAL, t1 REAL, window_id INTEGER,
  run_id TEXT, prediction_id INTEGER, pipeline_id TEXT, verdict TEXT, model_label TEXT, model_score REAL,
  reviewers TEXT, reviewed_at TEXT, keyframe TEXT, emb_model TEXT, dim INTEGER, vec BLOB, updated_at TEXT,
  PRIMARY KEY(concept, video_id, t0, t1));
CREATE INDEX IF NOT EXISTS memory_concept_idx ON memory_items(concept, emb_model);
"""


def memory_path(ctx) -> Path:
    return ctx.paths.data / "memory.sqlite"


@dataclass
class MemoryItem:
    concept: str
    video_id: str
    t0: float
    t1: float
    verdict: str
    window_id: int | None = None
    run_id: str | None = None
    prediction_id: int | None = None
    pipeline_id: str | None = None
    model_label: str | None = None
    model_score: float | None = None
    reviewers: list = field(default_factory=list)
    reviewed_at: str = ""
    keyframe: str | None = None
    emb_model: str | None = None
    vec: np.ndarray | None = None

    @property
    def id(self) -> str:
        return f"{self.video_id}:{self.window_id if self.window_id is not None else f'{self.t0:g}'}"

    @property
    def model_yes(self) -> bool | None:
        return None if self.model_score is None else self.model_score >= 0.5

    def confusable(self, positive_label: str) -> bool:
        """A hard negative: the model said yes, the reviewer said something else."""
        return self.model_yes is True and self.verdict != positive_label

    def same_review(self, o: "MemoryItem") -> bool:
        return (self.prediction_id, self.verdict, self.model_label, self.model_score, self.reviewed_at,
                sorted(self.reviewers)) == (o.prediction_id, o.verdict, o.model_label, o.model_score, o.reviewed_at,
                                            sorted(o.reviewers))


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=60)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    # ---- writes -----------------------------------------------------------------------------------------
    def upsert(self, items: list[MemoryItem]) -> int:
        rows = []
        for it in items:
            vec = None if it.vec is None else np.asarray(it.vec, dtype=np.float16).tobytes()
            dim = None if it.vec is None else int(np.asarray(it.vec).shape[-1])
            rows.append((it.concept, it.video_id, float(it.t0), float(it.t1), it.window_id, it.run_id,
                         it.prediction_id, it.pipeline_id, it.verdict, it.model_label, it.model_score,
                         json.dumps(sorted(it.reviewers)), it.reviewed_at, it.keyframe,
                         it.emb_model if it.vec is not None else None, dim, vec, now()))
        with self._lock:
            self.db.executemany(
                "INSERT INTO memory_items(concept, video_id, t0, t1, window_id, run_id, prediction_id, pipeline_id, "
                "verdict, model_label, model_score, reviewers, reviewed_at, keyframe, emb_model, dim, vec, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(concept, video_id, t0, t1) DO UPDATE SET "
                "window_id=excluded.window_id, run_id=excluded.run_id, prediction_id=excluded.prediction_id, "
                "pipeline_id=excluded.pipeline_id, verdict=excluded.verdict, model_label=excluded.model_label, "
                "model_score=excluded.model_score, reviewers=excluded.reviewers, reviewed_at=excluded.reviewed_at, "
                "keyframe=excluded.keyframe, emb_model=excluded.emb_model, dim=excluded.dim, vec=excluded.vec, "
                "updated_at=excluded.updated_at", rows)
            self.db.commit()
        return len(rows)

    def delete(self, concept: str, keys: list[tuple[str, float, float]]) -> int:
        with self._lock:
            self.db.executemany("DELETE FROM memory_items WHERE concept=? AND video_id=? AND t0=? AND t1=?",
                                [(concept, v, float(a), float(b)) for v, a, b in keys])
            self.db.commit()
        return len(keys)

    # ---- reads ------------------------------------------------------------------------------------------
    @staticmethod
    def _item(r) -> MemoryItem:
        vec = None
        if r["vec"] is not None:
            vec = np.frombuffer(r["vec"], dtype=np.float16).astype(np.float32)
        return MemoryItem(concept=r["concept"], video_id=r["video_id"], t0=r["t0"], t1=r["t1"], verdict=r["verdict"],
                          window_id=r["window_id"], run_id=r["run_id"], prediction_id=r["prediction_id"],
                          pipeline_id=r["pipeline_id"], model_label=r["model_label"], model_score=r["model_score"],
                          reviewers=json.loads(r["reviewers"] or "[]"), reviewed_at=r["reviewed_at"] or "",
                          keyframe=r["keyframe"], emb_model=r["emb_model"], vec=vec)

    def items(self, concept: str, emb_model: str | None = None, with_vectors_only: bool = False) -> list[MemoryItem]:
        sql, args = "SELECT * FROM memory_items WHERE concept=?", [concept]
        if emb_model:
            sql += " AND emb_model=?"
            args.append(emb_model)
        if with_vectors_only:
            sql += " AND vec IS NOT NULL"
        with self._lock:
            rows = self.db.execute(sql + " ORDER BY video_id, t0", args).fetchall()
        return [self._item(r) for r in rows]

    def matrix(self, concept: str, emb_model: str) -> tuple[list[MemoryItem], np.ndarray]:
        """Items with a vector of `emb_model` and their [N, D] float32 matrix (most common dim only)."""
        its = self.items(concept, emb_model, with_vectors_only=True)
        if not its:
            return [], np.zeros((0, 0), dtype=np.float32)
        dim = Counter(len(i.vec) for i in its).most_common(1)[0][0]
        its = [i for i in its if len(i.vec) == dim]
        return its, np.stack([i.vec for i in its]).astype(np.float32)

    def count(self, concept: str) -> int:
        with self._lock:
            return int(self.db.execute("SELECT COUNT(*) FROM memory_items WHERE concept=?", (concept,)).fetchone()[0])

    def signature(self, concept: str) -> tuple:
        """Changes whenever items of the concept change (cheap check before reloading the matrix)."""
        with self._lock:
            r = self.db.execute("SELECT COUNT(*), MAX(updated_at), TOTAL(rowid) FROM memory_items WHERE concept=?",
                                (concept,)).fetchone()
        return tuple(r)

    def stats(self, concept: str) -> dict:
        its = self.items(concept)
        return {"items": len(its), "with_vector": sum(i.vec is not None for i in its),
                "videos": len({i.video_id for i in its}), "verdicts": dict(Counter(i.verdict for i in its)),
                "model_yes": sum(i.model_yes is True for i in its), "emb_models": dict(Counter(i.emb_model for i in its)),
                "newest_review": max((i.reviewed_at for i in its), default=None)}


# ---- sync from the label store --------------------------------------------------------------------------------
def consolidate(rows: list[dict]) -> list[dict]:
    """One verdict per prediction: majority over reviewers ('unsure' abstains, ties dropped).

    rows: review rows with prediction fields (id, video_id, t0, t1, ...), reviewer, verdict, reviewed_at."""
    by_pred: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_pred[r["id"]].append(r)
    out = []
    for rs in by_pred.values():
        votes = Counter(r["verdict"] for r in rs if r["verdict"] and r["verdict"] != UNSURE).most_common()
        if not votes or (len(votes) > 1 and votes[0][1] == votes[1][1]):
            continue
        w = dict(rs[0])
        w.update(verdict=votes[0][0], reviewers=sorted({r["reviewer"] for r in rs}),
                 reviewed_at=max(str(r.get("reviewed_at") or "") for r in rs))
        out.append(w)
    return out


def _review_rows(ctx) -> list[dict]:
    return ctx.store.q(
        "SELECT r.reviewer, r.verdict, r.created_at AS reviewed_at, p.id, p.run_id, p.video_id, p.t0, p.t1, "
        "p.window_id, p.score, p.raw_score, p.label FROM reviews r JOIN predictions p ON p.id = r.prediction_id "
        "WHERE p.concept=?", (ctx.concept,))


def keyframe(ctx, video_id: str, t0: float, t1: float) -> str | None:
    frames = window_frames(ctx.frames_dir(video_id), ctx.fps, t0, t1)
    return frames[len(frames) // 2] if frames else None


def sync_from_reviews(ctx, mem: MemoryStore | None = None, emb_model: str = DEFAULT_EMB_MODEL, compute: bool = True,
                      ensure=None) -> dict:
    """Bring the memory in line with the label store's reviews; returns counts.

    New or changed windows get their embedding (cache, else `emb_model` embed_windows when compute=True; a failure
    stores the item without a vector and is retried by the next sync). Windows whose consensus disappeared (a tie,
    unsure only, or now in the test split) are removed."""
    from autolabel.memory.embed import window_embeddings

    own = mem is None
    mem = mem or MemoryStore(memory_path(ctx))
    try:
        concept = ctx.concept
        test = set(ctx.store.split_videos(concept, "test"))
        all_rows = _review_rows(ctx)
        rows = [r for r in all_rows if r["video_id"] not in test]
        wins = consolidate(rows)
        latest: dict[tuple, dict] = {}
        for w in wins:   # a window reviewed in several runs: the newest consolidated review wins
            k = (w["video_id"], float(w["t0"]), float(w["t1"]))
            if k not in latest or (w["reviewed_at"], w["id"]) > (latest[k]["reviewed_at"], latest[k]["id"]):
                latest[k] = w
        pipelines: dict[str, str | None] = {}

        def pipeline_id(run_id):
            if run_id not in pipelines:
                run = ctx.store.run(run_id) or {}
                pipelines[run_id] = (run.get("pipeline") or {}).get("id")
            return pipelines[run_id]

        have = {(i.video_id, float(i.t0), float(i.t1)): i for i in mem.items(concept)}
        stale = [k for k in have if k not in latest]
        todo: dict[str, list[MemoryItem]] = defaultdict(list)
        n = Counter(unchanged=0)
        for k, w in latest.items():
            raw = w["raw_score"] if w["raw_score"] is not None else w["score"]
            it = MemoryItem(concept=concept, video_id=w["video_id"], t0=float(w["t0"]), t1=float(w["t1"]),
                            verdict=w["verdict"], window_id=w["window_id"], run_id=w["run_id"], prediction_id=w["id"],
                            pipeline_id=pipeline_id(w["run_id"]), model_label=w["label"],
                            model_score=None if raw is None else float(raw), reviewers=w["reviewers"],
                            reviewed_at=w["reviewed_at"], keyframe=keyframe(ctx, w["video_id"], w["t0"], w["t1"]),
                            emb_model=emb_model)
            old = have.get(k)
            if old is not None and old.same_review(it) and old.vec is not None and old.emb_model == emb_model:
                n["unchanged"] += 1
                continue
            todo[it.video_id].append(it)
        for vid, its in todo.items():
            try:
                X = window_embeddings(ctx, vid, [(i.t0, i.t1) for i in its], emb_model, compute=compute,
                                      ensure=ensure)
            except Exception as e:   # noqa: BLE001 - no embedding now: keep the item, retry next sync
                log.warning("memory: no %s embeddings for %s (%s: %s)", emb_model, vid, type(e).__name__, e)
                X = None
            for j, it in enumerate(its):
                it.vec = None if X is None or not np.any(X[j]) else X[j]
            n["no_vector"] += sum(i.vec is None for i in its)
        upd = [i for its in todo.values() for i in its]
        mem.upsert(upd)
        mem.delete(concept, stale)
        out = {"windows": len(latest), "upserted": len(upd), "removed": len(stale), "unchanged": n["unchanged"],
               "no_vector": n["no_vector"], "test_split_reviews_skipped": len(all_rows) - len(rows)}
        if upd or stale:
            ctx.store.log(concept, "memory_sync", out)
        return out
    finally:
        if own:
            mem.close()
