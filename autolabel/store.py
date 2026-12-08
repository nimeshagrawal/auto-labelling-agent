"""Label store (SQLite): one schema for every label, with lineage.

Tables
  videos            source media (one row per video, any concept)
  concept_videos    which videos belong to a concept, where they came from, how far they got
  gt_segments       human labels (source = 'gt' for annotated GT videos, 'review' for QC verdicts)
  gt_coverage       which time ranges a human actually looked at (absence of a segment = background)
  splits            frozen seed / pool / test assignment (by channel), never silently changed
  runs              every pipeline execution (bake-off, label, benchmark) with its pipeline JSON
  predictions       per-window model output + per-stage scores + QC routing status
  reviews           human (or simulated) verdicts on routed windows (+ the look-alike a reviewer named for a
                    background verdict, `other:<name>` in the review CSV)
  thresholds        QC band per concept+pipeline, versioned by the feedback loop
  model_scores      measured quality of each library model per concept (bake-off, feedback, benchmark)
  concept_state     key/value state: current pipeline, prompt notes, champion, students
  datasets          frozen dataset versions (manifest path + sha256)
  net_ledger        bytes downloaded per run (bandwidth budget)
  events            append-only audit log
"""
from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from autolabel.schema import BACKGROUND, segments_to_window_labels

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(video_id TEXT PRIMARY KEY, source TEXT, uri TEXT, title TEXT, channel_id TEXT,
  duration REAL, path TEXT, meta TEXT, added_at TEXT);
CREATE TABLE IF NOT EXISTS concept_videos(concept TEXT, video_id TEXT, origin TEXT, status TEXT, info TEXT,
  updated_at TEXT, PRIMARY KEY(concept, video_id));
CREATE TABLE IF NOT EXISTS gt_segments(id INTEGER PRIMARY KEY, concept TEXT, video_id TEXT, t0 REAL, t1 REAL,
  label TEXT, annotator TEXT, source TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS gt_seg_idx ON gt_segments(concept, video_id, source);
CREATE TABLE IF NOT EXISTS gt_coverage(id INTEGER PRIMARY KEY, concept TEXT, video_id TEXT, t0 REAL, t1 REAL,
  annotator TEXT, source TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS gt_cov_idx ON gt_coverage(concept, video_id, source);
CREATE TABLE IF NOT EXISTS splits(concept TEXT, video_id TEXT, split TEXT, created_at TEXT, PRIMARY KEY(concept, video_id));
CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, concept TEXT, kind TEXT, pipeline TEXT, params TEXT,
  status TEXT, stats TEXT, started_at TEXT, finished_at TEXT);
CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY, run_id TEXT, concept TEXT, video_id TEXT, t0 REAL,
  t1 REAL, score REAL, label TEXT, attributes TEXT, stage_scores TEXT, qc_status TEXT, qc_reason TEXT,
  window_id INTEGER, raw_score REAL);
CREATE INDEX IF NOT EXISTS pred_run_idx ON predictions(run_id, video_id);
CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, prediction_id INTEGER, run_id TEXT, reviewer TEXT,
  verdict TEXT, created_at TEXT, lookalike TEXT, UNIQUE(prediction_id, reviewer));
CREATE TABLE IF NOT EXISTS thresholds(id INTEGER PRIMARY KEY, concept TEXT, pipeline_id TEXT, low REAL, high REAL,
  version INTEGER, info TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS model_scores(concept TEXT, model_id TEXT, metric TEXT, value REAL, n INTEGER,
  source TEXT, updated_at TEXT, PRIMARY KEY(concept, model_id, metric, source));
CREATE TABLE IF NOT EXISTS concept_state(concept TEXT, key TEXT, value TEXT, updated_at TEXT, PRIMARY KEY(concept, key));
CREATE TABLE IF NOT EXISTS datasets(dataset_id TEXT PRIMARY KEY, concept TEXT, version INTEGER, manifest TEXT,
  sha256 TEXT, stats TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS net_ledger(id INTEGER PRIMARY KEY, run_id TEXT, video_id TEXT, kind TEXT, bytes INTEGER, ts REAL);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, concept TEXT, kind TEXT, payload TEXT, ts TEXT);
"""


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _j(x) -> str | None:
    return None if x is None else json.dumps(x, sort_keys=True)


def _uj(x):
    return None if x is None else json.loads(x)


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=60)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self._migrate()
        self.db.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a store was created (SQLite has no ADD COLUMN IF NOT EXISTS)."""
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(predictions)")}
        for name, typ in (("window_id", "INTEGER"), ("raw_score", "REAL")):
            if name not in cols:
                self.db.execute(f"ALTER TABLE predictions ADD COLUMN {name} {typ}")
        if "lookalike" not in {r[1] for r in self.db.execute("PRAGMA table_info(reviews)")}:
            self.db.execute("ALTER TABLE reviews ADD COLUMN lookalike TEXT")

    @contextmanager
    def tx(self):
        with self._lock:
            try:
                yield self.db
                self.db.commit()
            except Exception:
                self.db.rollback()
                raise

    def q(self, sql: str, args=()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    # ---- videos ---------------------------------------------------------------------------------------
    def upsert_video(self, video_id: str, **f) -> None:
        cur = self.get_video(video_id) or {}
        meta = {**(cur.get("meta") or {}), **(f.pop("meta", None) or {})}
        row = {**{k: cur.get(k) for k in ("source", "uri", "title", "channel_id", "duration", "path")}, **f}
        with self.tx() as db:
            db.execute(
                "INSERT INTO videos(video_id, source, uri, title, channel_id, duration, path, meta, added_at) "
                "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(video_id) DO UPDATE SET source=excluded.source, uri=excluded.uri, "
                "title=excluded.title, channel_id=excluded.channel_id, duration=excluded.duration, path=excluded.path, "
                "meta=excluded.meta",
                (video_id, row.get("source"), row.get("uri"), row.get("title"), row.get("channel_id"), row.get("duration"),
                 row.get("path"), _j(meta), cur.get("added_at") or now()))

    def get_video(self, video_id: str) -> dict | None:
        r = self.q("SELECT * FROM videos WHERE video_id=?", (video_id,))
        if not r:
            return None
        r[0]["meta"] = _uj(r[0]["meta"]) or {}
        return r[0]

    # ---- concept membership ---------------------------------------------------------------------------
    def add_concept_video(self, concept: str, video_id: str, origin: str, status: str, info: dict | None = None) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO concept_videos(concept, video_id, origin, status, info, updated_at) VALUES(?,?,?,?,?,?) "
                       "ON CONFLICT(concept, video_id) DO NOTHING", (concept, video_id, origin, status, _j(info), now()))

    def set_concept_video(self, concept: str, video_id: str, status: str, info: dict | None = None) -> None:
        with self.tx() as db:
            if info is None:
                db.execute("UPDATE concept_videos SET status=?, updated_at=? WHERE concept=? AND video_id=?",
                           (status, now(), concept, video_id))
            else:
                old = self.q("SELECT info FROM concept_videos WHERE concept=? AND video_id=?", (concept, video_id))
                merged = {**((_uj(old[0]["info"]) or {}) if old else {}), **info}
                db.execute("UPDATE concept_videos SET status=?, info=?, updated_at=? WHERE concept=? AND video_id=?",
                           (status, _j(merged), now(), concept, video_id))

    def concept_videos(self, concept: str, origin: str | None = None, status: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM concept_videos WHERE concept=?", [concept]
        if origin:
            sql += " AND origin=?"
            args.append(origin)
        if status:
            sql += " AND status=?"
            args.append(status)
        rows = self.q(sql + " ORDER BY video_id", args)
        for r in rows:
            r["info"] = _uj(r["info"]) or {}
        return rows

    # ---- GT ---------------------------------------------------------------------------------------------
    def add_gt(self, concept: str, video_id: str, segments: list[dict], annotator: str, source: str,
               coverage: list[tuple[float, float]]) -> None:
        with self.tx() as db:
            for s in segments:
                db.execute("INSERT INTO gt_segments(concept, video_id, t0, t1, label, annotator, source, created_at) "
                           "VALUES(?,?,?,?,?,?,?,?)", (concept, video_id, s["t0"], s["t1"], s["label"], annotator, source, now()))
            for t0, t1 in coverage:
                db.execute("INSERT INTO gt_coverage(concept, video_id, t0, t1, annotator, source, created_at) "
                           "VALUES(?,?,?,?,?,?,?)", (concept, video_id, t0, t1, annotator, source, now()))

    def clear_gt(self, concept: str, video_id: str, source: str) -> None:
        with self.tx() as db:
            db.execute("DELETE FROM gt_segments WHERE concept=? AND video_id=? AND source=?", (concept, video_id, source))
            db.execute("DELETE FROM gt_coverage WHERE concept=? AND video_id=? AND source=?", (concept, video_id, source))

    def remove_gt(self, concept: str, video_id: str, source: str, annotator: str, t0: float, t1: float,
                  label: str | None = None) -> None:
        """Retract one window's GT written by `annotator` (newest matching rows): the segment with `label`
        (None = background, i.e. coverage only) and its coverage row. Used when a reviewer changes a verdict."""
        where = "concept=? AND video_id=? AND source=? AND annotator=? AND abs(t0-?)<1e-6 AND abs(t1-?)<1e-6"
        args = (concept, video_id, source, annotator, t0, t1)
        with self.tx() as db:
            if label is not None:
                db.execute(f"DELETE FROM gt_segments WHERE id=(SELECT id FROM gt_segments WHERE {where} AND label=? "
                           "ORDER BY id DESC LIMIT 1)", (*args, label))
            db.execute(f"DELETE FROM gt_coverage WHERE id=(SELECT id FROM gt_coverage WHERE {where} "
                       "ORDER BY id DESC LIMIT 1)", args)

    def gt_videos(self, concept: str, source: str = "gt") -> list[str]:
        return [r["video_id"] for r in self.q(
            "SELECT DISTINCT video_id FROM gt_coverage WHERE concept=? AND source=? ORDER BY video_id", (concept, source))]

    def gt_segments(self, concept: str, video_id: str, sources=("gt", "review")) -> list[dict]:
        qs = ",".join("?" * len(sources))
        return self.q(f"SELECT t0, t1, label, source, annotator FROM gt_segments WHERE concept=? AND video_id=? "
                      f"AND source IN ({qs}) ORDER BY t0", (concept, video_id, *sources))

    def gt_window_labels(self, concept: str, video_id: str, n: int, window_s: float,
                         sources=("gt",)) -> list[str | None]:
        """Per-window human label; None where no human looked. Review labels override GT on overlap."""
        qs = ",".join("?" * len(sources))
        cov = self.q(f"SELECT t0, t1 FROM gt_coverage WHERE concept=? AND video_id=? AND source IN ({qs})",
                     (concept, video_id, *sources))
        if not cov:
            return [None] * n
        amount = [0.0] * n   # coverage fragments add up (two half-window reviews cover the window)
        for c in cov:
            for i in range(n):
                w0, w1 = i * window_s, (i + 1) * window_s
                amount[i] += max(0.0, min(w1, c["t1"]) - max(w0, c["t0"]))
        covered = [a >= 0.5 * window_s - 1e-6 for a in amount]
        segs = self.gt_segments(concept, video_id, sources)
        base = [s for s in segs if s["source"] != "review"]
        labels = segments_to_window_labels(base, n, window_s, default=BACKGROUND)
        rev = [s for s in segs if s["source"] == "review"]
        if rev:
            rl = segments_to_window_labels(rev, n, window_s, default="")
            labels = [r if r else lab for r, lab in zip(rl, labels)]
        return [lab if cv else None for lab, cv in zip(labels, covered)]

    # ---- splits -----------------------------------------------------------------------------------------
    def set_splits(self, concept: str, mapping: dict[str, str], force: bool = False) -> int:
        existing = self.splits(concept)
        n = 0
        with self.tx() as db:
            for vid, sp in mapping.items():
                if vid in existing and existing[vid] != sp and not force:
                    raise ValueError(f"{vid} already in split {existing[vid]!r}; splits are frozen (use force=True)")
                db.execute("INSERT INTO splits(concept, video_id, split, created_at) VALUES(?,?,?,?) "
                           "ON CONFLICT(concept, video_id) DO UPDATE SET split=excluded.split", (concept, vid, sp, now()))
                n += 1
        return n

    def splits(self, concept: str) -> dict[str, str]:
        return {r["video_id"]: r["split"] for r in self.q("SELECT video_id, split FROM splits WHERE concept=?", (concept,))}

    def split_videos(self, concept: str, split: str) -> list[str]:
        return [r["video_id"] for r in self.q("SELECT video_id FROM splits WHERE concept=? AND split=? ORDER BY video_id",
                                              (concept, split))]

    # ---- runs + predictions --------------------------------------------------------------------------
    def new_run(self, concept: str, kind: str, pipeline: dict | None = None, params: dict | None = None) -> str:
        run_id = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        with self.tx() as db:
            db.execute("INSERT INTO runs(run_id, concept, kind, pipeline, params, status, started_at) VALUES(?,?,?,?,?,?,?)",
                       (run_id, concept, kind, _j(pipeline), _j(params), "running", now()))
        return run_id

    def finish_run(self, run_id: str, status: str = "done", stats: dict | None = None) -> None:
        with self.tx() as db:
            db.execute("UPDATE runs SET status=?, stats=?, finished_at=? WHERE run_id=?", (status, _j(stats), now(), run_id))

    def run(self, run_id: str) -> dict | None:
        r = self.q("SELECT * FROM runs WHERE run_id=?", (run_id,))
        if not r:
            return None
        for k in ("pipeline", "params", "stats"):
            r[0][k] = _uj(r[0][k])
        return r[0]

    def runs(self, concept: str, kind: str | None = None) -> list[dict]:
        sql, args = "SELECT run_id FROM runs WHERE concept=?", [concept]
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        return [self.run(r["run_id"]) for r in self.q(sql + " ORDER BY started_at, rowid", args)]

    def latest_run(self, concept: str, kind: str, status: str = "done") -> dict | None:
        r = self.q("SELECT run_id FROM runs WHERE concept=? AND kind=? AND status=? ORDER BY started_at DESC, rowid DESC LIMIT 1",
                   (concept, kind, status))
        return self.run(r[0]["run_id"]) if r else None

    def add_predictions(self, run_id: str, concept: str, rows: list[dict]) -> None:
        with self.tx() as db:
            db.executemany(
                "INSERT INTO predictions(run_id, concept, video_id, t0, t1, score, label, attributes, stage_scores, qc_status, "
                "window_id, raw_score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                [(run_id, concept, r["video_id"], r["t0"], r["t1"], r["score"], r.get("label"), _j(r.get("attributes") or {}),
                  _j(r.get("stage_scores") or {}), r.get("qc_status", "unrouted"), r.get("window_id"), r.get("raw_score"))
                 for r in rows])

    def predictions(self, run_id: str, qc_status: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM predictions WHERE run_id=?", [run_id]
        if qc_status:
            sql += " AND qc_status=?"
            args.append(qc_status)
        rows = self.q(sql + " ORDER BY video_id, t0", args)
        for r in rows:
            r["attributes"] = _uj(r["attributes"]) or {}
            r["stage_scores"] = _uj(r["stage_scores"]) or {}
        return rows

    def set_qc(self, updates: list[tuple[int, str, str | None]]) -> None:
        with self.tx() as db:
            db.executemany("UPDATE predictions SET qc_status=?, qc_reason=? WHERE id=?", [(s, r, i) for i, s, r in updates])

    # ---- reviews ----------------------------------------------------------------------------------------
    def add_reviews(self, rows: list[dict]) -> int:
        """Upsert verdicts ({prediction_id, run_id, reviewer, verdict, lookalike?}); lookalike = the look-alike a
        reviewer named for a background verdict (None otherwise)."""
        with self.tx() as db:
            db.executemany("INSERT INTO reviews(prediction_id, run_id, reviewer, verdict, created_at, lookalike) "
                           "VALUES(?,?,?,?,?,?) ON CONFLICT(prediction_id, reviewer) DO UPDATE SET "
                           "verdict=excluded.verdict, lookalike=excluded.lookalike",
                           [(r["prediction_id"], r["run_id"], r["reviewer"], r["verdict"], now(), r.get("lookalike"))
                            for r in rows])
            db.executemany("UPDATE predictions SET qc_status='reviewed' WHERE id=?", [(r["prediction_id"],) for r in rows])
        return len(rows)

    def reviews(self, run_id: str) -> list[dict]:
        rows = self.q("SELECT r.reviewer, r.verdict, r.lookalike, p.* FROM reviews r JOIN predictions p "
                      "ON p.id = r.prediction_id "
                      "WHERE r.run_id=? ORDER BY p.video_id, p.t0", (run_id,))
        for r in rows:
            r["attributes"] = _uj(r["attributes"]) or {}
            r["stage_scores"] = _uj(r["stage_scores"]) or {}
        return rows

    # ---- thresholds, model scores, state ------------------------------------------------------------------
    def set_thresholds(self, concept: str, pipeline_id: str, low: float, high: float, info: dict | None = None) -> int:
        cur = self.thresholds(concept, pipeline_id)
        v = (cur["version"] + 1) if cur else 1
        with self.tx() as db:
            db.execute("INSERT INTO thresholds(concept, pipeline_id, low, high, version, info, created_at) VALUES(?,?,?,?,?,?,?)",
                       (concept, pipeline_id, low, high, v, _j(info), now()))
        return v

    def thresholds(self, concept: str, pipeline_id: str) -> dict | None:
        r = self.q("SELECT * FROM thresholds WHERE concept=? AND pipeline_id=? ORDER BY version DESC LIMIT 1",
                   (concept, pipeline_id))
        if not r:
            return None
        r[0]["info"] = _uj(r[0]["info"])
        return r[0]

    def upsert_model_score(self, concept: str, model_id: str, metric: str, value: float, n: int, source: str) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO model_scores(concept, model_id, metric, value, n, source, updated_at) VALUES(?,?,?,?,?,?,?) "
                       "ON CONFLICT(concept, model_id, metric, source) DO UPDATE SET value=excluded.value, n=excluded.n, "
                       "updated_at=excluded.updated_at", (concept, model_id, metric, float(value), int(n), source, now()))

    def model_scores(self, concept: str) -> list[dict]:
        return self.q("SELECT * FROM model_scores WHERE concept=? ORDER BY model_id, source", (concept,))

    def set_state(self, concept: str, key: str, value) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO concept_state(concept, key, value, updated_at) VALUES(?,?,?,?) "
                       "ON CONFLICT(concept, key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                       (concept, key, json.dumps(value), now()))

    def get_state(self, concept: str, key: str, default=None):
        r = self.q("SELECT value FROM concept_state WHERE concept=? AND key=?", (concept, key))
        return json.loads(r[0]["value"]) if r else default

    # ---- datasets ---------------------------------------------------------------------------------------
    def next_dataset_version(self, concept: str) -> int:
        r = self.q("SELECT MAX(version) AS v FROM datasets WHERE concept=?", (concept,))
        return int(r[0]["v"] or 0) + 1

    def add_dataset(self, concept: str, version: int, manifest: str, sha256: str, stats: dict) -> str:
        did = f"{concept}-v{version}"
        with self.tx() as db:
            db.execute("INSERT INTO datasets(dataset_id, concept, version, manifest, sha256, stats, created_at) "
                       "VALUES(?,?,?,?,?,?,?)", (did, concept, version, manifest, sha256, _j(stats), now()))
        return did

    def datasets(self, concept: str) -> list[dict]:
        rows = self.q("SELECT * FROM datasets WHERE concept=? ORDER BY version", (concept,))
        for r in rows:
            r["stats"] = _uj(r["stats"])
        return rows

    # ---- network ledger + events ------------------------------------------------------------------------
    def add_net(self, run_id: str, video_id: str | None, kind: str, nbytes: int) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO net_ledger(run_id, video_id, kind, bytes, ts) VALUES(?,?,?,?,?)",
                       (run_id, video_id, kind, int(nbytes), time.time()))

    def net_bytes(self, run_id: str | None = None, since_hours: float | None = None) -> int:
        sql, args = "SELECT COALESCE(SUM(bytes),0) AS b FROM net_ledger WHERE 1=1", []
        if run_id:
            sql += " AND run_id=?"
            args.append(run_id)
        if since_hours is not None:
            sql += " AND ts>=?"
            args.append(time.time() - since_hours * 3600)
        return int(self.q(sql, args)[0]["b"])

    def log(self, concept: str, kind: str, payload: dict) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO events(concept, kind, payload, ts) VALUES(?,?,?,?)", (concept, kind, _j(payload), now()))

    def events(self, concept: str, kind: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM events WHERE concept=?", [concept]
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        rows = self.q(sql + " ORDER BY id", args)
        for r in rows:
            r["payload"] = _uj(r["payload"])
        return rows
