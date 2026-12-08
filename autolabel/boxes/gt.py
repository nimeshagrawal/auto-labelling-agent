"""Box / mask GT and reviewer verdicts: one JSONL interchange format and its tables in the label store.

No box GT exists yet, so this module defines how it reaches the engine (labelling tool exports, Label Studio
conversions, reviewer verdicts on auto-labels). Frames are identified by their index on the concept's frame grid
(`frame`, 0-based, the k-th JPEG of ctx.frames_dir(video), at fps 4) or by time `t` (frame = round(t * fps)). Boxes
are [x1, y1, x2, y2] pixels of those frames; give "W"/"H" when they were drawn on another resolution and metrics
rescale them.

One JSON object per line ('#' lines and blank lines are ignored):

  {"kind": "frame", "video_id": "v1", "frame": 120, "annotator": "alice"}
      The frame was looked at EXHAUSTIVELY for every box class: no box line = no object (a negative frame).
  {"kind": "box", "video_id": "v1", "frame": 120, "label": "razor", "box": [x1, y1, x2, y2], "track_id": "r1"}
      One GT box. It also declares its frame exhaustively annotated, unless "partial": true.
  {"kind": "track", "video_id": "v1", "track_id": "r1", "label": "razor",
   "boxes": [{"frame": 120, "box": [...]}, {"t": 30.5, "box": [...]}]}
      A track = box lines sharing track_id (each listed frame counts as exhaustively annotated).
  {"kind": "mask", "video_id": "v1", "frame": 120, "label": "razor", "rle": {"size": [H, W], "counts": [...]}}
      A GT mask (COCO uncompressed RLE, see boxes.geometry); its box is the mask's tight box unless "box" is given.
  {"kind": "review", "video_id": "v1", "frame": 120, "label": "razor", "pred_box": [...], "score": 0.41,
   "verdict": "accept" | "reject" | "correct" | "missed", "box": [...], "run_id": "...", "pipeline_id": "...",
   "reviewer": "bob", "frame_complete": false}
      A reviewer verdict on one auto-labelled box (autolabel.boxes.review writes these lines for review):
      accept = pred_box is right; reject = no such object there; correct = the object is there, `box` is the
      corrected box; missed = an object the pipeline did not box (`box`, no pred_box). frame_complete = the
      reviewer also checked that no other object is missing on that frame (the frame becomes exhaustive GT).

Optional on box / mask / frame lines: "annotator", "W", "H", "t". Verdicts are stored as reviews and also as
GT boxes with source "review" (accept -> pred_box, correct / missed -> box), so later bake-offs and the ranker
score every pipeline against everything humans confirmed.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from autolabel.boxes.geometry import rle_area, rle_box, valid_box

VERDICTS = ("accept", "reject", "correct", "missed")
KINDS = ("frame", "box", "track", "mask", "review")
DEFAULT_ANNOTATOR = "unknown"
MAX_ERRORS = 20

SCHEMA = """
CREATE TABLE IF NOT EXISTS box_gt(id INTEGER PRIMARY KEY, concept TEXT, video_id TEXT, frame INTEGER, t REAL,
  label TEXT, box TEXT, mask TEXT, track_id TEXT, W INTEGER, H INTEGER, source TEXT, annotator TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS box_gt_idx ON box_gt(concept, video_id, source);
CREATE TABLE IF NOT EXISTS box_coverage(concept TEXT, video_id TEXT, frame INTEGER, source TEXT, annotator TEXT,
  PRIMARY KEY(concept, video_id, frame, source));
CREATE TABLE IF NOT EXISTS box_reviews(id INTEGER PRIMARY KEY, concept TEXT, run_id TEXT, pipeline_id TEXT,
  video_id TEXT, frame INTEGER, t REAL, label TEXT, pred_box TEXT, score REAL, verdict TEXT, box TEXT,
  reviewer TEXT, frame_complete INTEGER, created_at TEXT);
CREATE INDEX IF NOT EXISTS box_rev_idx ON box_reviews(concept, run_id, pipeline_id);
"""


class BoxGTError(ValueError):
    """Malformed box GT / review file; the message lists every problem as `file:line: reason`."""


def ensure_tables(store) -> None:
    with store.tx() as db:
        db.executescript(SCHEMA)


def _num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(x)


def _frame(d: dict, fps: int, errors: list[str], where: str) -> tuple[int, float] | None:
    f, t = d.get("frame"), _num(d.get("t"))
    if f is not None and (isinstance(f, bool) or not isinstance(f, int) or f < 0):
        errors.append(f"{where}: frame must be a non-negative integer")
        return None
    if f is None and t is None:
        errors.append(f"{where}: needs frame or t")
        return None
    if f is None:
        if t < 0:
            errors.append(f"{where}: t must be >= 0")
            return None
        f = int(round(t * fps))
    elif t is not None and abs(t * fps - f) > 0.5 + 1e-6:
        errors.append(f"{where}: t={t:g} is not frame {f} at {fps} fps")
        return None
    return int(f), round(f / fps, 4)


def parse_records(records: Iterable[tuple[int, dict]], labels: Iterable[str], fps: int = 4,
                  where: str = "<records>") -> dict:
    """Validate records -> {"boxes": [...], "frames": [...], "reviews": [...]} (flat, frame-indexed)."""
    allowed = set(labels)
    errors: list[str] = []
    out: dict[str, list] = {"boxes": [], "frames": [], "reviews": []}

    def lab_ok(lab, at) -> bool:
        if lab not in allowed:
            errors.append(f"{at}: label {lab!r} is not a box class ({', '.join(sorted(allowed))})")
            return False
        return True

    def dims(d) -> tuple[int | None, int | None]:
        return (int(d["W"]) if _num(d.get("W")) else None, int(d["H"]) if _num(d.get("H")) else None)

    for lineno, d in records:
        at = f"{where}:{lineno}"
        if not isinstance(d, dict):
            errors.append(f"{at}: expected a JSON object")
            continue
        kind, vid = d.get("kind"), d.get("video_id")
        if kind not in KINDS:
            errors.append(f"{at}: kind must be one of {KINDS}")
            continue
        if not isinstance(vid, str) or not vid:
            errors.append(f"{at}: video_id missing")
            continue
        ann = str(d.get("annotator") or d.get("reviewer") or DEFAULT_ANNOTATOR)
        W, H = dims(d)
        if kind == "track":
            items = d.get("boxes")
            if not isinstance(items, list) or not items:
                errors.append(f"{at}: track needs a non-empty boxes list")
                continue
            if not lab_ok(d.get("label"), at):
                continue
            for j, it in enumerate(items):
                fr = _frame(it if isinstance(it, dict) else {}, fps, errors, f"{at}[{j}]")
                if fr is None:
                    continue
                if not valid_box(it.get("box")):
                    errors.append(f"{at}[{j}]: box must be [x1, y1, x2, y2] with x2 > x1, y2 > y1")
                    continue
                out["boxes"].append({"video_id": vid, "frame": fr[0], "t": fr[1], "label": d["label"],
                                     "box": [float(v) for v in it["box"]], "mask": None,
                                     "track_id": str(d.get("track_id") or ""), "W": W, "H": H, "annotator": ann})
                out["frames"].append({"video_id": vid, "frame": fr[0], "annotator": ann})
            continue
        fr = _frame(d, fps, errors, at)
        if fr is None:
            continue
        if kind == "frame":
            out["frames"].append({"video_id": vid, "frame": fr[0], "annotator": ann})
        elif kind in ("box", "mask"):
            if not lab_ok(d.get("label"), at):
                continue
            box, mask = d.get("box"), None
            if kind == "mask":
                rle = d.get("rle")
                if not (isinstance(rle, dict) and isinstance(rle.get("size"), list) and len(rle["size"]) == 2
                        and isinstance(rle.get("counts"), list)
                        and sum(rle["counts"]) == rle["size"][0] * rle["size"][1]):
                    errors.append(f"{at}: rle must be {{size: [H, W], counts: [...]}} with counts summing to H*W")
                    continue
                if rle_area(rle) == 0:
                    errors.append(f"{at}: empty mask")
                    continue
                mask = rle
                box = box or rle_box(rle)
                H, W = H or rle["size"][0], W or rle["size"][1]
            if not valid_box(box):
                errors.append(f"{at}: box must be [x1, y1, x2, y2] with x2 > x1, y2 > y1")
                continue
            out["boxes"].append({"video_id": vid, "frame": fr[0], "t": fr[1], "label": d["label"],
                                 "box": [float(v) for v in box], "mask": mask, "track_id": str(d.get("track_id") or ""),
                                 "W": W, "H": H, "annotator": ann})
            if not d.get("partial"):
                out["frames"].append({"video_id": vid, "frame": fr[0], "annotator": ann})
        else:   # review
            v = d.get("verdict")
            if v not in VERDICTS:
                errors.append(f"{at}: verdict must be one of {VERDICTS}")
                continue
            if not lab_ok(d.get("label"), at):
                continue
            pb, box = d.get("pred_box"), d.get("box")
            if v != "missed" and not valid_box(pb):
                errors.append(f"{at}: verdict {v} needs pred_box")
                continue
            if v in ("correct", "missed") and not valid_box(box):
                errors.append(f"{at}: verdict {v} needs the corrected / missed box in `box`")
                continue
            out["reviews"].append({"video_id": vid, "frame": fr[0], "t": fr[1], "label": d["label"],
                                   "pred_box": [float(x) for x in pb] if valid_box(pb) else None,
                                   "score": _num(d.get("score")), "verdict": v,
                                   "box": [float(x) for x in box] if valid_box(box) else None,
                                   "run_id": d.get("run_id"), "pipeline_id": d.get("pipeline_id"),
                                   "reviewer": ann, "frame_complete": bool(d.get("frame_complete"))})
    if errors:
        more = f"\n... and {len(errors) - MAX_ERRORS} more" if len(errors) > MAX_ERRORS else ""
        raise BoxGTError(f"{len(errors)} problem(s) in box GT file:\n" + "\n".join(errors[:MAX_ERRORS]) + more)
    return out


def read_jsonl(path: str | Path) -> list[tuple[int, dict]]:
    recs = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                recs.append((i, json.loads(s)))
            except json.JSONDecodeError as e:
                raise BoxGTError(f"{path}:{i}: invalid JSON ({e.msg})") from e
    return recs


# ---- store ----------------------------------------------------------------------------------------------------
def _now() -> str:
    from autolabel.store import now

    return now()


def import_box_jsonl(ctx, path: str | Path, replace: bool = True) -> dict:
    """Validate and import a box GT / review JSONL into the store. GT lines (frame/box/track/mask) of a video
    replace that video's earlier GT boxes when replace=True (idempotent re-import); review lines are upserted on
    review_key (a re-imported verdict replaces the earlier one) and mirrored as source "review" GT boxes."""
    from autolabel.boxes.spec import box_spec

    labels = list(box_spec(ctx).classes)
    parsed = parse_records(read_jsonl(path), labels, ctx.fps, where=str(path))
    return store_parsed(ctx, parsed, replace=replace)


def store_parsed(ctx, parsed: dict, replace: bool = True) -> dict:
    store, concept, ts = ctx.store, ctx.concept, _now()
    ensure_tables(store)
    gt_vids = sorted({b["video_id"] for b in parsed["boxes"]} | {f["video_id"] for f in parsed["frames"]})
    with store.tx() as db:
        if replace:
            for v in gt_vids:
                db.execute("DELETE FROM box_gt WHERE concept=? AND video_id=? AND source='gt'", (concept, v))
                db.execute("DELETE FROM box_coverage WHERE concept=? AND video_id=? AND source='gt'", (concept, v))
        for b in parsed["boxes"]:
            db.execute("INSERT INTO box_gt(concept, video_id, frame, t, label, box, mask, track_id, W, H, source, "
                       "annotator, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (concept, b["video_id"], b["frame"], b["t"], b["label"], json.dumps(b["box"]),
                        json.dumps(b["mask"]) if b["mask"] else None, b["track_id"], b["W"], b["H"], "gt",
                        b["annotator"], ts))
        for f in parsed["frames"]:
            db.execute("INSERT OR IGNORE INTO box_coverage VALUES(?,?,?,?,?)",
                       (concept, f["video_id"], f["frame"], "gt", f["annotator"]))
        touched: set[tuple[str, int]] = set()
        for r in parsed["reviews"]:
            if _drop_review(db, concept, r):   # upsert: a re-imported verdict replaces the earlier one
                touched.add((r["video_id"], r["frame"]))
            db.execute("INSERT INTO box_reviews(concept, run_id, pipeline_id, video_id, frame, t, label, pred_box, "
                       "score, verdict, box, reviewer, frame_complete, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (concept, r["run_id"], r["pipeline_id"], r["video_id"], r["frame"], r["t"], r["label"],
                        json.dumps(r["pred_box"]) if r["pred_box"] else None, r["score"], r["verdict"],
                        json.dumps(r["box"]) if r["box"] else None, r["reviewer"], int(r["frame_complete"]), ts))
            confirmed = r["pred_box"] if r["verdict"] == "accept" else r["box"] if r["verdict"] != "reject" else None
            if confirmed:
                db.execute("INSERT INTO box_gt(concept, video_id, frame, t, label, box, mask, track_id, W, H, source, "
                           "annotator, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (concept, r["video_id"], r["frame"], r["t"], r["label"], json.dumps(confirmed), None, "",
                            None, None, "review", r["reviewer"], ts))
            if r["frame_complete"]:
                db.execute("INSERT OR IGNORE INTO box_coverage VALUES(?,?,?,?,?)",
                           (concept, r["video_id"], r["frame"], "review", r["reviewer"]))
        for vid, fr in touched:   # a replaced frame_complete verdict may no longer cover its frame
            if not db.execute("SELECT 1 FROM box_reviews WHERE concept=? AND video_id=? AND frame=? AND "
                              "frame_complete=1 LIMIT 1", (concept, vid, fr)).fetchone():
                db.execute("DELETE FROM box_coverage WHERE concept=? AND video_id=? AND frame=? AND source='review'",
                           (concept, vid, fr))
    c = Counter(r["verdict"] for r in parsed["reviews"])
    return {"videos": len(gt_vids), "boxes": len(parsed["boxes"]),
            "frames": len({(f["video_id"], f["frame"]) for f in parsed["frames"]}),
            "reviews": len(parsed["reviews"]), **{f"verdict_{k}": n for k, n in sorted(c.items())}}


def _rbox(b) -> tuple | None:
    return tuple(round(float(v), 1) for v in b) if b else None


def review_key(r: dict) -> tuple:
    """Identity of a verdict: (run, video, frame, pred_box or box (missed lines), reviewer). Re-importing a review
    file replaces the verdicts with the same key instead of adding them again."""
    pb = r.get("pred_box")
    return (r.get("run_id"), r["video_id"], int(r["frame"]), "p" if pb else "b", _rbox(pb or r.get("box")),
            str(r.get("reviewer")))


def _confirmed(verdict: str, pred_box, box):
    return pred_box if verdict == "accept" else box if verdict != "reject" else None


def _drop_review(db, concept: str, r: dict) -> bool:
    """Delete stored verdicts with r's key and the review GT boxes they mirrored; True when one existed."""
    key = review_key(r)
    rows = db.execute("SELECT id, run_id, video_id, frame, label, pred_box, box, verdict, reviewer FROM box_reviews "
                      "WHERE concept=? AND video_id=? AND frame=? AND reviewer IS ? AND run_id IS ?",
                      (concept, r["video_id"], r["frame"], r["reviewer"], r["run_id"])).fetchall()
    hit = False
    for row in rows:
        old = {"run_id": row[1], "video_id": row[2], "frame": row[3], "label": row[4],
               "pred_box": json.loads(row[5]) if row[5] else None, "box": json.loads(row[6]) if row[6] else None,
               "verdict": row[7], "reviewer": row[8]}
        if review_key(old) != key:
            continue
        hit = True
        db.execute("DELETE FROM box_reviews WHERE id=?", (row[0],))
        conf = _confirmed(old["verdict"], old["pred_box"], old["box"])
        if conf:
            db.execute("DELETE FROM box_gt WHERE id=(SELECT id FROM box_gt WHERE concept=? AND video_id=? AND frame=? "
                       "AND source='review' AND label=? AND box=? AND annotator IS ? ORDER BY id LIMIT 1)",
                       (concept, old["video_id"], old["frame"], old["label"], json.dumps(conf), old["reviewer"]))
    return hit


def gt_frames(ctx, video_ids=None, sources=("gt", "review")) -> dict[tuple[str, int], list[dict]]:
    """(video, frame) -> GT boxes [{"box", "label", "mask", "W", "H", "track_id", "source"}] for every frame that is
    EXHAUSTIVELY annotated (coverage); a covered frame without boxes maps to []. Review boxes on frames that are
    not covered are left out (use review.verdict_scores for those)."""
    store = ctx.store
    ensure_tables(store)
    src = list(sources)
    qs = ",".join("?" * len(src))
    cov = store.q(f"SELECT DISTINCT video_id, frame FROM box_coverage WHERE concept=? AND source IN ({qs})",
                  (ctx.concept, *src))
    vids = set(video_ids) if video_ids is not None else None
    out: dict[tuple[str, int], list[dict]] = {(r["video_id"], int(r["frame"])): [] for r in cov
                                              if vids is None or r["video_id"] in vids}
    rows = store.q(f"SELECT * FROM box_gt WHERE concept=? AND source IN ({qs}) ORDER BY id", (ctx.concept, *src))
    for r in rows:
        k = (r["video_id"], int(r["frame"]))
        if k in out:
            out[k].append({"box": json.loads(r["box"]), "label": r["label"],
                           "mask": json.loads(r["mask"]) if r["mask"] else None, "W": r["W"], "H": r["H"],
                           "track_id": r["track_id"], "source": r["source"]})
    for k, bs in out.items():   # a review box can repeat a GT box: keep one
        seen, uniq = set(), []
        for b in bs:
            key = (b["label"], tuple(round(v, 1) for v in b["box"]))
            if key not in seen:
                seen.add(key)
                uniq.append(b)
        out[k] = uniq
    return out


def box_reviews(ctx, run_id: str | None = None, pipeline_id: str | None = None) -> list[dict]:
    ensure_tables(ctx.store)
    sql, args = "SELECT * FROM box_reviews WHERE concept=?", [ctx.concept]
    if run_id:
        sql, args = sql + " AND run_id=?", args + [run_id]
    if pipeline_id:
        sql, args = sql + " AND pipeline_id=?", args + [pipeline_id]
    out = []
    for r in ctx.store.q(sql + " ORDER BY id", tuple(args)):
        r = dict(r)
        r["pred_box"] = json.loads(r["pred_box"]) if r["pred_box"] else None
        r["box"] = json.loads(r["box"]) if r["box"] else None
        r["frame_complete"] = bool(r["frame_complete"])
        out.append(r)
    return out


def gt_videos(ctx) -> list[str]:
    ensure_tables(ctx.store)
    return [r["video_id"] for r in ctx.store.q(
        "SELECT DISTINCT video_id FROM box_coverage WHERE concept=? ORDER BY video_id", (ctx.concept,))]


def export_box_jsonl(ctx, path: str | Path, video_ids=None) -> int:
    """Write the GT (source gt) of the concept back to the interchange format; returns lines written."""
    frames = gt_frames(ctx, video_ids, sources=("gt",))
    n = 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for (vid, fr), bs in sorted(frames.items()):
            f.write(json.dumps({"kind": "frame", "video_id": vid, "frame": fr}) + "\n")
            n += 1
            for b in bs:
                d = {"kind": "mask" if b["mask"] else "box", "video_id": vid, "frame": fr, "label": b["label"],
                     "box": b["box"]}
                if b["mask"]:
                    d["rle"] = b["mask"]
                if b["track_id"]:
                    d["track_id"] = b["track_id"]
                for k in ("W", "H"):
                    if b[k]:
                        d[k] = b[k]
                f.write(json.dumps(d) + "\n")
                n += 1
    return n
