"""GT (ground truth) interchange: one JSONL format in and out of the label store.

Why one file format instead of per-source importers: GT reaches the engine from several places (the
overnight contact-sheet trial, the labelling team's tool, Label Studio exports, other projects). Each of them
converts to this format, and the store only learns GT through `import_gt_jsonl`. Validation (labels in the
concept vocabulary, segments inside the annotated range) and idempotency therefore live in one place, and any
GT set can be exported, diffed, versioned and re-imported on another machine.

Format: one JSON object per line. Blank lines and lines starting with '#' are ignored. Lines may come in any
order, but every segment's video needs a "video" line in the same file.

  {"kind": "video", "video_id": "7nYGwpofDVo", "duration": 148.0, "channel_id": "UC...", "title": "...",
   "path": "/data/.../7nYGwpofDVo.v360.mp4", "annotator": "alice"}
      Declares a FULLY annotated video: a human looked at [0, duration). Any time without a segment is
      background. Optional extras: "coverage": [[t0, t1], ...] narrows that to the ranges a human actually
      looked at (export writes it for partially covered videos), and "source", "uri", "meta" pass through
      to the videos table.

  {"kind": "segment", "video_id": "7nYGwpofDVo", "t0": 76.0, "t1": 92.0, "label": "shaving_face",
   "annotator": "alice"}
      One labelled time range [t0, t1) in seconds. `label` must be one of the concept's labels (positive,
      hard negatives, background, unsure). A segment without an annotator inherits the video's annotator.

Windows are never stored. They are derived from segments: a window takes the label covering at least half of
it (autolabel.schema).
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from autolabel.media.video import n_frames
from autolabel.schema import n_windows_from_frames

VIDEO_FIELDS = ("source", "uri", "title", "channel_id", "duration", "path", "meta")   # -> videos table
VIDEO_KEYS = frozenset({"kind", "video_id", "annotator", "coverage", *VIDEO_FIELDS})
SEGMENT_KEYS = frozenset({"kind", "video_id", "t0", "t1", "label", "annotator"})
DEFAULT_ANNOTATOR = "unknown"
EPS = 1e-6
MAX_ERRORS = 20          # problems listed in one GTFormatError message


class GTFormatError(ValueError):
    """The GT file is malformed. The message lists every problem found as `file:line: reason`."""


@dataclass
class GTVideo:
    video_id: str
    duration: float
    annotator: str
    coverage: list[tuple[float, float]]
    fields: dict                                   # videos-table columns given on the video line
    segments: list[dict] = field(default_factory=list)


def _num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(x)


def merge_intervals(iv: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in iv):
        if out and a <= out[-1][1] + EPS:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


# ---- parsing + validation (no store access) ---------------------------------------------------------------
def _raise_if(errors: list[str]) -> None:
    if errors:
        more = f"\n... and {len(errors) - MAX_ERRORS} more" if len(errors) > MAX_ERRORS else ""
        raise GTFormatError(f"{len(errors)} problem(s) in GT file:\n" + "\n".join(errors[:MAX_ERRORS]) + more)


def validate_gt_records(records: Iterable[tuple[int, dict]], labels: Iterable[str], where: str = "<records>",
                        errors: list[str] | None = None) -> dict[str, GTVideo]:
    """Validate (line number, record) pairs. Returns videos in file order; raises GTFormatError listing every
    problem (including any already in `errors`)."""
    allowed = list(labels)
    videos: dict[str, GTVideo] = {}
    segs: list[tuple[int, dict]] = []
    errors = [] if errors is None else errors

    def bad(lineno: int, msg: str) -> None:
        errors.append(f"{where}:{lineno}: {msg}")

    for lineno, d in records:
        if not isinstance(d, dict):
            bad(lineno, "expected a JSON object")
            continue
        kind, vid = d.get("kind"), d.get("video_id")
        if kind not in ("video", "segment"):
            bad(lineno, f"kind must be 'video' or 'segment', got {kind!r}")
            continue
        if not isinstance(vid, str) or not vid:
            bad(lineno, "video_id must be a non-empty string")
            continue
        extra = set(d) - (VIDEO_KEYS if kind == "video" else SEGMENT_KEYS)
        if extra:  # strict: a typo such as "chanel_id" would silently break channel-grouped splits
            bad(lineno, f"unknown key(s) on a {kind} line: {', '.join(sorted(extra))}")
            continue
        ann = d.get("annotator")
        if ann is not None and (not isinstance(ann, str) or not ann):
            bad(lineno, "annotator must be a non-empty string")
            continue
        if kind == "video":
            dur = _num(d.get("duration"))
            if dur is None or dur <= 0:
                bad(lineno, f"video {vid}: duration must be a positive number, got {d.get('duration')!r}")
                continue
            if vid in videos:
                bad(lineno, f"video {vid} declared twice")
                continue
            for k in ("source", "uri", "title", "channel_id", "path"):
                if d.get(k) is not None and not isinstance(d[k], str):
                    bad(lineno, f"video {vid}: {k} must be a string")
            if d.get("meta") is not None and not isinstance(d["meta"], dict):
                bad(lineno, f"video {vid}: meta must be an object")
            coverage = [(0.0, dur)]
            if d.get("coverage") is not None:
                cov = d["coverage"]
                pairs = [(_num(c[0]), _num(c[1])) if isinstance(c, (list, tuple)) and len(c) == 2 else (None, None)
                         for c in (cov if isinstance(cov, list) else [None])]
                if not pairs or any(a is None or b is None or not (0 <= a < b <= dur + EPS) for a, b in pairs):
                    bad(lineno, f"video {vid}: coverage must be a non-empty list of [t0, t1], 0 <= t0 < t1 <= duration")
                    continue
                coverage = merge_intervals(pairs)
            fields_ = {k: d[k] for k in VIDEO_FIELDS if k in d}
            fields_["duration"] = dur
            videos[vid] = GTVideo(vid, dur, ann or DEFAULT_ANNOTATOR, coverage, fields_)
        else:
            t0, t1, lab = _num(d.get("t0")), _num(d.get("t1")), d.get("label")
            if t0 is None or t1 is None or not (0 <= t0 < t1):
                bad(lineno, f"segment of {vid}: need numbers 0 <= t0 < t1, got t0={d.get('t0')!r} t1={d.get('t1')!r}")
                continue
            if lab not in allowed:
                bad(lineno, f"segment of {vid}: label {lab!r} is not one of {', '.join(allowed)}")
                continue
            segs.append((lineno, {"video_id": vid, "t0": t0, "t1": t1, "label": lab, "annotator": ann}))
    for lineno, s in segs:
        v = videos.get(s["video_id"])
        if v is None:
            bad(lineno, f"segment of {s['video_id']} but the file has no 'video' line for it")
        elif s["t1"] > v.duration + EPS:
            bad(lineno, f"segment of {s['video_id']} ends at {s['t1']:g}s, after the declared duration {v.duration:g}s")
        else:
            v.segments.append(s)
    _raise_if(errors)
    return videos


def read_gt_jsonl(path: str | os.PathLike, labels: Iterable[str]) -> dict[str, GTVideo]:
    """Parse and validate a GT file without touching the store."""
    path = Path(path)
    records: list[tuple[int, dict]] = []
    errors: list[str] = []
    with open(path) as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                records.append((lineno, json.loads(line)))
            except json.JSONDecodeError as e:
                errors.append(f"{path}:{lineno}: invalid JSON ({e.msg})")
    return validate_gt_records(records, labels, where=str(path), errors=errors)


def write_gt_jsonl(path: str | os.PathLike, records: Iterable[dict]) -> int:
    """Write records atomically (tmp file + rename) so a crash never leaves half a GT file. Returns lines written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


# ---- store I/O --------------------------------------------------------------------------------------------
def import_gt_jsonl(ctx, path: str | os.PathLike, source: str = "gt", replace: bool = False) -> dict:
    """Validate the whole file first, then write it to the store.

    Idempotent: a video that already has GT of this `source` is skipped, unless replace=True, in which case
    its old GT of that source (segments + coverage) is cleared first. GT of other sources (e.g. QC reviews)
    is never touched. A video already registered for the concept keeps its origin; its status moves from
    'discovered' to 'downloaded' when its media file exists locally.
    """
    concept, store = ctx.concept, ctx.store
    videos = read_gt_jsonl(path, ctx.spec.labels)
    have = set(store.gt_videos(concept, source))
    members = {r["video_id"]: r for r in store.concept_videos(concept)}
    counts = {"file": str(path), "source": source, "videos": 0, "segments": 0, "skipped": 0, "replaced": 0,
              "downloaded": 0, "kept_origin": 0, "labels": Counter()}
    for v in videos.values():
        if v.video_id in have:
            if not replace:
                counts["skipped"] += 1
                continue
            store.clear_gt(concept, v.video_id, source)
            counts["replaced"] += 1
        store.upsert_video(v.video_id, **v.fields)
        by_ann: dict[str, list[dict]] = {}
        for s in v.segments:
            by_ann.setdefault(s["annotator"] or v.annotator, []).append(
                {"t0": s["t0"], "t1": s["t1"], "label": s["label"]})
        store.add_gt(concept, v.video_id, by_ann.pop(v.annotator, []), v.annotator, source, coverage=v.coverage)
        for ann, segs in by_ann.items():   # other annotators' segments share the video's coverage
            store.add_gt(concept, v.video_id, segs, ann, source, coverage=[])
        media = (store.get_video(v.video_id) or {}).get("path")
        local = bool(media) and Path(media).exists()
        old = members.get(v.video_id)
        if old is None:
            store.add_concept_video(concept, v.video_id, origin="gt", status="downloaded" if local else "discovered",
                                    info={"gt_file": str(path)})
        else:
            counts["kept_origin"] += int(old["origin"] != "gt")
            if local and old["status"] == "discovered":
                store.set_concept_video(concept, v.video_id, "downloaded")
        counts["videos"] += 1
        counts["downloaded"] += int(local)
        counts["segments"] += len(v.segments)
        counts["labels"].update(s["label"] for s in v.segments)
    counts["labels"] = dict(sorted(counts["labels"].items()))
    store.log(concept, "gt_import", counts)
    return counts


def _coverage(store, concept: str, video_id: str, source: str) -> list[dict]:
    return store.q("SELECT t0, t1, annotator FROM gt_coverage WHERE concept=? AND video_id=? AND source=? ORDER BY t0",
                   (concept, video_id, source))


def export_gt_jsonl(ctx, path: str | os.PathLike, source: str = "gt") -> int:
    """Write every video with GT of `source` (one video line, then its segments). Returns the number of videos.

    The output re-imports to the same store state: "coverage" is written only when it is not [0, duration).
    """
    concept, store = ctx.concept, ctx.store
    records: list[dict] = []
    vids = store.gt_videos(concept, source)
    for vid in vids:
        v = store.get_video(vid) or {}
        rows = _coverage(store, concept, vid, source)
        cov = merge_intervals((r["t0"], r["t1"]) for r in rows)
        secs: Counter = Counter()
        for r in rows:
            secs[r["annotator"] or DEFAULT_ANNOTATOR] += r["t1"] - r["t0"]
        annotator = secs.most_common(1)[0][0]
        end = cov[-1][1]
        dur = float(v["duration"]) if v.get("duration") and v["duration"] >= end - EPS else end
        line: dict = {"kind": "video", "video_id": vid, "duration": dur}
        for k in ("channel_id", "title", "path", "source", "uri"):
            if v.get(k) is not None:
                line[k] = v[k]
        line["annotator"] = annotator
        if not (len(cov) == 1 and cov[0][0] <= EPS and cov[0][1] >= dur - EPS):
            line["coverage"] = [[a, b] for a, b in cov]
        records.append(line)
        for s in store.gt_segments(concept, vid, sources=(source,)):
            records.append({"kind": "segment", "video_id": vid, "t0": s["t0"], "t1": s["t1"], "label": s["label"],
                            "annotator": s["annotator"] or annotator})
    write_gt_jsonl(path, records)
    return len(vids)


def gt_stats(ctx, source: str = "gt") -> dict:
    """What the GT set holds: videos, channels, windows per label, positive and annotated minutes.

    Window counts use the extracted frames (ctx.n_windows) when they exist, else duration // window_s.
    Windows outside the annotated coverage are counted as 'not_covered'.
    """
    concept, store, w = ctx.concept, ctx.store, ctx.window_s
    pos_label = ctx.spec.positive_label
    by_label: Counter = Counter({lab: 0 for lab in ctx.spec.labels})
    windows = from_frames = with_pos = no_channel = 0
    pos_s = covered_s = 0.0
    channels: set[str] = set()
    vids = store.gt_videos(concept, source)
    for vid in vids:
        v = store.get_video(vid) or {}
        cov = merge_intervals((r["t0"], r["t1"]) for r in _coverage(store, concept, vid, source))
        nf = n_frames(ctx.frames_dir(vid))
        if nf:
            n = n_windows_from_frames(nf, ctx.fps, w)
            from_frames += 1
        else:
            n = int((v.get("duration") or cov[-1][1]) // w)
        labs = store.gt_window_labels(concept, vid, n, w, sources=(source,))
        by_label.update("not_covered" if lab is None else lab for lab in labs)
        windows += n
        pos = merge_intervals((s["t0"], s["t1"]) for s in store.gt_segments(concept, vid, sources=(source,))
                              if s["label"] == pos_label)
        pos_s += sum(b - a for a, b in pos)
        with_pos += int(bool(pos))
        covered_s += sum(b - a for a, b in cov)
        if v.get("channel_id"):
            channels.add(v["channel_id"])
        else:
            no_channel += 1
    pos_windows = by_label[pos_label]
    return {"concept": concept, "source": source, "videos": len(vids), "videos_with_positive": with_pos,
            "channels": len(channels), "videos_without_channel": no_channel, "windows": windows,
            "windows_by_label": dict(by_label), "positive_label": pos_label, "positive_windows": pos_windows,
            "positive_minutes": round(pos_s / 60, 2), "annotated_minutes": round(covered_s / 60, 2),
            "windows_from_frames": from_frames, "windows_from_duration": len(vids) - from_frames}
