"""Label Studio round trip for the QC review set (the alternative to the review CSV).

Why: a reviewer judges a 4 s window better with the whole video at hand. Label Studio's video timeline shows each
routed window as a pre-annotated range carrying the model's suggestion; the reviewer accepts it, relabels it or
deletes it, and the export comes back as one verdict per window.

export_tasks writes
  labeling_config.xml  <Video frameRate=fr> + <TimelineLabels> with one <Label> per spec label (incl. unsure)
  tasks.json           one task per video: data {video, video_id, run_id, windows: [{id, t0, t1, reason, score}]}
                       + predictions (model_version = pipeline id): one timelinelabels range per window, labelled
                       with the model's activity if it is a spec label, else positive/background by score
                       (unsure when the model gave no score)
import_annotations reads a Label Studio JSON export (tasks with "annotations"). Ranges are frames at frame_rate;
each window takes the label covering >= 50% of it, else background, so deleting a suggested range means "neither
the concept nor a look-alike". Label Studio counts frames from 1: that one-frame offset is absorbed by the 50% rule.
Cancelled (skipped) annotations are ignored; each annotator's annotation is a separate review.

Serving the videos: run Label Studio with LOCAL_FILES_SERVING_ENABLED=true and
LOCAL_FILES_DOCUMENT_ROOT=<root>, and add a Local Files storage covering the media dir. Video URLs are relative
to `document_root` (default: that environment variable) when the file lies under it, else absolute (root "/").
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import quoteattr

from autolabel.qc.reviewfile import normalise_verdict
from autolabel.qc.router import REVIEW, get_run, run_pipeline_id
from autolabel.schema import BACKGROUND, UNSURE

FROM_NAME, TO_NAME = "videoLabels", "video"
VIDEO_EXT = (".mp4", ".mkv", ".webm", ".mov", ".avi")
_NEG_COLOURS = ["#e65100", "#c62828", "#6a1b9a", "#ad1457", "#4e342e", "#00838f", "#283593"]


def labeling_config(spec, frame_rate: int = 25) -> str:
    fixed = {spec.positive_label: "#2e7d32", BACKGROUND: "#9e9e9e", UNSURE: "#f9a825"}
    labels = [f'    <Label value="{lab}" background="{fixed.get(lab) or _NEG_COLOURS[i % len(_NEG_COLOURS)]}"/>'
              for i, lab in enumerate(spec.labels)]
    header = quoteattr(f"Label every highlighted range: is it {spec.description}? Relabel a range if it is a "
                       f"look-alike; background (or deleting the range) = neither.")
    return "\n".join(["<View>", f"  <Header value={header}/>",
                      f'  <Video name="{TO_NAME}" value="$video" frameRate="{frame_rate}"/>',
                      f'  <TimelineLabels name="{FROM_NAME}" toName="{TO_NAME}">', *labels, "  </TimelineLabels>",
                      "</View>", ""])


def video_file(path: str | None) -> str | None:
    """The store's video path, or the first video file inside it when the store keeps the media dir."""
    if path and Path(path).is_dir():
        found = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in VIDEO_EXT)
        return str(found[0]) if found else path
    return path


def local_file_url(path: str | None, document_root: str | None = None) -> str:
    if not path:
        return ""
    p = Path(path).absolute()
    root = document_root or os.environ.get("LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT") \
        or os.environ.get("LOCAL_FILES_DOCUMENT_ROOT")
    d = str(p)
    if root:
        try:
            d = str(p.relative_to(Path(root).absolute()))
        except ValueError:
            pass
    return "/data/local-files/?d=" + quote(d, safe="/")


def suggested_label(spec, p: dict) -> str:
    if p["label"] in spec.labels:
        return p["label"]
    if p["score"] is None:
        return UNSURE
    return spec.positive_label if p["score"] >= 0.5 else BACKGROUND


def export_tasks(ctx, run_id: str, out_dir: str | Path, frame_rate: int = 25,
                 document_root: str | None = None) -> dict[str, Path]:
    """Write labeling_config.xml + tasks.json for the run's review set; returns {"config": path, "tasks": path}."""
    spec, store = ctx.spec, ctx.store
    pipeline_id = run_pipeline_id(get_run(ctx, run_id))
    by_video: dict[str, list[dict]] = defaultdict(list)
    for p in store.predictions(run_id, qc_status=REVIEW):
        by_video[p["video_id"]].append(p)
    tasks = []
    for vid, ps in by_video.items():
        v = store.get_video(vid) or {}
        windows = [{"id": p["id"], "t0": p["t0"], "t1": p["t1"], "reason": p["qc_reason"], "score": p["score"],
                    "model_label": p["label"]} for p in ps]
        result = [{"id": f"w{p['id']}", "from_name": FROM_NAME, "to_name": TO_NAME, "type": "timelinelabels",
                   "value": {"ranges": [{"start": int(p["t0"] * frame_rate), "end": int(p["t1"] * frame_rate)}],
                             "timelinelabels": [suggested_label(spec, p)]}} for p in ps]
        tasks.append({"data": {"video": local_file_url(video_file(v.get("path")), document_root), "video_id": vid,
                               "run_id": run_id, "windows": windows},
                      "predictions": [{"model_version": pipeline_id, "result": result}]})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"config": out / "labeling_config.xml", "tasks": out / "tasks.json"}
    paths["config"].write_text(labeling_config(spec, frame_rate))
    paths["tasks"].write_text(json.dumps(tasks, indent=1))
    store.log(ctx.concept, "qc_export", {"run_id": run_id, "format": "labelstudio", "path": str(out),
                                         "tasks": len(tasks), "n": sum(len(ps) for ps in by_video.values())})
    return paths


def _annotator(completed_by) -> str | None:
    """Label Studio exports the annotator as a user id or as a user object."""
    if isinstance(completed_by, dict):
        completed_by = completed_by.get("email") or completed_by.get("username") or completed_by.get("id")
    if completed_by is None or completed_by == "":
        return None
    return completed_by if isinstance(completed_by, str) else f"ls_user_{completed_by}"


def _covered(ranges: list[tuple[float, float]], t0: float, t1: float) -> float:
    """Seconds of [t0, t1) covered by the union of ranges."""
    total, end = 0.0, t0
    for a, b in sorted(ranges):
        a, b = max(a, end), min(b, t1)
        if b > a:
            total, end = total + (b - a), b
    return total


def window_label(spans: dict[str, list[tuple[float, float]]], t0: float, t1: float) -> str:
    """The label covering >= 50% of [t0, t1) (the most-covering one), else background."""
    best, cover = BACKGROUND, 0.0
    for lab, ranges in spans.items():
        c = _covered(ranges, t0, t1)
        if c > cover:
            best, cover = lab, c
    return best if cover >= 0.5 * (t1 - t0) - 1e-6 else BACKGROUND


def import_annotations(ctx, run_id: str, path: str | Path, frame_rate: int = 25, reviewer: str | None = None) -> int:
    """Store one verdict per exported window per annotation; returns reviews added.

    Reviewer: the annotation's completed_by (email, else ls_user_<id>), else the `reviewer` argument, else
    "unknown". Unknown labels, windows of another run or tasks exported for another run fail the whole import."""
    spec, store = ctx.spec, ctx.store
    get_run(ctx, run_id)
    tasks = json.loads(Path(path).read_text())
    if isinstance(tasks, dict):
        tasks = [tasks]
    known = {p["id"] for p in store.predictions(run_id)}
    out: dict[tuple[int, str], dict] = {}
    bad = []
    for k, task in enumerate(tasks):
        data, tid = task.get("data") or {}, task.get("id", k)
        if data.get("run_id") not in (None, run_id):
            bad.append(f"task {tid}: exported for run {data['run_id']}")
            continue
        for ann in task.get("annotations") or []:
            if ann.get("was_cancelled"):
                continue
            who = _annotator(ann.get("completed_by")) or reviewer or "unknown"
            spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for res in ann.get("result") or []:
                if res.get("type") != "timelinelabels":
                    continue
                val = res.get("value") or {}
                for raw in val.get("timelinelabels") or []:
                    lab = normalise_verdict(spec, raw)
                    if lab is None:
                        bad.append(f"task {tid}: label {raw!r} is not one of {', '.join(spec.labels)}")
                        continue
                    for rg in val.get("ranges") or []:
                        a, b = float(rg["start"]) / frame_rate, float(rg.get("end", rg["start"])) / frame_rate
                        spans[lab].append((min(a, b), max(a, b)))
            for w in data.get("windows") or []:
                pid = int(w["id"])
                if pid not in known:
                    bad.append(f"task {tid}: window {pid} is not a prediction of run {run_id}")
                    continue
                out[(pid, who)] = {"prediction_id": pid, "run_id": run_id, "reviewer": who,
                                   "verdict": window_label(spans, float(w["t0"]), float(w["t1"]))}
    if bad:
        raise ValueError(f"{path}: {len(bad)} problem(s), nothing imported:\n  " + "\n  ".join(bad))
    n = store.add_reviews(list(out.values())) if out else 0
    store.log(ctx.concept, "qc_import", {"run_id": run_id, "format": "labelstudio", "path": str(path), "n": n})
    return n
