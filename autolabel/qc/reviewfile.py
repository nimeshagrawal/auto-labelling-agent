"""Review CSV: the labelling team's format for the QC review set (one row per window routed to review).

Why: the labelling team works in spreadsheets. A flat CSV with the window's clip path and the allowed labels on
every row needs no tooling: they fill `verdict` (and optionally `reviewer`) and hand the file back.

Columns: task_id (prediction id), video_id, t0, t1, score, model_label, reason, clip, allowed_labels, verdict,
reviewer. Verdicts are normalised (case, spaces/hyphens -> underscores); yes/y/1/true mean the positive label and
no/n/0/false/none mean background, and so does "other" (the VLM's none-of-the-listed answer, which model_label
shows, so a reviewer who copies it is not refused); anything else must be one of spec.labels, or the whole import
fails listing the bad rows (nothing is written). Files re-saved by Excel (UTF-8 BOM, ';' or tab separators) are accepted.

Named look-alikes: `other:<snake_case_name>` (e.g. `other:towel_hanging`) means "background, and it is this
look-alike". Why: feedback only learns from look-alikes it can name, and the spec's hard_negatives cannot list
what nobody has seen yet (a towel hanging from the dispenser with no hand). The window is stored as background
(it IS background for the concept: GT, scoring and thresholds see background) and the name is kept on the review
row (reviews.lookalike), so feedback can write a prompt note for a name that dominates the false positives and
propose it as a new hard_negative. A name that is already a hard_negative is stored as that label; the positive
label or `unsure` as a name is refused.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from autolabel.media.video import clip_path
from autolabel.qc.router import REVIEW, get_run
from autolabel.schema import BACKGROUND, UNSURE
from autolabel.spec import OTHER

COLUMNS = ["task_id", "video_id", "t0", "t1", "score", "model_label", "reason", "clip", "allowed_labels",
           "verdict", "reviewer"]
YES = {"yes", "y", "1", "true"}
NO = {"no", "n", "0", "false", "none", OTHER}   # "other": the VLM's none-of-the-listed answer (model_label column)
LOOKALIKE_PREFIX = f"{OTHER}:"                    # other:<name> = background, and it is look-alike <name>
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
VERDICT_HELP = "the positive label or yes, background or no, unsure, a label of the concept, or other:<look_alike>"


def _norm(x: str) -> str:
    return str(x).strip().lower().replace(" ", "_").replace("-", "_")


def parse_verdict(spec, raw) -> tuple[str, str | None] | None:
    """(stored label, named look-alike or None) for a reviewer's answer; None if it is not allowed.

    `other:<name>` -> (background, name); a name that is a hard_negative -> (that label, None); background / other /
    none as the name -> plain background; the positive label, unsure or a non-snake_case name -> None."""
    text = str(raw).strip()
    head, sep, name = text.partition(":")
    if sep and _norm(head) == OTHER:
        name = _norm(name)
        if name in spec.hard_negatives:
            return name, None
        if name in (BACKGROUND, OTHER, "none"):
            return BACKGROUND, None
        if name in (spec.positive_label, UNSURE) or not NAME_RE.match(name):
            return None
        return BACKGROUND, name
    v = _norm(text)
    if v in YES:
        return spec.positive_label, None
    if v in NO:
        return BACKGROUND, None
    return (v, None) if v in spec.labels else None


def normalise_verdict(spec, raw) -> str | None:
    """Canonical label for a reviewer's answer (other:<name> -> background), or None if it is not allowed."""
    p = parse_verdict(spec, raw)
    return None if p is None else p[0]


def verdict_text(label: str, lookalike: str | None = None) -> str:
    """The verdict cell that parses back to (label, lookalike)."""
    return f"{LOOKALIKE_PREFIX}{lookalike}" if lookalike else label


def read_rows(path: str | Path) -> tuple[list[str], list[tuple[int, dict]]]:
    """(lower-cased header, [(line number, row)]) with every value stripped."""
    text = Path(path).read_text(encoding="utf-8-sig")
    head = text.split("\n", 1)[0]
    reader = csv.DictReader(io.StringIO(text), delimiter=max(",;\t", key=head.count))
    reader.fieldnames = [h.strip().lower() for h in (reader.fieldnames or [])]
    rows = [(reader.line_num, {k: (v or "").strip() for k, v in row.items()
                               if k is not None and not isinstance(v, list)})   # extra cells: key None
            for row in reader]
    return list(reader.fieldnames), rows


def write_rows(path: str | Path, fields: list[str], rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def export_csv(ctx, run_id: str, path: str | Path) -> int:
    """Write the run's review set (qc_status 'review') as a CSV for the labelling team; returns the row count."""
    spec, store = ctx.spec, ctx.store
    get_run(ctx, run_id)
    allowed = "|".join(spec.labels)
    rows = []
    for p in store.predictions(run_id, qc_status=REVIEW):
        wid = int(round(p["t0"] / ctx.window_s))
        rows.append({"task_id": p["id"], "video_id": p["video_id"], "t0": p["t0"], "t1": p["t1"],
                     "score": "" if p["score"] is None else round(p["score"], 4), "model_label": p["label"] or "",
                     "reason": p["qc_reason"] or "", "clip": str(clip_path(ctx.clips_dir(p["video_id"]), wid)),
                     "allowed_labels": allowed, "verdict": "", "reviewer": ""})
    write_rows(path, COLUMNS, rows)
    store.log(ctx.concept, "qc_export", {"run_id": run_id, "format": "csv", "path": str(path), "n": len(rows)})
    return len(rows)


def import_csv(ctx, run_id: str, path: str | Path, reviewer: str | None = None) -> int:
    """Store the verdicts of a filled review CSV (rows with an empty verdict are skipped); returns reviews added.

    Reviewer per row: the `reviewer` column, else the `reviewer` argument, else "unknown"."""
    spec, store = ctx.spec, ctx.store
    get_run(ctx, run_id)
    fields, rows = read_rows(path)
    missing = sorted({"task_id", "verdict"} - set(fields))
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
    known = {p["id"] for p in store.predictions(run_id)}
    out: dict[tuple[int, str], dict] = {}   # (window, reviewer) -> review; a later duplicate row wins
    bad = []
    for line, row in rows:
        raw = row.get("verdict", "")
        if not raw:
            continue
        try:
            pid = int(float(row.get("task_id", "")))
        except ValueError:
            bad.append(f"line {line}: task_id {row.get('task_id')!r} is not a number")
            continue
        parsed = parse_verdict(spec, raw)
        if parsed is None:
            bad.append(f"line {line} (task_id {pid}): verdict {raw!r} is not an allowed label")
        elif pid not in known:
            bad.append(f"line {line}: task_id {pid} is not a window of run {run_id}")
        else:
            who = row.get("reviewer") or reviewer or "unknown"
            out[(pid, who)] = {"prediction_id": pid, "run_id": run_id, "reviewer": who, "verdict": parsed[0],
                               "lookalike": parsed[1]}
    if bad:
        raise ValueError(f"{path}: {len(bad)} invalid row(s), nothing imported. Allowed verdicts: "
                         f"{', '.join(spec.labels)} (or yes/no, or other:<look_alike> for background that is a "
                         "named look-alike)\n  " + "\n  ".join(bad))
    n = store.add_reviews(list(out.values())) if out else 0
    store.log(ctx.concept, "qc_import", {"run_id": run_id, "format": "csv", "path": str(path), "n": n})
    return n
