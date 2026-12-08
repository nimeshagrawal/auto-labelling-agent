"""Simulated reviewer: answer a review CSV from hidden GT, to test the QC -> feedback loop end to end.

Why: pool videos can carry GT the engine never reads (source 'gt'). Filling the review CSV from it shows what the
routing budget, the recalibrated thresholds and the prompt notes buy, without waiting for the labelling team.
It is a test harness: its reviews are marked reviewer "simulated_gt". Windows no human looked at (GT None) are
left blank, so they are skipped by import_csv like any unanswered row; GT labels the spec no longer knows count
as background (not the concept, not a known look-alike). A review file with windows on test-split videos is
refused: answering them from the frozen test GT would feed test labels into thresholds, scores and prompt notes.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from autolabel.qc.reviewfile import read_rows, write_rows
from autolabel.qc.router import get_run, refuse_test_split
from autolabel.schema import BACKGROUND

REVIEWER = "simulated_gt"


def simulate_review_csv(ctx, run_id: str, in_csv: str | Path, out_csv: str | Path) -> int:
    """Copy in_csv to out_csv with verdict/reviewer filled from GT; returns the number of rows answered."""
    store, spec, w = ctx.store, ctx.spec, ctx.window_s
    get_run(ctx, run_id)
    fields, rows = read_rows(in_csv)
    fields += [c for c in ("verdict", "reviewer") if c not in fields]
    max_t1: dict[str, float] = defaultdict(float)
    for _, r in rows:
        max_t1[r["video_id"]] = max(max_t1[r["video_id"]], float(r["t1"]))
    refuse_test_split(ctx, run_id, max_t1, "answered from its GT")
    gt = {}
    for vid, t1 in max_t1.items():   # frames may be gone (or never extracted here): the CSV's windows set n too
        n = max(ctx.n_windows(vid), math.ceil(t1 / w - 1e-9))
        gt[vid] = store.gt_window_labels(ctx.concept, vid, n, w, sources=("gt",))
    filled = 0
    for _, r in rows:
        labels, i = gt[r["video_id"]], int(round(float(r["t0"]) / w))
        lab = labels[i] if 0 <= i < len(labels) else None
        if lab is None:
            continue
        r["verdict"], r["reviewer"] = (lab if lab in spec.labels else BACKGROUND), REVIEWER
        filled += 1
    write_rows(out_csv, fields, [r for _, r in rows])
    store.log(ctx.concept, "qc_simulate", {"run_id": run_id, "in": str(in_csv), "out": str(out_csv),
                                           "rows": len(rows), "filled": filled})
    return filled
