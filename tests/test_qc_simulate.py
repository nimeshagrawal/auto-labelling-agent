"""Simulated reviewer: review CSV verdicts come from hidden GT; windows without GT stay blank."""
from __future__ import annotations

import csv

PIPE = {"id": "p-test", "label_type": "temporal_segment", "stages": [
    {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}


def _run(ctx, vid, n):
    from autolabel.qc.router import route

    ctx.spec.budgets.human_review_pct = 100
    ctx.spec.budgets.audit_pct = 0
    rows = [{"video_id": vid, "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": 0.4 + 0.02 * i, "label": None}
            for i in range(n)]
    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, rows)
    route(ctx, run)
    return run


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_simulate_fills_from_gt_and_imports(ctx, media, tmp_path):
    from autolabel.qc.reviewfile import export_csv, import_csv
    from autolabel.qc.simulate import simulate_review_csv

    media("vS", 10)
    ctx.store.add_gt(ctx.concept, "vS", [{"t0": 0.0, "t1": 12.0, "label": "shaving_face"},
                                         {"t0": 12.0, "t1": 16.0, "label": "beard_trimmer"}],
                     annotator="annotator1", source="gt", coverage=[(0.0, 24.0)])   # windows 6-9: nobody looked
    run = _run(ctx, "vS", 10)
    export_csv(ctx, run, tmp_path / "in.csv")
    assert simulate_review_csv(ctx, run, tmp_path / "in.csv", tmp_path / "out.csv") == 6

    rows = _read(tmp_path / "out.csv")
    assert [r["verdict"] for r in rows] == ["shaving_face"] * 3 + ["beard_trimmer"] + ["background"] * 2 + [""] * 4
    assert [r["reviewer"] for r in rows] == ["simulated_gt"] * 6 + [""] * 4
    assert _read(tmp_path / "in.csv")[0]["verdict"] == ""          # input untouched

    assert import_csv(ctx, run, tmp_path / "out.csv") == 6
    assert {r["reviewer"] for r in ctx.store.reviews(run)} == {"simulated_gt"}


def test_simulate_without_frames_uses_window_times(ctx, tmp_path):
    from autolabel.qc.reviewfile import export_csv
    from autolabel.qc.simulate import simulate_review_csv

    # no media on disk (ctx.n_windows == 0): the CSV's own window times size the GT grid; review GT is ignored
    ctx.store.add_gt(ctx.concept, "vX", [{"t0": 8.0, "t1": 20.0, "label": "shaving_face"}],
                     annotator="a", source="gt", coverage=[(0.0, 20.0)])
    run = _run(ctx, "vX", 5)
    export_csv(ctx, run, tmp_path / "in.csv")
    # review GT written after routing (e.g. another reviewer) must not leak into the simulated verdicts
    ctx.store.add_gt(ctx.concept, "vX", [{"t0": 0.0, "t1": 4.0, "label": "manikin"}],
                     annotator="r", source="review", coverage=[(0.0, 4.0)])
    assert simulate_review_csv(ctx, run, tmp_path / "in.csv", tmp_path / "out.csv") == 5
    assert [r["verdict"] for r in _read(tmp_path / "out.csv")] == ["background"] * 2 + ["shaving_face"] * 3
