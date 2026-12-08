"""Review CSV: export of the review set, import with verdict aliases, Excel re-saves, and strict validation."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

PIPE = {"id": "p-test", "label_type": "temporal_segment", "stages": [
    {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}]}


def _routed_run(ctx, media, review_all=True):
    from autolabel.qc.router import route

    media("vA", 6)
    media("vB", 4)
    if review_all:
        ctx.spec.budgets.human_review_pct = 100
        ctx.spec.budgets.audit_pct = 0
    rows = [{"video_id": "vA", "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": s, "label": lab}
            for i, (s, lab) in enumerate([(0.55, "shaving_face"), (0.4, "beard_trimmer"), (0.6, None), (None, None),
                                          (0.3, "other"), (0.7, "manikin")])]
    rows += [{"video_id": "vB", "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": s, "label": None}
             for i, s in enumerate([0.45, 0.5, 0.65, 0.2])]
    run = ctx.store.new_run(ctx.concept, "label", PIPE)
    ctx.store.add_predictions(run, ctx.concept, rows)
    route(ctx, run)
    return run


def _read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_export_columns_and_clip_paths(ctx, media, tmp_path):
    from autolabel.qc.reviewfile import COLUMNS, export_csv

    run = _routed_run(ctx, media)
    n = export_csv(ctx, run, tmp_path / "sub" / "review.csv")
    rows = _read(tmp_path / "sub" / "review.csv")
    assert n == len(rows) == 10
    assert list(rows[0]) == COLUMNS
    review_ids = {p["id"] for p in ctx.store.predictions(run, qc_status="review")}
    assert {int(r["task_id"]) for r in rows} == review_ids
    by_t0 = {(r["video_id"], float(r["t0"])): r for r in rows}
    r = by_t0[("vA", 8.0)]
    assert Path(r["clip"]) == ctx.clips_dir("vA") / "00002.mp4" and Path(r["clip"]).exists()
    assert r["allowed_labels"].split("|") == ctx.spec.labels
    assert (r["score"], r["model_label"], r["reason"], r["verdict"], r["reviewer"]) == ("0.6", "", "uncertain", "", "")
    assert (by_t0[("vA", 12.0)]["score"], by_t0[("vA", 12.0)]["reason"]) == ("", "error")
    assert by_t0[("vA", 4.0)]["model_label"] == "beard_trimmer"


def test_import_normalises_aliases_and_reviewers(ctx, media, tmp_path):
    from autolabel.qc.reviewfile import export_csv, import_csv

    run = _routed_run(ctx, media)
    path = tmp_path / "review.csv"
    export_csv(ctx, run, path)
    rows = _read(path)
    answers = ["Yes", "n", "Beard Trimmer", "UNSURE", "true", " none ", "", "shaving-face", "0", "Background"]
    who = ["alice", "", "", "alice", "", "", "", "", "", ""]
    for r, a, w in zip(rows, answers, who):
        r["verdict"], r["reviewer"] = a, w
    # as re-saved by a spreadsheet: UTF-8 BOM and ';' separators
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        wr.writeheader()
        wr.writerows(rows)

    assert import_csv(ctx, run, path, reviewer="bob") == 9
    got = {r["id"]: (r["verdict"], r["reviewer"]) for r in ctx.store.reviews(run)}
    expected = ["shaving_face", "background", "beard_trimmer", "unsure", "shaving_face", "background", None,
                "shaving_face", "background", "background"]
    for r, v, w in zip(rows, expected, who):
        pid = int(r["task_id"])
        if v is None:
            assert pid not in got
            assert next(p for p in ctx.store.predictions(run) if p["id"] == pid)["qc_status"] == "review"
        else:
            assert got[pid] == (v, w or "bob")
    assert len(ctx.store.predictions(run, qc_status="reviewed")) == 9

    # no reviewer anywhere -> "unknown"; re-importing a corrected verdict updates it in place
    rows[6]["verdict"], rows[6]["reviewer"] = "manikin", ""
    rows[0]["verdict"] = "no"
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows[:1] + rows[6:7])
    assert import_csv(ctx, run, path) == 2
    got = {(r["id"], r["reviewer"]): r["verdict"] for r in ctx.store.reviews(run)}
    assert got[(int(rows[6]["task_id"]), "unknown")] == "manikin"
    assert got[(int(rows[0]["task_id"]), "alice")] == "background"


def test_invalid_labels_fail_listing_rows_and_write_nothing(ctx, media, tmp_path):
    from autolabel.qc.reviewfile import export_csv, import_csv

    run = _routed_run(ctx, media)
    path = tmp_path / "review.csv"
    export_csv(ctx, run, path)
    rows = _read(path)
    rows[0]["verdict"], rows[3]["verdict"], rows[5]["verdict"] = "yes", "shaving_legs", "maybe"
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with pytest.raises(ValueError) as e:
        import_csv(ctx, run, path)
    msg = str(e.value)
    assert "2 invalid row(s)" in msg and "line 5" in msg and "'shaving_legs'" in msg and "line 7" in msg
    assert f"task_id {rows[3]['task_id']}" in msg and "'maybe'" in msg
    assert ctx.store.reviews(run) == []

    # a window of another run is refused too
    rows = [dict(rows[0], task_id="999999", verdict="yes")]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with pytest.raises(ValueError, match="not a window of run"):
        import_csv(ctx, run, path)


def test_export_only_routed_review_rows(ctx, media, tmp_path):
    from autolabel.qc.reviewfile import export_csv

    run = _routed_run(ctx, media, review_all=False)   # default 12% budget: 2 reviews of 10 + 0 auto windows
    n = export_csv(ctx, run, tmp_path / "r.csv")
    assert n == len(ctx.store.predictions(run, qc_status="review")) == 2
    assert {r["reason"] for r in _read(tmp_path / "r.csv")} <= {"error", "uncertain"}


def test_other_model_label_is_a_background_verdict(ctx):
    from autolabel.qc.reviewfile import normalise_verdict
    from autolabel.schema import BACKGROUND

    # model_label shows "other" for the VLM's none-of-the-listed answer: copying it means background
    assert normalise_verdict(ctx.spec, "other") == BACKGROUND and normalise_verdict(ctx.spec, " Other ") == BACKGROUND
    assert normalise_verdict(ctx.spec, "otherwise") is None
