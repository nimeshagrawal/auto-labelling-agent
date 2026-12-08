"""Fix 13: the default dataset build takes silver from every finished label run (later runs override), not only
the latest one; explicit run lists are applied in the store's run order too."""
from __future__ import annotations

from autolabel.datasets.build import build_dataset, load_manifest

C, BG = "shaving_face", "background"
PIPE = {"id": "p-siglip", "label_type": "temporal_segment", "stages": [
    {"model": "siglip-so400m", "task": "zero_shot_windows", "role": "classifier", "params": {}}]}


def _label_run(ctx, statuses: dict[str, list], status: str | None = "done") -> str:
    rid = ctx.store.new_run(C, "label", pipeline=PIPE)
    ctx.store.add_predictions(rid, C, [{"video_id": vid, "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": 0.5,
                                        "qc_status": st} for vid, sts in statuses.items()
                                       for i, st in enumerate(sts) if st])
    if status:
        ctx.store.finish_run(rid, status)
    return rid


def _silver(info: dict) -> dict[str, dict[int, str]]:
    out: dict[str, dict[int, str]] = {}
    for it in load_manifest(info["manifest"])["items"]["train"]:
        if it["source"] == "silver":
            out.setdefault(it["video_id"], {})[it["window_id"]] = it["label"]
    return out


def test_fix_qc_default_build_reads_silver_from_every_done_label_run(ctx, media):
    media("p1", 3, "c1")
    media("p2", 3, "c2")
    ctx.store.set_splits(C, {"p1": "pool", "p2": "pool"})
    a = _label_run(ctx, {"p1": ["auto_pos", "auto_neg", "auto_pos"]})
    b = _label_run(ctx, {"p2": ["auto_neg", "auto_pos", "auto_neg"]})      # the latest run: other pool video
    _label_run(ctx, {"p2": ["auto_pos"] * 3}, status="failed")              # never silver
    _label_run(ctx, {"p1": ["auto_neg"] * 3}, status=None)                  # still running: never silver

    info = build_dataset(ctx)
    assert _silver(info) == {"p1": {0: C, 1: BG, 2: C}, "p2": {0: BG, 1: C, 2: BG}}   # a's silver is kept
    assert load_manifest(info["manifest"])["params"]["label_run_ids"] == [a, b]
    assert info["stats"]["train"]["by_source"] == {"silver": 6}


def test_fix_qc_later_run_overrides_even_within_the_same_second(ctx, media):
    media("p1", 3, "c1")
    ctx.store.set_splits(C, {"p1": "pool"})
    a = _label_run(ctx, {"p1": ["auto_pos", "auto_pos", "auto_neg"]})
    e = _label_run(ctx, {"p1": ["review", None, "auto_pos"]})             # newer: w0 back in review, w2 flips
    with ctx.store.tx() as db:   # started_at has 1 s resolution: same-second runs are ordered by insertion
        db.execute("UPDATE runs SET started_at='2026-10-01T00:00:00'")

    want = {"p1": {1: C, 2: C}}
    assert _silver(build_dataset(ctx)) == want
    explicit = build_dataset(ctx, label_run_ids=[e, a, e])                  # caller's order does not matter
    assert _silver(explicit) == want
    assert load_manifest(explicit["manifest"])["params"]["label_run_ids"] == [a, e]
    assert explicit["stats"]["excluded"] == {"qc_review": 1}
