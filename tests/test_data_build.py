"""Dataset build: seed GT + pool review/silver for train, frozen GT for test; the pool's hidden GT is never read."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from autolabel.datasets.build import build_dataset, load_manifest
from autolabel.datasets.splits import assign_splits

C = "shaving_face"
BG = "background"
PIPE = {"id": "p-siglip", "label_type": "temporal_segment", "calibration": None, "notes": "",
        "stages": [{"model": "siglip-so400m", "task": "zero_shot_windows", "role": "classifier", "params": {}}]}


def seg(t0: float, t1: float, label: str = C) -> dict:
    return {"t0": t0, "t1": t1, "label": label}


def label_run(ctx, statuses: dict[str, list]) -> str:
    """A finished label run with one prediction per window that has a QC status (None = no prediction)."""
    rid = ctx.store.new_run(C, "label", pipeline=PIPE)
    rows = [{"video_id": vid, "t0": i * 4.0, "t1": (i + 1) * 4.0, "score": 0.5, "qc_status": st}
            for vid, sts in statuses.items() for i, st in enumerate(sts) if st]
    ctx.store.add_predictions(rid, C, rows)
    ctx.store.finish_run(rid)
    return rid


@pytest.fixture
def world(ctx, media):
    """seed1 (GT), pool1 (hidden all-positive GT + reviews of w0-w2), test1 (GT); one label run over all three."""
    st = ctx.store
    media("seed1", 6, "c_seed")
    media("pool1", 6, "c_pool")
    media("test1", 5, "c_test")
    st.add_gt(C, "seed1", [seg(4, 12), seg(16, 20, "unsure"), seg(20, 24, "applying_lather")], "ann", "gt", [(0, 24)])
    st.add_gt(C, "pool1", [seg(0, 24)], "ann", "gt", [(0, 24)])                       # hidden GT
    st.add_gt(C, "pool1", [seg(0, 4), seg(8, 12, "unsure")], "rev", "review", [(0, 12)])  # w0 pos, w1 bg, w2 unsure
    st.add_gt(C, "test1", [seg(0, 8)], "ann", "gt", [(0, 20)])
    st.set_splits(C, {"seed1": "seed", "pool1": "pool", "test1": "test"})
    return label_run(ctx, {"pool1": ["auto_neg", "auto_pos", "auto_pos", "auto_pos", "auto_neg", "review"],
                           "test1": ["auto_pos"] * 5, "seed1": ["auto_neg"] * 6})


def by_window(items: list[dict], vid: str) -> dict[int, tuple]:
    return {it["window_id"]: (it["label"], it["source"], it["weight"]) for it in items if it["video_id"] == vid}


def test_train_is_seed_gt_plus_review_then_silver_and_test_is_gt_only(ctx, world):
    info = build_dataset(ctx, silver_weight=0.25)
    m = load_manifest(info["manifest"])
    train, test = m["items"]["train"], m["items"]["test"]
    assert by_window(train, "seed1") == {0: (BG, "gt", 1.0), 1: (C, "gt", 1.0), 2: (C, "gt", 1.0),
                                         3: (BG, "gt", 1.0), 5: ("applying_lather", "gt", 1.0)}   # w4 unsure
    # review beats silver (w0, w1), unsure review drops the window (w2), silver weighted (w3, w4),
    # a window still routed to review is left out (w5); hidden GT (all positive) never shows up (w1, w4)
    assert by_window(train, "pool1") == {0: (C, "review", 1.0), 1: (BG, "review", 1.0),
                                         3: (C, "silver", 0.25), 4: (BG, "silver", 0.25)}
    # the frozen test split only ever carries GT, whatever the label run said about it
    assert by_window(test, "test1") == {0: (C, "gt", 1.0), 1: (C, "gt", 1.0), 2: (BG, "gt", 1.0),
                                        3: (BG, "gt", 1.0), 4: (BG, "gt", 1.0)}
    it = next(i for i in train if i["video_id"] == "pool1" and i["window_id"] == 3)
    assert (it["t0"], it["t1"], it["target"]) == (12.0, 16.0, 1)
    assert it["clip"] == str(ctx.clips_dir("pool1") / "00003.mp4") and it["frames_dir"] == str(ctx.frames_dir("pool1"))
    s = info["stats"]
    assert s["train"]["by_source"] == {"gt": 5, "review": 2, "silver": 2} and s["train"]["positives"] == 4
    assert s["test"] == {"n": 5, "positives": 2, "videos": 1, "weight": 5.0, "by_source": {"gt": 5},
                         "positives_by_source": {"gt": 2}, "by_label": {C: 2, BG: 3}}
    assert s["excluded"] == {"unsure": 2, "qc_review": 1}
    assert info["dataset_id"] == m["dataset_id"] == f"{C}-v1" and info["sha256"] == m["sha256"]
    assert ctx.store.datasets(C)[0]["manifest"] == info["manifest"]
    assert Path(info["manifest"]) == ctx.paths.datasets / C / "v1" / "manifest.json"


def test_pool_hidden_gt_is_never_read(ctx, world, monkeypatch):
    calls = []
    window_labels, segments = ctx.store.gt_window_labels, ctx.store.gt_segments

    def spy_window_labels(concept, vid, n, window_s, sources=("gt",)):
        calls.append((vid, tuple(sources)))
        return window_labels(concept, vid, n, window_s, sources=sources)

    def spy_segments(concept, vid, sources=("gt", "review")):   # also catches the store's internal read
        calls.append((vid, tuple(sources)))
        return segments(concept, vid, sources)

    monkeypatch.setattr(ctx.store, "gt_window_labels", spy_window_labels)
    monkeypatch.setattr(ctx.store, "gt_segments", spy_segments)
    build_dataset(ctx)
    assert ("pool1", ("review",)) in calls
    assert not [c for c in calls if c[0] == "pool1" and "gt" in c[1]]
    assert ("seed1", ("gt",)) in calls and ("test1", ("gt",)) in calls


def test_sha256_stable_versions_increment_and_tampering_detected(ctx, world):
    a, b = build_dataset(ctx), build_dataset(ctx)
    assert (a["version"], b["version"]) == (1, 2) and a["sha256"] == b["sha256"]
    assert [d["dataset_id"] for d in ctx.store.datasets(C)] == [f"{C}-v1", f"{C}-v2"]
    ctx.store.add_gt(C, "pool1", [], "rev", "review", [(20, 24)])    # a new review (w5 -> background)
    c = build_dataset(ctx)
    assert c["sha256"] != a["sha256"]
    assert by_window(load_manifest(c["manifest"])["items"]["train"], "pool1")[5] == (BG, "review", 1.0)
    p = Path(a["manifest"])
    m = json.loads(p.read_text())
    m["items"]["train"][0]["label"] = C
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="sha256"):
        load_manifest(p)


def test_later_label_run_overrides_and_silver_can_be_off(ctx, world):
    r2 = label_run(ctx, {"pool1": [None, None, None, "review", None, "auto_pos"]})
    m = load_manifest(build_dataset(ctx, label_run_ids=[world, r2])["manifest"])
    assert {k: v[1] for k, v in by_window(m["items"]["train"], "pool1").items()} == \
        {0: "review", 1: "review", 4: "silver", 5: "silver"}                # w3 is back in review
    assert m["params"]["label_run_ids"] == [world, r2]
    off = build_dataset(ctx, label_run_ids=[world], include_silver=False)
    assert off["stats"]["train"]["by_source"] == {"gt": 5, "review": 2}
    assert off["stats"]["excluded"]["silver_off"] == 2
    with pytest.raises(ValueError, match="unknown label run"):
        build_dataset(ctx, label_run_ids=["label-nope"])


def test_manifest_lineage(ctx, world):
    ctx.store.set_thresholds(C, "p-siglip", 0.2, 0.8)
    ctx.store.set_state(C, "prompt_notes", ["Lather alone is not shaving."])
    ctx.store.set_state(C, "current_pipeline", PIPE)
    m = load_manifest(build_dataset(ctx)["manifest"])
    lin = m["lineage"]
    assert [(r["run_id"], r["pipeline_id"]) for r in lin["label_runs"]] == [(world, "p-siglip")]
    assert lin["thresholds"]["p-siglip"]["low"] == 0.2 and lin["thresholds"]["p-siglip"]["version"] == 1
    assert lin["prompt_notes"] == ["Lather alone is not shaving."]
    assert lin["current_pipeline"]["id"] == "p-siglip"
    assert lin["models"] == {"siglip-so400m": "google/siglip-so400m-patch14-384"}
    assert (m["spec_version"], m["window_s"], m["fps"], m["positive_label"]) == (1, 4, 4, C)
    assert m["splits"] == {"seed": 1, "pool": 1, "test": 1}
    assert m["labels"] == ctx.spec.labels


def test_sourced_video_from_a_test_channel_never_reaches_train(ctx, world, media):
    media("src_leak", 3, "c_test")      # sourced after the split froze, same channel as test1
    ctx.store.add_concept_video(C, "src_leak", "sourced", "downloaded")
    ctx.store.add_concept_video(C, "src_ok", "sourced", "downloaded")   # no media -> reported, not crashed
    out = assign_splits(ctx)
    assert ctx.store.splits(C)["src_leak"] == "pool" and out["leaked_channels"] == ["c_test"]
    rid = label_run(ctx, {"src_leak": ["auto_pos"] * 3})
    info = build_dataset(ctx, label_run_ids=[world, rid])
    vids = {it["video_id"] for it in load_manifest(info["manifest"])["items"]["train"]}
    assert "src_leak" not in vids and {"seed1", "pool1"} <= vids
    assert info["stats"]["leak_videos"] == ["src_leak"] and info["stats"]["excluded"]["leak"] == 3
    assert info["stats"]["missing_media"] == ["src_ok"]
