"""Regression: import-local never forks a GT video (symlinked media, sidecar id, other copy) and never rewrites a
known channel; a missing channel is filled from the sidecar."""
from __future__ import annotations

import json
import os

import pytest

from autolabel.sourcing import local
from autolabel.sourcing.local import import_local_dir

VID = "7nYGwpofDVo"


@pytest.fixture
def trial_gt(ctx, tmp_path, monkeypatch):
    """shaving_bot layout: trial raw/<vid>/ files, engine media/<vid>/ symlinks to them, GT row on the link, frozen test."""
    monkeypatch.setattr(local, "probe_duration", lambda cfg, p: 99.0)
    raw = tmp_path / "trial" / "raw" / VID
    raw.mkdir(parents=True)
    (raw / f"{VID}.v360.mp4").write_bytes(b"\0" * 8)
    (raw / f"{VID}.info.json").write_text(json.dumps({"id": VID, "title": "GT shave", "channel_id": "UCgt"}))
    media = ctx.paths.media / VID
    media.mkdir(parents=True)
    for f in raw.iterdir():
        os.symlink(f, media / f.name)
    link = str(media / f"{VID}.v360.mp4")
    ctx.store.upsert_video(VID, source="youtube", title="GT shave", channel_id="UCgt", duration=120.0, path=link)
    ctx.store.add_gt(ctx.concept, VID, [{"t0": 0, "t1": 30, "label": "shaving_face"}], "ann", "gt", [(0, 120)])
    ctx.store.add_concept_video(ctx.concept, VID, origin="gt", status="downloaded")
    ctx.store.set_splits(ctx.concept, {VID: "test"})
    return {"raw": raw.parent, "link": link}


def members(ctx):
    return {r["video_id"]: r["origin"] for r in ctx.store.concept_videos(ctx.concept)}


def test_reimporting_the_trial_raw_dir_does_not_fork_symlinked_gt(ctx, trial_gt):
    assert import_local_dir(ctx, trial_gt["raw"], channel_id="batchX") == 1
    assert members(ctx) == {VID: "gt"}                                   # no '<vid>-xxxxxx' sourced copy
    v = ctx.store.get_video(VID)
    assert v["path"] == trial_gt["link"] and v["channel_id"] == "UCgt"   # link kept, frozen channel kept
    assert ctx.store.splits(ctx.concept) == {VID: "test"}
    assert ctx.store.events(ctx.concept, "import_local")[-1]["payload"]["channel_kept"] == 1


def test_other_copy_of_a_gt_video_is_not_forked(ctx, trial_gt, tmp_path):
    drop = tmp_path / "external_drop"
    drop.mkdir()
    (drop / f"{VID}.v720.mp4").write_bytes(b"\1" * 64)                 # another encode, same YouTube id
    (drop / f"{VID}.info.json").write_text(json.dumps({"id": VID, "channel_id": "UCgt"}))
    (drop / "clip01.mp4").write_bytes(b"\2")                             # file-name id of a GT video below
    other = tmp_path / "gt_clip01.mp4"
    other.write_bytes(b"\3" * 4)
    ctx.store.upsert_video("clip01", source="local", channel_id="chA", duration=50.0, path=str(other))
    ctx.store.add_gt(ctx.concept, "clip01", [], "ann", "gt", [(0, 50)])
    import_local_dir(ctx, drop)
    assert members(ctx) == {VID: "gt", "clip01": "sourced"}             # clip01 had GT but no concept row
    assert ctx.store.get_video(VID)["path"] == trial_gt["link"] and ctx.store.get_video(VID)["duration"] == 120.0
    assert ctx.store.get_video("clip01")["path"] == str(other) and ctx.store.get_video("clip01")["duration"] == 50.0


def test_sidecar_channel_fills_a_row_without_one(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(local, "probe_duration", lambda cfg, p: 10.0)
    ctx.store.upsert_video("abcDEF12345", source="youtube", title="from search")   # no channel known yet
    ctx.store.upsert_video("plain", source="local", title="plain")
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "abcDEF12345.mp4").write_bytes(b"\0")
    (drop / "abcDEF12345.info.json").write_text(json.dumps({"id": "abcDEF12345", "channel_id": "UCbob"}))
    (drop / "plain.mp4").write_bytes(b"\0")
    import_local_dir(ctx, drop)
    assert ctx.store.get_video("abcDEF12345")["channel_id"] == "UCbob" and ctx.store.get_video("plain")["channel_id"] is None
    import_local_dir(ctx, drop, channel_id="batch2")
    assert ctx.store.get_video("abcDEF12345")["channel_id"] == "UCbob"   # known: not overwritten
    assert ctx.store.get_video("plain")["channel_id"] == "batch2"        # missing: filled


def test_gt_file_without_sidecar_is_not_registered_again_under_its_file_name(ctx, trial_gt):
    (trial_gt["raw"] / VID / f"{VID}.info.json").unlink()                # id would come from the name: '<vid>.v360'
    assert import_local_dir(ctx, trial_gt["raw"], channel_id="batchX") == 1
    assert members(ctx) == {VID: "gt"} and ctx.store.get_video(f"{VID}.v360") is None
    assert ctx.store.get_video(VID)["path"] == trial_gt["link"] and ctx.store.get_video(VID)["channel_id"] == "UCgt"


def test_sidecar_channel_beats_the_batch_channel(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(local, "probe_duration", lambda cfg, p: 10.0)
    ctx.store.upsert_video("known0000ab", source="youtube", title="from search")   # no channel known yet
    drop = tmp_path / "drop"
    drop.mkdir()
    for vid in ("new00000abc", "known0000ab"):
        (drop / f"{vid}.mp4").write_bytes(vid.encode())
        (drop / f"{vid}.info.json").write_text(json.dumps({"id": vid, "channel_id": "UCreal"}))
    (drop / "nosidecar.mp4").write_bytes(b"\0")
    import_local_dir(ctx, drop, channel_id="batchX")
    ch = {v: ctx.store.get_video(v)["channel_id"] for v in ("new00000abc", "known0000ab", "nosidecar")}
    assert ch == {"new00000abc": "UCreal", "known0000ab": "UCreal", "nosidecar": "batchX"}
    assert ctx.store.events(ctx.concept, "import_local")[-1]["payload"]["channel_kept"] == 2
