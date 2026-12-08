"""Splits: grouped by channel, deterministic, frozen; new GT joins its channel's split; sourced videos are pool."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from autolabel.datasets.splits import SPLITS, assign_splits

C = "shaving_face"


def add_gt(ctx, media, vid: str, channel: str) -> str:
    media(vid, 1, channel)
    ctx.store.add_gt(C, vid, [{"t0": 0.0, "t1": 4.0, "label": C}], "tester", "gt", [(0.0, 4.0)])
    return vid


def add_sourced(ctx, media, vid: str, channel: str, status: str = "downloaded") -> str:
    media(vid, 1, channel)
    ctx.store.add_concept_video(C, vid, "sourced", status)
    return vid


def six_channels(ctx, media, seed: int = 4, pool: int = 4) -> None:
    """12 GT videos, 2 per channel c0..c5."""
    ctx.spec.gt.seed_videos, ctx.spec.gt.pool_videos = seed, pool
    for c in range(6):
        for k in range(2):
            add_gt(ctx, media, f"v{c}{k}", f"c{c}")


def splits_by_channel(ctx) -> dict[str, set]:
    out = defaultdict(set)
    for vid, sp in ctx.store.splits(C).items():
        out[ctx.store.get_video(vid)["channel_id"] or vid].add(sp)
    return out


def channel_in(ctx, split: str) -> str:
    return ctx.store.get_video(ctx.store.split_videos(C, split)[0])["channel_id"]


def test_channel_grouped_splits_are_deterministic(ctx, media):
    six_channels(ctx, media)
    out = assign_splits(ctx)
    first = ctx.store.splits(C)
    assert (out["seed"], out["pool"], out["test"]) == (4, 4, 4)
    assert out["channels"] == {"seed": 2, "pool": 2, "test": 2}
    assert out["gt"] == {"seed": 4, "pool": 4, "test": 4} and not out["frozen"] and out["new"] == 12
    assert all(len(sps) == 1 for sps in splits_by_channel(ctx).values())   # no channel spans two splits
    # the documented recipe: sorted groups, default_rng(random_seed) permutation, seed -> pool -> test
    order = [f"c{i}" for i in np.random.default_rng(ctx.spec.gt.random_seed).permutation(6)]
    expect = dict(zip(order, ["seed", "seed", "pool", "pool", "test", "test"]))
    assert {ctx.store.get_video(v)["channel_id"]: sp for v, sp in first.items()} == expect
    # re-splitting from scratch gives the same answer
    assign_splits(ctx, force=True)
    assert ctx.store.splits(C) == first
    assert ctx.store.events(C, "splits")[-1]["payload"]["force"] is True


def test_same_split_in_a_fresh_store_whatever_the_insert_order(ctx, media, tmp_path, monkeypatch):
    six_channels(ctx, media)
    assign_splits(ctx)
    first = ctx.store.splits(C)

    from autolabel.context import Ctx

    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / "other"))
    other = Ctx.load(C)
    other.spec.gt.seed_videos, other.spec.gt.pool_videos = 4, 4
    for vid in sorted(first, reverse=True):
        other.store.upsert_video(vid, channel_id=ctx.store.get_video(vid)["channel_id"])
        other.store.add_gt(C, vid, [], "tester", "gt", [(0.0, 4.0)])
    assign_splits(other)
    assert other.store.splits(C) == first


def test_frozen_splits_new_gt_joins_its_channel(ctx, media):
    six_channels(ctx, media)
    assign_splits(ctx)
    before = ctx.store.splits(C)
    for sp in SPLITS:
        add_gt(ctx, media, f"new_{sp}", channel_in(ctx, sp))
    add_gt(ctx, media, "new_channel", "c_new")
    add_sourced(ctx, media, "src", "c_src")
    add_gt(ctx, media, "gt_src_channel", "c_src")   # channel only known through a sourced (pool) video
    out = assign_splits(ctx)
    after = ctx.store.splits(C)
    assert {v: after[v] for v in before} == before    # nothing that was assigned moved
    assert all(after[f"new_{sp}"] == sp for sp in SPLITS)
    assert after["new_channel"] == "test"
    assert after["src"] == after["gt_src_channel"] == "pool"
    assert out["frozen"] and out["new"] == 6 and out["test"] == 6 and out["leaked_channels"] == []
    assert all(len(sps) == 1 for sps in splits_by_channel(ctx).values())
    assert assign_splits(ctx)["new"] == 0              # idempotent


def test_sourced_videos_are_pool_and_keep_their_channel_out_of_test(ctx, media):
    six_channels(ctx, media)
    assign_splits(ctx)
    test_ch = channel_in(ctx, "test")
    add_sourced(ctx, media, "s_same", test_ch)          # shares a channel with GT that was headed for test
    add_sourced(ctx, media, "s_new", "c_x", status="labelled")
    add_sourced(ctx, media, "s_skip", "c_y", status="discovered")   # no media yet -> no split
    out = assign_splits(ctx, force=True)
    sp = ctx.store.splits(C)
    assert sp["s_same"] == sp["s_new"] == "pool" and "s_skip" not in sp
    assert {sp[v] for v in sp if ctx.store.get_video(v)["channel_id"] == test_ch} == {"pool"}
    assert out["sourced"] == 2 and out["gt"]["test"] == 2 and out["gt"]["pool"] == 6
    assert out["leaked_channels"] == []
    assert all(len(sps) == 1 for sps in splits_by_channel(ctx).values())


def test_gt_on_sourced_pool_videos_does_not_freeze_the_split(ctx, media):
    ctx.spec.gt.seed_videos, ctx.spec.gt.pool_videos = 2, 2
    add_sourced(ctx, media, "src0", "c_src")
    assign_splits(ctx)                                               # before any GT: sourced -> pool
    ctx.store.add_gt(C, "src0", [], "tester", "gt", [(0.0, 4.0)])     # the team annotates that pool video
    for k in range(4):
        add_gt(ctx, media, f"v{k}", f"c{k}")
    add_gt(ctx, media, "v_src", "c_src")
    out = assign_splits(ctx)
    sp = ctx.store.splits(C)
    assert not out["frozen"] and sp["src0"] == sp["v_src"] == "pool"   # joins its channel's GT
    assert out["gt"] == {"seed": 2, "pool": 2, "test": 2}               # pool quota already met by those two
    assert all(len(sps) == 1 for sps in splits_by_channel(ctx).values())


def test_split_by_video_and_missing_channel_fallback(ctx, media):
    ctx.spec.gt.seed_videos, ctx.spec.gt.pool_videos = 2, 2
    for k in range(6):
        add_gt(ctx, media, f"v{k}", "one_channel")
    out = assign_splits(ctx)
    assert (out["seed"], out["pool"], out["test"]) == (6, 0, 0)   # one channel = one group

    ctx.spec.gt.split_by = "video"
    out = assign_splits(ctx, force=True)
    assert (out["seed"], out["pool"], out["test"]) == (2, 2, 2)

    ctx.spec.gt.split_by = "channel"
    for k in range(6):
        ctx.store.upsert_video(f"v{k}", channel_id=None)      # no channel id -> the video is its own group
    out = assign_splits(ctx, force=True)
    assert (out["seed"], out["pool"], out["test"]) == (2, 2, 2) and out["channels"]["test"] == 2
