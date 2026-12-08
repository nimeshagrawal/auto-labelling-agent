"""Frozen seed / pool / test splits, grouped by channel.

Why by channel: in the trials, splitting by video leaked the same person and bathroom into both train and
test and inflated test AP. So a channel (fallback: the video itself) is the unit of assignment.

  seed  GT the engine may use (bake-off, calibration, training)
  pool  GT hidden from the engine (it only ever sees QC reviews of it) + every sourced video
  test  frozen GT: never trained on, never auto-labelled

Assignments are never changed by a re-run, which only places videos without a split: a new GT video joins the
split its channel's GT already uses. Once GT sits in seed or test the split is frozen and a GT video from an
unseen channel goes to test; before that, new channels are filled seed -> pool -> test. Sourced videos are
training data (pool), so a GT video sharing a channel with one never lands in test either.
`force=True` re-splits everything from scratch.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

SPLITS = ("seed", "pool", "test")
SOURCED_STATUSES = ("downloaded", "labelled")   # sourced videos with media, i.e. usable as pool


def channel_of(store, video_id: str) -> str:
    v = store.get_video(video_id) or {}
    return v.get("channel_id") or video_id


def group_key(ctx, video_id: str) -> str:
    """The unit that must never span two splits: the channel, or the video itself when split_by == 'video'."""
    return channel_of(ctx.store, video_id) if ctx.spec.gt.split_by == "channel" else video_id


def sourced_videos(ctx) -> list[str]:
    return [r["video_id"] for r in ctx.store.concept_videos(ctx.concept, origin="sourced")
            if r["status"] in SOURCED_STATUSES]


def leaked_videos(ctx, splits: dict[str, str] | None = None) -> dict[str, str]:
    """Pool videos whose group (channel) also has test videos, mapped to that group: the videos behind
    assign_splits' `leaked_channels` that would be labelled. datasets.build drops them from train by the same rule;
    the engine service never labels them either."""
    splits = ctx.store.splits(ctx.concept) if splits is None else splits
    test_groups = {group_key(ctx, v) for v, sp in splits.items() if sp == "test"}
    if not test_groups:
        return {}
    out = {}
    for v, sp in splits.items():
        if sp == "pool":
            k = group_key(ctx, v)
            if k in test_groups:
                out[v] = k
    return out


def _fill(groups: dict[str, list[str]], gt_cfg, train_bound: set[str], n: Counter) -> dict[str, str]:
    """Deterministic shuffle of groups; seed until >= seed_videos, then pool until >= pool_videos, rest test.

    `n` holds the GT videos already in each split, so a fill that continues an earlier one tops it up.
    """
    keys = sorted(groups)
    order = np.random.default_rng(gt_cfg.random_seed).permutation(len(keys))
    out: dict[str, str] = {}
    for idx in order:
        k = keys[idx]
        if n["seed"] < gt_cfg.seed_videos:
            sp = "seed"
        elif n["pool"] < gt_cfg.pool_videos:
            sp = "pool"
        else:
            sp = "test"
        if sp == "test" and k in train_bound:   # its channel already feeds training (sourced pool videos)
            sp = "pool"
        n[sp] += len(groups[k])
        for v in groups[k]:
            out[v] = sp
    return out


def _gt_group_splits(existing: dict[str, str], key: dict[str, str], gt: set[str]) -> dict[str, str]:
    """Split each group's GT videos already use (majority, should a channel id ever have changed)."""
    votes: dict[str, Counter] = {}
    for v, sp in existing.items():
        if v in gt:
            votes.setdefault(key[v], Counter())[sp] += 1
    return {k: c.most_common(1)[0][0] for k, c in votes.items()}


def assign_splits(ctx, force: bool = False) -> dict:
    """Assign every GT and sourced video of the concept to seed/pool/test; returns counts (store state after)."""
    store, concept = ctx.store, ctx.concept
    gt_list = store.gt_videos(concept, "gt")
    gt = set(gt_list)
    sourced = [v for v in sourced_videos(ctx) if v not in gt]   # sourced videos that got GT count as GT
    existing = {} if force else store.splits(concept)
    key = {v: group_key(ctx, v) for v in {*gt_list, *sourced, *existing}}
    # groups that already feed training: their GT must not become test
    train_bound = {key[v] for v in sourced} | {key[v] for v, sp in existing.items() if sp != "test"}
    # frozen once GT sits in seed or test (GT in pool alone can come from annotating sourced videos)
    frozen = any(sp in ("seed", "test") for v, sp in existing.items() if v in gt)

    new: dict[str, str] = {v: "pool" for v in sourced if v not in existing}   # sourced -> always pool
    groups: dict[str, list[str]] = {}
    for v in gt_list:
        if v not in existing:
            groups.setdefault(key[v], []).append(v)
    used = _gt_group_splits(existing, key, gt)
    n = Counter(sp for v, sp in existing.items() if v in gt)
    to_fill: dict[str, list[str]] = {}
    for k, vids in groups.items():
        if k in used:          # the channel already has GT in a split: join it (no leakage)
            sp = used[k]
        elif frozen:           # unseen channel after the freeze: test, unless its channel already trains
            sp = "pool" if k in train_bound else "test"
        else:
            to_fill[k] = vids
            continue
        n[sp] += len(vids)
        new.update({v: sp for v in vids})
    new.update(_fill(to_fill, ctx.spec.gt, train_bound, n))
    if new:
        store.set_splits(concept, new, force=force)

    final = store.splits(concept)
    out: dict = {sp: 0 for sp in SPLITS}
    channels: dict[str, set] = {sp: set() for sp in SPLITS}
    gt_counts = {sp: 0 for sp in SPLITS}
    by_group: dict[str, set] = {}
    for v, sp in final.items():
        out[sp] = out.get(sp, 0) + 1
        channels.setdefault(sp, set()).add(channel_of(store, v))
        if v in gt:
            gt_counts[sp] = gt_counts.get(sp, 0) + 1
        by_group.setdefault(key.get(v) or group_key(ctx, v), set()).add(sp)
    out["channels"] = {sp: len(c) for sp, c in channels.items()}
    out["gt"] = gt_counts
    out["sourced"] = sum(1 for v in sourced if final.get(v) == "pool")
    out["new"] = len(new)
    out["frozen"] = frozen
    out["force"] = force
    # a test group that also has training videos would leak; only possible when a sourced video from a test
    # channel arrives after the split was frozen (datasets.build drops such videos from train)
    out["leaked_channels"] = sorted(k for k, sps in by_group.items() if "test" in sps and sps - {"test"})
    store.log(concept, "splits", out)
    return out
