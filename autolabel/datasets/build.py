"""Versioned, frozen datasets built from the label store.

What goes in, and why:
  train  seed GT (weight 1) + pool windows a human reviewed (weight 1) + pool windows QC auto-accepted
         ("silver", weight `silver_weight`). Trials: silver alone hurt, while seed GT + silver + the
         human-fixed uncertain windows reached AP 0.822 (fully labelled: 0.828), so all three are combined.
         Silver comes from the given label runs, by default every finished label run of the concept (label runs
         may cover different pool videos); where runs overlap, the later run's QC status wins.
         + per-video reviewer labels (a sheet's yes / no, autolabel.eval.video_level; weight `video_weight`): a "no"
         video's windows are background (they override silver positives: the reviewer saw none), a "yes" video's
         strongest windows in the label runs (its top `video_top_k` with score >= `video_min_score`) are positive and
         its other windows stay out (the action is somewhere, not everywhere). Priority: review > video label > silver.
  test   the frozen GT test split only. It never receives auto-labels.

Pool videos may carry hidden GT (used to simulate reviews and measure silver precision); it is never read here.
Train videos whose channel is also in the test split (a sourced video that arrived after the split was frozen)
are dropped, so the trial's channel leak cannot come back through silver labels.

Each manifest records its lineage (label runs + pipelines, QC thresholds, prompt notes, model versions) and a
sha256 over its items, so every trained model traces back to the exact windows it saw.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from autolabel.datasets.splits import SPLITS, group_key
from autolabel.media.video import clip_path
from autolabel.schema import BACKGROUND, UNSURE
from autolabel.store import now

AUTO = ("auto_pos", "auto_neg")   # QC statuses that mean auto-accepted (silver): positive / background


def items_sha256(items: dict) -> str:
    blob = json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def load_manifest(path: str | os.PathLike, verify: bool = True) -> dict:
    """Read a manifest (file or its dataset dir); with verify, refuse one whose items no longer match sha256."""
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.json"
    with open(path) as f:
        m = json.load(f)
    if verify and m.get("sha256") and items_sha256(m["items"]) != m["sha256"]:
        raise ValueError(f"{path}: items do not match the recorded sha256 (dataset was modified)")
    m["_path"] = str(path.absolute())
    return m


def _item(ctx, vid: str, i: int, win: tuple[float, float], label: str, weight: float, source: str) -> dict:
    return {"video_id": vid, "window_id": i, "t0": win[0], "t1": win[1], "label": label,
            "target": int(label == ctx.spec.positive_label), "weight": float(weight), "source": source,
            "clip": str(clip_path(ctx.clips_dir(vid), i)), "frames_dir": str(ctx.frames_dir(vid))}


def _label_runs(ctx, ids) -> list[dict]:
    """The label runs silver comes from, oldest first; ids None = every finished ('done') label run."""
    store = ctx.store
    if ids is None:   # store.runs orders by start time, then insertion (same-second runs keep their order)
        return [r for r in store.runs(ctx.concept, "label") if r["status"] == "done"]
    runs: dict[str, dict] = {}
    for rid in [ids] if isinstance(ids, str) else ids:
        r = store.run(rid)
        if r is None:
            raise ValueError(f"unknown label run {rid!r}")
        if r["concept"] != ctx.concept:
            raise ValueError(f"run {rid} belongs to concept {r['concept']!r}, not {ctx.concept!r}")
        runs[rid] = r
    # the store's order, not the caller's: started_at has 1 s resolution, so same-second runs fall back to insertion
    order = {r["run_id"]: k for k, r in enumerate(store.runs(ctx.concept))}
    return sorted(runs.values(), key=lambda r: order[r["run_id"]])   # later runs override earlier ones


def _qc_status(ctx, runs: list[dict], pool: set[str]) -> dict[str, dict[int, str]]:
    """Latest QC status per pool window across the label runs (a newer run's verdict replaces an older one)."""
    out: dict[str, dict[int, str]] = {}
    for r in runs:
        for p in ctx.store.predictions(r["run_id"]):
            if p["video_id"] in pool:
                out.setdefault(p["video_id"], {})[int(round(p["t0"] / ctx.window_s))] = p["qc_status"]
    return out


def _fingerprint(p: dict) -> str:   # same as orchestrator.pipeline.Pipeline.fingerprint for to_dict() output
    return hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]


def _lineage(ctx, runs: list[dict]) -> dict:
    store, concept = ctx.store, ctx.concept
    pipelines: dict[str, dict] = {}
    label_runs = []
    for r in runs:
        p = r.get("pipeline") or {}
        pid = p.get("id")
        label_runs.append({"run_id": r["run_id"], "kind": r["kind"], "status": r["status"],
                           "started_at": r["started_at"], "pipeline_id": pid,
                           "pipeline_fingerprint": _fingerprint(p) if p else None})
        if pid:
            pipelines[pid] = p
    current = store.get_state(concept, "current_pipeline")
    if isinstance(current, dict) and current.get("id"):
        pipelines.setdefault(current["id"], current)
    thresholds = {}
    for pid in pipelines:
        t = store.thresholds(concept, pid)
        thresholds[pid] = None if t is None else {"low": t["low"], "high": t["high"], "version": t["version"],
                                                  "created_at": t["created_at"]}
    models = {}
    for p in pipelines.values():
        for s in p.get("stages") or []:
            mid = s.get("model")
            if mid:
                models[mid] = ctx.registry[mid].version if mid in ctx.registry else None
    return {"label_runs": label_runs, "thresholds": thresholds, "prompt_notes": ctx.prompt_notes(),
            "current_pipeline": current, "models": models}


def _split_stats(items: list[dict]) -> dict:
    pos = [it for it in items if it["target"]]
    return {"n": len(items), "positives": len(pos), "videos": len({it["video_id"] for it in items}),
            "weight": round(sum(it["weight"] for it in items), 6),
            "by_source": dict(Counter(it["source"] for it in items)),
            "positives_by_source": dict(Counter(it["source"] for it in pos)),
            "by_label": dict(Counter(it["label"] for it in items))}


def _run_scores(ctx, runs: list[dict], vids: set[str]) -> dict[str, dict[int, float]]:
    """video -> window id -> score from the label runs (later runs override earlier ones)."""
    out: dict[str, dict[int, float]] = {}
    for r in runs:
        for p in ctx.store.predictions(r["run_id"]):
            if p["video_id"] in vids and p.get("window_id") is not None and p.get("score") is not None:
                out.setdefault(p["video_id"], {})[int(p["window_id"])] = float(p["score"])
    return out


def build_dataset(ctx, label_run_ids: list[str] | str | None = None, silver_weight: float = 0.5,
                  include_silver: bool = True, video_weight: float = 0.5, video_top_k: int = 3,
                  video_min_score: float = 0.3) -> dict:
    """Freeze a new dataset version for the concept; returns {dataset_id, version, manifest, sha256, stats}."""
    spec, store, concept, w = ctx.spec, ctx.store, ctx.concept, ctx.window_s
    splits = store.splits(concept)
    by_split = {sp: sorted(v for v, s in splits.items() if s == sp) for sp in SPLITS}
    runs = _label_runs(ctx, label_run_ids)
    qc = _qc_status(ctx, runs, set(by_split["pool"]))
    vlabels = {v: int(y) for v, y in (store.get_state(concept, "video_labels") or {}).items() if splits.get(v) == "pool"}
    vscores = _run_scores(ctx, runs, {v for v, y in vlabels.items() if y}) if vlabels else {}
    test_groups = {group_key(ctx, v) for v in by_split["test"]}

    train: list[dict] = []
    test: list[dict] = []
    excluded: Counter = Counter()
    leak_videos: list[str] = []
    missing_media: list[str] = []

    def gt_items(vid: str, wins: list[tuple[float, float]], out: list[dict]) -> None:
        labels = store.gt_window_labels(concept, vid, len(wins), w, sources=("gt",))
        for i, (win, lab) in enumerate(zip(wins, labels)):
            if lab is None:
                excluded["no_gt"] += 1
            elif lab == UNSURE:
                excluded["unsure"] += 1
            else:
                out.append(_item(ctx, vid, i, win, lab, 1.0, "gt"))

    for vid in by_split["seed"] + by_split["pool"]:
        ctx.check_stop()
        wins = ctx.windows(vid)
        if not wins:
            missing_media.append(vid)
        elif group_key(ctx, vid) in test_groups:
            leak_videos.append(vid)
            excluded["leak"] += len(wins)
        elif splits[vid] == "seed":
            gt_items(vid, wins, train)
        else:
            # pool: human review first, then silver; the hidden GT (source 'gt') of pool videos is never read
            review = store.gt_window_labels(concept, vid, len(wins), w, sources=("review",))
            status = qc.get(vid, {})
            vy = vlabels.get(vid)
            top: set[int] = set()
            if vy:
                ranked = sorted(vscores.get(vid, {}).items(), key=lambda x: -x[1])
                top = {i for i, sc in ranked[:video_top_k] if sc >= video_min_score}
            for i, (win, lab) in enumerate(zip(wins, review)):
                st = status.get(i)
                if lab == UNSURE:
                    excluded["unsure"] += 1
                elif lab is not None:
                    train.append(_item(ctx, vid, i, win, lab, 1.0, "review"))
                elif vy == 0:
                    train.append(_item(ctx, vid, i, win, BACKGROUND, video_weight, "video"))
                elif vy == 1 and i in top:
                    train.append(_item(ctx, vid, i, win, spec.positive_label, video_weight, "video"))
                elif vy == 1:
                    excluded["video_pos_other"] += 1   # a yes video: which other windows show it is unknown
                elif st in AUTO and include_silver:
                    label = spec.positive_label if st == "auto_pos" else BACKGROUND
                    train.append(_item(ctx, vid, i, win, label, silver_weight, "silver"))
                else:   # silver off, routed to review but not reviewed yet, audit, unrouted, or never labelled
                    excluded["silver_off" if st in AUTO else f"qc_{st}" if st else "unlabelled"] += 1

    for vid in by_split["test"]:
        ctx.check_stop()
        wins = ctx.windows(vid)
        if wins:
            gt_items(vid, wins, test)
        else:
            missing_media.append(vid)

    items = {"train": train, "test": test}
    sha = items_sha256(items)
    version = store.next_dataset_version(concept)
    dataset_id = f"{concept}-v{version}"
    stats = {"train": _split_stats(train), "test": _split_stats(test), "excluded": dict(excluded),
             "leak_videos": leak_videos, "missing_media": missing_media}
    manifest = {
        "dataset_id": dataset_id, "concept": concept, "version": version, "created_at": now(),
        "spec_version": spec.version, "window_s": w, "fps": ctx.fps, "positive_label": spec.positive_label,
        "labels": spec.labels,
        "params": {"label_run_ids": [r["run_id"] for r in runs], "silver_weight": silver_weight,
                   "include_silver": include_silver, "video_labels": len(vlabels), "video_weight": video_weight,
                   "video_top_k": video_top_k, "video_min_score": video_min_score},
        "splits": {sp: len(v) for sp, v in by_split.items()},
        "stats": stats, "lineage": _lineage(ctx, runs), "sha256": sha, "items": items,
    }
    path = ctx.paths.datasets / concept / f"v{version}" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp, path)
    did = store.add_dataset(concept, version, str(path), sha, stats)
    if did != dataset_id:
        raise RuntimeError(f"store named the dataset {did!r}, manifest says {dataset_id!r}")
    store.log(concept, "dataset", {"dataset_id": did, "sha256": sha, "n_train": len(train), "n_test": len(test),
                                   "label_runs": manifest["params"]["label_run_ids"]})
    return {"dataset_id": did, "version": version, "manifest": str(path), "sha256": sha, "stats": stats}
