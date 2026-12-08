"""Fine-tune a closed-set box detector (Ultralytics YOLO / RT-DETR) on a concept's own box GT and reviews.

Why: zero-shot detectors miss what their text prompts don't describe (on an in-house test project 48% of the GT boxes
were never proposed, so a re-scorer, which only re-ranks proposals, cannot recover them). A detector trained on the
project's labelled frames proposes them: on in-house test cameras (400 seed images) it reached box AP50 0.48 vs 0.23 for
mm-Grounding-DINO and 0.37 for SAM3 zero-shot, and 0.58 fused with the zero-shot detectors (our benchmark log section 11).

    train(ctx)              seed split's box GT videos (autolabel.boxes.rescorer.seed_box_videos) -> model dir with
                            weights + model.yaml (kind inprocess, adapter yolo_detector, concept = ctx.concept)
    load_entry(ctx, yaml)   the trained detector as a registry entry for this process (benchmark it)
    promote(...)            autolabel.boxes.rescorer.promote: the same test-split gate

Settings: runtime.yaml training.box_detector (base weights, epochs, imgsz, batch, val groups).
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import yaml

DEFAULTS = {"base_weights": "data/external/yolo11l.pt", "epochs": 120, "imgsz": 1024, "batch": 8,
            "val_groups": 2, "patience": 30, "min_images": 20}


def settings(ctx) -> dict:
    return {**DEFAULTS, **(((ctx.cfg.get("training") or {}).get("box_detector")) or {})}


def _norm(name: str) -> str:
    return " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())


def class_names(classes: list[str], base_names: dict | list | None) -> tuple[list[str], dict[str, int]]:
    """The training label set: the base model's classes in their own order, then the concept's classes it lacks.
    A concept class whose name matches a base class (case, _ and - ignored) keeps that class's index, so the
    fine-tune starts from the pretrained head for it: retraining COCO's 'cup' as a fresh class on 150 images
    scored AP50 0.27 on COCO kitchen test frames vs 0.69 for the untouched pretrained model."""
    base = list(base_names.values()) if isinstance(base_names, dict) else list(base_names or [])
    names = list(base)
    by_norm = {_norm(n): i for i, n in enumerate(base)}
    cid = {}
    for c in classes:
        i = by_norm.get(_norm(c))
        if i is None:
            names.append(c)
            i = len(names) - 1
        names[i] = c   # the concept's spelling: predictions come back under its class names
        cid[c] = i
    return names, cid


def export(ctx, gt: dict, keys: list, classes: list[str], out: Path, cid: dict[str, int] | None = None) -> int:
    """YOLO layout: out/images/<i>.jpg (symlinks to the frames) + out/labels/<i>.txt (class cx cy w h, 0..1).
    cid: class -> training index (class_names; default the classes' order)."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    cid = cid or {c: i for i, c in enumerate(classes)}
    files: dict[str, list[str]] = {}
    n = 0
    for i, (vid, k) in enumerate(keys):
        if vid not in files:
            files[vid] = sorted(str(p) for p in Path(ctx.frames_dir(vid)).glob("*.jpg"))
        if k >= len(files[vid]):
            continue
        img = out / "images" / f"{i:06d}.jpg"
        if not img.exists():
            os.symlink(files[vid][k], img)
        lines = []
        for b in gt[(vid, k)]:
            if b["label"] not in cid or not b.get("W") or not b.get("H"):
                continue
            W, H = float(b["W"]), float(b["H"])
            x0, y0, x1, y1 = (max(0.0, min(float(v), lim)) for v, lim in zip(b["box"], (W, H, W, H)))
            if x1 - x0 >= 1 and y1 - y0 >= 1:
                lines.append(f"{cid[b['label']]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                             f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (out / "labels" / f"{i:06d}.txt").write_text("".join(x + "\n" for x in lines))
        n += 1
    return n


def _new_dir(base: Path) -> tuple[Path, int]:
    base.mkdir(parents=True, exist_ok=True)
    n = sum(1 for p in base.iterdir() if p.is_dir() and p.name.startswith("box-detector-v")) + 1
    while True:
        d = base / f"box-detector-v{n}"
        try:
            d.mkdir()
            return d, n
        except FileExistsError:
            n += 1


def train(ctx, video_ids=None, **overrides) -> dict:
    """Fit a detector on the box GT (+ reviews) of `video_ids` (default: the seed split's box GT videos); the
    videos are split into train / val groups (val = early stopping only). Not promoted."""
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.rescorer import seed_box_videos
    from autolabel.boxes.spec import box_spec
    from autolabel.config import ROOT
    from autolabel.models.registry import artifact_sha256
    from autolabel.resources import ultralytics_device

    cfg = {**settings(ctx), **{k: v for k, v in overrides.items() if v is not None}}
    classes = list(box_spec(ctx).classes)
    vids = sorted(video_ids if video_ids is not None else seed_box_videos(ctx))
    gt = boxgt.gt_frames(ctx, vids)
    if len(gt) < int(cfg["min_images"]):
        raise ValueError(f"{len(gt)} exhaustively labelled frames < training.box_detector.min_images "
                         f"{cfg['min_images']}")
    groups = list(vids)
    random.Random(0).shuffle(groups)
    n_val = min(int(cfg["val_groups"]), max(0, len(groups) - 1))
    val_g = set(groups[:n_val])
    keys = sorted(gt)
    train_keys = [k for k in keys if k[0] not in val_g]
    val_keys = [k for k in keys if k[0] in val_g] or train_keys[-max(1, len(train_keys) // 8):]
    base = Path(cfg["base_weights"])
    base = base if base.is_absolute() else ROOT / base
    if not base.exists():
        raise FileNotFoundError(f"base weights {base} not found (training.box_detector.base_weights; downloads go "
                                "through the shared link only with approval)")
    from ultralytics import RTDETR, YOLO

    cls = RTDETR if "rtdetr" in base.name.lower() else YOLO
    model = cls(str(base))
    names, cid = class_names(classes, model.names)
    mdir, n = _new_dir(ctx.paths.models / ctx.concept)
    data = mdir / "data"
    n_train = export(ctx, gt, train_keys, classes, data / "train", cid)
    n_val_img = export(ctx, gt, val_keys, classes, data / "val", cid)
    (mdir / "data.yaml").write_text(yaml.safe_dump({"path": str(data), "train": "train/images", "val": "val/images",
                                                    "names": dict(enumerate(names))}))
    t0 = time.time()
    model.train(data=str(mdir / "data.yaml"), epochs=int(cfg["epochs"]), imgsz=int(cfg["imgsz"]),
                         batch=int(cfg["batch"]), device=ultralytics_device(ctx.cfg), project=str(mdir), name="run",
                         exist_ok=True,
                         patience=int(cfg["patience"]), workers=4, seed=0, verbose=False, plots=False, cos_lr=True,
                         close_mosaic=10)
    weights = (mdir / "run" / "weights" / "best.pt").absolute()
    model_id = f"box-detector-{ctx.concept}-v{n}"
    metrics = {"model_id": model_id, "base_weights": str(base), "classes": classes, "n_videos": len(vids),
               "train_images": n_train, "val_images": n_val_img, "val_groups": sorted(val_g),
               "train_s": round(time.time() - t0), **{k: cfg[k] for k in ("epochs", "imgsz", "batch")}}
    entry = {"id": model_id, "kind": "inprocess", "adapter": "yolo_detector", "version": f"v{n}",
             "tasks": ["detect_boxes"], "roles": ["detector"], "label_types": ["bbox_track", "mask"],
             "gpu_mem_gb": 2.0, "concept": ctx.concept,
             "params": {"weights": str(weights), "weights_sha256": artifact_sha256(weights), "classes": classes,
                        "names": names, "imgsz": int(cfg["imgsz"])},
             "metrics": {"train_images": n_train, "classes": classes}}
    (mdir / "model.yaml").write_text(yaml.safe_dump(entry, sort_keys=False))
    (mdir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    ctx.store.log(ctx.concept, "train", {"trainer": "box_detector", "model_id": model_id,
                                         "model_yaml": str(mdir / "model.yaml"), "metrics": metrics})
    return {"model_id": model_id, "model_yaml": str(mdir / "model.yaml"), "entry": entry, "metrics": metrics}


def load_entry(ctx, model_yaml: str | Path):
    from autolabel.boxes.rescorer import load_entry as load

    return load(ctx, model_yaml)


def promote(ctx, model_id: str, report: dict, margin: float | None = None) -> dict:
    """Gate on a test-split box benchmark (report = {"split": "test", "rows": evaluate_candidates rows}): the best
    pipeline using `model_id` must beat the best pipeline without it by the concept's promote margin on the primary
    metric. Passed -> registry overlay entry (a box candidate from now on) and the concept's current pipeline."""
    store, concept = ctx.store, ctx.concept
    margin = float(ctx.spec.target.promote_margin if margin is None else margin)
    rows = [r for r in report.get("rows", []) if r.get("primary") is not None]
    mine = max((r for r in rows if model_id in r["id"]), key=lambda r: r["primary"], default=None)
    base = max((r for r in rows if model_id not in r["id"]), key=lambda r: r["primary"], default=None)
    decision = {"model_id": model_id, "split": report.get("split"), "margin": margin,
                "pipeline_id": mine and mine["id"], "baseline_id": base and base["id"]}

    def done(ok: bool, why: str) -> dict:
        decision.update(promoted=ok, reason=why)
        store.log(concept, "promotion", decision)
        return decision

    if report.get("split") != "test":
        return done(False, "promotion needs a benchmark on the test split")
    if mine is None or base is None:
        return done(False, "the report must score a pipeline with the trained detector and one without it")
    decision.update(value=mine["primary"], baseline=base["primary"])
    if mine["primary"] < base["primary"] + margin:
        return done(False, f"{mine['primary']:.4f} does not beat {base['id']} {base['primary']:.4f} by {margin:g}")
    ctx.registry.add_overlay(ctx.registry[model_id])
    store.set_state(concept, "current_pipeline", mine["pipeline"].to_dict())
    decision["current_pipeline"] = mine["id"]
    return done(True, f"{mine['primary']:.4f} vs {base['id']} {base['primary']:.4f}")
