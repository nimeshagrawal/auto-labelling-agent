"""Image datasets with box / mask GT as engine videos: every group of images becomes one pseudo-video whose k-th
frame is the k-th image (a symlink in ctx.frames_dir), so box and mask concepts are labelled, benchmarked, reviewed
and trained on them like on real video keyframes (set the concept's boxes.det_fps to its fps: every image is a
keyframe).

  COCO (instances_*.json, polygon or RLE masks)   coco_groups(...)
  YOLO (one .txt per image: class cx cy w h, or YOLO-seg class x1 y1 x2 y2 ... polygons, normalised)
                                                   yolo_groups(...); polygons become masks
  import_groups(ctx, groups, splits)   symlinks + videos / concept_videos / splits rows + box GT JSONL import

GT lines: every image is a "frame" line (exhaustive for the concept's classes: COCO and YOLO annotate every
instance of their classes), plus one "box" line (or "mask" line with the COCO mask as uncompressed RLE) per object
of a mapped class. Images with COCO crowd regions of a mapped class are skipped (their instances are not listed).
"""
from __future__ import annotations

import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

from autolabel.boxes import gt as boxgt
from autolabel.boxes.geometry import rle_encode

ANNOTATOR = "dataset"


def coco_groups(ann_json: str | Path, images_dir: str | Path, class_map: dict[str, list[str]], n_images: int,
                group_size: int = 25, negatives: float = 0.2, seed: int = 0, prefix: str = "coco",
                masks: bool = True) -> dict[str, list[dict]]:
    """{video_id: [{"image", "W", "H", "objects": [{"label", "box", "rle"?}]}]} for n_images COCO images: images
    with an object of a mapped class, plus a `negatives` share without any (negative frames)."""
    from pycocotools.coco import COCO

    coco = COCO(str(ann_json))
    name_to_label = {n: lab for lab, names in class_map.items() for n in names}
    cats = {c["id"]: name_to_label[c["name"]] for c in coco.loadCats(coco.getCatIds()) if c["name"] in name_to_label}
    if len(set(cats.values())) != len(class_map):
        missing = set(class_map) - set(cats.values())
        raise ValueError(f"COCO has no category for {sorted(missing)}")
    pos, neg = [], []
    for img_id in sorted(coco.getImgIds()):
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id], iscrowd=None))
        mine = [a for a in anns if a["category_id"] in cats]
        if any(a.get("iscrowd") for a in mine):
            continue
        (pos if mine else neg).append((img_id, mine))
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_neg = int(round(n_images * negatives))
    chosen = pos[:n_images - n_neg] + neg[:n_neg]
    rng.shuffle(chosen)
    out: dict[str, list[dict]] = {}
    for i, (img_id, anns) in enumerate(chosen):
        info = coco.loadImgs([img_id])[0]
        objs = []
        for a in anns:
            x, y, w, h = a["bbox"]
            o = {"label": cats[a["category_id"]], "box": [x, y, x + w, y + h]}
            if masks:
                o["rle"] = rle_encode(coco.annToMask(a).astype(bool))
            objs.append(o)
        out.setdefault(f"{prefix}_{i // group_size:03d}", []).append(
            {"image": str(Path(images_dir) / info["file_name"]), "W": info["width"], "H": info["height"],
             "objects": objs})
    return out


def yolo_groups(images: list[str | Path], labels_dir: str | Path, names: dict[int, str], class_map: dict[str, list[str]],
                group_of, prefix: str = "yolo", masks: bool = True) -> dict[str, list[dict]]:
    """{video_id: frames} for YOLO images; group_of(image file name) -> group key (e.g. the clip id). A line with
    more than 4 numbers after the class is a YOLO-seg polygon: its box is the polygon's bounds, its mask the
    filled polygon (masks=True)."""
    from PIL import Image, ImageDraw

    import numpy as np

    name_to_label = {n: lab for lab, ns in class_map.items() for n in ns}
    out: dict[str, list[dict]] = {}
    for img in sorted(map(Path, images)):
        with Image.open(img) as im:
            W, H = im.size
        objs = []
        lab_file = Path(labels_dir) / (img.stem + ".txt")
        if lab_file.exists():
            for line in lab_file.read_text().split("\n"):
                p = line.split()
                if len(p) < 5 or names.get(int(p[0])) not in name_to_label:
                    continue
                lab = name_to_label[names[int(p[0])]]
                v = [float(x) for x in p[1:]]
                if len(v) == 4:
                    cx, cy, w, h = v
                    objs.append({"label": lab, "box": [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W,
                                                       (cy + h / 2) * H]})
                    continue
                xs, ys = [x * W for x in v[0::2]], [y * H for y in v[1::2]]
                o = {"label": lab, "box": [min(xs), min(ys), max(xs), max(ys)]}
                if masks:
                    m = Image.new("1", (W, H), 0)
                    ImageDraw.Draw(m).polygon(list(zip(xs, ys)), fill=1)
                    o["rle"] = rle_encode(np.asarray(m, dtype=bool))
                objs.append(o)
        out.setdefault(f"{prefix}_{group_of(img.name)}", []).append({"image": str(img), "W": W, "H": H,
                                                                      "objects": objs})
    return out


def split_groups(video_ids, test_share: float = 0.5, seed: int = 0) -> dict[str, str]:
    """Whole groups go to seed or test (no image in both)."""
    vids = sorted(video_ids)
    random.Random(seed).shuffle(vids)
    n_test = int(round(len(vids) * test_share))
    return {v: ("test" if i < n_test else "seed") for i, v in enumerate(vids)}


def import_groups(ctx, groups: dict[str, list[dict]], splits: dict[str, str], source: str = "imageset",
                  annotator: str = ANNOTATOR, exhaustive: bool = True, copy: bool = False) -> dict:
    """Symlink frames, register the pseudo-videos, set their splits and import their box / mask GT.
    exhaustive=False: the objects are only SOME of those present (e.g. reviewer-added actions): no negative frame
    lines, and every box is "partial" (its frame is not declared complete).
    copy=True: copy the images instead of symlinking them, for images outside /data (the only path the model
    containers mount; e.g. /data2)."""
    store, concept, fps = ctx.store, ctx.concept, ctx.fps
    lines = []
    for vid, frames in groups.items():
        d = ctx.frames_dir(vid)
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.jpg"):
            f.unlink()
        for k, fr in enumerate(frames):
            if copy:
                shutil.copyfile(fr["image"], d / f"{k + 1:06d}.jpg")
            else:
                os.symlink(os.path.abspath(fr["image"]), d / f"{k + 1:06d}.jpg")
            if exhaustive:
                lines.append({"kind": "frame", "video_id": vid, "frame": k, "annotator": annotator})
            for o in fr["objects"]:
                line = {"kind": "mask" if o.get("rle") else "box", "video_id": vid, "frame": k, "label": o["label"],
                        "box": [round(float(v), 2) for v in o["box"]], "W": fr["W"], "H": fr["H"],
                        "annotator": annotator}
                if o.get("rle"):
                    line["rle"] = o["rle"]
                if not exhaustive:
                    line["partial"] = True
                lines.append(line)
        store.upsert_video(vid, source=source, uri=str(Path(frames[0]["image"]).parent), title=vid,
                           channel_id=vid, duration=len(frames) / fps, path=None,
                           meta={"images": len(frames), "imageset": source})
        store.add_concept_video(concept, vid, origin=source, status="prepared", info={"images": len(frames)})
    store.set_splits(concept, splits, force=True)
    path = ctx.paths.gt / f"{concept}_{source}_boxes.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    res = boxgt.import_box_jsonl(ctx, path)
    n_obj = Counter(o["label"] for fr in (x for g in groups.values() for x in g) for o in fr["objects"])
    return {"videos": len(groups), "images": sum(len(g) for g in groups.values()), "objects": dict(n_obj),
            "splits": dict(Counter(splits.values())), "gt_jsonl": str(path), "import": res}
