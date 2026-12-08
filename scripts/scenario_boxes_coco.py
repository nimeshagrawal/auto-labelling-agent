"""Boxes, masks and the box training loop on public images with exhaustive GT (COCO val2017; 2026-10-22).

1. import N COCO images with cup / bowl / bottle / knife / sink (boxes + polygon masks) as pseudo-videos of 25
   images, half seed, half test (whole groups);
2. zero-shot boxes: every detector alone on the TEST half (box AP50, per class, seconds per image); the two best
   detectors by SEED box AP (no test peeking) then get SAM3 masks for their boxes >= 0.3, alone and after the
   Qwen3-VL crop check (mask AP50 on the masked boxes);
3. training loop: a box re-scorer per detector trained on the SEED half's GT (it stands in for reviewer verdicts,
   which become the same GT rows), scored on the TEST half as boxes, and for the two best detectors as masks too,
   where the promotion gate decides;
4. learning curve: box AP of the best detector's re-scorer trained on 1, 2, 4 and all seed groups.

    AUTOLABEL_DATA=data/exp_boxes_<date> PYTHONPATH=. python3 scripts/scenario_boxes_coco.py [--n 400]
Writes data/reports/scenario_boxes_coco.json (under AUTOLABEL_DATA). Re-runs reuse the box cache.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

from autolabel.boxes import pipelines as bp
from autolabel.boxes import rescorer
from autolabel.boxes.executor import BoxExecutor
from autolabel.boxes.imageset import import_groups, split_groups, yolo_groups
from autolabel.boxes.rank import evaluate_candidates
from autolabel.context import Ctx
from autolabel.orchestrator import agent
from autolabel.orchestrator.pipeline import Pipeline, Stage

# COCO val2017 as YOLO-seg labels (class + polygon per object, all instances; the JSON copies on this host are
# truncated). COCO-80 ids: 39 bottle, 41 cup, 43 knife, 45 bowl, 71 sink.
COCO = Path("/data/coco")
NAMES = {39: "bottle", 41: "cup", 43: "knife", 45: "bowl", 71: "sink"}
CLASSES = {n: [n] for n in NAMES.values()}
DETECTORS = ("gdino-base", "mmgdino-large", "owlv2-large", "owlv2-base")
SEG_FLOOR = 0.3


def sample(n: int, negatives: float = 0.15, seed: int = 0) -> list[Path]:
    """n val2017 images: those with one of the classes, plus a share without any (negative frames)."""
    pos, neg = [], []
    for lab in sorted((COCO / "labels/val2017").glob("*.txt")):
        ids = {int(line.split()[0]) for line in lab.read_text().split("\n") if line.strip()}
        (pos if ids & set(NAMES) else neg).append(COCO / "images/val2017" / (lab.stem + ".jpg"))
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    k = int(round(n * negatives))
    out = pos[:n - k] + neg[:k]
    rng.shuffle(out)
    return out


def row(r: dict) -> dict:
    m = r["metrics"]
    return {"id": r["id"], "box_ap50": m.get("ap50"), "mask_ap50": m.get("mask_ap50"), "box_ap50_95": m.get("ap50_95"),
            "per_class_ap": m.get("per_class_ap"), "mask_per_class_ap": m.get("mask_per_class_ap"),
            "recall_any": m.get("recall_any"), "s_per_image": r.get("s_per_frame"), "error": m.get("error")}


def gated(p: Pipeline) -> Pipeline:
    """The candidate with its segmenter limited to boxes >= SEG_FLOOR (same id)."""
    stages = [copy.deepcopy(s) for s in p.stages]
    for i, s in enumerate(stages):
        if s.role == "segmenter":
            stages[i] = Stage(s.model, s.task, s.role, {**s.params, "min_score": SEG_FLOOR})
    return Pipeline(p.id, p.label_type, stages, notes=p.notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400, help="images (half seed, half test)")
    a = ap.parse_args()
    bp.register()
    ctx = Ctx.load("coco_kitchen_mask")
    out_json = ctx.paths.reports / "scenario_boxes_coco.json"
    rep = json.loads(out_json.read_text()) if out_json.exists() else {}

    def save():
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, indent=1, default=str))

    if not ctx.store.split_videos(ctx.concept, "test"):
        imgs = sample(a.n)
        group = {p.name: f"{i // 25:03d}" for i, p in enumerate(imgs)}
        groups = yolo_groups(imgs, COCO / "labels/val2017", NAMES, CLASSES, group_of=group.get, prefix="coco")
        rep["import"] = import_groups(ctx, groups, split_groups(groups, 0.5), source="coco_val2017")
        save()
    seed, test = ctx.store.split_videos(ctx.concept, "seed"), ctx.store.split_videos(ctx.concept, "test")
    print("seed", len(seed), "test", len(test), flush=True)
    before = agent.running_services(ctx)
    try:
        with agent.loop_lock(ctx):
            ex = BoxExecutor(ctx)
            dp = bp.detector_params(ex.bs)

            def box_only(d: str) -> Pipeline:
                return Pipeline(f"box:{d}", "bbox_track", [Stage(d, "detect_boxes", "detector", dict(dp))])

            def cands() -> dict:
                return {p.id: p for p in bp.box_candidates(ctx)}

            # 2. zero-shot boxes on test, and on seed to choose the mask candidates
            if "boxes_test" not in rep:
                t0 = time.time()
                rep["boxes_test"] = [row(r) for r in evaluate_candidates(ctx, [box_only(d) for d in DETECTORS],
                                                                         test, ex)]
                rep["boxes_seed"] = [row(r) for r in evaluate_candidates(ctx, [box_only(d) for d in DETECTORS],
                                                                         seed, ex)]
                rep["boxes_wall_s"] = round(time.time() - t0)
                save()
                print("boxes", [(r["id"], r["box_ap50"]) for r in rep["boxes_test"]], flush=True)
            best = [r["id"][4:] for r in rep["boxes_seed"] if r["box_ap50"] is not None][:2]
            rep["mask_detectors"] = best
            if "masks_test" not in rep:
                c = cands()
                ps = [gated(c[f"box:{d}+seg:sam3"]) for d in best] + \
                     [c[f"box:{d}+verify:qwen3vl-8b+seg:sam3"] for d in best] + [c["box:sam3"]]
                rep["masks_test"] = [row(r) for r in evaluate_candidates(ctx, ps, test, ex)]
                save()
                print("masks", [(r["id"], r["box_ap50"], r["mask_ap50"]) for r in rep["masks_test"]], flush=True)
            # 3. training loop: re-scorer per detector on seed GT, scored on test (boxes; masks + gate for `best`)
            rep.setdefault("trained", {})
            for d in DETECTORS:
                if d in rep["trained"]:
                    continue
                t0 = time.time()
                out = rescorer.train(ctx, d, video_ids=seed, executor=ex)
                rescorer.load_entry(ctx, out["model_yaml"])
                mid = out["model_id"]
                mine = Pipeline(f"box:{d}+rescore:{mid}", "bbox_track",
                                [Stage(d, "detect_boxes", "detector", dict(dp)), Stage(mid, "rescore_boxes", "rescorer", {})])
                entry = {"model_id": mid, "train": out["metrics"], "train_s": round(time.time() - t0),
                         "boxes": [row(r) for r in evaluate_candidates(ctx, [box_only(d), mine], test, ex)]}
                if d in best:
                    c = cands()
                    rows = evaluate_candidates(ctx, [gated(c[f"box:{d}+seg:sam3"]), c[f"box:{d}+rescore:{mid}+seg:sam3"]],
                                               test, ex)
                    decision = rescorer.promote(ctx, mid, {"split": "test", "rows": rows})
                    entry["masks"] = [row(r) for r in rows]
                    entry["promotion"] = {k: decision.get(k) for k in
                                          ("promoted", "reason", "value", "baseline", "current_pipeline")}
                rep["trained"][d] = entry
                save()
                print("trained", d, [(r["id"], r["box_ap50"], r["mask_ap50"]) for r in entry["boxes"] + entry.get(
                    "masks", [])], (entry.get("promotion") or {}).get("reason"), flush=True)
            # 4. learning curve (boxes) for the detector whose re-scorer gained most
            if "learning_curve" not in rep:
                gain = {d: (t["boxes"][1]["box_ap50"] or 0) - (t["boxes"][0]["box_ap50"] or 0)
                        for d, t in rep["trained"].items()}
                d = max(gain, key=gain.get)
                curve = []
                for n_groups in (1, 2, 4, len(seed)):
                    try:
                        out = rescorer.train(ctx, d, video_ids=seed[:n_groups], executor=ex)
                    except ValueError as e:   # too few correct / wrong boxes of every class to learn from
                        curve.append({"seed_groups": n_groups, "seed_images": 25 * n_groups, "error": str(e)[:300]})
                        continue
                    rescorer.load_entry(ctx, out["model_yaml"])
                    mid = out["model_id"]
                    mine = Pipeline(f"box:{d}+rescore:{mid}", "bbox_track",
                                    [Stage(d, "detect_boxes", "detector", dict(dp)),
                                     Stage(mid, "rescore_boxes", "rescorer", {})])
                    r = evaluate_candidates(ctx, [mine], test, ex)[0]
                    curve.append({"seed_groups": n_groups, "seed_images": 25 * n_groups,
                                  "train_boxes": out["metrics"]["n_rows"], **row(r)})
                    print("curve", n_groups, r["primary"], flush=True)
                rep["learning_curve"] = {"detector": d, "points": curve}
                save()
    finally:
        agent.release_models(ctx, before)
    print("done", out_json, flush=True)


if __name__ == "__main__":
    main()
