"""Box re-scorer: the trainable stage of box / mask pipelines (the box counterpart of the window student).

Box GT and review verdicts say which detector boxes are right. The re-scorer learns that per class, in two parts
(the recipe of the fused temporal pipeline): a logistic head on the SigLIP embedding of a crop around each box,
fitted out of fold by video group, then a 3-parameter fusion with the detector's own score,
score = sigmoid(a logit(det) + b head + c). A head without signal gets b ~ 0, so the detector's ranking is kept
(a first version that fed the detector score in as one of 1153 features lost it on small training sets: COCO box
AP50 0.61 -> 0.51 with 200 images). It then re-scores every box of that detector:

  box:<det>+rescore:<id>            bbox_track
  box:<det>+rescore:<id>+seg:<sam>  mask: masks only for boxes it keeps (score >= boxes.segment_min_score)

Training rows: the detector's boxes on the training videos' GT frames (box GT plus confirmed review boxes).
TP = IoU >= boxes.iou with a not yet matched GT box of the same class (greedy by detector score), else FP. A GT
box the detector never proposed cannot be learned by re-scoring: recall stays the detector's, the gain is in
precision (AP). Classes with fewer than MIN_PER_SIDE positives or negatives keep the detector score.

Cost: CPU training in seconds; SigLIP embeds the crops on GPU1 (embed_images), and the re-scored values are cached
per box like verifier answers. Registry entry (data/registry.local.yaml after promotion): kind inprocess, adapter
box_rescorer, task rescore_boxes, params {weights, weights_sha256, feature_model, feature_fingerprint, detector,
pad}; model dir data/models/<concept>/box-rescorer-v<N>/ with head.npz, model.yaml and metrics.json.
"""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from autolabel.models.contract import InferRequest

log = logging.getLogger(__name__)

FEATURE_MODEL = "siglip-so400m"
PAD = 0.1            # crop margin around the box (fraction of its size)
MIN_PER_SIDE = 5     # positives and negatives a class needs to get its own head
EMBED_CHUNK = 256    # crops per embed_images request
TASK = "rescore_boxes"


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))




def embed_crops(ctx, executor, feature_model: str, vid: str, items: list[tuple[int, list[float]]], pad: float,
                crops_dir: Path) -> np.ndarray:
    """SigLIP embeddings of crops around (frame, box) items of one video (crops_dir is scratch)."""
    files = executor.frame_files(vid)
    crops_dir.mkdir(parents=True, exist_ok=True)
    for f in crops_dir.glob("*.jpg"):
        f.unlink()
    paths = []
    for i, (k, box) in enumerate(items):
        p = crops_dir / f"{i + 1:06d}.jpg"
        executor._crop(files[k], box, pad, p)
        paths.append(str(p))
    out = []
    for a in range(0, len(paths), EMBED_CHUNK):
        resp = ctx.client(feature_model).infer(InferRequest(task="embed_images", video_id=vid,
                                                            images=paths[a:a + EMBED_CHUNK], fps=ctx.fps))
        out += [r.attributes["emb"] for r in resp.results]
    return np.asarray(out, dtype=np.float32).reshape(len(paths), -1)


class Head:
    """Per-class crop heads fused with the detector score; classes without one keep the detector score."""

    def __init__(self, weights: str | Path):
        with np.load(weights, allow_pickle=False) as w:
            self.classes = [str(c) for c in w["classes"]]
            self.coef, self.intercept = w["coef"], w["intercept"]
            self.mean, self.scale, self.fuse = w["mean"], w["scale"], w["fuse"]
        self.index = {c: i for i, c in enumerate(self.classes)}

    def score(self, label: str, emb: np.ndarray, det_score: float) -> float:
        i = self.index.get(label)
        if i is None:
            return float(det_score)
        z = float(((np.asarray(emb, np.float64) - self.mean[i]) / self.scale[i]) @ self.coef[i] + self.intercept[i])
        a, b, c = self.fuse[i]
        v = a * _logit(det_score) + b * z + c
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, v))))


def fit_head(E: np.ndarray, det: list[float], y: np.ndarray, labels: list[str], groups: list[str],
             C: float = 0.1, folds: int = 5) -> tuple[dict, dict]:
    """Per class: crop head out of fold by group (video), then the fusion with logit(det) on those out-of-fold head
    scores -> (npz arrays, per-class info incl. out-of-fold AP of the detector alone and of the fused score)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import GroupKFold

    E, y = np.asarray(E, np.float64), np.asarray(y, int)
    labels, groups = np.asarray(labels), np.asarray(groups)
    d = np.array([_logit(s) for s in det], np.float64)
    out = {k: [] for k in ("classes", "coef", "intercept", "mean", "scale", "fuse")}
    info = {}
    for c in sorted(set(labels.tolist())):
        idx = labels == c
        Ec, dc, yc, gc = E[idx], d[idx], y[idx], groups[idx]
        pos, neg = int(yc.sum()), int(len(yc) - yc.sum())
        info[c] = {"pos": pos, "neg": neg, "groups": int(len(set(gc.tolist())))}
        if pos < MIN_PER_SIDE or neg < MIN_PER_SIDE or info[c]["groups"] < 2:
            info[c]["head"] = False
            continue
        mu, sd = Ec.mean(0), Ec.std(0) + 1e-6
        Z = (Ec - mu) / sd
        z_oof = np.zeros(len(yc))
        for tr, te in GroupKFold(min(folds, info[c]["groups"])).split(Z, yc, gc):
            if len(set(yc[tr].tolist())) == 2:
                z_oof[te] = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(
                    Z[tr], yc[tr]).decision_function(Z[te])
        fz = LogisticRegression(C=100.0, max_iter=5000).fit(np.column_stack([dc, z_oof]), yc)
        a, b = (float(v) for v in fz.coef_[0])
        fused = a * dc + b * z_oof + float(fz.intercept_[0])
        head = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Z, yc)
        out["classes"].append(c)
        out["coef"].append(head.coef_[0])
        out["intercept"].append(float(head.intercept_[0]))
        out["mean"].append(mu)
        out["scale"].append(sd)
        out["fuse"].append([a, b, float(fz.intercept_[0])])
        info[c].update(head=True, fuse=[round(a, 4), round(b, 4), round(float(fz.intercept_[0]), 4)],
                       oof_ap_detector=round(float(average_precision_score(yc, dc)), 4),
                       oof_ap_fused=round(float(average_precision_score(yc, fused)), 4))
    n, dim = len(out["classes"]), E.shape[1] if len(E) else 0
    arrays = {"classes": np.array(out["classes"], dtype=str),
              "coef": np.array(out["coef"], np.float64).reshape(n, dim),
              "intercept": np.array(out["intercept"], np.float64),
              "mean": np.array(out["mean"], np.float64).reshape(n, dim),
              "scale": np.array(out["scale"], np.float64).reshape(n, dim),
              "fuse": np.array(out["fuse"], np.float64).reshape(n, 3)}
    return arrays, info


def training_rows(ctx, executor, detector_pipeline, video_ids=None, sources=("gt", "review")) -> list[dict]:
    """The detector's boxes on GT frames, each marked tp True / False against the GT (see module doc)."""
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.metrics import match_frame

    gt = boxgt.gt_frames(ctx, video_ids, sources)
    if not gt:
        raise ValueError(f"no box GT for {ctx.concept} on the training videos")
    frames: dict[str, list[int]] = {}
    for vid, k in gt:
        frames.setdefault(vid, []).append(k)
    res = executor.run(detector_pipeline, sorted(frames), frames)
    rows = []
    for vid, fr in res["frames"].items():
        for k, f in fr.items():
            preds = [{**b, "W": f.get("W"), "H": f.get("H")} for b in f["boxes"]]
            for i, j, _ in match_frame(preds, gt.get((vid, int(k)), []), float(executor.bs.iou)):
                b = preds[i]
                rows.append({"video_id": vid, "frame": int(k), "label": b["label"], "box": b["box"],
                             "det_score": float(b["det_score"]), "tp": j is not None})
    return rows


def train(ctx, detector: str, video_ids=None, C: float = 0.1, pad: float = PAD,
          feature_model: str = FEATURE_MODEL, executor=None) -> dict:
    """Fit a re-scorer for `detector` on the GT of `video_ids` (default: the seed split's box GT videos) and write
    its model dir + model.yaml (not promoted: autolabel.boxes.rescorer.promote after a test-split benchmark)."""
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.pipelines import detector_params
    from autolabel.models.registry import artifact_sha256
    from autolabel.orchestrator.pipeline import Pipeline, Stage

    ex = executor or BoxExecutor(ctx)
    if detector not in ctx.registry or not ctx.registry[detector].can("detect_boxes"):
        raise ValueError(f"{detector} is not a box detector in the registry")
    # the detector alone (also for mask concepts, whose candidates all carry a segmenter)
    det = Pipeline(f"box:{detector}", "bbox_track", [Stage(detector, "detect_boxes", "detector",
                                                          detector_params(ex.bs))])
    if video_ids is None:
        video_ids = seed_box_videos(ctx)
    rows = training_rows(ctx, ex, det, video_ids)
    if not rows:
        raise ValueError(f"box:{detector} proposed no boxes on the training GT frames")
    embs, by_vid = [], {}
    for r in rows:
        by_vid.setdefault(r["video_id"], []).append(r)
    order = []
    ex._ensure(feature_model)
    for vid, rs in by_vid.items():
        E = embed_crops(ctx, ex, feature_model, vid, [(r["frame"], r["box"]) for r in rs], pad,
                        ex.root / "crops" / "rescorer-train" / vid)
        embs.append(E)
        order += rs
    y = np.array([r["tp"] for r in order], dtype=int)
    arrays, info = fit_head(np.vstack(embs), [r["det_score"] for r in order], y, [r["label"] for r in order],
                            [r["video_id"] for r in order], C)
    if not len(arrays["classes"]):
        raise ValueError(f"no class has {MIN_PER_SIDE}+ correct and wrong boxes to learn from: {info}")
    concept = ctx.concept
    mdir, n = _new_dir(ctx.paths.models / concept)
    model_id = f"box-rescorer-{concept}-v{n}"
    path = (mdir / "head.npz").absolute()
    np.savez(path, **arrays)
    fe = ctx.registry[feature_model]
    metrics = {"model_id": model_id, "detector": detector, "n_rows": len(order), "n_videos": len(by_vid),
               "tp": int(y.sum()), "fp": int(len(y) - y.sum()), "per_class": info, "C": C, "pad": pad,
               "by_label": dict(Counter(r["label"] for r in order))}
    entry = {"id": model_id, "kind": "inprocess", "adapter": "box_rescorer", "version": f"v{n}",
             "tasks": [TASK], "roles": ["rescorer"], "label_types": ["bbox_track", "mask"], "gpu_mem_gb": 0.0,
             "concept": concept,
             "params": {"weights": str(path), "weights_sha256": artifact_sha256(path), "feature_model": feature_model,
                        "feature_fingerprint": fe.fingerprint(), "detector": detector, "pad": pad},
             "metrics": {"n_rows": len(order), "classes": [str(c) for c in arrays["classes"]]}}
    with open(mdir / "model.yaml", "w") as f:
        yaml.safe_dump(entry, f, sort_keys=False)
    with open(mdir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    ctx.store.log(concept, "train", {"trainer": "box_rescorer", "model_id": model_id,
                                     "model_yaml": str(mdir / "model.yaml"), "metrics": metrics})
    return {"model_id": model_id, "model_yaml": str(mdir / "model.yaml"), "entry": entry, "metrics": metrics}


def seed_box_videos(ctx) -> list[str]:
    from autolabel.boxes import gt as boxgt

    split = ctx.store.splits(ctx.concept)
    vids = [v for v in boxgt.gt_videos(ctx) if split.get(v) == "seed"]
    if not vids:
        raise ValueError(f"no seed videos with box GT for {ctx.concept} (run `autolabel splits` after importing GT)")
    return vids


def _new_dir(base: Path) -> tuple[Path, int]:
    """box-rescorer-v{N}, never overwriting an existing dir."""
    base.mkdir(parents=True, exist_ok=True)
    n = sum(1 for p in base.iterdir() if p.is_dir() and p.name.startswith("box-rescorer-v")) + 1
    while True:
        d = base / f"box-rescorer-v{n}"
        try:
            d.mkdir()
            return d, n
        except FileExistsError:
            n += 1


def load_entry(ctx, model_yaml: str | Path):
    """A trained (not yet promoted) re-scorer as a registry entry, available to this process only."""
    from autolabel.models.registry import ModelEntry

    with open(model_yaml) as f:
        e = yaml.safe_load(f)
    entry = ModelEntry(**e)
    ctx.registry.entries[entry.id] = entry
    return entry


def promote(ctx, model_id: str, report: dict, margin: float | None = None) -> dict:
    """Gate on a test-split box benchmark: the re-scorer pipeline must beat its own detector by the concept's
    promote margin on the primary metric (AP50, or mask AP50 for mask). Passed -> registry overlay entry; it then
    becomes a box candidate, and the current pipeline when it also beats the current one in this report."""
    spec, store, concept = ctx.spec, ctx.store, ctx.concept
    margin = float(spec.target.promote_margin if margin is None else margin)
    entry = ctx.registry[model_id]
    rows = {r["id"]: r for r in report["rows"]}
    mine = next((r for r in report["rows"] if f"+rescore:{model_id}" in r["id"]), None)
    base_id = mine["id"].replace(f"+rescore:{model_id}", "") if mine else None
    base = rows.get(base_id)
    decision = {"model_id": model_id, "split": report.get("split"), "margin": margin,
                "pipeline_id": mine["id"] if mine else None, "baseline_id": base_id}

    def done(ok: bool, why: str) -> dict:
        decision.update(promoted=ok, reason=why)
        store.log(concept, "promotion", decision)
        return decision

    if report.get("split") != "test":
        return done(False, "promotion needs a benchmark on the test split")
    if not mine or mine.get("primary") is None or not base or base.get("primary") is None:
        return done(False, "the report must score the re-scorer pipeline and its detector")
    decision.update(value=mine["primary"], baseline=base["primary"])
    if mine["primary"] < base["primary"] + margin:
        return done(False, f"{mine['primary']:.4f} does not beat {base_id} {base['primary']:.4f} by {margin:g}")
    ctx.registry.add_overlay(entry)
    current = (store.get_state(concept, "current_pipeline") or {}).get("id")
    cur = rows.get(current)
    if cur is None or cur.get("primary") is None or mine["primary"] >= cur["primary"] + margin:
        store.set_state(concept, "current_pipeline", mine["pipeline"].to_dict())
        decision["current_pipeline"] = mine["id"]
    return done(True, f"{mine['primary']:.4f} vs {base_id} {base['primary']:.4f}")
