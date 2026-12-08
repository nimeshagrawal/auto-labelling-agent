"""Box / mask candidate pipelines, generated from the registry (planner.CANDIDATE_BUILDERS[label_type]).

Stage roles of a box pipeline (Pipeline.label_type bbox_track or mask):
  detector    detect_boxes on keyframes (open-vocab: mmgdino-large, owlv2-large/base, gdino-base, sam3 concepts)
  segmenter   segment_boxes: SAM-family masks prompted by the detector's boxes; for bbox_track the box becomes
              the mask's tight box (params.refine_box), for mask it adds the mask
  verifier    classify_windows of a VLM on a crop around each box; box score = sqrt(det score * p_yes)
  rescorer    a trained box re-scorer of this concept (autolabel.boxes.rescorer) for its own detector: box score =
              its probability that the box is right (SigLIP crop embedding + detector score)

Candidate ids
  box:<det>                     detector alone (sam3 as detector also returns its own masks for label_type mask)
  box:<det>+seg:<sam>           detector boxes -> box-prompted masks
  box:<det>+verify:<vlm>        detector boxes re-scored by a VLM on crops (only VLMs listed in boxes.verifiers
                                or named in `include`: one VLM call per box is expensive)
  box:<det>+rescore:<id>        detector boxes re-scored by a promoted re-scorer trained on reviews / box GT
  box:<det>+rescore:<id>+seg:<sam>   (mask) masks only for re-scored boxes >= boxes.segment_min_score
  box:fuse(<d1>,<d2>,..)         several detectors' boxes fused per keyframe (geometry.fuse_boxes): boxes the
                                detectors agree on score higher, each adds objects only it finds (boxes.fuse;
                                in-house test cameras: AP50 0.436 vs 0.371 for SAM3 alone, 0.233 for mm-Grounding-DINO)
  box:<trained>                 a detector trained on this concept's box GT (autolabel.boxes.detector_train)
  box:fuse(<trained>,<d1>,..)   the trained detector fused with the zero-shot ones (weight 3 : 1 each; in-house: 0.576)
  box:<det>+verify:<vlm>+seg:<sam>   (mask) the same, then masks only for boxes whose verified score is
                                >= boxes.segment_min_score (else verify_min_score): segmenter time follows the
                                verified boxes. Why: SAM3 on every Grounding-DINO box took 14 min for 7.7 min of
                                video in the dispenser test, mostly on boxes the VLM check then rejects.

Box pipelines carry no `classifier` stage: callers that need one score per window use
autolabel.boxes.executor.window_rows (best box score in the window).
"""
from __future__ import annotations

from autolabel.boxes.spec import box_spec
from autolabel.orchestrator.pipeline import Pipeline, Stage

LABEL_TYPES = ("bbox_track", "mask")
TRAINED_BOX_THRESHOLD = 0.01   # a trained detector's scores are calibrated low: keep its tail for AP / QC
TRAINED_FUSE_WEIGHT = 3.0      # trained : zero-shot weight in box:fuse(<trained>,...) (in-house val: 0.5 vs 3 x 1/6)
ROLES = ("detector", "segmenter", "verifier", "rescorer")


def detector_params(bs) -> dict:
    return {"queries": bs.queries, "box_threshold": float(bs.box_threshold), "text_threshold": float(bs.box_threshold),
            "det_fps": float(bs.det_fps), "max_dets": int(bs.max_dets)}


def box_candidates(ctx, include=None) -> list[Pipeline]:
    lt = ctx.spec.label_type
    if lt not in LABEL_TYPES:
        raise ValueError(f"box candidates are for {LABEL_TYPES}, not {lt!r}")
    bs, reg = box_spec(ctx), ctx.registry
    inc = set(include) if include else None

    def ok(*models: str) -> bool:
        return inc is None or all(m in inc for m in models)

    def usable(e) -> bool:
        return bool({"bbox_track", "mask"} & set(e.label_types)) and not e.concept

    dets = [e.id for e in reg.find(task="detect_boxes") if usable(e) and (not bs.detectors or e.id in bs.detectors)]
    segs = [e.id for e in reg.find(task="segment_boxes") if usable(e) and (not bs.segmenters or e.id in bs.segmenters)]
    vlms = [e.id for e in reg.find(task="classify_windows") if e.kind == "openai_vlm"
            and (e.id in bs.verifiers or (inc is not None and e.id in inc))]
    rescorers = [e for e in reg.find(task="rescore_boxes", concept=ctx.concept) if e.concept == ctx.concept
                 and (inc is None or e.id in inc or e.params.get("detector") in inc)]
    dp = detector_params(bs)
    out: list[Pipeline] = []
    trained = [e.id for e in reg.find(task="detect_boxes", concept=ctx.concept) if e.concept == ctx.concept
               and e.adapter == "yolo_detector" and ok(e.id)]
    fuse = [d for d in bs.fuse if d.partition("@")[0] in dets]   # "<model>@<n>": that detector on n x n tiles too
    tp = dict(dp, box_threshold=TRAINED_BOX_THRESHOLD)

    def zs_stage(entry: str) -> Stage:
        m, _, n = entry.partition("@")
        return Stage(m, "detect_boxes", "detector", dict(dp, tiles=int(n)) if n else dict(dp))

    def with_masks(p: Pipeline) -> Pipeline:
        """mask concepts: masks for the (fused / trained) boxes from the first segmenter."""
        if lt == "bbox_track" or not segs:
            return p
        return Pipeline(p.id + f"+seg:{segs[0]}", lt, [*p.stages, Stage(segs[0], "segment_boxes", "segmenter", {
            "refine_box": False, "mask_format": "rle"})], notes=f"{p.notes or ''}; {segs[0]} masks")

    if len(fuse) >= 2 and ok(*(f.partition("@")[0] for f in fuse)):
        out.append(with_masks(Pipeline(f"box:fuse({','.join(fuse)})", lt, [zs_stage(d) for d in fuse],
                                       notes=f"{', '.join(fuse)} boxes fused per keyframe")))
    for t in trained:
        out.append(with_masks(Pipeline(f"box:{t}", lt, [Stage(t, "detect_boxes", "detector", dict(tp))],
                                       notes=f"{t}: detector trained on this concept's boxes")))
        if fuse and ok(*(f.partition("@")[0] for f in fuse)):
            out.append(with_masks(Pipeline(
                f"box:fuse({','.join([t, *fuse])})", lt,
                [Stage(t, "detect_boxes", "detector", dict(tp, fuse_weight=TRAINED_FUSE_WEIGHT)),
                 *[zs_stage(d) for d in fuse]],
                notes=f"{t} fused with {', '.join(fuse)} (weight {TRAINED_FUSE_WEIGHT:g} : 1)")))
    for d in dets:
        native_masks = d in segs   # SAM3: its concept detections carry masks
        if lt == "bbox_track" or native_masks:
            params = dict(dp, return_masks=True) if (lt == "mask" and native_masks) else dict(dp)
            if ok(d):
                out.append(Pipeline(f"box:{d}", lt, [Stage(d, "detect_boxes", "detector", params)],
                                    notes=f"{d} open-vocab boxes for {', '.join(bs.queries)} at {bs.det_fps:g} fps"))
        for s in segs:
            if s == d or not ok(d, s):
                continue
            out.append(Pipeline(
                f"box:{d}+seg:{s}", lt,
                [Stage(d, "detect_boxes", "detector", dict(dp)),
                 Stage(s, "segment_boxes", "segmenter", {"refine_box": lt == "bbox_track", "mask_format": "rle"})],
                notes=f"{d} boxes prompt {s} masks" + (" (box = mask's tight box)" if lt == "bbox_track" else "")))
        for r in (r for r in rescorers if r.params.get("detector") == d):
            stages = [Stage(d, "detect_boxes", "detector", dict(dp)), Stage(r.id, "rescore_boxes", "rescorer", {})]
            if lt == "bbox_track":
                out.append(Pipeline(f"box:{d}+rescore:{r.id}", lt, stages,
                                    notes=f"{d} boxes re-scored by {r.id} (trained on this concept's reviews / GT)"))
            for s in (segs if lt == "mask" else []):
                if s != d:
                    out.append(Pipeline(
                        f"box:{d}+rescore:{r.id}+seg:{s}", lt,
                        stages + [Stage(s, "segment_boxes", "segmenter", {"refine_box": False, "mask_format": "rle",
                                                                          "min_score": bs.seg_min_score})],
                        notes=f"{d} boxes re-scored by {r.id}; {s} masks for re-scored boxes >= {bs.seg_min_score:g}"))
        verify = {"min_score": float(bs.verify_min_score), "combine": "geo_mean", "pad": 0.25}
        if lt == "bbox_track":
            for v in vlms:
                if not ok(d, v):
                    continue
                out.append(Pipeline(
                    f"box:{d}+verify:{v}", lt,
                    [Stage(d, "detect_boxes", "detector", dict(dp)),
                     Stage(v, "classify_windows", "verifier", dict(verify))],
                    notes=f"{d} boxes, re-scored by {v} on a crop around each box"))
        else:   # mask: verify first, then masks for the verified boxes only (stage order = execution order)
            for v in vlms:
                for s in segs:
                    if s == d or not ok(d, v, s):
                        continue
                    out.append(Pipeline(
                        f"box:{d}+verify:{v}+seg:{s}", lt,
                        [Stage(d, "detect_boxes", "detector", dict(dp)),
                         Stage(v, "classify_windows", "verifier", dict(verify)),
                         Stage(s, "segment_boxes", "segmenter", {"refine_box": False, "mask_format": "rle",
                                                                 "min_score": bs.seg_min_score})],
                        notes=f"{d} boxes re-scored by {v}; {s} masks only for verified boxes with score >= "
                              f"{bs.seg_min_score:g}"))
    return out


def register() -> None:
    """Make the planner enumerate box candidates for bbox_track and mask concepts."""
    from autolabel.orchestrator import planner

    reg = getattr(planner, "register_candidate_builder", None)
    for lt in LABEL_TYPES:
        if reg is not None:
            reg(lt, box_candidates)
        else:   # pragma: no cover - older planner
            planner.CANDIDATE_BUILDERS[lt] = box_candidates
