"""Selection mode: choose the first pipeline with seed GT (few-shot) or without any GT (zero-shot).

Why two modes: the bake-off (orchestrator.bakeoff) measures every candidate on seed GT and fits its Platt
calibration there, so without GT a brand-new concept could not be labelled at all. Zero-shot starts it anyway. The
pipeline comes from priors: the spec's choice, other concepts' bake-off and review scores, or a registry
selection_prior with stated provenance. It never comes from this concept's GT or from any frozen-test score. Scores stay
uncalibrated, and the cost of not knowing is paid in review: QC uses the spec's initial band and the first round
reviews budgets x selection.zero_shot_review_factor (review_policy). From the first verdicts on, the existing loop
learns: feedback fits the QC band per pipeline, and rerank shadow-scores the library on the reviewed windows and
switches (with a Platt refit) when another pipeline is clearly better. When the seed split later has enough GT, mode
auto re-runs the few-shot bake-off on the next loop round (upgrade_due).

Zero-shot choice rule (zero_shot_choice):
  1. selection.zero_shot_pipeline when the spec names one (it must be a usable candidate id);
  2. else the preferred shape first (shape_tier): one VLM classifier (vlm:<v>) for window concepts; the detector
     alone (bbox_track) or detector + segmenter (mask) for box concepts, VLM verifiers off; several detectors fused
     (box:fuse(...), boxes.fuse) count as one detector and come first without priors (zero-shot AP50 on held-out
     cameras / images: in-house 0.436, restaurant 0.411, COCO kitchen 0.793 vs 0.233 / 0.211 / 0.479 for
     mm-Grounding-DINO alone). Exception: a box
     concept with 2+ box classes and a VLM listed in boxes.verifiers prefers detector + VLM verifier (mask: then
     the segmenter on the verified boxes), because detectors alone confuse the classes (dispenser test:
     mm-Grounding-DINO alone called 87-88% of each type the other type; Grounding-DINO + Qwen3-VL verify reached
     AP 0.92 / 0.85). Dual-encoder (zs:) scores are logits that do not match the QC band uncalibrated, so they rank
     last;
  3. within a shape, the best prior on spec.target.metric; priors within PRIOR_TIE of the best go to the smaller
     GPU footprint. Without priors: the configured LLM VLM (window) or the fused detectors, else PRIMARY_DETECTOR
     (box), then fewer and smaller models.
  planner="llm": planner.llm_shortlist narrows the usable candidates first (advisory; it falls back to priors).

auto counts seed-split GT only (source "gt", no media needed): pool reviews feed reranking, test GT is frozen.
"""
from __future__ import annotations

import copy
import math
import statistics

from autolabel.datasets.splits import group_key
from autolabel.orchestrator.pipeline import Pipeline
from autolabel.schema import UNSURE

MODES = ("auto", "zero_shot", "few_shot")
PRIOR_SOURCES = ("feedback_ranked", "feedback", "bakeoff")   # never "benchmark" (frozen test split)
PRIOR_TIE = 0.005
PRIMARY_DETECTOR = "mmgdino-large"   # in-house box benchmark: best open-vocab detector (registry.yaml)
BOX_TYPES = ("bbox_track", "mask")


# ---- mode --------------------------------------------------------------------------------------------------------
def selection_mode(ctx) -> str | None:
    """The mode the current pipeline was chosen in ("zero_shot" / "few_shot" / "video_level"), None before any selection."""
    mode = ctx.store.get_state(ctx.concept, "selection_mode")
    return mode or (ctx.store.get_state(ctx.concept, "selection") or {}).get("mode")


def seed_support(ctx, videos: list[str]) -> dict:
    """GT on these (seed) videos, counted from the store without extracting media: GT videos, positive and negative
    windows (box / mask: GT frames with and without boxes; mask frames only when every box has a mask)."""
    s, box = ctx.spec.selection, ctx.spec.label_type in BOX_TYPES
    pos = neg = 0
    covered: set[str] = set()
    if box:
        from autolabel.boxes.gt import gt_frames

        frames = gt_frames(ctx, videos, sources=("gt",))
        usable = {k: bs for k, bs in frames.items() if ctx.spec.label_type != "mask" or all(b.get("mask") for b in bs)}
        pos = sum(bool(bs) for bs in usable.values())
        neg = len(usable) - pos
        covered = {v for v, _ in usable}
    else:
        for v in videos:
            end = ctx.store.q("SELECT MAX(t1) AS end FROM gt_coverage WHERE concept=? AND video_id=? AND source='gt'",
                              (ctx.concept, v))[0]["end"]
            if not end:
                continue
            n = ctx.n_windows(v) or math.ceil(end / ctx.window_s)
            labs = [x for x in ctx.store.gt_window_labels(ctx.concept, v, n, ctx.window_s, sources=("gt",))
                    if x not in (None, UNSURE)]
            pos += sum(x == ctx.spec.positive_label for x in labs)
            neg += sum(x != ctx.spec.positive_label for x in labs)
            if labs:
                covered.add(v)
    enough = (len(covered) >= s.min_gt_videos and pos >= s.min_gt_pos_windows
              and (box or neg >= s.min_gt_neg_windows))
    return {"videos": len(covered), "groups": len({group_key(ctx, v) for v in covered}), "positive": pos,
            "negative": neg, "unit": "frames" if box else "windows", "enough": enough,
            "minimum": {"videos": s.min_gt_videos, "positive": s.min_gt_pos_windows,
                        "negative": None if box else s.min_gt_neg_windows}}


def decision(ctx, videos: list[str], mode: str | None = None) -> dict:
    """{"mode": zero_shot | few_shot, "requested_mode", "reason"[, "seed_support"]}. An explicit mode is taken as
    given (zero_shot reads no GT; few_shot lets the bake-off refuse missing GT); auto checks the seed support."""
    requested = mode or ctx.spec.selection.mode
    if requested not in MODES:
        raise ValueError(f"selection mode must be one of {MODES}, got {requested!r}")
    if requested != "auto":
        src = "requested" if mode else "spec selection.mode"
        return {"requested_mode": requested, "mode": requested, "reason": f"{src} = {requested}"}
    sup = seed_support(ctx, videos)
    m = sup["minimum"]
    need = f">= {m['videos']} videos, {m['positive']} positive"
    need += f", {m['negative']} negative" if m["negative"] else ""
    why = (f"seed GT: {sup['videos']} videos, {sup['positive']} positive / {sup['negative']} negative {sup['unit']} "
           f"({'meets' if sup['enough'] else 'below'} the few-shot minimum {need} {sup['unit']})")
    return {"requested_mode": "auto", "mode": "few_shot" if sup["enough"] else "zero_shot", "reason": why,
            "seed_support": sup}


def upgrade_due(ctx) -> bool:
    """Mode auto, the current pipeline was chosen zero-shot, and the seed split now supports a few-shot bake-off."""
    if ctx.spec.selection.mode != "auto" or selection_mode(ctx) != "zero_shot":
        return False
    return bool(seed_support(ctx, ctx.store.split_videos(ctx.concept, "seed"))["enough"])


# ---- zero-shot choice ----------------------------------------------------------------------------------------------
def _value(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and 0 <= v <= 1 else None


def candidate_prior(ctx, pipe: Pipeline, scores: list[dict]) -> dict | None:
    """Prior on spec.target.metric: the mean over OTHER concepts of each one's most trusted score (pipeline id, else
    the single model), else a registry `selection_prior` that states its source and label type. This concept's own
    scores (seed GT, reviews) and frozen-test scores never count: zero-shot touches no GT of the concept."""
    metric = ctx.spec.target.metric
    keys = [pipe.id] + ([pipe.main_stage.model] if len(pipe.stages) == 1 else [])
    best: dict[str, tuple] = {}
    for r in scores:
        if (r["concept"] == ctx.concept or r["model_id"] not in keys or r["metric"] != metric
                or r["source"] not in PRIOR_SOURCES or not r["n"] or _value(r["value"]) is None):
            continue
        order = (PRIOR_SOURCES.index(r["source"]), keys.index(r["model_id"]))
        if r["concept"] not in best or order < best[r["concept"]][0]:
            best[r["concept"]] = (order, r)
    if best:
        ev = [r for _, r in best.values()]
        return {"value": statistics.mean(float(r["value"]) for r in ev), "source": "other_concepts", "metric": metric,
                "evidence": [{k: r[k] for k in ("concept", "model_id", "source", "value", "n")} for r in ev]}
    if len(pipe.stages) == 1:
        prior = ctx.registry[pipe.main_stage.model].metrics.get("selection_prior")
        if (isinstance(prior, dict) and prior.get("source") in ("published", "seed", "feedback")
                and prior.get("label_type") == pipe.label_type and prior.get("metric") == metric
                and _value(prior.get("value")) is not None):
            return {"value": float(prior["value"]), "source": "registry", "metric": metric, "evidence": prior}
    return None


def _is_vlm(ctx, model_id: str) -> bool:
    return ctx.registry[model_id].kind == "openai_vlm"


def verify_preference(ctx) -> str | None:
    """Why the zero-shot box shape is detector + VLM verifier (None = the detector alone): 2+ box classes and a
    VLM listed in boxes.verifiers. Single-class concepts keep the detector alone (one VLM call per box buys little
    when there is no type to confuse)."""
    if ctx.spec.label_type not in BOX_TYPES:
        return None
    from autolabel.boxes.spec import box_spec

    bs = box_spec(ctx)
    vlms = [v for v in bs.verifiers if v in ctx.registry and _is_vlm(ctx, v)]
    if len(bs.classes) < 2 or not vlms:
        return None
    return (f"{len(bs.classes)} box classes ({', '.join(bs.classes)}) and VLM verifier {', '.join(vlms)} listed in "
            "boxes.verifiers: detector + VLM verifier preferred"
            + (" (masks on the verified boxes)" if ctx.spec.label_type == "mask" else "")
            + ", since detectors alone confuse the classes (dispenser test: mm-Grounding-DINO alone 87-88% type "
              "confusion, Grounding-DINO + Qwen3-VL verify AP 0.92 / 0.85)")


def shape_tier(ctx, p: Pipeline, verify: bool | None = None) -> int:
    """0 = the preferred zero-shot shape (one VLM classifier; detector alone for boxes, detector + masks for mask;
    with verify_preference: detector + verifier (+ segmenter for mask)), 1 = other VLM / detector shapes,
    2 = dual-encoder logits (uncalibrated they do not fit the QC band)."""
    if p.is_box:
        roles = [s.role for s in p.stages]
        if verify is None:
            verify = verify_preference(ctx) is not None
        if verify:
            return 0 if roles == ["detector", "verifier"] + (["segmenter"] if p.label_type == "mask" else []) else 1
        dets = roles[:roles.count("detector")]
        if not dets or roles[:len(dets)] != dets:
            return 1
        rest = roles[len(dets):]   # one detector, or several fused (box:fuse(...))
        if p.label_type == "bbox_track":
            return 0 if not rest else 1
        native = not rest and len(dets) == 1 and p.main_stage.params.get("return_masks")
        return 0 if native or rest == ["segmenter"] else 1
    if len(p.stages) == 1 and _is_vlm(ctx, p.main_stage.model):
        return 0
    return 1 if any(_is_vlm(ctx, m) for m in p.models()) else 2


def _unusable(ctx, p: Pipeline, named: bool = False) -> str | None:
    """Why a candidate cannot start without GT (None = usable)."""
    if p.label_type != ctx.spec.label_type:
        return f"label type {p.label_type} does not match the concept's {ctx.spec.label_type}"
    if not p.stages or any(m not in ctx.registry for m in p.models()):
        return "model not in the registry"
    if p.prefilter is not None and p.prefilter.params.get("thr") is None:
        return "cascade prefilter threshold is fitted on seed GT"
    if p.calibration:
        return "carries a calibration fitted elsewhere"
    if any(ctx.registry[m].concept or ctx.registry[m].adapter == "student" for m in p.models()):
        return "trained student: zero-shot uses pretrained models only"
    ver = p.stage("verifier")
    if ver is not None and not named and not (verify_preference(ctx) and ver.model in _listed_verifiers(ctx)):
        return ("VLM box verifier is off in zero-shot for single-class concepts or VLMs not in boxes.verifiers (one "
                "VLM call per box); name it in selection.zero_shot_pipeline")
    return None


def _listed_verifiers(ctx) -> list[str]:
    from autolabel.boxes.spec import box_spec

    return list(box_spec(ctx).verifiers)


def zero_shot_candidates(ctx, candidates=None) -> tuple[list[Pipeline], dict[str, str]]:
    """(usable candidates, {id: why dropped}) of the concept's label type."""
    from autolabel.orchestrator.planner import enumerate_candidates

    out, dropped = [], {}
    for c in enumerate_candidates(ctx) if candidates is None else candidates:
        p = Pipeline.from_dict(c) if isinstance(c, dict) else copy.deepcopy(c)
        why = _unusable(ctx, p)
        if why:
            dropped[p.id] = why
        else:
            out.append(p)
    ids = [p.id for p in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate candidate ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    if not out:
        raise ValueError("no pretrained pipeline can start without GT: "
                         + ("; ".join(f"{k}: {v}" for k, v in list(dropped.items())[:6]) or "no candidates"))
    return out, dropped


def _named(ctx, name: str, candidates) -> Pipeline:
    """selection.zero_shot_pipeline as a usable Pipeline (searched in the given candidates, then the full library)."""
    from autolabel.orchestrator.planner import enumerate_candidates

    pool = [*(candidates or []), *enumerate_candidates(ctx)]
    found = next((c for c in pool if (c["id"] if isinstance(c, dict) else c.id) == name), None)
    if found is None:
        raise ValueError(f"selection.zero_shot_pipeline {name!r} is not a candidate of {ctx.concept} "
                         f"({ctx.spec.label_type}); candidates: {', '.join(c.id for c in enumerate_candidates(ctx))}")
    p = Pipeline.from_dict(found) if isinstance(found, dict) else copy.deepcopy(found)
    why = _unusable(ctx, p, named=True)
    if why:
        raise ValueError(f"selection.zero_shot_pipeline {name!r} cannot start without GT: {why}")
    return p


def zero_shot_choice(ctx, candidates=None, planner: str = "deterministic", manage_models: bool = True) -> dict:
    """Pick the starting pipeline without GT (module docstring rule). Returns {"chosen": row, "rows", "dropped",
    "rule", "shortlist"}; a row = {"id", "pipeline", "tier", "prior", "gpu_mem_gb", "value": None}. Reads no GT and
    runs no model (except the LLM planner when asked)."""
    name = ctx.spec.selection.zero_shot_pipeline
    if name:
        cands, dropped, rule = [_named(ctx, name, candidates)], {}, "named in the spec (selection.zero_shot_pipeline)"
        shortlist = None
    else:
        cands, dropped = zero_shot_candidates(ctx, candidates)
        shortlist = None
        if planner == "llm":
            from autolabel.orchestrator.planner import llm_shortlist

            short = llm_shortlist(ctx, cands, manage_models=manage_models)
            shortlist = [c.id for c in short]
            dropped.update({c.id: "not in the LLM planner's shortlist" for c in cands if c.id not in set(shortlist)})
            cands = [c for c in cands if c.id in set(shortlist)] or cands
        rule = None
    scores = ctx.store.q("SELECT * FROM model_scores WHERE concept != ?", (ctx.concept,))
    shape = verify_preference(ctx)
    rows = [{"id": p.id, "pipeline": p.to_dict(), "tier": shape_tier(ctx, p, verify=shape is not None),
             "prior": candidate_prior(ctx, p, scores),
             "gpu_mem_gb": float(sum(ctx.registry[m].gpu_mem_gb or 0 for m in p.models())), "value": None,
             "notes": p.notes} for p in cands]
    default = PRIMARY_DETECTOR if ctx.spec.label_type in BOX_TYPES else ctx.llm_model

    def plain(r):   # no usable prior: fused detectors (box), the default model, then fewer and smaller models, then id
        p = Pipeline.from_dict(r["pipeline"])
        fused = sum(s.role == "detector" for s in p.stages) > 1
        return (not fused if p.is_box else False, p.main_stage.model != default, len(p.stages), r["gpu_mem_gb"],
                r["id"])

    top = min(r["tier"] for r in rows)
    tier = [r for r in rows if r["tier"] == top]
    known = [r for r in tier if r["prior"]]
    if known:
        best = max(r["prior"]["value"] for r in known)
        tied = [r for r in known if r["prior"]["value"] >= best - PRIOR_TIE - 1e-12]
        chosen = min(tied, key=lambda r: (r["gpu_mem_gb"], -r["prior"]["value"], plain(r)))
        rule = rule or (f"best prior in the preferred shape: {chosen['prior']['metric']} "
                        f"{chosen['prior']['value']:.3f} ({chosen['prior']['source']}); within {PRIOR_TIE:g} of the "
                        "best the smaller GPU footprint wins")
    else:
        chosen = min(tier, key=plain)
        rule = rule or ("no prior from other concepts or the registry: the preferred shape ("
                        + ("detector" + (" + VLM verifier" if shape else "")
                           + (" + segmenter" if ctx.spec.label_type == "mask" else "") + ", "
                           f"fused detectors (boxes.fuse) first, else {PRIMARY_DETECTOR}"
                           if ctx.spec.label_type in BOX_TYPES
                           else f"one VLM classifier, {ctx.llm_model} first")
                        + "), then fewer and smaller models")
    if shape and not name:
        rule += f"; shape: {shape}"
    if chosen["tier"] == 2:
        rule += ("; WARNING: dual-encoder scores are logits, so the initial QC band is approximate until reviews "
                 "fit thresholds")
    for r in rows:
        r["chosen"] = r["id"] == chosen["id"]
    return {"chosen": chosen, "rows": rows, "dropped": dropped, "rule": rule, "shortlist": shortlist,
            "shape_reason": shape}


def review_pcts(ctx) -> dict:
    """Review and audit shares of the first zero-shot round: budgets x zero_shot_review_factor (capped at 100),
    raised to selection.initial_review_pct / initial_audit_pct when the spec sets them."""
    s, b = ctx.spec.selection, ctx.spec.budgets
    return {"human_review_pct": min(100.0, max(b.human_review_pct * s.zero_shot_review_factor,
                                               s.initial_review_pct or 0.0)),
            "audit_pct": min(100.0, max(b.audit_pct * s.zero_shot_review_factor, s.initial_audit_pct or 0.0))}


def zero_shot_markdown(rep: dict) -> str:
    qc = rep["qc"]
    lines = [f"# Zero-shot selection {rep['run_id']} ({rep['concept']}, {rep['label_type']})", "",
             f"Mode: {rep['selection']['requested_mode']} -> **zero_shot**. {rep['selection']['reason']}.", "",
             "No GT was read and no model was run: the scores below are priors, not measurements on this concept.",
             "", f"| candidate | shape tier | prior ({rep['metric']}) | prior source | GPU GB | chosen |",
             "|---|---|---|---|---|---|"]
    for r in rep["candidates"]:
        p = r["prior"] or {}
        lines.append(f"| {r['id']} | {r['tier']} | {'-' if not p else format(p['value'], '.3f')} | "
                     f"{p.get('source', '-')} | {r['gpu_mem_gb']:g} | {'yes' if r['chosen'] else ''} |")
    lines += ["", f"Chosen: **{rep['chosen']}**: {rep['rule']}.", "",
              f"Calibration: none (uncalibrated scores). QC band: spec initial band {qc['band']}; first round reviews "
              f"{qc['human_review_pct']:g}% of windows and audits {qc['audit_pct']:g}% of each confident side "
              "(budgets x selection.zero_shot_review_factor). Feedback then fits the band and rerank switches or "
              "refits calibration on the reviewed windows."]
    if rep.get("shape_reason"):
        lines += ["", f"Preferred shape: {rep['shape_reason']}."]
    if rep.get("shortlist"):
        lines += ["", f"LLM planner shortlist: {', '.join(rep['shortlist'])}."]
    for cid, why in (rep.get("dropped") or {}).items():
        lines.append(f"- not considered {cid}: {why}")
    return "\n".join(lines) + "\n"


def run_zero_shot(ctx, choice: dict, candidates=None, planner: str = "deterministic", executor=None) -> dict:
    """Choose without GT and persist it like a bake-off: a store run of kind "bakeoff" (params mode zero_shot),
    reports/zeroshot-<run>.json + .md, state current_pipeline (calibration None), selection, selection_mode,
    bakeoff_report and a "bakeoff" event. Writes no model_scores: nothing was measured."""
    from autolabel.orchestrator.bakeoff import write_json

    store, concept = ctx.store, ctx.concept
    ctx.check_stop()
    picked = zero_shot_choice(ctx, candidates, planner, manage_models=bool(getattr(executor, "manage_models", True)))
    chosen = picked["chosen"]
    reason = f"{choice['reason']}; {picked['rule']}. Quality on this concept is unmeasured"
    selection = {**choice, "mode": "zero_shot", "pipeline": chosen["id"], "reason": reason, "calibrated": False}
    run_id = store.new_run(concept, "bakeoff", chosen["pipeline"],
                           {"mode": "zero_shot", "candidates": [r["id"] for r in picked["rows"]], "planner": planner,
                            "videos": [], "requested_mode": choice.get("requested_mode")})
    try:
        reports = ctx.paths.reports
        json_path, md_path = reports / f"zeroshot-{run_id}.json", reports / f"zeroshot-{run_id}.md"
        low, high = ctx.spec.qc.initial_band
        report = {"run_id": run_id, "kind": "bakeoff", "mode": "zero_shot", "concept": concept,
                  "label_type": ctx.spec.label_type, "planner": planner, "selection": selection, "reason": reason,
                  "rule": picked["rule"], "videos": [], "n_videos": 0, "candidates": picked["rows"],
                  "chosen": chosen["id"], "chosen_pipeline": chosen["pipeline"], "chosen_value": None,
                  "meets_floor": None, "metric": ctx.spec.target.metric, "floor": ctx.spec.target.floor,
                  "calibration": None, "qc": {"band": [low, high], **review_pcts(ctx)},
                  "dropped": picked["dropped"], "shortlist": picked["shortlist"],
                  "shape_reason": picked.get("shape_reason"),
                  "paths": {"json": str(json_path), "md": str(md_path)}}
        write_json(json_path, report)
        md_path.write_text(zero_shot_markdown(report))
        store.set_state(concept, "current_pipeline", chosen["pipeline"])
        store.set_state(concept, "selection", selection)
        store.set_state(concept, "selection_mode", "zero_shot")
        store.set_state(concept, "bakeoff_report", str(json_path))
    except BaseException as e:
        store.finish_run(run_id, "failed", {"error": f"{type(e).__name__}: {e}"})
        raise
    summary = {"mode": "zero_shot", "chosen": chosen["id"], "metric": ctx.spec.target.metric, "value": None,
               "meets_floor": None, "reason": reason, "report": str(json_path)}
    store.finish_run(run_id, "done", summary)
    store.log(concept, "bakeoff", {"run_id": run_id, **summary})
    return report


# ---- QC hook --------------------------------------------------------------------------------------------------------
def review_policy(ctx, run: dict) -> dict:
    """Review / audit shares for routing a label run (qc.router.route). The first zero-shot round, i.e. the
    concept's selection is zero_shot and the run's pipeline has neither calibration nor feedback thresholds yet, gets
    review_pcts(); every other run gets spec.budgets."""
    pipe = run.get("pipeline") or {}
    first = (selection_mode(ctx) == "zero_shot" and not pipe.get("calibration")
             and not ctx.store.thresholds(ctx.concept, pipe.get("id") or ""))
    b = ctx.spec.budgets
    pcts = review_pcts(ctx) if first else {"human_review_pct": b.human_review_pct, "audit_pct": b.audit_pct}
    return {"first_zero_shot_round": first, **pcts}
