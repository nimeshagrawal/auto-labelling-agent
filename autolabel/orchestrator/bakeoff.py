"""Bake-off: measure candidate pipelines on seed GT, keep the cheapest one that ties the best.

This is the few-shot selection mode. run_bakeoff first resolves spec.selection.mode (orchestrator.selection): a
concept without enough seed GT (mode auto) or in mode zero_shot gets a pipeline chosen from priors instead, with no
GT read and no calibration; everything below describes the few-shot path.

Why measure instead of assuming: on shaving_face (55 hand-labelled videos) Qwen3-VL on 4 s windows was the best
labeller (AUC 0.95, AP 0.86), SigLIP zero-shot reached AUC 0.93 at ~1/100 of the cost, a SigLIP prefilter keeping
95% of positive windows let the VLM see 45% of windows at the same F1, and detector crops added only +0.004 AUC.
Those are one concept's numbers, so every concept re-measures them here on its own GT and the selection rule
(best spec.target.metric; within tie_eps of it, the lowest measured GPU seconds per window) turns the
measurements into the pipeline that labels the pool.

Order of work, so each VLM container is brought up once: every non-VLM stage (zero-shot, detector, student) runs
over all windows first (plus the detector's crop clips); then per VLM the plain "vlm:<m>" candidate fills that
VLM's cache on all windows, crops candidates add the crop-clip variant, and cascades only re-read the cache
(their windows are a subset). Cascade thresholds are np.quantile(prefilter scores of GT-positive windows,
1 - recall). Platt calibration is fitted per candidate, on logit(p) when the classifier's scores are
probabilities (VLM p_yes, students) and on the raw score when they are logits (zero-shot): a fit on raw p in
[0, 1] is bounded to [sigmoid(b), sigmoid(a + b)] and on shaving_face topped out at 0.869, below the QC band's
0.9. Prefilter-stopped windows enter the fit one unit below the lowest classified window in that input space
and always score 0.0.

Thresholds and calibration are fitted on the same seed videos they are scored on, so bake-off F1 is in-sample;
eval.benchmark on the frozen test split gives the honest numbers. That is why a bake-off runs on seed videos only
(test is frozen, pool GT is hidden): pool or unsplit videos need allow_non_seed=True, recorded in the run, and
test-split videos are refused even then. A concept
student is the one candidate that was also trained on these videos, so its stages are served out-of-fold scores
(orchestrator.crossfit: the head re-fitted on channel folds of its own training manifest) for selection,
calibration and cascade thresholds; a student whose training manifest is gone is dropped, never scored in-sample.

Box / mask concepts (label_type bbox_track / mask): run_bakeoff hands over to run_box_bakeoff, which measures the
box candidates with autolabel.boxes.rank.evaluate_candidates on the seed videos' box GT (AP50, mask AP50 for mask;
the operating score threshold is the best-F1 one) and keeps the cheapest per frame among the tied, with the same
report files, state keys and model_scores rows.
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import numpy as np

from autolabel.eval.metrics import (PLATT_EPS, fit_fusion, fit_platt, is_fused, platt_space, platt_z, segment_metrics,
                                    window_metrics)
from autolabel.orchestrator.crossfit import NoTrainingManifest, crossfit, is_concept_student
from autolabel.orchestrator.executor import UNSCORED_EVAL, Executor, final_score, is_vlm
from autolabel.orchestrator.pipeline import Pipeline
from autolabel.orchestrator.planner import enumerate_candidates, llm_shortlist
from autolabel.resources import ResourceError
from autolabel.schema import UNSURE

log = logging.getLogger(__name__)

PLANNERS = ("deterministic", "llm")
SCORE_KEYS = ("ap", "auc", "f1", "seg_f1", "gpu_sec_per_video_min")   # written to model_scores per candidate
BOX_LABEL_TYPES = ("bbox_track", "mask")
BOX_SCORE_KEYS = ("ap50", "ap50_95", "mask_ap50", "mean_iou", "recall", "precision", "f1")


# ---- GT ------------------------------------------------------------------------------------------------------
def gt_video_ids(ctx, video_ids) -> list[str]:
    """Videos that have human GT coverage (cheap: no frames needed)."""
    covered = set(ctx.store.gt_videos(ctx.concept, "gt"))
    return [v for v in dict.fromkeys(video_ids) if v in covered]


def gt_labels(ctx, video_ids) -> dict[str, list]:
    """Per-window GT labels (source gt only) on the window grid; videos with no labelled window are skipped.
    Frames must exist (Executor.prepare) because the grid comes from the frame count."""
    out = {}
    for v in video_ids:
        labs = ctx.store.gt_window_labels(ctx.concept, v, ctx.n_windows(v), ctx.window_s, sources=("gt",))
        if any(lab is not None for lab in labs):
            out[v] = labs
    return out


def label_counts(ctx, gt: dict) -> tuple[int, int]:
    pos = neg = 0
    for labs in gt.values():
        for lab in labs:
            if lab in (None, UNSURE):
                continue
            pos, neg = (pos + 1, neg) if lab == ctx.spec.positive_label else (pos, neg + 1)
    return pos, neg


# ---- calibration ---------------------------------------------------------------------------------------------
def calibrate_prefilter(ctx, ex: Executor, pipeline: Pipeline, gt: dict, force: bool = True) -> float | None:
    """thr = np.quantile(prefilter scores of GT-positive windows, 1 - recall), stored in the prefilter params.

    Only stages with a "recall" param are calibrated; force=False keeps an existing thr (benchmark)."""
    pre = pipeline.prefilter
    if pre is None:
        return None
    if "recall" not in pre.params or (not force and pre.params.get("thr") is not None):
        return pre.params.get("thr")
    pos = []
    for v, labs in gt.items():
        out = ex.stage_outputs(pre, v)
        pos += [out[i]["score"] for i, lab in enumerate(labs)
                if lab == ctx.spec.positive_label and i in out and out[i].get("score") is not None]
    if not pos:
        log.warning("%s: no scored GT-positive windows, prefilter left without a threshold", pipeline.id)
        pre.params.pop("thr", None)
        return None
    thr = float(np.quantile(np.asarray(pos, dtype=np.float64), 1.0 - float(pre.params["recall"])))
    pre.params["thr"] = thr
    return thr


def fit_calibration(rows: list[dict], gt: dict, positive: str) -> dict | None:
    """Platt on classifier scores vs GT, in the input space the classifier's scores call for (metrics.platt_space:
    "logit" for probabilities, "raw" for logits). Prefilter-stopped windows never got a classifier score; they
    enter the fit as z = min(z of every classified window) - 1, i.e. below every classified window in the space
    the fit happens in. (A score-space floor would not do: min(p) - 1 is negative, which would flip the space to
    "raw", and in logit space any floor <= eps ties with the classified windows clipped to eps.) At labelling
    time the same windows score FILTERED_SCORE = 0.0, below every calibrated score sigmoid(.) > 0."""
    raws = [float(r["raw_score"]) for r in rows if "classifier" in r["reached"] and r["raw_score"] is not None]
    if not raws:
        return {"a": 1.0, "b": 0.0, "x": "raw", "eps": PLATT_EPS}
    space = platt_space(raws)
    floor = float(platt_z(raws, space).min()) - 1.0
    zs, ys = [], []
    for r in rows:
        labs = gt.get(r["video_id"])
        i = r["window_id"]
        if labs is None or i >= len(labs) or labs[i] in (None, UNSURE):
            continue
        if "classifier" in r["reached"]:
            if r["raw_score"] is None:
                continue
            zs.append(float(platt_z(float(r["raw_score"]), space)))
        else:
            zs.append(floor)
        ys.append(labs[i] == positive)
    if not zs:
        return None
    cal = fit_platt(zs, ys, x="raw")   # zs are already in `space`: fit a, b on them as they are
    if cal is None:   # single-class GT: nothing to calibrate against, pass scores through
        return None
    if cal["a"] <= 0:   # anti-correlated on seed GT: never rescue a model by flipping its ranking in-sample
        p = min(max(float(np.mean(ys)), 1e-6), 1 - 1e-6)
        return {"a": 1e-6, "b": float(np.log(p / (1 - p))), "x": space, "eps": PLATT_EPS}   # ~ constant prior
    return {**cal, "x": space, "eps": PLATT_EPS}


def fit_fusion_rows(rows: list[dict], gt: dict, positive: str) -> dict | None:
    """Weights of a fused pipeline (metrics.fit_fusion: classifier + prefilter score) from a run's rows: the windows
    that reached the classifier and carry a prefilter score. In the bake-off a concept student serves its
    out-of-fold seed scores (override_students), so the weights never see in-sample student scores. A single
    class or no scored window -> None (the pipeline then scores with the raw classifier score)."""
    cls, pre, ys = [], [], []
    for r in rows:
        labs = gt.get(r["video_id"]) or []
        i, ps = r["window_id"], (r.get("stage_scores") or {}).get("prefilter")
        if i >= len(labs) or labs[i] in (None, UNSURE) or "classifier" not in r["reached"] \
                or r["raw_score"] is None or ps is None:
            continue
        cls.append(float(r["raw_score"]))
        pre.append(float(ps))
        ys.append(labs[i] == positive)
    cal = fit_fusion(cls, pre, ys) if cls else None
    if cal is not None:
        cal["fit"] = {"n": len(ys), "pos": int(sum(ys))}
    return cal


# ---- evaluation ------------------------------------------------------------------------------------------------
def evaluate_pipeline(ctx, ex: Executor, pipeline: Pipeline, gt: dict, kind: str = "bakeoff",
                      fit: bool = False, keep_scores: bool = False) -> dict:
    """Run (write=False) on the GT videos; window + segment metrics on calibrated scores, plus measured cost.
    fit=True fits pipeline.calibration on these videos first (bake-off only, never on the test split).
    keep_scores=True adds the per-window calibrated scores ({video: [score]}) under "scores"."""
    positive = ctx.spec.positive_label
    res = ex.run(pipeline, list(gt), kind=kind, write=False)
    rows = res["rows"]
    if fit:
        pipeline.calibration = (fit_fusion_rows(rows, gt, positive) if is_fused(pipeline.calibration)
                                else fit_calibration(rows, gt, positive))
    scores = {v: [0.0] * len(labs) for v, labs in gt.items()}
    for r in rows:
        v, i = r["video_id"], r["window_id"]
        if v in scores and i < len(scores[v]):   # model failures count as uncertain, never silently dropped
            scores[v][i] = final_score(r["raw_score"], "classifier" in r["reached"], pipeline.calibration,
                                       unscored=UNSCORED_EVAL, pre=(r.get("stage_scores") or {}).get("prefilter"))
    labels = [lab for v in gt for lab in gt[v]]
    flat = [s for v in gt for s in scores[v]]
    wm = window_metrics(labels, flat, positive)
    sm = segment_metrics(gt, scores, positive, ctx.window_s)
    cost = res["cost"]
    vlm_share = min(1.0, sum(st["frac"] for st in cost["stages"].values() if is_vlm(ctx, st["model"])))
    out = {"id": pipeline.id, "pipeline": pipeline.to_dict(), "metrics": wm, "segments": sm, "cost": cost,
           "stats": res["stats"], "sec_per_window": cost["sec_per_window"],
           "gpu_sec_per_video_min": cost["gpu_sec_per_video_min"], "vlm_share": vlm_share, "n": wm.get("n", 0)}
    if keep_scores:
        out["scores"] = scores
    return out


def upsert_scores(ctx, result: dict, source: str) -> None:
    """model_scores rows under the pipeline id, and under the model id for single-model pipelines."""
    vals = {k: result["metrics"].get(k) for k in ("ap", "auc", "f1")}
    vals["seg_f1"] = result["segments"].get("seg_f1")
    vals["gpu_sec_per_video_min"] = result.get("gpu_sec_per_video_min")
    p = Pipeline.from_dict(result["pipeline"])
    keys = [result["id"]] + ([p.main_stage.model] if len(p.stages) == 1 else [])
    for key in keys:
        for metric in SCORE_KEYS:
            if vals.get(metric) is not None:
                ctx.store.upsert_model_score(ctx.concept, key, metric, float(vals[metric]), int(result["n"]), source)


def run_order(ctx, candidates: list[Pipeline]) -> list[Pipeline]:
    """Non-VLM candidates first, then per VLM (first-seen order): plain, crops, cascades (cache reuse)."""
    small, groups = [], {}
    for c in candidates:
        vlm = next((s.model for s in [c.classifier, *c.stages] if is_vlm(ctx, s.model)), None)
        (small if vlm is None else groups.setdefault(vlm, [])).append(c)
    out = list(small)
    for cs in groups.values():
        out += sorted(cs, key=lambda c: (c.prefilter is not None, c.crops is not None))
    return out


def precompute_small(ctx, ex: Executor, candidates: list[Pipeline], vids: list[str]) -> None:
    """Every non-VLM stage over all windows (and the detector's crop clips) before any VLM is needed."""
    jobs: dict[str, object] = {}
    for c in candidates:
        for s in c.stages:
            if not is_vlm(ctx, s.model):
                jobs.setdefault(ex.stage_key(s), s)
    for _, s in sorted(jobs.items(), key=lambda kv: kv[1].model):
        log.info("bake-off: %s %s on %d videos", s.model, s.task, len(vids))
        outs = {}
        for v in vids:
            ctx.check_stop()
            out = ex.stage_outputs(s, v)
            if s.role == "crops":
                outs[v] = out
        if s.role == "crops":
            ex.build_crops(s, vids, outs)


def student_models(ctx, candidates: list[Pipeline]) -> list[str]:
    return [m for m in dict.fromkeys(s.model for c in candidates for s in c.stages) if is_concept_student(ctx, m)]


def override_students(ctx, ex: Executor, candidates: list[Pipeline], vids: list[str]) -> tuple[dict, dict]:
    """Serve out-of-fold scores (crossfit) for every concept student among the candidates' stages on these seed
    videos, in place of the student's own in-sample outputs. Returns ({model: crossfit info}, {model: why it
    has no out-of-fold scores}); the caller drops candidates of the second kind and clears the overrides."""
    info, missing = {}, {}
    for m in student_models(ctx, candidates):
        ctx.check_stop()
        try:
            res = crossfit(ctx, ctx.registry[m], vids, manage_models=ex.manage_models)
        except NoTrainingManifest as e:
            missing[m] = str(e)
            log.warning("bake-off: dropping candidates of %s: %s", m, e)
            continue
        ex.override_scores(m, res["scores"])
        info[m] = {k: v for k, v in res.items() if k != "scores"}
        log.info("bake-off: %s scored out-of-fold (%d channel folds of %s)", m, res["k"], res["dataset_id"])
    return info, missing


def select(results: list[dict], tie_eps: float) -> dict:
    """Best value; among results within tie_eps of it the cheapest (then higher value, then list order)."""
    scored = [r for r in results if r.get("value") is not None]
    if not scored:
        raise ValueError("no candidate produced the target metric")
    best = max(r["value"] for r in scored)
    tied = [r for r in scored if r["value"] >= best - tie_eps - 1e-12]
    return min(tied, key=lambda r: (r["sec_per_window"], -r["value"]))


# ---- report ------------------------------------------------------------------------------------------------------
def _json_default(o):
    return o.item() if hasattr(o, "item") else str(o)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)


def fmt(x, pct: bool = False) -> str:
    if x is None:
        return "-"
    return f"{100 * x:.0f}%" if pct else f"{x:.3f}"


def bakeoff_markdown(rep: dict) -> str:
    lines = [f"# Bake-off {rep['run_id']} ({rep['concept']})", "",
             f"{rep['n_videos']} seed videos, {rep['n_windows']} GT windows ({rep['n_pos']} positive). Target "
             f"{rep['metric']} >= {rep['floor']:g}; candidates within {rep['tie_eps']:g} of the best go to the "
             "cheapest.",
             "", "| candidate | AP | AUC | F1 | seg F1 | VLM share of windows | GPU s per video-minute | chosen |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rep["candidates"]:
        m = r["metrics"]
        lines.append(f"| {r['id']} | {fmt(m.get('ap'))} | {fmt(m.get('auc'))} | {fmt(m.get('f1'))} | "
                     f"{fmt(r['segments'].get('seg_f1'))} | {fmt(r['vlm_share'], pct=True)} | "
                     f"{r['gpu_sec_per_video_min']:.2f} | {'yes' if r['chosen'] else ''} |")
    lines += ["", f"Chosen: **{rep['chosen']}** ({rep['metric']} {fmt(rep['chosen_value'])}; floor {rep['floor']:g} "
                  f"{'met' if rep['meets_floor'] else 'NOT met'})."]
    cascades = [r for r in rep["candidates"] if r.get("thr") is not None]
    if cascades:
        lines += ["", "Prefilter thresholds:"]
        lines += [f"- {r['id']}: thr {r['thr']:.4g}, classifier sees {fmt(r['stats']['classified_frac'], pct=True)} "
                  "of windows" for r in cascades]
    for m, o in (rep.get("oof") or {}).items():
        lines += ["", f"Student {m} is scored out-of-fold: its head re-fitted on {o['k']} channel folds of "
                      f"{o['dataset_id']}, each seed video scored by a head that never saw its channel."]
    for cid, why in (rep.get("dropped") or {}).items():
        lines += ["", f"Dropped {cid}: {why}."]
    if rep.get("non_seed_videos"):
        lines += ["", f"WARNING: allow_non_seed: {len(rep['non_seed_videos'])} non-seed video(s) were fitted on: "
                      + ", ".join(rep["non_seed_videos"][:10]) + (" ..." if len(rep["non_seed_videos"]) > 10 else "")]
    lines += ["", "F1 uses Platt calibration fitted on these same seed videos (in-sample), as are the prefilter "
                  "thresholds; the benchmark on the frozen test split gives the honest numbers."]
    return "\n".join(lines) + "\n"


# ---- entry points ---------------------------------------------------------------------------------------------------
def run_bakeoff(ctx, video_ids=None, candidates=None, planner: str = "deterministic", tie_eps: float = 0.005,
                executor: Executor | None = None, allow_non_seed: bool = False, mode: str | None = None) -> dict:
    """Choose the starting pipeline in the selection mode (`mode`, default spec.selection.mode; orchestrator.selection):
    few_shot measures the candidates on seed GT (below), zero_shot picks one from priors without GT, auto takes
    few_shot when the seed split has enough GT. The report carries "mode" and "selection" (also state selection and
    selection_mode)."""
    from autolabel.orchestrator.selection import decision, run_zero_shot

    if planner not in PLANNERS:
        raise ValueError(f"planner must be one of {PLANNERS}, got {planner!r}")
    requested, _ = _seed_guard(ctx, video_ids, allow_non_seed)
    choice = decision(ctx, requested, mode)
    if choice["mode"] == "zero_shot":
        return run_zero_shot(ctx, choice, candidates, planner, executor)
    report = _run_few_shot(ctx, video_ids, candidates, planner, tie_eps, executor, allow_non_seed)
    selection = {**choice, "pipeline": report["chosen"], "calibrated": True}
    report.update(mode="few_shot", selection=selection, reason=choice["reason"])
    write_json(Path(report["paths"]["json"]), report)
    ctx.store.set_state(ctx.concept, "selection", selection)
    ctx.store.set_state(ctx.concept, "selection_mode", "few_shot")
    return report


def _run_few_shot(ctx, video_ids=None, candidates=None, planner: str = "deterministic", tie_eps: float = 0.005,
                  executor: Executor | None = None, allow_non_seed: bool = False) -> dict:
    """Measure candidates on seed GT, choose, persist (current_pipeline, model_scores, reports); returns the report.

    executor: reuse one (e.g. Executor(ctx, manage_models=False) when containers are managed elsewhere).
    allow_non_seed: let video_ids include pool / unsplit videos (calibration and thresholds are fitted on them;
    recorded in the run params and the report). Refused by default since pool GT is hidden; test-split videos are
    refused always (frozen)."""
    spec, store, concept = ctx.spec, ctx.store, ctx.concept
    if planner not in PLANNERS:
        raise ValueError(f"planner must be one of {PLANNERS}, got {planner!r}")
    if spec.label_type in BOX_LABEL_TYPES:
        return run_box_bakeoff(ctx, video_ids, candidates, planner, tie_eps, executor, allow_non_seed)
    requested, non_seed = _seed_guard(ctx, video_ids, allow_non_seed)
    ex = executor or Executor(ctx)
    vids = gt_video_ids(ctx, requested)
    if not vids:
        raise ValueError(f"no GT videos among the {len(requested)} "
                         f"{'given' if video_ids is not None else 'seed-split'} videos of {concept}: "
                         "import GT and assign splits (datasets.splits.assign_splits) first, or start without GT in "
                         "zero_shot mode (selection.mode: zero_shot, `autolabel bakeoff --mode zero_shot`)")
    cands = [Pipeline.from_dict(c) if isinstance(c, dict) else copy.deepcopy(c)
             for c in (candidates if candidates is not None else enumerate_candidates(ctx))]
    if planner == "llm":
        cands = llm_shortlist(ctx, cands, manage_models=ex.manage_models, tie_eps=tie_eps)
    if not cands:
        raise ValueError("no candidate pipelines to measure")
    ids = [c.id for c in cands]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate candidate ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    used_non_seed = [v for v in vids if v in set(non_seed)] if non_seed else []
    run_id = store.new_run(concept, "bakeoff", None, {"videos": vids, "candidates": ids, "planner": planner,
                                                      "tie_eps": tie_eps, "allow_non_seed": bool(allow_non_seed),
                                                      "non_seed_videos": used_non_seed})
    try:
        return _bakeoff(ctx, ex, run_id, vids, cands, tie_eps, planner, used_non_seed)
    except BaseException as e:
        store.finish_run(run_id, "failed", {"error": f"{type(e).__name__}: {e}"})
        raise
    finally:   # out-of-fold scores are for these seed videos and this bake-off only
        for m in student_models(ctx, cands):
            ex.override_scores(m, None)


def _bakeoff(ctx, ex: Executor, run_id: str, vids: list[str], cands: list[Pipeline], tie_eps: float,
             planner: str, non_seed: list[str] | None = None) -> dict:
    spec, store, concept = ctx.spec, ctx.store, ctx.concept
    metric = spec.target.metric
    ex.prepare(vids)
    gt = gt_labels(ctx, vids)
    pos, neg = label_counts(ctx, gt)
    if not pos or not neg:
        raise ValueError(f"bake-off needs GT positive and negative windows; got {pos} positive and {neg} negative "
                         f"over {len(gt)} videos (without both, start in zero_shot mode)")
    vids = list(gt)
    oof, no_oof = override_students(ctx, ex, cands, vids)
    dropped = {c.id: no_oof[m] for c in cands for m in c.models() if m in no_oof}
    cands = [c for c in cands if c.id not in dropped]
    if not cands:
        raise ValueError(f"no candidate pipelines left to measure: {'; '.join(sorted(set(no_oof.values())))}")
    precompute_small(ctx, ex, cands, vids)

    results, unfit = {}, {}   # unfit: model -> why it could not start (GPU1 shared with other services)
    for c in run_order(ctx, cands):
        ctx.check_stop()
        blocked = next((m for m in c.models() if m in unfit), None)
        if blocked:
            dropped[c.id] = unfit[blocked]
            continue
        try:
            thr = calibrate_prefilter(ctx, ex, c, gt, force=True)
            r = evaluate_pipeline(ctx, ex, c, gt, kind="bakeoff", fit=True)
        except ResourceError as e:   # one model that does not fit must not abort the whole bake-off
            m = next((m for m in c.models() if m in str(e)), c.main_stage.model)
            unfit[m] = dropped[c.id] = f"{m} could not start: {e}"
            log.warning("bake-off: skipping %s (%s does not fit on the GPU now)", c.id, m)
            continue
        r.update(value=r["metrics"].get(metric), thr=thr)
        results[c.id] = r
        log.info("bake-off %s: %s=%s, %.2f GPU s per video-minute", c.id, metric, fmt(r["value"]),
                 r["gpu_sec_per_video_min"])
    ordered = [results[c.id] for c in cands if c.id in results]
    chosen = select(ordered, tie_eps)
    meets = chosen["value"] >= spec.target.floor
    for r in ordered:
        r["chosen"] = r["id"] == chosen["id"]

    reports = ctx.paths.reports
    json_path, md_path = reports / f"{run_id}.json", reports / f"{run_id}.md"   # run ids start with "bakeoff-"
    report = {"run_id": run_id, "kind": "bakeoff", "concept": concept, "planner": planner, "videos": vids,
              "n_videos": len(vids), "n_windows": pos + neg, "n_pos": pos, "n_neg": neg, "metric": metric,
              "floor": spec.target.floor, "tie_eps": tie_eps, "candidates": ordered, "chosen": chosen["id"],
              "chosen_value": chosen["value"], "meets_floor": bool(meets), "chosen_pipeline": chosen["pipeline"],
              "oof": oof, "dropped": dropped, "non_seed_videos": list(non_seed or []),
              "paths": {"json": str(json_path), "md": str(md_path)}}
    write_json(json_path, report)
    md_path.write_text(bakeoff_markdown(report))

    for r in ordered:
        upsert_scores(ctx, r, "bakeoff")
    store.set_state(concept, "current_pipeline", chosen["pipeline"])
    store.set_state(concept, "bakeoff_report", str(json_path))
    summary = {"chosen": chosen["id"], "metric": metric, "value": chosen["value"], "meets_floor": bool(meets),
               "gpu_sec_per_video_min": chosen["gpu_sec_per_video_min"], "n_videos": len(vids),
               "n_windows": pos + neg, "report": str(json_path),
               "candidates": {r["id"]: r["value"] for r in ordered}}
    store.finish_run(run_id, "done", summary)
    store.log(concept, "bakeoff", {"run_id": run_id, **{k: summary[k] for k in ("chosen", "metric", "value",
                                                                                  "meets_floor", "report")}})
    if not meets:
        log.warning("bake-off: best pipeline %s has %s %.3f < floor %.3f", chosen["id"], metric, chosen["value"],
                    spec.target.floor)
    return report


# ---- box / mask concepts ------------------------------------------------------------------------------------------
def _seed_guard(ctx, video_ids, allow_non_seed: bool) -> tuple[list[str], list[str]]:
    """(requested videos, the non-seed ones). Test-split videos are refused always, allow_non_seed or not: the
    test split is frozen GT for the honest benchmark, and a bake-off fits calibration, thresholds and the choice on
    its videos. Other non-seed videos (pool, unsplit) only with allow_non_seed=True (recorded in the run)."""
    store, concept = ctx.store, ctx.concept
    requested = list(dict.fromkeys(video_ids)) if video_ids is not None else store.split_videos(concept, "seed")
    splits = store.splits(concept)
    test = [v for v in requested if splits.get(v) == "test"]
    if test:
        raise ValueError(f"bake-off never runs on the frozen test split ({len(test)} test video(s): "
                         + ", ".join(test[:10]) + (" ..." if len(test) > 10 else "")
                         + "); allow_non_seed does not override this: measure test videos with the benchmark")
    non_seed = [v for v in requested if splits.get(v) != "seed"]
    if non_seed and not allow_non_seed:
        raise ValueError(f"bake-off fits calibration, thresholds and the choice on its videos, so it runs on seed "
                         f"videos only; {len(non_seed)} given video(s) are not in the seed split: "
                         + ", ".join(f"{v} ({splits.get(v) or 'no split'})" for v in non_seed[:10])
                         + (" ..." if len(non_seed) > 10 else "")
                         + ". Pool GT is hidden; pass allow_non_seed=True to override (recorded in the run; the "
                           "test split is refused regardless).")
    return requested, non_seed


def select_box(rows: list[dict], tie_eps: float) -> dict:
    """Best primary metric (AP50 / mask AP50); among rows within tie_eps of it the cheapest per frame."""
    scored = [r for r in rows if r.get("primary") is not None]
    if not scored:
        raise ValueError("no box candidate produced a metric: " + "; ".join(
            f"{r['id']}: {(r.get('metrics') or {}).get('error', 'no metric')}" for r in rows[:5]))
    best = max(r["primary"] for r in scored)
    tied = [r for r in scored if r["primary"] >= best - tie_eps - 1e-12]
    return min(tied, key=lambda r: (r.get("s_per_frame") if r.get("s_per_frame") is not None else float("inf"),
                                    r.get("cost_s") or 0.0, -r["primary"]))


def box_bakeoff_markdown(rep: dict) -> str:
    lines = [f"# Bake-off {rep['run_id']} ({rep['concept']}, {rep['label_type']})", "",
             f"{rep['n_videos']} seed videos, {rep['n_frames']} GT frames with {rep['n_gt']} GT boxes. Primary metric "
             f"{rep['primary']} (target {rep['metric']} >= {rep['floor']:g}); candidates within {rep['tie_eps']:g} of "
             "the best go to the cheapest per frame.", "",
             "| candidate | AP50 | AP50:95 | mask AP50 | mean IoU | recall | precision | score thr | GPU s / frame "
             "| chosen |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["candidates"]:
        m = r.get("metrics") or {}
        spf = r.get("s_per_frame")
        lines.append(f"| {r['id']} | {fmt(m.get('ap50'))} | {fmt(m.get('ap50_95'))} | {fmt(m.get('mask_ap50'))} | "
                     f"{fmt(m.get('mean_iou'))} | {fmt(m.get('recall'))} | {fmt(m.get('precision'))} | "
                     f"{fmt(m.get('score_thr'))} | {'-' if spf is None else f'{spf:.3f}'} | "
                     f"{'yes' if r.get('chosen') else ''} |")
    for r in rep["candidates"]:
        if (r.get("metrics") or {}).get("error"):
            lines += ["", f"Failed {r['id']}: {r['metrics']['error']}."]
    lines += ["", f"Chosen: **{rep['chosen']}** ({rep['primary']} {fmt(rep['chosen_value'])}; floor "
                  f"{rep['floor']:g} {'met' if rep['meets_floor'] else 'NOT met'}).",
              "", "The operating score threshold (best F1) is fitted on these same seed frames (in-sample)."]
    if rep.get("non_seed_videos"):
        lines += ["", f"WARNING: allow_non_seed: {len(rep['non_seed_videos'])} non-seed video(s) were used."]
    return "\n".join(lines) + "\n"


def run_box_bakeoff(ctx, video_ids=None, candidates=None, planner: str = "deterministic", tie_eps: float = 0.005,
                    executor=None, allow_non_seed: bool = False) -> dict:
    """bbox_track / mask: boxes.rank.evaluate_candidates on the seed videos' box GT; the best primary metric
    (AP50, mask AP50 for mask) wins, ties within tie_eps go to the lowest measured GPU seconds per frame. Same
    report files (reports/<run>.json + .md), state (current_pipeline, bakeoff_report) and model_scores rows
    (source "bakeoff"; the primary metric is also written under spec.target.metric so the planner prior and the
    ranker read one number) as the window bake-off."""
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.boxes.rank import evaluate_candidates
    from autolabel.orchestrator.planner import enumerate_candidates, llm_shortlist

    spec, store, concept = ctx.spec, ctx.store, ctx.concept
    requested, non_seed = _seed_guard(ctx, video_ids, allow_non_seed)
    covered = set(boxgt.gt_videos(ctx))
    vids = [v for v in requested if v in covered]
    if not vids:
        raise ValueError(f"no box GT on the {len(requested)} {'given' if video_ids is not None else 'seed-split'} "
                         f"videos of {concept}: import some with `autolabel boxes gt-import FILE` and assign splits, "
                         "or start without GT in zero_shot mode (`autolabel bakeoff --mode zero_shot`)")
    ex = executor if isinstance(executor, BoxExecutor) else BoxExecutor(
        ctx, manage_models=bool(getattr(executor, "manage_models", True)))
    cands = [Pipeline.from_dict(c) if isinstance(c, dict) else copy.deepcopy(c)
             for c in (candidates if candidates is not None else enumerate_candidates(ctx))]
    if planner == "llm":
        cands = llm_shortlist(ctx, cands, manage_models=ex.manage_models, tie_eps=tie_eps)
    if not cands:
        raise ValueError("no candidate pipelines to measure")
    ids = [c.id for c in cands]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate candidate ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    used_non_seed = [v for v in vids if v in set(non_seed)]
    run_id = store.new_run(concept, "bakeoff", None, {"videos": vids, "candidates": ids, "planner": planner,
                                                      "tie_eps": tie_eps, "allow_non_seed": bool(allow_non_seed),
                                                      "non_seed_videos": used_non_seed, "label_type": spec.label_type})
    try:
        rows = evaluate_candidates(ctx, cands, video_ids=vids, executor=ex)
        chosen = select_box(rows, tie_eps)
    except BaseException as e:
        store.finish_run(run_id, "failed", {"error": f"{type(e).__name__}: {e}"})
        raise
    primary_name = "mask_ap50" if spec.label_type == "mask" else "ap50"
    by_id = {r["id"]: r for r in rows}
    ordered = []
    for c in cands:   # candidate order, like the window bake-off report
        r = by_id[c.id]
        ordered.append({"id": r["id"], "pipeline": r["pipeline"].to_dict(), "value": r["primary"],
                        "primary": r["primary"], "metrics": r["metrics"], "cost_s": r["cost_s"],
                        "s_per_frame": r["s_per_frame"], "n_frames": r["n_frames"], "chosen": r["id"] == chosen["id"]})
    first = next((r["metrics"] for r in rows if "n_gt" in (r.get("metrics") or {})), {})
    meets = chosen["primary"] >= spec.target.floor
    reports = ctx.paths.reports
    json_path, md_path = reports / f"{run_id}.json", reports / f"{run_id}.md"
    report = {"run_id": run_id, "kind": "bakeoff", "concept": concept, "label_type": spec.label_type,
              "planner": planner, "videos": vids, "n_videos": len(vids), "n_frames": first.get("n_frames", 0),
              "n_gt": first.get("n_gt", 0), "metric": spec.target.metric, "primary": primary_name,
              "floor": spec.target.floor, "tie_eps": tie_eps, "candidates": ordered, "chosen": chosen["id"],
              "chosen_value": chosen["primary"], "meets_floor": bool(meets),
              "chosen_pipeline": chosen["pipeline"].to_dict(), "non_seed_videos": used_non_seed,
              "paths": {"json": str(json_path), "md": str(md_path)}}
    write_json(json_path, report)
    md_path.write_text(box_bakeoff_markdown(report))
    for r in ordered:
        m = r["metrics"] or {}
        n = int(m.get("n_gt") or 0)
        if r["primary"] is not None:
            store.upsert_model_score(concept, r["id"], spec.target.metric, float(r["primary"]), n, "bakeoff")
        for k in BOX_SCORE_KEYS:
            if isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool):
                store.upsert_model_score(concept, r["id"], k, float(m[k]), n, "bakeoff")
        if r["s_per_frame"] is not None:
            store.upsert_model_score(concept, r["id"], "gpu_sec_per_frame", float(r["s_per_frame"]), n, "bakeoff")
    store.set_state(concept, "current_pipeline", report["chosen_pipeline"])
    store.set_state(concept, "bakeoff_report", str(json_path))
    summary = {"chosen": chosen["id"], "metric": primary_name, "value": chosen["primary"], "meets_floor": bool(meets),
               "s_per_frame": chosen["s_per_frame"], "n_videos": len(vids), "report": str(json_path),
               "candidates": {r["id"]: r["value"] for r in ordered}}
    store.finish_run(run_id, "done", summary)
    store.log(concept, "bakeoff", {"run_id": run_id, **{k: summary[k] for k in ("chosen", "metric", "value",
                                                                                  "meets_floor", "report")}})
    if not meets:
        log.warning("bake-off: best box pipeline %s has %s %.3f < floor %.3f", chosen["id"], primary_name,
                    chosen["primary"], spec.target.floor)
    return report


def current_pipeline(ctx) -> Pipeline | None:
    """The pipeline the last bake-off chose (with its calibration and prefilter threshold)."""
    d = ctx.store.get_state(ctx.concept, "current_pipeline")
    return Pipeline.from_dict(d) if d else None
