"""Ranker: re-rank the model library from recent reviewer feedback and switch the labelling pipeline when another
candidate has become clearly better.

Why: the bake-off picks the first pipeline on a few seed GT videos. After that, the reviewers' verdicts on the
pool are the freshest and most relevant GT there is (the pool is what gets labelled, prompts change with the
feedback notes, new library models arrive), so they decide which model labels next. The engine never trains a
model: it only chooses among the library's pipelines.

One rerank (after the feedback step of a round, on that round's label run):

1. Reviewed windows: the consolidated per-window verdicts the feedback loop uses
   (feedback.loop.consolidated_windows: majority over reviewers, test split dropped, inverse-sampling weight per
   window from the QC route stats).
2. Shadow scoring: the current pipeline and every candidate (the last bake-off's fitted pipelines, plus
   planner.enumerate_candidates for models it did not measure) score ONLY the reviewed windows. Executor stage
   outputs are cached, so the current pipeline and anything measured before costs nothing; new model work is
   limited by a GPU budget (ranking.max_new_windows, ranking.max_gpu_s), cheapest candidates first; a VLM window
   the executor would re-ask (answered with another per-window memory prompt, or any window while the feedback
   memory can add examples) counts as new work. Every round is scored with the prompt notes ITS label run was
   answered with (run params / state "label_prompt:<run_id>"), not the notes the feedback step has just added from
   the same windows' false positives, which would tune the prompt in-sample. Windows of
   earlier rounds that are still in the decay horizon are backfilled for candidates that missed them, inside the
   same budget. Per-window scores are kept in state "ranking_shadow:<run_id>".
3. Recency-weighted metric per (concept, pipeline): every reviewed window of the pooled rounds counts with
   weight = inverse-sampling weight x decay, decay = 0.5 ** (rounds_ago / half_life_rounds) x
   0.5 ** (days_ago / half_life_days). The metric is spec.target.metric (AP by default; AUC, F1 at 0.5) on the
   pipeline's final scores, recomputed from the stored raw scores with the pipeline's CURRENT calibration so every
   pooled round is on one scale; support = decayed window count (plus decayed positives / negatives).
   Written to model_scores (source "feedback_ranked"), which the planner's prior trusts first.
4. Decision: the top-ranked candidate with enough support replaces current_pipeline only if, on the windows both
   scored, its metric beats the current one by >= ranking.margin AND the lower confidence bound of the
   difference (video-cluster bootstrap, ranking.confidence one-sided) is > 0. Otherwise the current pipeline
   stays. Every decision, with its reasons, goes to the event log ("rerank") and state "ranking_history".
5. Calibration of a new pipeline: Platt fitted on the pooled reviewed windows when there are at least
   ranking.calib_min_per_class of each class, else the bake-off calibration it came with.

The initial choice comes from the selection step (few-shot bake-off on seed GT, or a zero-shot pick from priors
with calibration None); reranking takes over after the first review round. It never switches to a pipeline whose
scores are dual-encoder logits while that pipeline cannot be calibrated (fewer than calib_min_per_class
reviewed windows per class): uncalibrated logits would not match the probability scale of the QC band. A kept
uncalibrated pipeline stays uncalibrated: the feedback step's QC thresholds are fitted on its raw scores, and a
calibration changed under them would shift every window across the band.

Concept students (trained on reviewed pool windows) are excluded from the shadow candidates unless
ranking.include_students is set: their scores on reviewed windows can be in-sample.

Other label types: SHADOW_SCORERS maps a label type to fn(ctx, executor, pipeline, {video: [ids]}). For
temporal_segment the ids are windows and the result is {(video, window_id): (final score, raw score, reached
classifier)}. For bbox_track / mask (shadow_score_boxes) the ids are reviewed keyframes and the result is the
pipeline's boxes {(video, frame): [box]}: rerank() then hands over to rerank_boxes, which reads the box verdicts
(autolabel.boxes.review: accept / reject / correct / missed of the label run's exported boxes) instead of window
verdicts, scores each candidate with boxes.review.verdict_scores (AP50 on reviewed boxes, the same scoring as
boxes.rank.rank_on_reviews), pools the review rounds of the decay horizon (the newest review of a frame wins; the
verdict metric is unweighted, decay only decides which rounds are pooled) and applies the same switch rule (top
eligible candidate, gain >= margin, video-bootstrap lower bound > 0). The verdicts only cover the boxes the
current pipeline exported, so a candidate's boxes matching no verdict are unknown and left out of its AP50: a box
switch also needs the candidate's unknown share within ranking.max_unknown_gap of the current one's, and the lower
bound counts every unknown box of the candidate as a false positive.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Callable

import numpy as np

from autolabel.orchestrator.pipeline import Pipeline
from autolabel.store import now

log = logging.getLogger(__name__)

SCORE_SOURCE = "feedback_ranked"
HISTORY_KEY = "ranking_history"
SHADOW_PREFIX = "ranking_shadow:"
EVENT = "rerank"

DEFAULTS = {
    "enabled": True,
    "half_life_rounds": 3.0,      # decay over review rounds (None/0 disables)
    "half_life_days": 14.0,       # decay over wall-clock time (None/0 disables)
    "max_rounds": 20,             # review rounds pooled at most
    "min_decay": 0.01,            # rounds whose decay falls below this are not pooled
    "margin": 0.02,               # metric gain over the current pipeline needed to switch
    "min_support": 30.0,          # decayed reviewed windows a candidate needs
    "min_pos": 5.0,               # decayed positive windows
    "min_neg": 5.0,               # decayed negative windows
    "min_videos": 3,              # videos (bootstrap clusters) in the paired comparison
    "confidence": 0.9,            # one-sided: the lower bound of the paired gain must be > 0
    "bootstrap": 200,
    "seed": 0,
    "use_weights": True,          # inverse-sampling weights from the QC route (population estimate)
    "max_new_windows": 2000,      # GPU budget per rerank: new model calls (windows x stages)
    "max_gpu_s": 900.0,           # GPU budget per rerank: estimated model seconds (measured stage costs)
    "backfill": True,             # score older pooled rounds for candidates that missed them (same budget)
    "calib_min_per_class": 10,    # reviewed windows of each class to refit Platt for a new pipeline
    "include_students": False,
    "manage_models": True,
    "history_keep": 50,
    "max_unknown_gap": 0.1,       # boxes: a candidate's share of unreviewed (unknown) boxes may exceed the current
                                  # pipeline's by at most this much (its unknowns can hide false positives)
}


def ranking_config(ctx, **overrides) -> dict:
    """DEFAULTS < runtime.yaml `ranking:` < keyword overrides (None values ignored)."""
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in ((ctx.cfg or {}).get("ranking") or {}).items()})
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


# ---- metrics ---------------------------------------------------------------------------------------------------
def weighted_metric(y, s, w, metric: str) -> float | None:
    """spec.target.metric on weighted windows: ap / auc (both classes needed, else None) or f1 at 0.5."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    keep = w > 0
    y, s, w = y[keep], s[keep], w[keep]
    if not len(y):
        return None
    if metric == "f1":
        pred = s >= 0.5
        tp, fp, fn = w[pred & y].sum(), w[pred & ~y].sum(), w[~pred & y].sum()
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        return float(2 * p * r / max(p + r, 1e-12)) if y.any() else None
    if y.all() or not y.any():
        return None
    if metric == "auc":
        return float(roc_auc_score(y, s, sample_weight=w))
    return float(average_precision_score(y, s, sample_weight=w))


def decay_factor(rounds_ago: float, days_ago: float, half_life_rounds, half_life_days) -> float:
    d = 1.0
    if half_life_rounds:
        d *= 0.5 ** (max(0.0, rounds_ago) / float(half_life_rounds))
    if half_life_days:
        d *= 0.5 ** (max(0.0, days_ago) / float(half_life_days))
    return d


# ---- shadow scoring ------------------------------------------------------------------------------------------------
def shadow_score_temporal(ctx, ex, p: Pipeline, by_vid: dict[str, list[int]]) -> dict[tuple, tuple]:
    """Run pipeline `p` on exactly these windows (stage-major, cached like Executor.run): prefilter on every
    window, detector + crop clips on the windows it lets through, classifier on those. Returns
    {(video, window_id): (final score, raw classifier score, reached classifier)}; final scores follow
    Executor.final_score with failures counted as uncertain (UNSCORED_EVAL), as in evaluations."""
    from autolabel.orchestrator.executor import UNSCORED_EVAL, final_score

    pre, crops, clf = p.prefilter, p.crops, p.classifier
    thr = pre.params.get("thr") if pre else None
    reached: dict[str, list[int]] = {}
    pre_scores: dict[tuple, float | None] = {}   # for a fused calibration
    for v, ids in by_vid.items():
        ctx.check_stop()
        if pre is None:
            reached[v] = list(ids)
            continue
        out = ex.stage_outputs(pre, v, ids)
        pre_scores.update({(v, int(i)): out[i].get("score") for i in ids if i in out})
        reached[v] = [i for i in ids if thr is None
                      or (out[i].get("score") is not None and out[i]["score"] >= float(thr))]
    variant = "clips"
    if crops is not None:
        det = {}
        for v in by_vid:
            ctx.check_stop()
            if reached[v]:
                det[v] = ex.stage_outputs(crops, v, reached[v])
        if det:
            ex.build_crops(crops, list(det), det)
        variant = f"crops:{crops.model}:{ex.stage_key(crops)}"
    res = {}
    for v, ids in by_vid.items():
        ctx.check_stop()
        ok = set(reached[v])
        out = {}
        if ok:
            cd, fb = (ctx.crops_dir(crops.model, v), ctx.clips_dir(v)) if crops is not None else (None, None)
            out = ex.stage_outputs(clf, v, sorted(ok), clips_dir=cd, fallback_clips_dir=fb, variant=variant)
        for i in ids:
            raw = out[i].get("score") if i in ok and i in out else None
            res[(v, int(i))] = (final_score(raw, i in ok, p.calibration, unscored=UNSCORED_EVAL,
                                            pre=pre_scores.get((v, int(i)))), raw, i in ok)
    return res


def shadow_score_boxes(ctx, ex, p: Pipeline, by_vid: dict[str, list[int]]) -> dict[tuple, list]:
    """Box / mask pipeline `p` on exactly these keyframes (BoxExecutor, cached per stage): {(video, frame): [box]},
    scored by rerank_boxes with boxes.review.verdict_scores."""
    from autolabel.boxes.executor import frame_preds

    return frame_preds(ex.run(p, sorted(by_vid), {v: list(ids) for v, ids in by_vid.items()}))


BOX_LABEL_TYPES = ("bbox_track", "mask")
# label_type -> fn(ctx, executor, pipeline, {video: [ids]}): windows -> (final, raw, reached) for temporal_segment;
# keyframes -> [box] for bbox_track / mask (see the module docstring)
SHADOW_SCORERS: dict[str, Callable] = {"temporal_segment": shadow_score_temporal,
                                       "bbox_track": shadow_score_boxes, "mask": shadow_score_boxes}


def _uncached(ex, stage, vid: str, ids: list[int], variant: str = "clips", want_prompt=None) -> int:
    """How many of these windows the stage has no usable cached output for (upper bound if the cache is
    unreadable). want_prompt: None for a non-VLM stage; for a VLM classifier, "all" when the feedback memory may give
    windows a per-window prompt now (its hashes cannot be known without embedding the windows: every window counts),
    else "base" (a cached window answered with a per-window prompt is re-asked with the base prompt)."""
    if want_prompt == "all":
        return len(ids)
    try:
        have = ex._load(ex._cache_path(ex.stage_key(stage, variant), vid))["windows"]
    except Exception:   # an executor without this cache layout: assume nothing is cached
        return len(ids)
    n = 0
    for i in ids:
        d = have.get(str(int(i)))
        if d is None or (want_prompt == "base" and isinstance(d, dict) and d.get("prompt_hash") is not None):
            n += 1
    return n


def _memory_prompts(ctx, stage, vids) -> dict[str, str] | None:
    """Per video, how Executor.window_prompts would prompt a VLM classifier stage now: "base" (memory off, or no
    usable memory item for that video) or "all" (examples may be retrieved: every window may be re-asked).
    None when the stage is not a VLM classifier."""
    from autolabel.orchestrator.executor import is_vlm

    if stage.task != "classify_windows" or not is_vlm(ctx, stage.model):
        return None
    try:
        from autolabel.memory.fewshot import FewShot, memory_config

        cfg = memory_config(ctx, stage.params)
        if not cfg.enabled or int(cfg.k) <= 0:
            return {v: "base" for v in vids}
        fs = FewShot(ctx)
        try:   # every item, with or without a vector yet: the scorer's own sync may embed it first
            items = fs.mem.items(ctx.concept)
        finally:
            fs.close()
        test = set(ctx.store.split_videos(ctx.concept, "test"))
        srcs = {it.video_id for it in items if it.video_id not in test}
        return {v: "all" if srcs - {v} else "base" for v in vids}
    except Exception as e:  # noqa: BLE001 - unknown memory state: assume every window is re-asked
        log.debug("ranker: memory state unknown for %s (%s); counting every window", stage.model, e)
        return {v: "all" for v in vids}


def estimate_cost(ctx, ex, p: Pipeline, by_vid: dict[str, list[int]]) -> dict:
    """Upper bound of new model work to shadow-score `p` on these windows: every stage on every window (a cascade
    classifier may see fewer). {"windows": new stage-window calls, "gpu_s": estimated seconds, "unknown_cost":
    stages with no measured cost}."""
    n = 0
    gpu = 0.0
    unknown = []
    variant = "clips"
    if p.crops is not None:
        try:
            variant = f"crops:{p.crops.model}:{ex.stage_key(p.crops)}"
        except Exception:
            variant = "crops"
    for st in p.stages:
        v = variant if st.role == "classifier" else "clips"
        mem = _memory_prompts(ctx, st, list(by_vid))
        k = sum(_uncached(ex, st, vid, ids, v, None if mem is None else mem.get(vid, "all"))
                for vid, ids in by_vid.items())
        if not k:
            continue
        n += k
        try:
            c = float(ex.stage_cost(st, v))
        except Exception:
            c = 0.0
        if c <= 0:
            unknown.append(st.model)
        gpu += c * k
    return {"windows": int(n), "gpu_s": float(gpu), "unknown_cost": unknown}


# ---- candidates ------------------------------------------------------------------------------------------------------
def _bakeoff_pipelines(ctx) -> dict[str, Pipeline]:
    """Fitted pipelines (calibration, prefilter thr) of the last bake-off report, by id."""
    path = ctx.store.get_state(ctx.concept, "bakeoff_report")
    out = {}
    if not path:
        return out
    try:
        with open(path) as f:
            rep = json.load(f)
        for c in rep.get("candidates") or []:
            if isinstance(c, dict) and isinstance(c.get("pipeline"), dict):
                p = Pipeline.from_dict(c["pipeline"])
                out[p.id] = p
    except Exception as e:   # a lost report only means fewer fitted candidates
        log.warning("ranker: cannot read bake-off report %s (%s)", path, e)
    return out


def candidate_pool(ctx, current: Pipeline, cfg: dict, include=None, extra=None) -> tuple[list[Pipeline], dict]:
    """(pipelines to shadow-score, {candidate id: why skipped}); the current pipeline is always first."""
    from autolabel.orchestrator.crossfit import is_concept_student
    from autolabel.orchestrator.planner import enumerate_candidates

    fitted = _bakeoff_pipelines(ctx)
    pool: dict[str, Pipeline] = {current.id: copy.deepcopy(current)}
    skipped: dict[str, str] = {}
    try:
        enumerated = enumerate_candidates(ctx, include=include)
    except NotImplementedError as e:
        enumerated = []
        skipped["*"] = str(e)
    allowed = set(include) if include is not None else None
    ordered = [*(extra or []), *fitted.values(), *enumerated]
    for c in ordered:
        c = Pipeline.from_dict(c) if isinstance(c, dict) else c
        if c.id in pool or c.id in skipped:
            continue
        c = copy.deepcopy(fitted.get(c.id, c))
        missing = [m for m in c.models() if m not in ctx.registry]
        if missing:
            skipped[c.id] = f"model(s) not in the registry: {', '.join(missing)}"
            continue
        if allowed is not None and c.id not in {getattr(e, "id", None) for e in enumerated} \
                and not set(c.models()) <= allowed:
            skipped[c.id] = "not among the requested models"
            continue
        if not cfg.get("include_students") and any(is_concept_student(ctx, m) for m in c.models()):
            skipped[c.id] = "concept student: trained on reviewed pool windows, its scores there can be in-sample"
            continue
        if c.prefilter is not None and "recall" in c.prefilter.params and c.prefilter.params.get("thr") is None:
            skipped[c.id] = "prefilter threshold not fitted on seed GT (re-run the bake-off to measure it)"
            continue
        if c.label_type != current.label_type:
            skipped[c.id] = f"label_type {c.label_type} differs from the current pipeline's {current.label_type}"
            continue
        pool[c.id] = c
    return list(pool.values()), skipped


# ---- history / shadow state ---------------------------------------------------------------------------------------
def _ts(x) -> float:
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return time.mktime(time.strptime(str(x), "%Y-%m-%dT%H:%M:%S"))
    except (TypeError, ValueError):
        return time.time()


def ranking_history(ctx) -> list[dict]:
    return list(ctx.store.get_state(ctx.concept, HISTORY_KEY, []) or [])


def shadow_state(ctx, run_id: str) -> dict | None:
    return ctx.store.get_state(ctx.concept, SHADOW_PREFIX + run_id)


def _key(v: str, i: int) -> str:
    return f"{v}|{int(i)}"


# ---- the prompt a label run was answered with ------------------------------------------------------------------
LABEL_PROMPT_PREFIX = "label_prompt:"


def prompt_snapshot(ctx) -> dict:
    """What shapes a VLM's prompt now: the review notes (ctx.prompt_notes) and, when the feedback memory is on, the
    memory signature. Stored with every label run (run params + state "label_prompt:<run_id>") so the rerank of
    that run shadow-scores with the prompt the run was labelled with, not the notes the feedback step just added
    from the same windows' false positives (that would tune the prompt in-sample)."""
    snap = {"prompt_notes": list(ctx.prompt_notes() or []), "memory_signature": None}
    try:
        from autolabel.memory.fewshot import memory_config
        from autolabel.memory.store import MemoryStore, memory_path

        if memory_config(ctx).enabled and memory_path(ctx).exists():
            mem = MemoryStore(memory_path(ctx))
            try:
                snap["memory_signature"] = list(mem.signature(ctx.concept))
            finally:
                mem.close()
    except Exception as e:  # noqa: BLE001 - the signature is informational
        log.debug("ranker: no memory signature (%s)", e)
    return snap


def record_label_prompt(ctx, run_id: str, snap: dict | None = None) -> dict:
    """Persist the prompt snapshot of a label run (state "label_prompt:<run_id>")."""
    snap = prompt_snapshot(ctx) if snap is None else snap
    if run_id:
        ctx.store.set_state(ctx.concept, LABEL_PROMPT_PREFIX + run_id, snap)
    return snap


def label_prompt_notes(ctx, run_id: str) -> list[str] | None:
    """The prompt notes a label run was answered with (run params, else state), None when it was not recorded."""
    try:
        params = (ctx.store.run(run_id) or {}).get("params") or {}
    except Exception:
        params = {}
    if isinstance(params, dict) and isinstance(params.get("prompt_notes"), list):
        return list(params["prompt_notes"])
    st = ctx.store.get_state(ctx.concept, LABEL_PROMPT_PREFIX + run_id)
    if isinstance(st, dict) and isinstance(st.get("prompt_notes"), list):
        return list(st["prompt_notes"])
    return None


@contextmanager
def using_prompt_notes(ctx, notes: list[str] | None):
    """ctx.prompt_notes() returns `notes` inside the block (None: unchanged)."""
    if notes is None:
        yield
        return
    had = "prompt_notes" in vars(ctx)
    prev = vars(ctx).get("prompt_notes")
    frozen = list(notes)
    ctx.prompt_notes = lambda: list(frozen)
    try:
        yield
    finally:
        if had:
            ctx.prompt_notes = prev
        else:
            del ctx.prompt_notes


# ---- the rerank ------------------------------------------------------------------------------------------------------
def rerank(ctx, run_id: str, include=None, candidates=None, executor=None, dry_run: bool = False,
           now_ts: float | None = None, **overrides) -> dict:
    """Shadow-score the library on the reviewed windows of `run_id` (and earlier pooled rounds), rank it by the
    recency-weighted metric and switch current_pipeline when a candidate is clearly better (module docstring).

    include     registry ids the candidates may use (like --models)
    candidates  extra Pipelines (or dicts) to consider beside the bake-off's and the planner's
    executor    an Executor to reuse (default Executor(ctx, manage_models=ranking.manage_models))
    dry_run     rank and decide, but write no state, scores or events and never switch
    now_ts      epoch seconds to measure decay against (tests); default: now
    overrides   any ranking.* config key (margin=0.05, max_new_windows=0, ...)

    Returns the decision report (also appended to state "ranking_history" unless dry_run)."""
    from autolabel.feedback.loop import consolidated_windows
    from autolabel.orchestrator.bakeoff import current_pipeline

    cfg = ranking_config(ctx, **overrides)
    store, concept, spec = ctx.store, ctx.concept, ctx.spec
    metric = spec.target.metric
    t_now = float(now_ts) if now_ts is not None else time.time()
    current = current_pipeline(ctx)
    if isinstance(current, dict):
        current = Pipeline.from_dict(current)
    if current is None:
        raise RuntimeError(f"no current pipeline for {concept}: run the bake-off first; reranking takes over after it")
    scorer = SHADOW_SCORERS.get(current.label_type)
    if scorer is None:
        raise NotImplementedError(f"ranker: no shadow scorer for label_type {current.label_type!r} "
                                  f"(registered: {', '.join(sorted(SHADOW_SCORERS))})")
    if not cfg.get("enabled", True):
        return {"run_id": run_id, "skipped": "ranking disabled (runtime.yaml ranking.enabled: false)",
                "current": current.id, "switched": False}
    if current.label_type in BOX_LABEL_TYPES:
        return rerank_boxes(ctx, run_id, current, cfg, include=include, candidates=candidates, executor=executor,
                            dry_run=dry_run, t_now=t_now)

    wins = consolidated_windows(ctx, run_id)
    use_w = bool(cfg["use_weights"])
    this_round = {"run_id": run_id, "ts": t_now, "created_at": now(),
                  "windows": [{"video_id": w["video_id"], "window_id": int(w["window_id"]), "y": bool(w["is_pos"]),
                               "w": float(w["weight"]) if use_w else 1.0, "verdict": w["verdict"]} for w in wins],
                  "scores": {}, "pipelines": {}, "skipped": {}}
    prev = shadow_state(ctx, run_id)
    if prev and {_key(w["video_id"], w["window_id"]) for w in prev.get("windows", [])} == \
            {_key(w["video_id"], w["window_id"]) for w in this_round["windows"]}:
        # same reviewed windows (a re-run): keep the scores already measured, but re-measure the current pipeline
        this_round["scores"] = {k: v for k, v in (prev.get("scores") or {}).items() if k != current.id}
        this_round["pipelines"] = {k: v for k, v in (prev.get("pipelines") or {}).items() if k != current.id}
        this_round["ts"] = float(prev.get("ts") or t_now)

    # rounds to pool: earlier ranked runs (history order) + this one as the newest
    history = ranking_history(ctx)
    order = [h["run_id"] for h in history if h.get("run_id") and h["run_id"] != run_id] + [run_id]
    order = order[-int(cfg["max_rounds"]):]
    rounds: list[dict] = []
    for k, rid in enumerate(order):
        sh = this_round if rid == run_id else shadow_state(ctx, rid)
        if not sh or not sh.get("windows"):
            continue
        rounds_ago = len(order) - 1 - k
        days_ago = (t_now - _ts(sh.get("ts"))) / 86400.0
        d = decay_factor(rounds_ago, days_ago, cfg["half_life_rounds"], cfg["half_life_days"])
        if d < float(cfg["min_decay"]) and rid != run_id:
            continue
        rounds.append({"run_id": rid, "shadow": sh, "decay": d, "rounds_ago": rounds_ago,
                       "days_ago": round(days_ago, 3)})

    pool, skipped = candidate_pool(ctx, current, cfg, include=include, extra=candidates)
    from autolabel.orchestrator.executor import Executor
    ex = executor or Executor(ctx, manage_models=bool(cfg["manage_models"]))

    # ---- shadow scoring within the budget: this round first, then backfill of older rounds; cheapest first
    budget_w, budget_s = float(cfg["max_new_windows"]), float(cfg["max_gpu_s"])
    used = {"windows": 0, "gpu_s": 0.0}
    work = []
    notes_by_run: dict[str, list[str] | None] = {r["run_id"]: label_prompt_notes(ctx, r["run_id"]) for r in rounds}
    for r in reversed(rounds):   # newest first
        if r["run_id"] != run_id and not cfg["backfill"]:
            continue
        sh = r["shadow"]
        by_vid: dict[str, list[int]] = defaultdict(list)
        for w in sh["windows"]:
            by_vid[w["video_id"]].append(int(w["window_id"]))
        by_vid = {v: sorted(set(ids)) for v, ids in by_vid.items()}
        todo = [p for p in pool if p.id not in (sh.get("scores") or {})
                or (r["run_id"] == run_id and p.id == current.id)]
        costs = []
        with using_prompt_notes(ctx, notes_by_run.get(r["run_id"])):   # the round's own prompt (R9)
            for p in todo:
                try:
                    costs.append((estimate_cost(ctx, ex, p, by_vid), p))
                except Exception as e:
                    sh.setdefault("skipped", {})[p.id] = f"cost estimate failed: {type(e).__name__}: {e}"
        costs.sort(key=lambda t: (t[1].id != current.id, t[0]["gpu_s"], t[0]["windows"]))
        work.append((r, by_vid, costs))
    up: dict[str, bool] = {}

    def down(p) -> list[str]:
        """The pipeline's models that are not serving (checked once per rerank; clients without a health check,
        e.g. test fakes, count as serving)."""
        for m in p.models():
            if m not in up:
                try:
                    up[m] = bool(getattr(ctx.client(m), "ready", lambda: True)())
                except Exception:   # noqa: BLE001 - no client at all: the scorer reports it
                    up[m] = True
        return [m for m in p.models() if not up[m]]

    for r, by_vid, costs in work:
        sh = r["shadow"]
        sh.setdefault("scores", {})
        sh.setdefault("pipelines", {})
        sh.setdefault("skipped", {})
        notes = notes_by_run.get(r["run_id"])
        if notes is not None:
            sh["prompt_notes"] = list(notes)
        for est, p in costs:
            ctx.check_stop()
            free = est["windows"] == 0
            if not free and p.id != current.id and (used["windows"] + est["windows"] > budget_w
                                                    or used["gpu_s"] + est["gpu_s"] > budget_s):
                sh["skipped"][p.id] = (f"over the GPU budget ({est['windows']} new stage-window calls, "
                                       f"~{est['gpu_s']:.0f} GPU s; used {used['windows']}/{budget_w:g} windows, "
                                       f"{used['gpu_s']:.0f}/{budget_s:g} s)")
                continue
            if not free and p.id != current.id and not getattr(ex, "manage_models", True) and (off := down(p)):
                # ranking.manage_models false: nothing is started, and every call to a stopped model only retries
                sh["skipped"][p.id] = f"model(s) not running and not started (ranking.manage_models false): " \
                                      f"{', '.join(off)}"
                continue
            try:
                with using_prompt_notes(ctx, notes):
                    res = scorer(ctx, ex, p, by_vid)
            except Exception as e:
                from autolabel import resources
                if isinstance(e, resources.Stopped):
                    raise
                sh["skipped"][p.id] = f"shadow scoring failed: {type(e).__name__}: {e}"
                log.warning("ranker: %s on %s failed: %s", p.id, r["run_id"], e)
                continue
            used["windows"] += est["windows"]
            used["gpu_s"] += est["gpu_s"]
            sh["scores"][p.id] = [list(res.get((w["video_id"], int(w["window_id"])), (None, None, False)))
                                  for w in sh["windows"]]
            sh["pipelines"][p.id] = p.to_dict()
            sh["skipped"].pop(p.id, None)

    # ---- pooled, recency-weighted metric per pipeline
    pool_ids = [p.id for p in pool]
    by_id = {p.id: p for p in pool}
    table = _pooled(rounds, pool_ids, by_id)
    ranking = []
    for pid in pool_ids:
        t = table.get(pid)
        if t is None:
            ranking.append({"id": pid, "value": None, "support": 0.0, "pos": 0.0, "neg": 0.0, "n_windows": 0,
                            "rounds": 0})
            continue
        val = weighted_metric(t["y"], t["s"], t["w"], metric)
        ranking.append({"id": pid, "value": val, "support": round(float(t["d"].sum()), 3),
                        "pos": round(float(t["d"][t["y"]].sum()), 3), "neg": round(float(t["d"][~t["y"]].sum()), 3),
                        "n_windows": int(len(t["y"])), "rounds": len(t["rounds"])})
    for r in ranking:
        r["eligible"], r["why_not"] = _eligible(r, cfg)
    ranking.sort(key=lambda r: (not r["eligible"], r["value"] is None, -(r["value"] or 0.0), r["id"] != current.id))

    decision = _decide(current.id, ranking, table, metric, cfg)
    report = {"run_id": run_id, "created_at": now(), "ts": t_now, "metric": metric, "current_before": current.id,
              "current_after": current.id, "switched": False, "decision": decision, "ranking": ranking,
              "rounds": [{k: r[k] for k in ("run_id", "decay", "rounds_ago", "days_ago")} for r in rounds],
              "budget": {"used_windows": used["windows"], "used_gpu_s": round(used["gpu_s"], 3),
                         "max_new_windows": budget_w, "max_gpu_s": budget_s},
              "skipped": {**skipped, **this_round.get("skipped", {})},
              "config": {k: cfg[k] for k in ("half_life_rounds", "half_life_days", "margin", "min_support", "min_pos",
                                             "min_neg", "confidence", "bootstrap", "use_weights")},
              "dry_run": bool(dry_run),
              "prompt_notes": {"source": "label run" if notes_by_run.get(run_id) is not None
                               else "live (the label run recorded none)",
                               "notes": notes_by_run.get(run_id)
                               if notes_by_run.get(run_id) is not None else list(ctx.prompt_notes() or [])}}
    if decision["switch"]:
        new = copy.deepcopy(by_id[decision["to"]])
        cal, why = _refit_calibration(ctx, rounds, new, cfg)
        if cal is not None:
            new.calibration = cal
        if new.calibration is None and not probability_scores(new):
            decision.update(switch=False, to=None)
            decision["reasons"] += [f"keep {current.id}: {new.id} would label with uncalibrated dual-encoder logits "
                                    f"({why}), which do not match the QC band"]
    if decision["switch"] and not dry_run:
        report["calibration"] = {"source": why, "calibration": new.calibration}
        store.set_state(concept, "current_pipeline", new.to_dict())
        report["switched"] = True
        report["current_after"] = new.id
    elif decision["switch"]:
        report["current_after"] = decision["to"]   # what would happen
    if not dry_run:
        for r in ranking:
            if r["value"] is not None:
                store.upsert_model_score(concept, r["id"], metric, float(r["value"]), int(round(r["support"])),
                                         SCORE_SOURCE)
        for r in rounds:   # persist new shadow scores (backfills included)
            store.set_state(concept, SHADOW_PREFIX + r["run_id"], _jsonable(r["shadow"]))
        entry = {k: report[k] for k in ("run_id", "created_at", "ts", "metric", "current_before", "current_after",
                                        "switched", "decision", "budget")}
        entry["ranking"] = [{k: r[k] for k in ("id", "value", "support", "pos", "neg", "n_windows", "eligible")}
                            for r in ranking]
        hist = [h for h in history if h.get("run_id") != run_id]
        if any(h.get("run_id") == run_id for h in history):   # a re-run keeps its place in the round order
            hist = [entry if h.get("run_id") == run_id else h for h in history]
        else:
            hist.append(entry)
        store.set_state(concept, HISTORY_KEY, _jsonable(hist[-int(cfg["history_keep"]):]))
        store.log(concept, EVENT, _jsonable({
            "run_id": run_id, "metric": metric, "from": current.id, "to": report["current_after"],
            "switched": report["switched"], "reasons": decision["reasons"], "top": decision.get("top"),
            "gain": decision.get("gain"), "lcb": decision.get("lcb"), "budget": report["budget"],
            "calibration": (report.get("calibration") or {}).get("source"),
            "ranking": [(r["id"], r["value"], r["support"]) for r in ranking[:10]]}))
        path = ctx.paths.reports / f"rerank-{run_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_jsonable(report), indent=1))
        report["report_path"] = str(path)
    return _jsonable(report)


def _pooled(rounds: list[dict], pool_ids: list[str], pipelines: dict | None = None) -> dict[str, dict]:
    """Per pipeline: arrays over every pooled window it has a score for (y, final score, metric weight w = ipw x
    decay, decay d, video cluster, window key).

    Final scores are recomputed from the stored raw score with the pipeline's CURRENT calibration (pipelines:
    {id: Pipeline}): a round stores the final score under the calibration of its time, and a calibration refit
    between rounds would otherwise pool two scales into one AP. A pipeline missing from `pipelines` keeps the
    stored final scores."""
    from autolabel.orchestrator.executor import UNSCORED_EVAL, final_score

    pipelines = pipelines or {}
    acc: dict[str, dict[str, list]] = {}
    for r in rounds:
        sh = r["shadow"]
        for pid, sc in (sh.get("scores") or {}).items():
            if pid not in pool_ids:
                continue
            a = acc.setdefault(pid, {"y": [], "s": [], "w": [], "d": [], "vid": [], "key": [], "rounds": set()})
            p = pipelines.get(pid)
            cal = getattr(p, "calibration", None) if p is not None else None
            for w, row in zip(sh["windows"], sc):
                if row is None or row[0] is None:
                    continue
                s_ = float(row[0])
                if p is not None and len(row) >= 3:   # one scale for every round: raw -> current calibration
                    f = final_score(None if row[1] is None else float(row[1]), bool(row[2]), cal,
                                    unscored=UNSCORED_EVAL)
                    s_ = s_ if f is None else float(f)
                a["y"].append(bool(w["y"]))
                a["s"].append(s_)
                a["w"].append(float(w.get("w", 1.0)) * r["decay"])
                a["d"].append(r["decay"])
                a["vid"].append(w["video_id"])
                a["key"].append(f"{r['run_id']}|{w['video_id']}|{int(w['window_id'])}")
                a["rounds"].add(r["run_id"])
    out = {}
    for pid, a in acc.items():
        if not a["y"]:
            continue
        out[pid] = {"y": np.array(a["y"], dtype=bool), "s": np.array(a["s"]), "w": np.array(a["w"]),
                    "d": np.array(a["d"]), "vid": np.array(a["vid"], dtype=object), "key": a["key"],
                    "rounds": sorted(a["rounds"])}
    return out


def _eligible(r: dict, cfg: dict) -> tuple[bool, str | None]:
    if r["value"] is None:
        return False, "no metric (both classes needed among its scored windows)"
    for k, name in (("support", "min_support"), ("pos", "min_pos"), ("neg", "min_neg")):
        if r[k] < float(cfg[name]) - 1e-9:
            return False, f"decayed {k} {r[k]:g} < {name} {float(cfg[name]):g}"
    return True, None


def paired_gain(a: dict, b: dict, metric: str, cfg: dict) -> dict:
    """Metric of a minus metric of b on the windows both scored, with a video-cluster bootstrap lower bound."""
    ia = {k: j for j, k in enumerate(a["key"])}
    common = [(ia[k], j) for j, k in enumerate(b["key"]) if k in ia]
    if not common:
        return {"n": 0, "gain": None, "lcb": None, "videos": 0}
    ja = np.array([c[0] for c in common])
    jb = np.array([c[1] for c in common])
    y, w, vid = a["y"][ja], a["w"][ja], a["vid"][ja]
    sa, sb = a["s"][ja], b["s"][jb]
    va, vb = weighted_metric(y, sa, w, metric), weighted_metric(y, sb, w, metric)
    out = {"n": len(common), "videos": int(len(set(vid.tolist()))), "a": va, "b": vb,
           "gain": None if va is None or vb is None else va - vb, "lcb": None, "boot_valid": 0}
    if out["gain"] is None:
        return out
    clusters = sorted(set(vid.tolist()))
    idx = {c: np.flatnonzero(vid == c) for c in clusters}
    rng = np.random.default_rng(int(cfg["seed"]))
    diffs = []
    for _ in range(int(cfg["bootstrap"])):
        pick = rng.integers(0, len(clusters), len(clusters))
        sel = np.concatenate([idx[clusters[k]] for k in pick])
        x, z = weighted_metric(y[sel], sa[sel], w[sel], metric), weighted_metric(y[sel], sb[sel], w[sel], metric)
        if x is not None and z is not None:
            diffs.append(x - z)
    out["boot_valid"] = len(diffs)
    if len(diffs) >= max(10, int(cfg["bootstrap"]) // 2):
        out["lcb"] = float(np.quantile(np.asarray(diffs), 1.0 - float(cfg["confidence"])))
    return out


def _decide(current_id: str, ranking: list[dict], table: dict, metric: str, cfg: dict, paired=None) -> dict:
    """Switch only to the top eligible candidate, only with gain >= margin and a positive lower bound.
    paired(a, b, metric, cfg) compares two table entries (default paired_gain on window arrays)."""
    paired = paired or paired_gain
    cur = next((r for r in ranking if r["id"] == current_id), None)
    top = next((r for r in ranking if r["eligible"]), None)
    reasons: list[str] = []
    d = {"switch": False, "to": None, "top": top["id"] if top else None, "gain": None, "lcb": None,
         "reasons": reasons}
    if top is None:
        reasons.append("no candidate has enough recent review support: "
                       + "; ".join(f"{r['id']}: {r['why_not']}" for r in ranking[:5]))
        return d
    if top["id"] == current_id:
        reasons.append(f"current pipeline {current_id} ranks first ({metric} {top['value']:.4f}, support "
                       f"{top['support']:g})")
        return d
    if cur is None or current_id not in table:
        reasons.append(f"current pipeline {current_id} has no shadow scores on the reviewed windows; not switching "
                       "blind")
        return d
    pg = paired(table[top["id"]], table[current_id], metric, cfg)
    d.update(gain=pg["gain"], lcb=pg["lcb"], paired=pg)
    if pg["gain"] is None:
        reasons.append(f"no paired {metric} for {top['id']} vs {current_id} on their common windows "
                       f"({pg['n']} windows)")
        return d
    if pg["videos"] < int(cfg["min_videos"]):
        reasons.append(f"paired comparison spans {pg['videos']} video(s) < min_videos {int(cfg['min_videos'])}")
    if pg["gain"] < float(cfg["margin"]) - 1e-12:
        reasons.append(f"{top['id']} beats {current_id} by {pg['gain']:+.4f} {metric}, below the margin "
                       f"{float(cfg['margin']):g}")
    if pg["lcb"] is None:
        reasons.append("bootstrap lower bound undefined (too few resamples with both classes)")
    elif pg["lcb"] <= 0:
        reasons.append(f"the {float(cfg['confidence']):.0%} lower bound of the gain is {pg['lcb']:+.4f} <= 0 "
                       "(not clearly better)")
    if reasons:
        reasons.insert(0, f"keep {current_id}")
        return d
    d.update(switch=True, to=top["id"])
    reasons.append(f"switch {current_id} -> {top['id']}: {metric} {pg['a']:.4f} vs {pg['b']:.4f} on {pg['n']} "
                   f"common reviewed windows ({pg['videos']} videos), gain {pg['gain']:+.4f} >= margin "
                   f"{float(cfg['margin']):g}, {float(cfg['confidence']):.0%} lower bound {pg['lcb']:+.4f} > 0, "
                   f"support {top['support']:g}")
    return d


# ---- box / mask concepts ------------------------------------------------------------------------------------------
def _box_stage_paths(ex, p: Pipeline) -> list[tuple[str, str, str]]:
    """(role, stage model, cache key) per model stage of a box pipeline, as BoxExecutor.run keys them (verifier: one key
    per box class)."""
    det = p.stage("detector")
    if det is None:
        return []
    out = [("detector", det.model, ex.key(det))]
    det_key = f"{ex.key(det)}:m{float(ex.bs.merge_iou):g}"
    seg, ver = p.stage("segmenter"), p.stage("verifier")
    if seg is not None:
        out.append(("segmenter", seg.model, ex.key(seg, det_key)))
    if ver is not None:
        from autolabel.orchestrator.pipeline import Stage

        pad = float(ver.params.get("pad", 0.25))
        for cls in ex.bs.classes:
            params = {"prompt": ex.bs.verify_question(cls), "vocab": {"positive_label": cls, "hard_negatives": []},
                      "mode": "images", "n_frames": 1, "pad": pad}
            out.append(("verifier", ver.model, ex.key(Stage(ver.model, ver.task, ver.role, params), det_key)))
    return out


def estimate_box_cost(ctx, ex, p: Pipeline, by_vid: dict[str, list[int]]) -> dict:
    """Upper bound of new model work to shadow-score a box pipeline on these keyframes: per stage the frames its
    cache lacks (a segmenter / verifier with no cache file for a video counts every frame, else the detector's new
    frames), seconds from the stage's measured
    cost per cached frame (timing_s / n over its cache files)."""
    n, gpu, unknown = 0, 0.0, []
    det_missing: dict[str, int] = {}
    for role, model, key in _box_stage_paths(ex, p):
        k = 0
        for vid, ids in by_vid.items():
            path = ex._path(key, vid)
            if role != "detector":   # cached only for frames / boxes the detector found: no file = every frame
                # new, else as many as the detector has new
                k += det_missing.get(vid, 0) if path.exists() else len(ids)
                continue
            have = ex._load(path)["frames"]
            miss = sum(str(int(i)) not in have for i in ids)
            if role == "detector":
                det_missing[vid] = miss
            k += miss
        if not k:
            continue
        n += k
        tot_t, tot_n = 0.0, 0
        for f in (ex.root / key).glob("*.json"):
            try:
                d = json.loads(f.read_text())
                tot_t += float(d.get("timing_s") or 0.0)
                tot_n += int(d.get("n") or len(d.get("frames") or {}))
            except (OSError, ValueError):
                continue
        c = tot_t / tot_n if tot_n else 0.0
        if c <= 0:
            unknown.append(model)
        gpu += c * k
    return {"windows": int(n), "gpu_s": float(gpu), "unknown_cost": unknown}


def _box_reviews_pooled(ctx, rounds: list[dict]) -> list[dict]:
    """Reviews of the pooled rounds; a frame reviewed in several rounds keeps the newest round's verdicts."""
    from autolabel.boxes import gt as boxgt

    owner: dict[tuple[str, int], str] = {}
    by_round = {}
    for r in rounds:   # oldest first: a later round overwrites the frame's owner
        revs = boxgt.box_reviews(ctx, run_id=r["run_id"])
        by_round[r["run_id"]] = revs
        for v in revs:
            owner[(v["video_id"], int(v["frame"]))] = r["run_id"]
    return [v for rid, revs in by_round.items() for v in revs if owner[(v["video_id"], int(v["frame"]))] == rid]


def _unknown_stats(m: dict) -> tuple[int, int, float | None]:
    """(known, unknown, unknown share) of a pipeline's boxes on reviewed frames, from boxes.review.verdict_scores
    (keys n_known / n_unknown / unknown_share; older versions: n_known_preds / n_unknown_preds)."""
    known = m.get("n_known", m.get("n_known_preds"))
    unknown = m.get("n_unknown", m.get("n_unknown_preds"))
    known, unknown = int(known or 0), int(unknown or 0)
    share = m.get("unknown_share")
    if share is None:
        share = unknown / (known + unknown) if known + unknown else None
    return known, unknown, None if share is None else float(share)


def _box_entry(preds: dict, reviews: list[dict], iou_thr: float) -> dict:
    from autolabel.boxes.review import verdict_scores

    m = verdict_scores(preds, reviews, iou_thr)
    n_known, n_unknown, share = _unknown_stats(m)
    n_tp = int(round((m.get("recall_reviewed") or 0.0) * m["n_confirmed"]))
    return {"value": m["ap50_reviewed"], "support": float(m["n_confirmed"] + n_known - n_tp),
            "pos": float(m["n_confirmed"]), "neg": float(n_known - n_tp), "metrics": m,
            "n_unknown": n_unknown, "unknown_share": share}


def _all_complete(reviews: list[dict]) -> list[dict]:
    """The reviews with every frame marked complete: a box matching no verdict then counts as a false positive
    instead of unknown (the pessimistic reading of a pipeline's unreviewed boxes)."""
    return [{**r, "frame_complete": True} for r in reviews]


def box_paired_gain(a: dict, b: dict, reviews: list[dict], iou_thr: float, cfg: dict) -> dict:
    """AP50-on-verdicts of preds a (the candidate) minus preds b (the current pipeline), with a video-cluster
    bootstrap lower bound (a resampled video is renamed per draw so repeated videos count twice).

    The verdicts only cover the boxes the CURRENT pipeline exported, so a candidate's boxes that match no verdict
    are unknown and verdict_scores leaves them out: a candidate whose false positives fall on unreviewed places
    looks better than it is. "gain" is the plain difference; the lower bound "lcb" is computed with every unknown
    box of the candidate counted as a false positive ("gain_pessimistic" is that difference on all videos), so a
    switch needs the candidate to win even then."""
    from autolabel.boxes.review import verdict_scores

    vids = sorted({r["video_id"] for r in reviews})
    complete = _all_complete(reviews)
    va = verdict_scores(a, reviews, iou_thr)["ap50_reviewed"]
    vb = verdict_scores(b, reviews, iou_thr)["ap50_reviewed"]
    vp = verdict_scores(a, complete, iou_thr)["ap50_reviewed"]
    out = {"n": len({(r["video_id"], int(r["frame"])) for r in reviews}), "videos": len(vids), "a": va, "b": vb,
           "gain": None if va is None or vb is None else va - vb, "lcb": None, "boot_valid": 0,
           "a_pessimistic": vp, "gain_pessimistic": None if vp is None or vb is None else vp - vb}
    if out["gain"] is None or not vids:
        return out
    revs_by = {v: [r for r in reviews if r["video_id"] == v] for v in vids}
    rng = np.random.default_rng(int(cfg["seed"]))
    diffs = []
    for _ in range(int(cfg["bootstrap"])):
        pick = rng.integers(0, len(vids), len(vids))
        rv, pa, pb = [], {}, {}
        for j, k in enumerate(pick):
            v, nv = vids[k], f"{vids[k]}#{j}"
            for r in revs_by[v]:
                rv.append({**r, "video_id": nv})
                key = (v, int(r["frame"]))
                pa[(nv, key[1])] = a.get(key) or []
                pb[(nv, key[1])] = b.get(key) or []
        x = verdict_scores(pa, _all_complete(rv), iou_thr)["ap50_reviewed"]
        z = verdict_scores(pb, rv, iou_thr)["ap50_reviewed"]
        if x is not None and z is not None:
            diffs.append(x - z)
    out["boot_valid"] = len(diffs)
    if len(diffs) >= max(10, int(cfg["bootstrap"]) // 2):
        out["lcb"] = float(np.quantile(np.asarray(diffs), 1.0 - float(cfg["confidence"])))
    return out


def _unknown_gate(decision: dict, ranking: list[dict], current_id: str, cfg: dict) -> dict:
    """Veto a box switch when the candidate's share of unknown boxes exceeds the current pipeline's by more than
    ranking.max_unknown_gap: its AP50 on the verdicts leaves out more of its boxes, so it is not comparable."""
    if not decision.get("switch"):
        return decision
    by = {r["id"]: r for r in ranking}
    cand, cur = by.get(decision["to"]) or {}, by.get(current_id) or {}
    cs, us = cand.get("unknown_share"), cur.get("unknown_share")
    gap = float(cfg.get("max_unknown_gap", DEFAULTS["max_unknown_gap"]))
    decision["unknown_share"] = {"candidate": cs, "current": us, "max_gap": gap}
    if cs is None or float(cs) <= float(us or 0.0) + gap + 1e-12:
        return decision
    decision["reasons"][:] = [f"keep {current_id}",
                              f"{decision['to']} has {float(cs):.0%} of its boxes on reviewed frames unreviewed "
                              f"(unknown) vs {float(us or 0.0):.0%} for {current_id}, more than max_unknown_gap "
                              f"{gap:g} apart: its AP50 on the verdicts ignores boxes that may be false positives",
                              *decision["reasons"]]
    decision.update(switch=False, to=None)
    return decision


def rerank_boxes(ctx, run_id: str, current: Pipeline, cfg: dict, include=None, candidates=None, executor=None,
                 dry_run: bool = False, t_now: float | None = None) -> dict:
    """rerank() for bbox_track / mask concepts (module docstring): shadow-score the box library on the reviewed
    keyframes of the pooled rounds, rank by AP50 on box verdicts, switch on the shared rule."""
    from autolabel.boxes.executor import BoxExecutor

    store, concept = ctx.store, ctx.concept
    metric = "ap50_reviewed"
    t_now = float(t_now) if t_now is not None else time.time()
    history = ranking_history(ctx)
    order = [h["run_id"] for h in history if h.get("run_id") and h["run_id"] != run_id] + [run_id]
    order = order[-int(cfg["max_rounds"]):]
    rounds = []
    for k, rid in enumerate(order):
        sh = shadow_state(ctx, rid) or {}
        ts = t_now if rid == run_id else _ts(sh.get("ts"))
        rounds_ago = len(order) - 1 - k
        d = decay_factor(rounds_ago, (t_now - ts) / 86400.0, cfg["half_life_rounds"], cfg["half_life_days"])
        if d < float(cfg["min_decay"]) and rid != run_id:
            continue
        rounds.append({"run_id": rid, "decay": d, "rounds_ago": rounds_ago,
                       "days_ago": round((t_now - ts) / 86400.0, 3), "ts": ts})
    reviews = _box_reviews_pooled(ctx, rounds)
    from autolabel.boxes.review import reviewed_frames

    frames = reviewed_frames(reviews)
    ex = executor if isinstance(executor, BoxExecutor) else BoxExecutor(
        ctx, manage_models=bool(getattr(executor, "manage_models", cfg["manage_models"])))
    pool, skipped = candidate_pool(ctx, current, cfg, include=include, extra=candidates)
    scorer = SHADOW_SCORERS[current.label_type]
    budget_w, budget_s = float(cfg["max_new_windows"]), float(cfg["max_gpu_s"])
    used = {"windows": 0, "gpu_s": 0.0}
    costs = []
    for p in pool:
        try:
            costs.append((estimate_box_cost(ctx, ex, p, frames), p))
        except Exception as e:
            skipped[p.id] = f"cost estimate failed: {type(e).__name__}: {e}"
    costs.sort(key=lambda t: (t[1].id != current.id, t[0]["gpu_s"], t[0]["windows"]))
    table: dict[str, dict] = {}
    for est, p in costs:
        ctx.check_stop()
        if not frames:
            break
        free = est["windows"] == 0
        if not free and p.id != current.id and (used["windows"] + est["windows"] > budget_w
                                                or used["gpu_s"] + est["gpu_s"] > budget_s):
            skipped[p.id] = (f"over the GPU budget ({est['windows']} new stage-frame calls, ~{est['gpu_s']:.0f} GPU s; "
                             f"used {used['windows']}/{budget_w:g}, {used['gpu_s']:.0f}/{budget_s:g} s)")
            continue
        try:
            table[p.id] = scorer(ctx, ex, p, frames)
        except Exception as e:
            from autolabel import resources
            if isinstance(e, resources.Stopped):
                raise
            skipped[p.id] = f"shadow scoring failed: {type(e).__name__}: {e}"
            log.warning("ranker: %s on the reviewed frames failed: %s", p.id, e)
            continue
        used["windows"] += est["windows"]
        used["gpu_s"] += est["gpu_s"]
    iou_thr = float(ex.bs.iou)
    ranking = []
    for p in pool:
        if p.id not in table:
            ranking.append({"id": p.id, "value": None, "support": 0.0, "pos": 0.0, "neg": 0.0, "n_windows": 0,
                            "rounds": 0})
            continue
        e = _box_entry(table[p.id], reviews, iou_thr)
        ranking.append({"id": p.id, "value": e["value"], "support": e["support"], "pos": e["pos"], "neg": e["neg"],
                        "n_windows": int(e["metrics"]["n_frames"]), "rounds": len(rounds),
                        "n_unknown": e["n_unknown"], "unknown_share": e["unknown_share"], "metrics": e["metrics"]})
    for r in ranking:
        r["eligible"], r["why_not"] = _eligible(r, cfg)
    ranking.sort(key=lambda r: (not r["eligible"], r["value"] is None, -(r["value"] or 0.0), r["id"] != current.id))
    if not reviews:
        decision = {"switch": False, "to": None, "top": None, "gain": None, "lcb": None,
                    "reasons": [f"no box reviews for {run_id} or the pooled rounds: export the label run's boxes "
                                "(`autolabel boxes review-export`) and import the verdicts first"]}
    else:
        decision = _decide(current.id, ranking, table, metric, cfg,
                           paired=lambda a, b, _m, c: box_paired_gain(a, b, reviews, iou_thr, c))
        decision = _unknown_gate(decision, ranking, current.id, cfg)
    by_id = {p.id: p for p in pool}
    report = {"run_id": run_id, "created_at": now(), "ts": t_now, "metric": metric, "label_type": current.label_type,
              "current_before": current.id, "current_after": current.id, "switched": False, "decision": decision,
              "ranking": ranking, "rounds": [{k: r[k] for k in ("run_id", "decay", "rounds_ago", "days_ago")}
                                             for r in rounds],
              "n_reviews": len(reviews), "n_frames": sum(len(v) for v in frames.values()),
              "budget": {"used_windows": used["windows"], "used_gpu_s": round(used["gpu_s"], 3),
                         "max_new_windows": budget_w, "max_gpu_s": budget_s},
              "skipped": skipped,
              "config": {k: cfg[k] for k in ("half_life_rounds", "half_life_days", "margin", "min_support", "min_pos",
                                             "min_neg", "confidence", "bootstrap", "max_unknown_gap")},
              "dry_run": bool(dry_run)}
    if decision["switch"] and not dry_run:
        new = copy.deepcopy(by_id[decision["to"]])
        report["calibration"] = {"source": "kept bake-off score threshold" if new.calibration else "none",
                                 "calibration": new.calibration}
        store.set_state(concept, "current_pipeline", new.to_dict())
        report["switched"] = True
        report["current_after"] = new.id
    elif decision["switch"]:
        report["current_after"] = decision["to"]
    if not dry_run:
        _persist(ctx, report, ranking, history, cfg, run_id,
                 shadows={run_id: {"run_id": run_id, "kind": "boxes", "ts": t_now, "created_at": now(),
                                   "frames": frames, "scored": sorted(table), "skipped": skipped}})
    return _jsonable(report)


def _persist(ctx, report: dict, ranking: list[dict], history: list[dict], cfg: dict, run_id: str,
             shadows: dict) -> None:
    """model_scores (feedback_ranked), shadow state, ranking_history, the rerank event and report file."""
    store, concept = ctx.store, ctx.concept
    metric = ctx.spec.target.metric if report.get("label_type") in BOX_LABEL_TYPES else report["metric"]
    for r in ranking:
        if r["value"] is not None:
            store.upsert_model_score(concept, r["id"], metric, float(r["value"]), int(round(r["support"])),
                                     SCORE_SOURCE)
    for rid, sh in shadows.items():
        store.set_state(concept, SHADOW_PREFIX + rid, _jsonable(sh))
    entry = {k: report[k] for k in ("run_id", "created_at", "ts", "metric", "current_before", "current_after",
                                    "switched", "decision", "budget")}
    entry["ranking"] = [{k: r[k] for k in ("id", "value", "support", "pos", "neg", "n_windows", "eligible")}
                        for r in ranking]
    if any(h.get("run_id") == run_id for h in history):   # a re-run keeps its place in the round order
        hist = [entry if h.get("run_id") == run_id else h for h in history]
    else:
        hist = [*history, entry]
    store.set_state(concept, HISTORY_KEY, _jsonable(hist[-int(cfg["history_keep"]):]))
    decision = report["decision"]
    store.log(concept, EVENT, _jsonable({
        "run_id": run_id, "metric": report["metric"], "from": report["current_before"], "to": report["current_after"],
        "switched": report["switched"], "reasons": decision["reasons"], "top": decision.get("top"),
        "gain": decision.get("gain"), "lcb": decision.get("lcb"), "budget": report["budget"],
        "calibration": (report.get("calibration") or {}).get("source"),
        "ranking": [(r["id"], r["value"], r["support"]) for r in ranking[:10]]}))
    path = ctx.paths.reports / f"rerank-{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(report), indent=1))
    report["report_path"] = str(path)


def probability_scores(p: Pipeline) -> bool:
    """Whether the pipeline's uncalibrated scores are probabilities (VLM p_yes, students) rather than dual-encoder
    logits (zero_shot_windows classifiers)."""
    return p.main_stage.task != "zero_shot_windows"


def _refit_calibration(ctx, rounds: list[dict], p: Pipeline, cfg: dict) -> tuple[dict | None, str]:
    """Platt for the new pipeline on its pooled reviewed windows (bakeoff.fit_calibration), when both classes
    have calib_min_per_class windows; else (None, why) and the pipeline keeps its bake-off calibration."""
    from autolabel.eval.metrics import is_fused
    from autolabel.orchestrator.bakeoff import fit_calibration

    if is_fused(p.calibration):   # shadow rows carry no prefilter score: a Platt refit would drop the student
        return None, "kept the fused bake-off weights (reviewed windows carry no student score to refit them)"
    rows, gt = [], {}
    for r in rounds:
        sc = (r["shadow"].get("scores") or {}).get(p.id)
        if not sc:
            continue
        for w, row in zip(r["shadow"]["windows"], sc):
            if row is None:
                continue
            key = f"{r['run_id']}|{w['video_id']}"   # one GT list per (round, video): verdicts may differ by round
            i = int(w["window_id"])
            labs = gt.setdefault(key, [])
            if len(labs) <= i:
                labs.extend([None] * (i + 1 - len(labs)))
            labs[i] = w.get("verdict") or (ctx.spec.positive_label if w["y"] else "background")
            rows.append({"video_id": key, "window_id": i, "raw_score": row[1],
                         "reached": ["classifier"] if row[2] else []})
    pos = sum(1 for r in rows if gt[r["video_id"]][r["window_id"]] == ctx.spec.positive_label)
    neg = len(rows) - pos
    k = int(cfg["calib_min_per_class"])
    kept = "kept bake-off calibration" if p.calibration is not None else "left uncalibrated"
    if pos < k or neg < k:
        return None, f"{kept}: {pos} positive / {neg} negative reviewed windows < {k} per class"
    try:
        cal = fit_calibration(rows, gt, ctx.spec.positive_label)
    except Exception as e:
        return None, f"{kept}: Platt fit failed ({type(e).__name__}: {e})"
    if cal is None:
        return None, f"{kept}: Platt fit returned nothing"
    return cal, f"Platt refit on {len(rows)} reviewed windows ({pos} positive, {neg} negative)"


def _jsonable(x):
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "tolist"):
        return _jsonable(x.tolist())
    return str(x)


# ---- reading back (for the CLI) ----------------------------------------------------------------------------------
def format_ranking(entry: dict, n: int = 15) -> str:
    """Plain-text table of one rerank report or history entry."""
    lines = [f"rerank {entry.get('run_id')} ({entry.get('metric')}): {entry.get('current_before')} -> "
             f"{entry.get('current_after')}{' (SWITCHED)' if entry.get('switched') else ''}"]
    for why in (entry.get("decision") or {}).get("reasons", []):
        lines.append(f"  {why}")
    lines.append(f"  {'pipeline':<50} {'value':>7} {'support':>8} {'pos':>6} {'neg':>6} eligible")
    for r in (entry.get("ranking") or [])[:n]:
        v = "-" if r.get("value") is None else f"{r['value']:.4f}"
        lines.append(f"  {r['id']:<50} {v:>7} {r.get('support', 0):>8.1f} {r.get('pos', 0):>6.1f} "
                     f"{r.get('neg', 0):>6.1f} {'yes' if r.get('eligible') else 'no'}")
    return "\n".join(lines)
