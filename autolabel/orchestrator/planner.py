"""Planner: which pipelines a bake-off should measure for a concept.

Why enumerate from the registry instead of hard-coding the shaving trial's winner: the trials (Qwen3-VL best,
SigLIP zero-shot ~100x cheaper at slightly lower AUC, a 95%-recall SigLIP prefilter halving VLM work, detector
crops adding almost nothing) are one concept's measurements. Every candidate shape is generated from the
registry's tasks/roles/kinds, so a new model or a promoted student becomes a candidate without code changes,
and the bake-off re-measures the trade-offs on each concept's own GT.

Candidate ids
  zs:<m>                          zero-shot dual encoder as the classifier
  vlm:<v>                         VLM on every whole-frame window clip
  cascade:<p>><v>@r<recall>       cheap prefilter (zero-shot or student) keeping `recall` of GT-positive windows
                                  (thr is calibrated by the bake-off), VLM on the rest
  crops:<d>><v>                   detector crop clips (focus + context objects) classified by the VLM
  touch:<d>                       the detector alone: the focus (person / hand) box touching a context object (tool),
                                  for "interacting with an object" concepts (no VLM; selection.touch_candidates)
  gate:<d>><v>@r                  that touch score as a calibrated prefilter (recall r on seed GT), then the VLM
                                  on the windows it keeps (selection.touch_candidates)
  student:<s>                     promoted student head as the classifier
  fuse:<s>+<v> / fuse:<s>><v>@r   student and VLM scores combined (on every window / as a cascade)
  fuse:<v1>+<v2>                  two VLMs on every window, scores combined (selection.vlm_pairs; mean until fitted)

Candidate builders are registered per label type (CANDIDATE_BUILDERS, register_candidate_builder): the temporal
builder below is registered for temporal_segment; autolabel.boxes.register() (called when this module is imported)
registers the box / mask builders for bbox_track / mask, so the bake-off and the feedback ranker (orchestrator.ranker) rank models of any type for that label type.

The LLM shortlist only narrows this list (it never invents pipelines) and always keeps a cheap zero-shot baseline.
An `include` list (--models) names library models: a concept student is kept when its feature model is included
(or the student is named itself), so naming the models to use never silently drops the promoted students.
"""
from __future__ import annotations

import inspect
import logging
from typing import Callable

from autolabel.models.contract import InferRequest
from autolabel.orchestrator.executor import ensure_model
from autolabel.orchestrator.pipeline import Pipeline, Stage

log = logging.getLogger(__name__)

SOURCE_PRIORITY = ("feedback_ranked", "feedback", "bakeoff")
# most trusted first: recency-weighted shadow scores on reviews (orchestrator.ranker) > the labelling pipeline's
# own review scores > seed
EXCLUDED_SOURCES = frozenset({"benchmark"})
# scores measured on the frozen test split: reported (eval.benchmark, report), never used to choose a pipeline or a
# shortlist, or the test split would stop being an honest held-out measurement


def _recall_tag(r: float) -> str:
    return f"r{float(r):g}"


# ---- candidate builders per label type ------------------------------------------------------------------------
# label_type -> fn(ctx, include) -> list[Pipeline]. A module that adds a label type (the box / mask path) registers
# its builder here (planner.CANDIDATE_BUILDERS["bbox_track"] = fn, or register_candidate_builder) and its candidates
# then flow through the bake-off and the feedback ranker like the temporal ones. A builder may accept the optional
# keyword `recall_targets` (cascade prefilter recalls); it is only passed to builders whose signature has it.
CANDIDATE_BUILDERS: dict[str, Callable] = {}


def register_candidate_builder(label_type: str, fn: Callable) -> None:
    """Make `fn(ctx, include) -> list[Pipeline]` the candidate builder of `label_type` (replaces an earlier one)."""
    CANDIDATE_BUILDERS[str(label_type)] = fn


def enumerate_candidates(ctx, include=None, recall_targets=(0.95,)) -> list[Pipeline]:
    """Every pipeline shape the registry supports for the concept's label type (deterministic order), from the
    label type's registered builder (CANDIDATE_BUILDERS)."""
    lt = ctx.spec.label_type
    builder = CANDIDATE_BUILDERS.get(lt)
    if builder is None:
        raise NotImplementedError(
            f"planner: no candidate pipelines for label_type {lt!r} yet (builders registered for: "
            f"{', '.join(sorted(CANDIDATE_BUILDERS)) or 'none'}). Register one with "
            "planner.register_candidate_builder(label_type, fn) together with registry models that list that "
            "label type.")
    try:
        takes_recall = "recall_targets" in inspect.signature(builder).parameters
    except (TypeError, ValueError):
        takes_recall = False
    out = builder(ctx, include, recall_targets=recall_targets) if takes_recall else builder(ctx, include)
    out = list(out or [])
    for c in out:
        if c.label_type != lt:
            raise ValueError(f"candidate builder for {lt!r} returned pipeline {c.id} of label_type {c.label_type!r}")
    return out


def temporal_candidates(ctx, include=None, recall_targets=(0.95,)) -> list[Pipeline]:
    """temporal_segment candidates: zs, vlm, cascade, crops and student pipelines (see the module docstring)."""
    spec, reg = ctx.spec, ctx.registry
    lt = "temporal_segment"
    zs = [e.id for e in reg.find(task="zero_shot_windows", role="classifier", label_type=lt)]
    pre = [e.id for e in reg.find(task="zero_shot_windows", role="prefilter", label_type=lt)]
    vlms = [e.id for e in reg.find(task="classify_windows", role="classifier", label_type=lt)
            if e.kind == "openai_vlm"]
    dets = [e.id for e in reg.find(task="detect_boxes", role="crops", label_type=lt)] if spec.detect else []
    students = [e.id for e in reg.find(concept=ctx.concept) if e.adapter == "student"]

    def vlm_stage(v: str) -> Stage:
        return Stage(v, "classify_windows", "classifier", {})

    out: list[Pipeline] = []
    for m in zs:
        out.append(Pipeline(f"zs:{m}", lt, [Stage(m, "zero_shot_windows", "classifier", {})],
                            notes=f"{m} zero-shot score (mean over the window's frames, best positive prompt)"))
    for v in vlms:
        out.append(Pipeline(f"vlm:{v}", lt, [vlm_stage(v)], notes=f"{v} on every whole-frame window clip"))
    for p in pre:
        for v in vlms:
            for r in recall_targets:
                out.append(Pipeline(
                    f"cascade:{p}>{v}@{_recall_tag(r)}", lt,
                    [Stage(p, "zero_shot_windows", "prefilter", {"recall": float(r)}), vlm_stage(v)],
                    notes=f"{p} zero-shot prefilter keeping {r:.0%} of GT-positive windows, then {v}"))
    if spec.detect and getattr(spec.selection, "touch_candidates", False):   # any detector with a touch mode
        touchers = [e.id for e in reg.find(task="detect_boxes") if e.adapter in ("grounding_dino", "owlv2")]
        for d in touchers:
            out.append(Pipeline(f"touch:{d}", lt, [Stage(d, "detect_boxes", "classifier", {})],
                                notes=f"{d}: {spec.detect.focus} touching {', '.join(spec.detect.context)} (no VLM)"))
            # the detector as a calibrated gate: the VLM only sees windows where the object is (2026-11-07: our in-house
            # detector in front of Qwen3-VL on vacuuming videos, F1 0.55 -> 0.63 with 92% fewer VLM calls)
            for v in vlms:
                for r in recall_targets:
                    out.append(Pipeline(
                        f"gate:{d}>{v}@{_recall_tag(r)}", lt,
                        [Stage(d, "detect_boxes", "prefilter", {"recall": float(r)}), vlm_stage(v)],
                        notes=f"{d} touch score keeping {r:.0%} of GT-positive windows, then {v}"))
    for d in dets:
        for v in vlms:
            out.append(Pipeline(f"crops:{d}>{v}", lt, [Stage(d, "detect_boxes", "crops", {}), vlm_stage(v)],
                                notes=f"{d} crop clips ({spec.detect.focus} + {', '.join(spec.detect.context)}), "
                                      f"then {v}"))
    if getattr(spec.selection, "vlm_pairs", False):
        for i, v1 in enumerate(vlms):
            for v2 in vlms[i + 1:]:
                out.append(Pipeline(
                    f"fuse:{v1}+{v2}", lt, [Stage(v1, "classify_windows", "prefilter", {}), vlm_stage(v2)],
                    calibration={"x": "fuse", "default": "mean"},
                    notes=f"{v1} and {v2} on every window, scores combined (mean until a bake-off fits weights)"))
    for s in students:
        out.append(Pipeline(f"student:{s}", lt, [Stage(s, "classify_windows", "classifier", {})],
                            notes=f"promoted student {s}"))
        for v in vlms:
            for r in recall_targets:
                out.append(Pipeline(
                    f"cascade:{s}>{v}@{_recall_tag(r)}", lt,
                    [Stage(s, "classify_windows", "prefilter", {"recall": float(r)}), vlm_stage(v)],
                    notes=f"student {s} prefilter keeping {r:.0%} of GT-positive windows, then {v}"))
            # fused: the VLM's and the student's scores combined (weights fitted on seed with the student's
            # out-of-fold scores, bakeoff.evaluate_pipeline); on every window, and as a cascade
            out.append(Pipeline(
                f"fuse:{s}+{v}", lt, [Stage(s, "classify_windows", "prefilter", {}), vlm_stage(v)],
                calibration={"x": "fuse"}, notes=f"{v} score fused with student {s}"))
            for r in recall_targets:
                out.append(Pipeline(
                    f"fuse:{s}>{v}@{_recall_tag(r)}", lt,
                    [Stage(s, "classify_windows", "prefilter", {"recall": float(r)}), vlm_stage(v)],
                    calibration={"x": "fuse"},
                    notes=f"student {s} prefilter keeping {r:.0%} of GT-positive windows, then {v}; scores fused"))
    if include is not None:
        allowed = set(include)

        def ok(m: str) -> bool:   # include filters library models; a student stands for its feature model
            if m in allowed or m not in students:
                return m in allowed
            return (reg[m].params or {}).get("feature_model") in allowed

        out = [c for c in out if all(ok(m) for m in c.models())]
    return out


register_candidate_builder("temporal_segment", temporal_candidates)


def _register_box_builders() -> None:
    """bbox_track / mask candidates come from autolabel.boxes.pipelines (detector, +segmenter, +VLM verifier)."""
    try:
        from autolabel.boxes import register
    except ImportError as e:   # pragma: no cover - box package missing: temporal concepts still work
        log.warning("planner: box candidate builders unavailable (%s)", e)
        return
    register()


_register_box_builders()


# ---- priors ------------------------------------------------------------------------------------------------
def _score_table(ctx, metric: str) -> dict[tuple[str, str], float]:
    return {(r["model_id"], r["source"]): float(r["value"]) for r in ctx.store.model_scores(ctx.concept)
            if r["metric"] == metric and r["value"] is not None and r["source"] not in EXCLUDED_SOURCES}


def prior_score(table: dict, pipeline: Pipeline) -> tuple[float, str, str] | None:
    """Most trusted known score for the pipeline id, else its classifier model: (value, source, key)."""
    sources = list(SOURCE_PRIORITY) + sorted({s for _, s in table} - set(SOURCE_PRIORITY) - EXCLUDED_SOURCES)
    for src in sources:
        for key in (pipeline.id, pipeline.main_stage.model):
            if (key, src) in table:
                return table[(key, src)], src, key
    return None


def prior_rank(ctx, candidates) -> list[Pipeline]:
    """Candidates by best known score for spec.target.metric (feedback > bakeoff; frozen-test benchmark scores are
    never used); unknown last, stable."""
    table = _score_table(ctx, ctx.spec.target.metric)
    keyed = [(prior_score(table, c), k, c) for k, c in enumerate(candidates)]
    keyed.sort(key=lambda t: (t[0] is None, -(t[0][0] if t[0] else 0.0), t[1]))
    return [c for _, _, c in keyed]


# ---- LLM shortlist ---------------------------------------------------------------------------------------------
SHORTLIST_PROMPT = """You plan a model bake-off for a video auto-labelling engine. Every candidate pipeline scores
fixed {window:g}-second windows; the bake-off measures each shortlisted candidate on human ground truth (GT) and
keeps the cheapest one within {eps} of the best {metric}.

Concept: {concept}: {description}
Question asked about each window: {question}
Target: {metric} >= {floor}

Cost facts: a zero-shot dual encoder (zs:) costs roughly 1/100 of a VLM (vlm:) per window; a cascade runs the VLM
only on the windows its prefilter keeps (often about half of them); crops: adds a detector pass before the VLM;
a student is a tiny trained head (nearly free).

Candidates (id | models with GPU memory | measured scores on this concept, if any):
{rows}

Pick at most {max_n} candidate ids worth measuring: the likely best, the cheaper options that might tie it, and
at least one zero-shot (zs:) candidate. Use only ids from the list above.
Return ONLY a JSON object: {{"ids": ["<candidate id>", ...], "reason": "<one sentence>"}}"""


def _is_zero_shot(c: Pipeline) -> bool:
    return len(c.stages) == 1 and c.main_stage.task == "zero_shot_windows"


def _candidate_rows(ctx, candidates) -> str:
    metric = ctx.spec.target.metric
    scores = {}
    for r in ctx.store.model_scores(ctx.concept):
        if r["source"] in EXCLUDED_SOURCES:   # frozen test: never shown to the planner
            continue
        if r["metric"] in (metric, "gpu_sec_per_video_min"):
            scores.setdefault(r["model_id"], []).append(f"{r['metric']} {r['value']:.3g} ({r['source']}, n={r['n']})")
    lines = []
    for c in candidates:
        models = ", ".join(f"{m} ({ctx.registry[m].gpu_mem_gb:g} GB)" if m in ctx.registry else m for m in c.models())
        main = c.main_stage.model
        known = scores.get(c.id) or [f"{main}: {s}" for s in scores.get(main, [])]
        lines.append(f"- {c.id} | {models} | {'; '.join(known) or 'none'}")
    return "\n".join(lines)


def _with_zero_shot(ctx, picked: list[Pipeline], candidates, max_n: int) -> list[Pipeline]:
    """Guarantee a cheap zero-shot baseline in the shortlist (replacing the last pick when full)."""
    if any(_is_zero_shot(c) for c in picked):
        return picked
    zs = prior_rank(ctx, [c for c in candidates if _is_zero_shot(c)])
    if not zs:
        return picked
    keep = picked if len(picked) < max_n else picked[:max(0, max_n - 1)]
    return keep + [zs[0]]


def llm_shortlist(ctx, candidates, max_n: int = 6, manage_models: bool = True,
                  tie_eps: float = 0.005) -> list[Pipeline]:
    """Ask the local LLM which candidates to measure; any failure or unknown id -> prior_rank(...)[:max_n]."""
    candidates = list(candidates)
    by_id = {c.id: c for c in candidates}
    spec = ctx.spec
    prompt = SHORTLIST_PROMPT.format(
        window=ctx.window_s, eps=f"{tie_eps:g}", metric=spec.target.metric, concept=spec.concept,
        description=spec.description, question=spec.question.strip(), floor=spec.target.floor,
        rows=_candidate_rows(ctx, candidates), max_n=max_n)
    picked, reason, why_fallback = None, None, None
    try:
        ensure_model(ctx, ctx.llm_model, manage_models)
        resp = ctx.client(ctx.llm_model).infer(InferRequest(task="chat_json", texts=[prompt],
                                                            params={"max_tokens": 512}))
        ans = resp.artifacts["json"]
        ids = ans["ids"]
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise ValueError(f"'ids' must be a non-empty list of strings, got {ids!r}")
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise ValueError(f"unknown candidate ids {unknown}")
        picked = [by_id[i] for i in dict.fromkeys(ids)][:max_n]
        reason = ans.get("reason")
    except Exception as e:   # the LLM is advisory: never let it block a bake-off
        why_fallback = f"{type(e).__name__}: {e}"
        log.warning("LLM shortlist failed (%s); using prior_rank", why_fallback)
        picked = prior_rank(ctx, candidates)[:max_n]
    out = _with_zero_shot(ctx, picked, candidates, max_n)
    ctx.store.log(ctx.concept, "planner", {"planner": "llm", "ids": [c.id for c in out], "reason": reason,
                                           "fallback": why_fallback, "n_candidates": len(candidates)})
    return out
