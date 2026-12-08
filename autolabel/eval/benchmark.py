"""Benchmark on the frozen test split, and the gate a trained student must pass to enter the registry.

Why a separate split: the bake-off fits calibration and prefilter thresholds on the seed videos it scores, so
its numbers are in-sample. The test split (channel-disjoint, never trained on, never used to fit anything) is
where pipelines are compared honestly: nothing is fitted on it here. A cascade that still has only a target
recall gets its threshold from seed GT, never from the split being scored; when its prefilter is a concept
student (trained on that seed GT), from the student's out-of-fold seed scores (orchestrator.crossfit), so the
threshold keeps the target recall on windows the head never saw.

Promotion: only on an identity-checked test-split report. A student enters the registry overlay
(data/registry.local.yaml, never configs/) only if its finite benchmark metric meets spec.target.floor
and beats the previously promoted student by spec.target.promote_margin; the
previous student is compared as scored in the same report (callers add it: agent.benchmark_pipelines), and its
stored metric is used only when it was measured on the same evaluation set (split, videos, GT windows). If the
student also beats the champion pipeline in the same report by that margin, it becomes the champion. A promoted
student is then a candidate (classifier, or cascade prefilter) in the next bake-off.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import logging
import math
import time
from pathlib import Path

import yaml

from autolabel.config import resolve
from autolabel.eval.metrics import fit_fusion, is_fused
from autolabel.eval.thresholds import readiness, readiness_markdown, video_sources
from autolabel.models.registry import ModelEntry, artifact_sha256
from autolabel.orchestrator.bakeoff import (calibrate_prefilter, evaluate_pipeline, fmt, gt_labels, gt_video_ids,
                                            label_counts, upsert_scores, write_json)
from autolabel.orchestrator.crossfit import NoTrainingManifest, crossfit, is_concept_student
from autolabel.orchestrator.executor import Executor
from autolabel.orchestrator.pipeline import Pipeline
from autolabel.schema import UNSURE
from autolabel.store import now

log = logging.getLogger(__name__)

ENTRY_FIELDS = {f.name for f in dataclasses.fields(ModelEntry)}


# ---- students on disk ------------------------------------------------------------------------------------------
def find_student_yaml(ctx, model_id: str, report: dict | None = None) -> tuple[dict, Path] | None:
    """The trainer's model.yaml for model_id: report["students"][id]["model_yaml"], else a search under
    data/models/<concept>/ (the trainer writes <version dir>/model.yaml)."""
    hint = (((report or {}).get("students") or {}).get(model_id) or {}).get("model_yaml")
    paths = [Path(hint)] if hint else []
    base = ctx.paths.models / ctx.concept
    if base.exists():
        paths += sorted(base.glob("*/model.yaml")) + sorted(base.rglob("model.yaml"))
    seen: set[Path] = set()
    for p in paths:
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        try:
            with open(p) as f:
                d = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError) as e:
            log.warning("skipping unreadable %s (%s)", p, e)
            continue
        if isinstance(d, dict) and d.get("id") == model_id:
            return d, p
    return None


def entry_from_yaml(d: dict, model_id: str, extra_metrics: dict | None = None) -> ModelEntry:
    kw = {k: v for k, v in d.items() if k in ENTRY_FIELDS and k != "id"}
    if extra_metrics:
        kw["metrics"] = {**(kw.get("metrics") or {}), **extra_metrics}
    return ModelEntry(id=model_id, **kw)


def _register_students(ctx, pipelines: list[Pipeline]) -> tuple[dict[str, dict], list[str]]:
    """Make not-yet-promoted students resolvable for this benchmark (in memory; the caller removes them again,
    so a rejected student never becomes a bake-off candidate) and describe every student in the run."""
    students: dict[str, dict] = {}
    temporary: list[str] = []
    ids = {p.id for p in pipelines}
    for p in pipelines:
        for m in p.models():
            found = None
            if m not in ctx.registry:
                found = find_student_yaml(ctx, m)
                if found is None:
                    for t in temporary:
                        ctx.registry.entries.pop(t, None)
                    raise KeyError(f"model {m!r} is neither in the registry nor a trained student under "
                                   f"{ctx.paths.models / ctx.concept}")
                ctx.registry.entries[m] = entry_from_yaml(found[0], m)
                temporary.append(m)
            if ctx.registry[m].adapter == "student" and m not in students:
                found = found or find_student_yaml(ctx, m)
                students[m] = {"model_yaml": str(found[1]) if found else None,
                               "pipeline_id": f"student:{m}" if f"student:{m}" in ids else None}
    return students, temporary


# ---- fused pipelines ----------------------------------------------------------------------------------------------
def fit_fused(ctx, ex: Executor, p: Pipeline, seed_gt: dict | None, oof) -> str:
    """Fit a fused pipeline's calibration (metrics.fit_fusion: VLM score + student prefilter score) on SEED GT, never
    on the split being scored. A concept student prefilter contributes its out-of-fold seed scores (crossfit), so
    the weights are fitted on scores the head did not train on; without them the pipeline stays unfitted (every
    window unscored) and the note says why. Returns the note."""
    pre = p.prefilter
    student = is_concept_student(ctx, pre.model)
    if not seed_gt:
        return "fusion not fitted: no seed GT"
    if student and not isinstance(oof, dict):
        return f"fusion not fitted ({oof or 'no out-of-fold seed scores'})"
    if student:
        ex.override_scores(pre.model, oof["scores"])
    try:
        rows = ex.run(p, list(seed_gt), kind="benchmark", write=False)["rows"]
    finally:
        if student:
            ex.override_scores(pre.model, None)
    positive = ctx.spec.positive_label
    cls, prs, ys = [], [], []
    for r in rows:
        labs = seed_gt.get(r["video_id"]) or []
        i = r["window_id"]
        pre_s = (r.get("stage_scores") or {}).get("prefilter")
        if i >= len(labs) or labs[i] in (None, UNSURE) or "classifier" not in r["reached"] \
                or r["raw_score"] is None or pre_s is None:
            continue
        cls.append(float(r["raw_score"]))
        prs.append(float(pre_s))
        ys.append(labs[i] == positive)
    cal = fit_fusion(cls, prs, ys)
    if cal is None:
        return "fusion not fitted: seed windows reaching the classifier have a single class"
    src = f"out-of-fold seed scores ({oof['k']} channel folds)" if student else "seed scores"
    cal["fit"] = {"n": len(ys), "pos": int(sum(ys)), "prefilter": src}
    p.calibration = cal
    return (f"fused on seed GT ({len(ys)} windows, prefilter {src}): sigmoid({cal['a']:.3f} logit(vlm) + "
            f"{cal['c']:.3f} logit(student) + {cal['b']:.3f})")


# ---- benchmark --------------------------------------------------------------------------------------------------
def _unique(path: Path) -> Path:
    k, out = 2, path
    while out.exists() or out.with_suffix(".md").exists():
        out = path.with_name(f"{path.stem}-{k}{path.suffix}")
        k += 1
    return out


def benchmark_markdown(rep: dict) -> str:
    lines = [f"# Benchmark {rep['run_id']} ({rep['concept']}, split {rep['split']})", "",
             f"{rep['n_videos']} videos, {rep['n_windows']} GT windows ({rep['n_pos']} positive); nothing is fitted "
             f"on this split. Target {rep['metric']}.", "",
             "| pipeline | AP | AUC | F1 | seg F1 | VLM share of windows | GPU s per video-minute | calibration |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rep["pipelines"]:
        m = r["metrics"]
        c = r["pipeline"].get("calibration")
        cal = f"platt ({c.get('x') or 'raw'})" if c else "none"   # stored as fitted; a missing "x" is "raw"
        lines.append(f"| {r['id']} | {fmt(m.get('ap'))} | {fmt(m.get('auc'))} | {fmt(m.get('f1'))} | "
                     f"{fmt(r['segments'].get('seg_f1'))} | {fmt(r['vlm_share'], pct=True)} | "
                     f"{r['gpu_sec_per_video_min']:.2f} | {cal} |")
    notes = [f"- {r['id']}: {n}" for r in rep["pipelines"] for n in r.get("notes") or []]
    if notes:
        lines += ["", *notes]
    lines += readiness_markdown(rep)
    return "\n".join(lines) + "\n"


def benchmark(ctx, pipelines, split: str = "test", executor: Executor | None = None) -> dict:
    """Evaluate pipelines (as given: their calibration and thresholds) on the split's GT videos; returns the report."""
    store, concept = ctx.store, ctx.concept
    ps = [Pipeline.from_dict(p) if isinstance(p, dict) else copy.deepcopy(p) for p in pipelines]
    if not ps:
        raise ValueError("benchmark needs at least one pipeline")
    ids = [p.id for p in ps]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate pipeline ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    students, temporary = _register_students(ctx, ps)
    try:
        ex = executor or Executor(ctx)
        vids = gt_video_ids(ctx, store.split_videos(concept, split))
        if not vids:
            raise ValueError(f"no {split}-split videos with GT for {concept}")
        run_id = store.new_run(concept, "benchmark", None, {"split": split, "videos": vids, "pipelines": ids})
        try:
            return _benchmark(ctx, ex, run_id, split, vids, ps, students)
        except BaseException as e:
            store.finish_run(run_id, "failed", {"error": f"{type(e).__name__}: {e}"})
            raise
    finally:   # promotion re-adds a passing student through the registry overlay
        for m in temporary:
            ctx.registry.entries.pop(m, None)


def _benchmark(ctx, ex: Executor, run_id: str, split: str, vids: list[str], ps: list[Pipeline],
               students: dict) -> dict:
    store, concept, metric = ctx.store, ctx.concept, ctx.spec.target.metric
    ex.prepare(vids)
    gt = gt_labels(ctx, vids)
    pos, neg = label_counts(ctx, gt)
    if not pos or not neg:
        raise ValueError(f"benchmark needs GT positive and negative windows on split {split}; got {pos} positive "
                         f"and {neg} negative")
    seed_gt = None
    sources = video_sources(ctx, gt)   # readiness is also checked per data source (YouTube, bathroom camera, ...)
    oof: dict[str, dict | str] = {}   # student -> crossfit result, or why it has none
    results = []
    for p in ps:
        ctx.check_stop()
        notes = []
        pre = p.prefilter
        if pre is not None and "recall" in pre.params and pre.params.get("thr") is None:
            if seed_gt is None:   # fit thresholds on seed GT only, never on the split being scored
                seed = gt_video_ids(ctx, store.split_videos(concept, "seed"))
                ex.prepare(seed)
                seed_gt = gt_labels(ctx, seed)
            student = is_concept_student(ctx, pre.model)
            if seed_gt and student and pre.model not in oof:
                try:
                    oof[pre.model] = crossfit(ctx, ctx.registry[pre.model], list(seed_gt),
                                              manage_models=ex.manage_models)
                except NoTrainingManifest as e:
                    oof[pre.model] = str(e)
            if not seed_gt:
                thr = None
                notes.append("no seed GT to calibrate the prefilter: every window reaches the classifier")
            elif student and isinstance(oof[pre.model], str):   # in-sample student scores would bias thr upward
                thr = None
                notes.append(f"prefilter not calibrated ({oof[pre.model]}): every window reaches the classifier")
            elif student:
                ex.override_scores(pre.model, oof[pre.model]["scores"])
                try:
                    thr = calibrate_prefilter(ctx, ex, p, seed_gt, force=False)
                finally:
                    ex.override_scores(pre.model, None)
                notes.append(f"prefilter thr {thr:.4g} calibrated on out-of-fold seed scores "
                             f"({oof[pre.model]['k']} channel folds of {oof[pre.model]['dataset_id']})"
                             if thr is not None else "no scored seed GT positive: every window reaches the classifier")
            else:
                thr = calibrate_prefilter(ctx, ex, p, seed_gt, force=False)
                notes.append(f"prefilter thr {thr:.4g} calibrated on seed GT" if thr is not None
                             else "no scored seed GT positive: every window reaches the classifier")
        if pre is not None and is_fused(p.calibration) and "a" not in p.calibration:
            if seed_gt is None:
                seed = gt_video_ids(ctx, store.split_videos(concept, "seed"))
                ex.prepare(seed)
                seed_gt = gt_labels(ctx, seed)
            if is_concept_student(ctx, pre.model) and seed_gt and pre.model not in oof:
                try:
                    oof[pre.model] = crossfit(ctx, ctx.registry[pre.model], list(seed_gt),
                                              manage_models=ex.manage_models)
                except NoTrainingManifest as e:
                    oof[pre.model] = str(e)
            notes.append(fit_fused(ctx, ex, p, seed_gt, oof.get(pre.model)))
        if p.calibration is None:
            notes.append("uncalibrated: raw score used as probability (sigmoid if outside 0..1)")
        r = evaluate_pipeline(ctx, ex, p, gt, kind="benchmark", fit=False, keep_scores=True)
        r["readiness"] = readiness(ctx, gt, r.pop("scores"), sources)
        r.update(value=r["metrics"].get(metric), thr=pre.params.get("thr") if pre else None, notes=notes)
        results.append(r)
        log.info("benchmark %s: %s=%s", p.id, metric, fmt(r["value"]))
    by_id = {r["id"]: r for r in results}
    for s in students.values():
        s["value"] = by_id[s["pipeline_id"]]["value"] if s.get("pipeline_id") in by_id else None

    json_path = _unique(ctx.paths.reports / f"benchmark-{time.strftime('%Y%m%d-%H%M%S')}.json")
    md_path = json_path.with_suffix(".md")
    report = {"run_id": run_id, "kind": "benchmark", "concept": concept, "split": split, "created_at": now(),
              "spec_version": ctx.spec.version, "positive_label": ctx.spec.positive_label,
              "fps": ctx.fps, "window_s": ctx.window_s,
              "gt_sha256": hashlib.sha256(json.dumps(gt, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
              "model_fingerprints": {mid: ctx.registry[mid].fingerprint() for p in ps for mid in p.models()},
              "videos": list(gt), "n_videos": len(gt), "n_windows": pos + neg, "n_pos": pos, "n_neg": neg,
              "metric": metric, "pipelines": results, "students": students,
              "oof": {m: ({k: v for k, v in o.items() if k != "scores"} if isinstance(o, dict) else {"error": o})
                      for m, o in oof.items()},
              "paths": {"json": str(json_path), "md": str(md_path)}}
    write_json(json_path, report)
    md_path.write_text(benchmark_markdown(report))
    for r in results:
        upsert_scores(ctx, r, "benchmark")
    store.finish_run(run_id, "done", {"split": split, "metric": metric, "report": str(json_path),
                                      "results": {r["id"]: r["value"] for r in results}})
    store.log(concept, "benchmark", {"run_id": run_id, "split": split, "report": str(json_path),
                                     "results": {r["id"]: r["value"] for r in results},
                                     "readiness": {r["id"]: r["readiness"]["verdict"] for r in results}})
    return report


# ---- promotion ---------------------------------------------------------------------------------------------------
PROMOTE_SPLIT = "test"   # seed is the students' own training data, pool GT is hidden: neither may promote


def eval_set(report: dict) -> dict:
    """Evaluation identity, including actual labels/coverage and window geometry, not just class counts."""
    vids = sorted(report.get("videos") or [])
    return {"split": report.get("split"), "n_videos": len(vids), "n_windows": report.get("n_windows"),
            "n_pos": report.get("n_pos"), "videos_sha1": hashlib.sha1(json.dumps(vids).encode()).hexdigest(),
            **{k: report.get(k) for k in ("concept", "metric", "spec_version", "positive_label", "fps", "window_s",
                                         "gt_sha256")}}


def _metric_value(value) -> float | None:
    """All currently supported promotion metrics are finite numbers in [0, 1]."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and 0 <= number <= 1 else None


def promote_student(ctx, model_id: str, report: dict) -> dict:
    """Gate: matching test report and artifacts; finite student metric >= floor and previous student's + margin.
    The previous student is scored in this report, or its stored metric must use the same eval_set.

    Passed -> registry overlay entry + state "students"; also beats the champion pipeline in this report by the
    margin -> state "champion" = the student pipeline. Every decision is logged as a "promotion" event."""
    spec, store, concept = ctx.spec, ctx.store, ctx.concept
    metric, margin = spec.target.metric, float(spec.target.promote_margin)
    pid = f"student:{model_id}"
    by_id = {r["id"]: r for r in report.get("pipelines") or []}
    decision: dict = {"model_id": model_id, "pipeline_id": pid, "metric": metric, "margin": margin,
                      "split": report.get("split"), "report": (report.get("paths") or {}).get("json")}

    def done(promoted: bool, reason: str) -> dict:
        decision.update(promoted=promoted, reason=reason)
        store.log(concept, "promotion", decision)
        log.info("promotion %s: %s (%s)", model_id, "PROMOTED" if promoted else "rejected", reason)
        return decision

    if report.get("split") != PROMOTE_SPLIT:
        return done(False, f"promotion needs a benchmark on the {PROMOTE_SPLIT} split, this report is on split "
                           f"{report.get('split')!r} (seed is the student's training data, pool GT is hidden)")
    r = by_id.get(pid)
    if r is None or r.get("value") is None:
        return done(False, f"{pid} has no {metric} in the benchmark report")
    expected = {"kind": "benchmark", "concept": concept, "metric": metric, "spec_version": spec.version,
                "positive_label": spec.positive_label, "fps": ctx.fps, "window_s": ctx.window_s}
    for key, value in expected.items():
        if report.get(key) != value:
            return done(False, f"benchmark {key} must be {value!r}, got {report.get(key)!r}; run a new benchmark")
    digest = report.get("gt_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return done(False, "benchmark has no valid GT fingerprint; run a new benchmark")
    if any(not isinstance(report.get(k), int) or isinstance(report[k], bool) or report[k] <= 0
           for k in ("n_pos", "n_neg")):
        return done(False, "benchmark needs positive and negative human GT windows")
    value = _metric_value(r["value"])
    if value is None:
        return done(False, f"{pid} has an invalid {metric}; expected a finite value in [0, 1]")
    decision["value"] = value
    if value < spec.target.floor:
        return done(False, f"{metric} {value:.4f} is below target floor {spec.target.floor:g}")
    here = eval_set(report)
    students = list(store.get_state(concept, "students", []) or [])
    if any(s.get("id") == model_id for s in students):
        return done(False, f"{model_id} is already promoted")
    if students:
        prev = students[-1]
        pr = by_id.get(f"student:{prev['id']}")
        if pr is not None and pr.get("value") is not None:
            prev_value, source = _metric_value(pr["value"]), "report"
        else:   # not scored here: its stored metric counts only if measured on this very evaluation set
            then = prev.get("eval_set")
            if not then:
                why = "no recorded evaluation set"
            elif then != here:
                why = f"measured on split {then.get('split')!r}, {then.get('n_videos')} other/changed videos"
            elif prev.get("metric_name", metric) != metric or prev.get("metric") is None:
                why = f"its metric is {prev.get('metric_name')!r}, not {metric!r}"
            else:
                why = None
            if why:
                decision["previous"] = {"id": prev["id"], "value": prev.get("metric"), "source": "state",
                                        "eval_set": then}
                return done(False, f"previous student {prev['id']} is not scored in this report and its stored "
                                   f"metric is not comparable ({why}; this report: {metric} on split "
                                   f"{here['split']!r}, {here['n_videos']} videos): benchmark student:{prev['id']} "
                                   f"alongside {pid}")
            prev_value, source = _metric_value(prev["metric"]), "state"
        if prev_value is None:
            return done(False, f"previous student {prev['id']} has an invalid {metric}; benchmark it again")
        decision["previous"] = {"id": prev["id"], "value": prev_value, "source": source}
        if value < prev_value + margin:
            return done(False, f"{metric} {value:.4f} < previous student {prev['id']} {prev_value:.4f} + margin "
                               f"{margin:g}")
    found = find_student_yaml(ctx, model_id, report)
    if found is None:
        return done(False, f"model.yaml for {model_id} not found under {ctx.paths.models / concept}")
    d, path = found
    try:
        entry = entry_from_yaml(d, model_id, {"benchmark": {"split": report.get("split"), metric: value,
                                                            "report": decision["report"]}})
    except TypeError as e:
        return done(False, f"{path} is not a valid registry entry: {e}")
    if entry.concept != concept or entry.adapter != "student" or spec.label_type not in entry.label_types:
        return done(False, f"{path} is not a student for {concept} / {spec.label_type}")
    if (report.get("model_fingerprints") or {}).get(model_id) != entry.fingerprint():
        return done(False, "student serving configuration changed or was not fingerprinted; benchmark it again")
    if entry.params.get("weights_sha256"):
        try:
            actual_digest = artifact_sha256(resolve(entry.params["weights"]))
        except (KeyError, OSError) as exc:
            return done(False, f"student weights are unavailable: {exc}")
        if actual_digest != entry.params["weights_sha256"]:
            return done(False, "student weights changed since training/benchmark; checksum mismatch")
    feature = entry.params.get("feature_model")
    if entry.params.get("feature_fingerprint") and (feature not in ctx.registry or
            ctx.registry[feature].fingerprint() != entry.params["feature_fingerprint"]):
        return done(False, "student feature model changed since training; restore it or retrain")
    pipeline = r.get("pipeline") or {}
    stages = pipeline.get("stages") or []
    if (pipeline.get("id") != pid or pipeline.get("label_type") != spec.label_type or len(stages) != 1
            or stages[0].get("model") != model_id or stages[0].get("role") != "classifier"
            or stages[0].get("task") != "classify_windows"):
        return done(False, f"benchmark pipeline does not describe the standalone student {model_id}")
    ctx.registry.add_overlay(entry)
    students.append({"id": model_id, "metric": value, "metric_name": metric, "eval_set": here, "ts": now()})
    store.set_state(concept, "students", students)
    decision.update(model_yaml=str(path), overlay=str(ctx.registry.overlay_path))

    champ = store.get_state(concept, "champion") or store.get_state(concept, "current_pipeline")
    cid = champ.get("id") if isinstance(champ, dict) else None
    cr = by_id.get(cid) if cid else None
    reason = "first promoted student" if not students[:-1] else \
        f"beats previous student {decision['previous']['id']} by >= {margin:g}"
    champion_value = _metric_value(cr.get("value")) if cr is not None else None
    if cid and cid != pid and champion_value is not None:
        beaten = value >= champion_value + margin
        decision["champion"] = {"id": cid, "value": champion_value, "beaten": beaten}
        if beaten:
            store.set_state(concept, "champion", r["pipeline"])
            decision["new_champion"] = pid
            reason += f"; new champion (beats {cid} {float(cr['value']):.4f})"
    else:
        decision["champion"] = {"id": cid, "value": None, "beaten": False}
        reason += f"; champion {cid or '(none)'} not in this report, champion unchanged"
    return done(True, reason)
