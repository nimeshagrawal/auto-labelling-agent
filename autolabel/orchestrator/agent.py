"""The agent: a deterministic, resumable executor of the whole concept data-engine loop.

    [discover -> screen -> fetch]                      (with_sourcing only)
    splits -> prepare -> bakeoff -> label -> qc_route -> qc_export -> review
           -> feedback -> rerank -> [dataset -> train -> benchmark -> promote] -> report

The default loop labels only and never trains: the engine auto-labels with the model library, the bakeoff step
makes the first choice in the concept's selection mode (few-shot: measured on seed GT; zero-shot: chosen from priors
with no GT; orchestrator.selection), and from then on the rerank step re-ranks the library on the reviewers' recent
verdicts and switches the labelling pipeline when another one is clearly better (orchestrator.ranker). The bakeoff
step runs only while there is no current pipeline, when forced, or (mode auto) to upgrade a zero-shot start to the
few-shot bake-off once the seed split has enough GT. The training steps (dataset, train, benchmark, promote) stay
available but are off unless runtime.yaml `loop.training: true` or run_loop(training=True).

Box / mask concepts (label_type bbox_track / mask) run the same steps through autolabel.boxes: label = a BoxExecutor
label run (window rows carrying the boxes), qc_export = one JSONL line per box of the routed windows, review = wait
for box verdicts (accept / reject / correct / missed), feedback = verdict summary, rerank = AP50 on the verdicts.

Why deterministic: every judgement call already lives inside a step (the bake-off planner, QC routing, the
ranker's switch rule, the promotion rule), so the loop itself is a fixed sequence. A round is reproducible and auditable: one
`loop_step` event per step, with its result or error.

Why resumable: steps take minutes to hours on GPU1 and the human review in the middle can take days. Progress
is persisted in store state "loop" after every step, so a crash, a STOP file or an unanswered review costs
nothing: the next `run_loop` call continues from the first step that is not done. The review step waits until
every window routed to review has a verdict (a partial import does not end the wait) unless the caller passes
accept_partial=True. A round whose steps are all done is archived in `history` and the next plain call starts a
new round (re-label the pool with what the feedback learned and the pipeline the ranker chose). Explicitly listed
steps always re-run, and every later step they invalidate is marked "stale" so the following plain call redoes it.

Batches: run_loop(videos=[...]) at the start of a fresh round labels only those pool videos (the engine service
labels each ingested batch on its own); the round keeps them in `videos`, so a plain resume works on the same
batch, and asking for other videos while the round's label run exists is a RoundConflict instead of a silent
re-label. videos=None labels the whole pool, as before.

Resource hygiene (shared box): RAM headroom is checked before heavy steps, only one loop per data dir runs at a
time (flock on data/.loop.lock via loop_lock, which the standalone GPU commands `label`, `bakeoff`, `benchmark`,
`rerank` and `prepare` take too: they all share GPU1 and the compose project), and the model containers the loop
started are stopped whenever it exits (done, waiting for humans, stopped or failed) so GPU1 is never held while
nothing computes; containers that were already running when it began are left alone.

Step modules are imported lazily inside each step: they stay optional at import time and tests replace them.
"""
from __future__ import annotations

import copy
import dataclasses
import fcntl
import json
import math
import os
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from autolabel import resources
from autolabel.orchestrator.pipeline import Pipeline, Stage
from autolabel.store import now

STATE_KEY = "loop"
SOURCING_STEPS = ("discover", "screen", "fetch")
CORE_STEPS = ("splits", "prepare", "bakeoff", "label", "qc_route", "qc_export", "review", "feedback", "boxes",
              "rerank", "dataset", "train", "benchmark", "promote", "report")
TRAINING_STEPS = ("dataset", "train", "benchmark", "promote")   # off by default (runtime.yaml loop.training)
LABEL_STEPS = tuple(s for s in CORE_STEPS if s not in TRAINING_STEPS)
ALL_STEPS = SOURCING_STEPS + CORE_STEPS
HEAVY_STEPS = frozenset({"prepare", "bakeoff", "train"})   # need RAM headroom on the shared box
IN_REPO_TRAINERS = ("student", "temporal_head")   # trainers whose result is a student registry entry
CASCADE_RECALL = 0.95   # student prefilter keeps this recall of seed GT positives (trial: VLM on 45% of windows)
HISTORY_KEEP = 20


class RoundConflict(ValueError):
    """run_loop(videos=...) names other videos than the open round already labelled (finish or drop that round)."""


class WaitingForReview(Exception):
    """Raised by the review step while humans have not answered: the loop pauses cleanly, nothing failed."""

    def __init__(self, info: dict):
        super().__init__("waiting for review")
        self.info = info


@dataclass
class LoopState:
    """What a step sees: the persisted round (`loop`, JSON) plus this call's options and in-process objects."""
    loop: dict
    simulate_review: bool = False
    approve_gb: float | None = None
    models: list[str] | None = None
    planner: str = "deterministic"
    cache: dict = field(default_factory=dict)   # this process only (e.g. the full benchmark report)
    accept_partial: bool = False   # review: continue with the verdicts so far instead of waiting for the rest
    training: bool = False         # this round includes dataset -> train -> benchmark -> promote
    force_bakeoff: bool = False    # run the bake-off even though a current pipeline exists
    explicit: list[str] | None = None   # steps the caller listed (a listed bakeoff is forced)

    @property
    def round(self) -> int:
        return int(self.loop["round"])

    def need(self, key: str, producer: str):
        v = self.loop.get(key)
        if not v:
            raise RuntimeError(f"loop round {self.round} has no {key}: run the {producer!r} step first")
        return v


# ---- steps: (ctx, state) -> JSON-able result ---------------------------------------------------------------
def step_discover(ctx, st: LoopState):
    from autolabel.sourcing.youtube import discover

    return {"discovered": discover(ctx)}


def step_screen(ctx, st: LoopState):
    import importlib
    import logging

    funnel = importlib.import_module("autolabel.screening.funnel")

    # The screen's text LLM (llm.model) and storyboard model must be up. A label step may have swapped them out for
    # the window labeller on GPU1 (reviso-9b labels, qwen3vl-8b screens: both do not fit at once); run_screen alone
    # would then silently fall back to keywords. A model that cannot start still degrades as before (warnings).
    for m in dict.fromkeys([ctx.llm_model, getattr(funnel, "SB_MODEL", None)]):
        if m and m in ctx.registry:
            try:
                importlib.import_module("autolabel.orchestrator.executor").ensure_model(ctx, m)
            except Exception as e:   # noqa: BLE001 - the screen reports the degraded run itself
                logging.getLogger(__name__).warning("screen: could not start %s (%s)", m, e)
    out = funnel.run_screen(ctx)
    if isinstance(out, dict):   # per-video decisions live in the store and the screen report, not in loop state
        out = {k: v for k, v in out.items() if k != "decisions"}
    return out


def step_fetch(ctx, st: LoopState):
    from autolabel.sourcing.youtube import fetch_accepted

    return fetch_accepted(ctx, approve_gb=st.approve_gb)


def step_splits(ctx, st: LoopState):
    from autolabel.datasets.splits import assign_splits

    return assign_splits(ctx)


def round_pool_videos(ctx, st: LoopState) -> list[str]:
    """The pool videos this round labels: the round's `videos` (each must be in the pool split), else the pool.

    A batch with videos outside the pool fails the step. While the round has no label run yet, the bad batch is
    also dropped from the round, so it cannot wedge the loop: a plain resume then labels the whole pool, and
    run_loop(videos=[...]) sets a corrected batch."""
    pool = ctx.store.split_videos(ctx.concept, "pool")
    want = st.loop.get("videos")
    if not want:
        return pool
    bad = sorted(set(want) - set(pool))
    if bad:
        splits = ctx.store.splits(ctx.concept)
        dropped = not st.loop.get("label_run")
        if dropped:
            st.loop["videos"] = None
        raise RuntimeError(f"{len(bad)} video(s) of this round are not in the pool split: "
                           + ", ".join(f"{v} ({splits.get(v) or 'no split'})" for v in bad[:10])
                           + ". Only pool videos are labelled: ingest or import them, then run the 'splits' step"
                           + ("; the batch was dropped from the round (a plain resume labels the whole pool, or "
                              "pass the corrected videos)" if dropped else ""))
    return [v for v in pool if v in set(want)]


def step_prepare(ctx, st: LoopState):
    from autolabel.orchestrator.executor import Executor

    by = {sp: ctx.store.split_videos(ctx.concept, sp) for sp in ("seed", "pool", "test")}
    if st.loop.get("videos"):   # a batch round: seed + test (bake-off / benchmark) and only its pool videos
        by["pool"] = round_pool_videos(ctx, st)
    vids = [v for sp in by.values() for v in sp]
    if not vids:
        raise RuntimeError("no videos in the seed/pool/test splits: import videos, then run the 'splits' step")
    out = Executor(ctx).prepare(vids) or {}   # {vid: {frames, clips}} for the videos that needed it
    return {"videos": {sp: len(v) for sp, v in by.items()}, "newly_prepared": len(out),
            "already_prepared": len(vids) - len(out)}


def bakeoff_skipped(ctx, st: LoopState) -> str | None:
    """Why the bake-off step does nothing this time (None = it runs): once a current pipeline exists, the ranker
    chooses from review feedback; a forced or explicitly listed bake-off still re-selects, and in selection mode auto
    a concept that started zero-shot is upgraded to the few-shot bake-off once its seed split has enough GT."""
    if st.force_bakeoff or (st.explicit and "bakeoff" in st.explicit):
        return None
    cur = ctx.store.get_state(ctx.concept, "current_pipeline")
    if not cur:
        return None
    if _upgrade_due(ctx, st):
        return None
    return (f"current pipeline {cur.get('id') if isinstance(cur, dict) else cur} exists; reranking on review "
            "feedback chooses from here (force with --force-bakeoff or by listing the step)")


def _upgrade_due(ctx, st: LoopState) -> bool:
    """selection.upgrade_due, computed once per round (bakeoff_skipped runs for the RAM check and in the step)."""
    if "upgrade_due" not in st.cache:
        from autolabel.orchestrator.selection import upgrade_due

        st.cache["upgrade_due"] = upgrade_due(ctx)
    return st.cache["upgrade_due"]


def step_bakeoff(ctx, st: LoopState):
    from autolabel.orchestrator.bakeoff import run_bakeoff
    from autolabel.orchestrator.planner import enumerate_candidates

    why = bakeoff_skipped(ctx, st)
    if why:
        return {"skipped": True, "reason": why}
    upgrade = (bool(ctx.store.get_state(ctx.concept, "current_pipeline")) and not st.force_bakeoff
               and not (st.explicit and "bakeoff" in st.explicit))
    candidates = enumerate_candidates(ctx, include=st.models)
    try:
        report = run_bakeoff(ctx, None, candidates, st.planner, **({"mode": "few_shot"} if upgrade else {}))
    except Exception as e:
        if not upgrade or isinstance(e, resources.Stopped):
            raise
        # the zero-shot pipeline still labels: a failed upgrade is retried next round, it does not stop the loop
        msg = f"upgrade to few_shot failed ({type(e).__name__}: {e}); the zero-shot pipeline keeps labelling"
        ctx.store.log(ctx.concept, "selection_upgrade", {"ok": False, "error": msg})
        return {"skipped": True, "reason": msg, "upgrade": "failed"}
    if isinstance(report, dict) and isinstance(report.get("candidates"), list):   # the full report is on disk
        report = {**{k: v for k, v in report.items() if k not in ("candidates", "videos", "chosen_pipeline")},
                  "values": {c.get("id"): c.get("value") for c in report["candidates"] if isinstance(c, dict)}}
    out = {"candidates": len(candidates), "report": report}
    if upgrade:
        out["upgrade"] = "zero_shot -> few_shot: the seed split now has enough GT"
        ctx.store.log(ctx.concept, "selection_upgrade", {"ok": True, "chosen": (report or {}).get("chosen")})
    return out


def is_box_concept(ctx) -> bool:
    """bbox_track / mask concepts label with autolabel.boxes (BoxExecutor, box review files, box verdicts)."""
    return ctx.spec.label_type in ("bbox_track", "mask")


def step_label(ctx, st: LoopState):
    pipe = current_pipeline(ctx)
    vids = round_pool_videos(ctx, st)
    if not vids:
        raise RuntimeError("no pool videos to label: import or source videos, then run the 'splits' step")
    import importlib

    rk = importlib.import_module("autolabel.orchestrator.ranker")   # tests may stand in a partial module
    # the prompt this run is answered with: rerank shadow-scores with it, not with the notes the feedback step adds
    # from this run's own false positives
    snap = rk.prompt_snapshot(ctx) if hasattr(rk, "prompt_snapshot") else None
    if is_box_concept(ctx) or pipe.is_box:
        from autolabel.boxes.executor import label_run

        out = label_run(ctx, pipe, vids)
    else:
        from autolabel.orchestrator.executor import Executor

        out = Executor(ctx).run(pipe, vids, kind="label", **({"params": snap} if snap is not None else {}))
    if snap is not None and hasattr(rk, "record_label_prompt"):
        rk.record_label_prompt(ctx, out["run_id"], snap)
    st.loop["label_run"] = out["run_id"]
    rows = out.get("rows")
    return {"run_id": out["run_id"], "pipeline": pipe.id, "videos": len(vids),
            "rows": len(rows) if isinstance(rows, (list, tuple)) else rows, "cost": out.get("cost"),
            "stats": out.get("stats")}


def step_qc_route(ctx, st: LoopState):
    from autolabel.qc.router import route

    return route(ctx, st.need("label_run", "label"))


def review_paths(ctx, run_id: str) -> dict[str, Path]:
    """Where the review files of a label run live (CSV for the team, Label Studio tasks, simulated answers)."""
    qc = ctx.paths.qc
    return {"csv": qc / f"{run_id}-review.csv", "labelstudio": qc / f"{run_id}-labelstudio",
            "simulated_csv": qc / f"{run_id}-review-simulated.csv", "boxes": qc / f"{run_id}-boxes-review.jsonl"}


def step_qc_export(ctx, st: LoopState):
    from autolabel.qc.reviewfile import export_csv

    run_id = st.need("label_run", "label")
    p = review_paths(ctx, run_id)
    if is_box_concept(ctx):   # one JSONL line per box to accept / reject / correct (plus missed objects)
        from autolabel.boxes.review import export_run

        return {"boxes_review": export_run(ctx, run_id, p["boxes"])}
    out = {"csv": str(p["csv"]), "csv_export": export_csv(ctx, run_id, p["csv"])}
    try:
        from autolabel.qc.labelstudio import export_tasks

        out["labelstudio_export"] = export_tasks(ctx, run_id, p["labelstudio"])
        out["labelstudio"] = str(p["labelstudio"])
    except resources.Stopped:
        raise
    except Exception as e:  # the CSV alone is enough to review; Label Studio is a convenience on top
        out["labelstudio_error"] = f"{type(e).__name__}: {e}"
        _say(f"  warning: Label Studio export failed ({out['labelstudio_error']}); review with {p['csv']}")
    return out


def step_review(ctx, st: LoopState):
    """Simulated: answer the review CSV from hidden GT and import it; windows hidden GT does not cover (sourced
    videos) stay unanswered and do not block. Otherwise pause until every window routed to review has a verdict:
    a partial import (the team sends half the file) keeps the round waiting, so the rest is still fed back.
    st.accept_partial continues with the verdicts so far once there is at least one."""
    from autolabel.qc.router import REVIEW

    run_id = st.need("label_run", "label")
    p = review_paths(ctx, run_id)
    if is_box_concept(ctx):
        return _box_review(ctx, st, run_id, p)
    simulated = None
    if st.simulate_review:
        from autolabel.qc.reviewfile import import_csv
        from autolabel.qc.simulate import REVIEWER, simulate_review_csv

        if any(r["reviewer"] != REVIEWER for r in ctx.store.reviews(run_id)):
            _say("  human reviews exist for this run: using them instead of simulating")
        else:
            if not p["csv"].exists():
                raise RuntimeError(f"{p['csv']} is missing: run the 'qc_export' step first")
            answered = simulate_review_csv(ctx, run_id, p["csv"], p["simulated_csv"])
            imported = import_csv(ctx, run_id, p["simulated_csv"], reviewer=REVIEWER)
            simulated = {"answered": answered, "imported": imported, "csv": str(p["simulated_csv"])}
    rows = ctx.store.reviews(run_id)
    answered = {r["id"] for r in rows}   # prediction ids with at least one verdict
    # routed to review, no verdict yet (a verdict also moves the window to qc_status "reviewed")
    pending = sum(pr["id"] not in answered for pr in ctx.store.predictions(run_id, qc_status=REVIEW))
    if pending and not st.simulate_review and not (st.accept_partial and rows):
        done = (f"{len(answered)} window(s) answered so far, " if answered else "")
        raise WaitingForReview({
            "label_run": run_id, "review_csv": str(p["csv"]), "labelstudio": str(p["labelstudio"]),
            "pending": pending, "answered": len(answered),
            "message": (f"{done}{pending} window(s) of {run_id} await human review: send {p['csv']} (or the "
                        f"Label Studio tasks in {p['labelstudio']}) to the labelling team, import the answers "
                        "with `autolabel qc import`, then re-run `autolabel run` to continue"
                        + (" (`autolabel run --accept-partial` continues with the verdicts so far)"
                           if answered else ""))})
    return {"reviews": len(rows), "answered": len(answered), "pending": pending,
            "partial": bool(pending and rows), "simulated": simulated,
            "verdicts": dict(Counter(str(r["verdict"]) for r in rows)),
            "reviewers": dict(Counter(str(r["reviewer"]) for r in rows))}


def _box_review(ctx, st: LoopState, run_id: str, p: dict):
    """Box concepts: wait until every exported box has a verdict (boxes.review.review_status); accept_partial
    continues with at least one. Simulated review is not available for boxes (no hidden box GT on the pool)."""
    from autolabel.boxes.review import review_status

    if st.simulate_review:
        raise RuntimeError("simulated review is not available for box concepts: review the exported boxes and "
                           "import them with `autolabel boxes review-import FILE`")
    rs = review_status(ctx, run_id)
    path = rs.get("path") or str(p["boxes"])
    if rs["pending"] and not (st.accept_partial and rs["answered"]):
        done = f"{rs['answered']} box(es) answered so far, " if rs["answered"] else ""
        raise WaitingForReview({
            "label_run": run_id, "review_file": path, "pending": rs["pending"], "answered": rs["answered"],
            "message": (f"{done}{rs['pending']} box(es) of {run_id} await review: fill in the verdicts of {path} "
                        f"(accept / reject / correct + box / missed), import them with `autolabel boxes "
                        f"review-import FILE --run {run_id}`, then re-run `autolabel run`"
                        + (" (`autolabel run --accept-partial` continues with the verdicts so far)"
                           if rs["answered"] else ""))})
    return {**rs, "partial": bool(rs["pending"] and rs["answered"])}


def step_feedback(ctx, st: LoopState):
    run_id = st.need("label_run", "label")
    if is_box_concept(ctx):
        from autolabel.boxes.review import feedback

        return feedback(ctx, run_id)
    from autolabel.feedback.loop import apply_feedback

    return apply_feedback(ctx, run_id)


def step_rerank(ctx, st: LoopState):
    """Re-rank the library on this round's (and recent rounds') reviewed windows; may switch current_pipeline."""
    from autolabel.orchestrator.ranker import rerank

    out = rerank(ctx, st.need("label_run", "label"), include=st.models)
    if isinstance(out, dict):   # the per-pipeline table is in the rerank report and state ranking_history
        keep = ("run_id", "metric", "current_before", "current_after", "switched", "budget", "skipped",
                "report_path")
        res = {k: out.get(k) for k in keep if k in out}
        res["reasons"] = (out.get("decision") or {}).get("reasons")
        res["top"] = [(r.get("id"), r.get("value"), r.get("support")) for r in (out.get("ranking") or [])[:5]]
        return res
    return out


def step_dataset(ctx, st: LoopState):
    from autolabel.datasets.build import build_dataset

    info = build_dataset(ctx, [st.need("label_run", "label")])
    st.loop["dataset"] = {k: _jsonable(info.get(k)) for k in ("dataset_id", "version", "manifest", "sha256")}
    return info


def step_train(ctx, st: LoopState):
    from autolabel.training import generate_config, get_trainer

    ds = st.need("dataset", "dataset")
    name = (ctx.cfg.get("training") or {}).get("trainer") or "student"   # runtime.yaml training.trainer
    if name not in IN_REPO_TRAINERS:
        raise ValueError(f"training.trainer {name!r}: the loop trains an in-repo student ({', '.join(IN_REPO_TRAINERS)})")
    trainer = get_trainer(name)
    out_dir = ctx.paths.models / ctx.concept / "runs" / f"{ds['dataset_id']}-{trainer.name}"
    config = generate_config(ctx, ds["manifest"], trainer, out_dir)
    out = trainer.train(ctx, ds["manifest"], config)
    entry = register_student(ctx, out)
    st.loop["student"] = {"id": entry.id, "entry": _jsonable(dataclasses.asdict(entry)), "config": str(config),
                          "dataset_id": ds["dataset_id"], "model_yaml": out.get("model_yaml")}
    return {"model_id": entry.id, "config": str(config), "model_yaml": out.get("model_yaml"),
            "metrics": entry.metrics, "n_train": out.get("n_train"), "n_test": out.get("n_test")}


def step_benchmark(ctx, st: LoopState):
    from autolabel.eval.benchmark import benchmark

    student = _round_student(ctx, st)
    current = current_pipeline(ctx)
    pipes = benchmark_pipelines(ctx, current, student, st.models)
    report = benchmark(ctx, pipes)
    path = ((report.get("paths") or {}).get("json") if isinstance(report, dict) else None) or ""
    if not Path(path).is_file():   # promote may run in a later process: keep the report on disk
        path = ctx.paths.reports / f"{ctx.concept}-loop-r{st.round}-benchmark.json"
        path.write_text(json.dumps(_jsonable(report), indent=1, sort_keys=True))
    st.cache["benchmark_report"] = report
    st.loop["student"]["benchmark"] = str(path)
    results = report.get("pipelines") if isinstance(report, dict) else None
    values = ({r.get("id"): r.get("value") for r in results if isinstance(r, dict)}
              if isinstance(results, list) else report)   # the full report stays in its JSON file
    return {"pipelines": [p.id for p in pipes], "path": str(path), "metric": ctx.spec.target.metric,
            "values": values}


def step_promote(ctx, st: LoopState):
    from autolabel.eval.benchmark import promote_student

    student = _round_student(ctx, st)
    report = st.cache.get("benchmark_report")
    if report is None:   # resumed in a new process: read back what the benchmark step saved
        path = st.loop["student"].get("benchmark")
        if not path or not Path(path).exists():
            raise RuntimeError(f"no benchmark report for {student.id}: run the 'benchmark' step first")
        report = json.loads(Path(path).read_text())
    out = promote_student(ctx, student.id, report)
    st.loop["student"]["promotion"] = _compact(out)
    return out


def step_boxes(ctx, st: LoopState):
    """Boxes for the round's labels: an action concept with a `boxes:` block gets who / where boxes on the keyframes
    of its positive windows (autolabel.boxes.labels.action_boxes); a box / mask concept's labels are boxes already."""
    run_id = st.need("label_run", "label")
    if is_box_concept(ctx):
        return {"skipped": "box / mask concept: its labels are boxes (GET /runs/{id}/labels)"}
    if ctx.spec.boxes is None:
        return {"skipped": "no `boxes:` block in the concept spec: the labels are time segments only"}
    try:   # boxes add to the round's labels: a failure here is reported, it does not fail the labels
        from autolabel.boxes.labels import action_boxes

        out = action_boxes(ctx, run_id, executor=st.cache.get("box_executor"))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    return {k: out[k] for k in ("pipeline", "min_score", "n_keyframes", "n_boxes", "gpu_s")}


def step_report(ctx, st: LoopState):
    from autolabel.report import concept_report

    out = concept_report(ctx)
    path = out.get("path") if isinstance(out, dict) else out
    st.loop["report"] = None if path is None else str(path)
    return {"path": st.loop["report"]} if not isinstance(out, dict) else out


STEPS: dict[str, Callable[[Any, LoopState], Any]] = {
    "discover": step_discover, "screen": step_screen, "fetch": step_fetch, "splits": step_splits,
    "prepare": step_prepare, "bakeoff": step_bakeoff, "label": step_label, "qc_route": step_qc_route,
    "qc_export": step_qc_export, "review": step_review, "feedback": step_feedback, "boxes": step_boxes,
    "rerank": step_rerank,
    "dataset": step_dataset,
    "train": step_train, "benchmark": step_benchmark, "promote": step_promote, "report": step_report,
}


# ---- pipelines + students -------------------------------------------------------------------------------------
def current_pipeline(ctx) -> Pipeline:
    from autolabel.orchestrator.bakeoff import current_pipeline as _current

    p = _current(ctx)
    if isinstance(p, dict):
        p = Pipeline.from_dict(p)
    if p is None:
        raise RuntimeError(f"no current pipeline for {ctx.concept}: run the 'bakeoff' step first")
    return p


def register_student(ctx, trained) -> Any:
    """ModelEntry from a trainer result ({"entry": {...}} / dict / ModelEntry), registered in memory if new.

    Only in memory: the benchmark needs to call it this run; writing data/registry.local.yaml is promotion's job.
    """
    from autolabel.models.registry import ModelEntry

    e = trained
    if isinstance(e, dict) and "entry" in e:
        e = e["entry"]
    if isinstance(e, dict):
        names = {f.name for f in dataclasses.fields(ModelEntry)}
        e = ModelEntry(**{k: v for k, v in e.items() if k in names})
    if not isinstance(e, ModelEntry):
        raise TypeError(f"trainer returned {type(trained).__name__}, expected a registry entry")
    if e.id not in ctx.registry.entries:
        ctx.registry.entries[e.id] = e
    return ctx.registry.entries[e.id]


def _round_student(ctx, st: LoopState):
    return register_student(ctx, st.need("student", "train")["entry"])


def _is_vlm(ctx, model_id: str) -> bool:
    e = ctx.registry.entries.get(model_id)
    return bool(e) and e.adapter == "vlm" and e.can("classify_windows")


def student_pipelines(ctx, current: Pipeline, student, models: list[str] | None = None,
                      recall: float = CASCADE_RECALL, fuse: bool = False) -> list[Pipeline]:
    """The student alone ("student:<id>", the id promotion looks up) and the cascade student -> VLM.

    In the cascade the student is the prefilter with only a target recall: the benchmark fits its threshold on
    seed GT (never on the split it scores), as the bake-off does for its cascades. The crops and VLM stages are
    the current pipeline's when its classifier is a VLM, so only the prefilter differs; otherwise the first VLM
    of `models` (else the configured LLM) classifies, uncalibrated. Ids match `autolabel benchmark`.
    """
    task = "classify_windows"
    alone = Pipeline(id=f"student:{student.id}", label_type=current.label_type,
                     stages=[Stage(student.id, task, "classifier")], notes="trained student alone")
    cls, cal = current.stage("classifier"), current.calibration   # None for box pipelines
    if cls is None or not _is_vlm(ctx, cls.model):
        vlm = next((m for m in [*(models or []), ctx.llm_model] if _is_vlm(ctx, m)), None)
        if vlm is None:
            return [alone]
        cls, cal = Stage(vlm, task, "classifier"), None
    stages = [Stage(student.id, task, "prefilter", {"recall": recall})]
    if current.crops:
        stages.append(copy.deepcopy(current.crops))
    stages.append(copy.deepcopy(cls))
    cascade = Pipeline(id=f"cascade:{student.id}>{cls.model}@r{recall:g}", label_type=current.label_type,
                       stages=stages, calibration=copy.deepcopy(cal),
                       notes=f"{student.id} prefilter (recall {recall:g} on seed GT) -> {cls.model}")
    if not fuse:
        return [alone, cascade]
    # fused: the VLM's and the student's scores combined (calibration fitted on seed GT by the benchmark, with
    # the student's out-of-fold seed scores); on every window, and as a cascade that only asks the VLM above thr
    rest = [copy.deepcopy(s) for s in stages[1:]]
    fused = Pipeline(id=f"fuse:{student.id}+{cls.model}", label_type=current.label_type,
                     stages=[Stage(student.id, task, "prefilter", {}), *rest], calibration={"x": "fuse"},
                     notes=f"{cls.model} score fused with {student.id} (fitted on seed GT)")
    fused_cascade = Pipeline(id=f"fuse:{student.id}>{cls.model}@r{recall:g}", label_type=current.label_type,
                             stages=[Stage(student.id, task, "prefilter", {"recall": recall}),
                                     *copy.deepcopy(rest)], calibration={"x": "fuse"},
                             notes=f"{student.id} prefilter (recall {recall:g}) -> {cls.model}, scores fused")
    return [alone, cascade, fused, fused_cascade]


def previous_student_pipeline(ctx, current: Pipeline, exclude: str | None = None) -> Pipeline | None:
    """The last promoted student alone ("student:<id>", state "students"), so the promotion gate compares the new
    student with it on the same report rather than with a number measured on another split or GT version. None
    when there is none, it is `exclude`, or its registry entry / model.yaml cannot be found (the gate then falls
    back to the stored metric)."""
    students = ctx.store.get_state(ctx.concept, "students", []) or []
    prev = (students[-1] or {}).get("id") if students else None
    if not prev or prev == exclude:
        return None
    if prev not in ctx.registry:
        try:
            from autolabel.eval.benchmark import find_student_yaml
        except ImportError:
            return None
        if find_student_yaml(ctx, prev) is None:
            _say(f"  note: previously promoted student {prev} not found: the gate uses its stored metric")
            return None
    return Pipeline(id=f"student:{prev}", label_type=current.label_type,
                    stages=[Stage(prev, "classify_windows", "classifier")],
                    notes="previously promoted student (promotion gate baseline)")


def benchmark_pipelines(ctx, current: Pipeline, student, models: list[str] | None = None) -> list[Pipeline]:
    """What the benchmark compares (loop and `autolabel benchmark` alike): the current pipeline, the student alone,
    the student -> VLM cascade and the previously promoted student. Ids are unique, first wins: the current
    pipeline may itself be the student or its cascade (eval.benchmark refuses duplicate ids)."""
    pipes: dict[str, Pipeline] = {current.id: current}
    extra = student_pipelines(ctx, current, student, models) if student is not None else []
    prev = previous_student_pipeline(ctx, current, exclude=student.id if student is not None else None)
    for p in [*extra, *([prev] if prev is not None else [])]:
        pipes.setdefault(p.id, p)
    return list(pipes.values())


# ---- loop driver -------------------------------------------------------------------------------------------------
def loop_state(ctx) -> dict | None:
    """The persisted loop progress of the concept (for `autolabel status`)."""
    return ctx.store.get_state(ctx.concept, STATE_KEY)


def run_loop(ctx, steps=None, simulate_review: bool = False, approve_gb: float | None = None, models=None,
             planner: str = "deterministic", with_sourcing: bool = False, release_gpu: bool = True,
             accept_partial: bool = False, training: bool | None = None, force_bakeoff: bool = False,
             videos=None) -> dict:
    """Run (or resume) the concept's loop.

    steps            explicit step names (list or "a,b"): run exactly these, in loop order, even if done
    simulate_review  answer the review CSV from hidden GT instead of waiting for the labelling team
    approve_gb       download cap for the fetch step (NetBudget)
    models           registry ids the bake-off may use (list or "a,b")
    planner          bake-off candidate planner ("deterministic" | "llm")
    with_sourcing    prepend discover -> screen -> fetch to the plan
    release_gpu      stop this project's model containers on exit
    accept_partial   review: continue with the verdicts imported so far (at least one) instead of waiting until
                     every window routed to review has one; the unanswered windows are not fed back this round
    training         include dataset -> train -> benchmark -> promote (None: runtime.yaml loop.training, default
                     off; the engine labels with the library and re-ranks it from reviews, it does not train)
    force_bakeoff    re-run the selection (spec.selection.mode) although a current pipeline exists (otherwise the
                     bake-off only runs for the first choice, or to upgrade a zero-shot start in mode auto, and the
                     rerank step chooses from review feedback)
    videos           pool video ids (list or "a,b") this round prepares and labels instead of the whole pool; kept
                     in the round, so a plain resume (videos=None) continues the same batch. Other videos than
                     the round's while its label run exists raise RoundConflict before anything runs

    Returns {"status": done | waiting_for_review | stopped | failed, "round", "round_status", "steps", "label_run",
    "report"} plus, when waiting: review_csv, labelstudio, pending, message; stopped: next_step, reason;
    failed: failed_step, error. Bad arguments raise ValueError before anything runs.
    """
    batch = _parse_names(videos)
    explicit = _parse_names(steps)
    unknown = [s for s in explicit or [] if s not in STEPS]
    if unknown:
        raise ValueError(f"unknown step(s) {', '.join(unknown)}; steps are: {', '.join(ALL_STEPS)}")
    if explicit is not None:
        explicit = [s for s in ALL_STEPS if s in explicit]
    model_ids = _parse_names(models)
    missing = [m for m in model_ids or [] if m not in ctx.registry]
    if missing:
        raise ValueError(f"model(s) not in the registry: {', '.join(missing)}")

    with loop_lock(ctx):   # before the try: a loop that is already running keeps its GPU
        if batch is not None:   # before the round is (re)opened: a conflict changes nothing
            check_batch(loop_state(ctx), batch, fresh_allowed=explicit is None)
        before = running_services(ctx) if release_gpu else None   # stop only what this loop starts
        loop = _open_round(ctx, fresh_allowed=explicit is None)
        if batch is not None:
            _set_batch(loop, batch)
        if training is not None or "training" not in loop:   # a plain resume keeps the round's choice
            loop["training"] = bool(training_default(ctx) if training is None else training)
        train = bool(loop["training"])
        plan = explicit or [*(SOURCING_STEPS if with_sourcing else ()), *round_steps(train)]
        st = LoopState(loop, simulate_review, approve_gb, model_ids, planner, accept_partial=accept_partial,
                       training=train, force_bakeoff=bool(force_bakeoff), explicit=explicit)
        if explicit is None:   # resume from the first step that is not done; everything after it re-runs
            first = next((i for i, s in enumerate(plan) if _status(loop, s) != "done"), len(plan))
            todo = plan[first:]
        else:
            todo = plan
        t_start, attempted, ran, nxt = time.time(), [], [], None
        status, extra = "failed", {}
        _say(f"[loop] {ctx.concept} round {st.round}: {len(todo)} step(s) to run"
             + (f" ({', '.join(todo)})" if todo else "") + (f"; {len(plan) - len(todo)} already done"
                                                            if len(plan) > len(todo) else ""))
        try:
            for i, name in enumerate(todo, 1):
                nxt = name
                ctx.check_stop()   # STOP file -> Stopped before this step starts
                attempted.append(name)
                _run_step(ctx, st, name, f"{i}/{len(todo)}")
                ran.append(name)
            status = "done"
        except WaitingForReview as w:
            status, extra = "waiting_for_review", w.info
        except (resources.Stopped, KeyboardInterrupt) as e:
            status = "stopped"
            extra = {"next_step": nxt, "reason": str(e) or type(e).__name__}
        except BaseException as e:   # recorded as failed; SystemExit & co are re-raised after the cleanup
            extra = {"failed_step": nxt, "error": f"{type(e).__name__}: {e}"}
            if not isinstance(e, Exception):
                raise
        finally:
            if explicit is not None and attempted:
                _mark_stale(loop, attempted[0], set(ran))
            if status == "done":
                loop["status"] = ("done" if all(_status(loop, s) == "done" for s in round_steps(train))
                                  else "incomplete")
            else:
                loop["status"] = status
            _save(ctx, loop)
            _say(_summary_line(ctx, st, status, extra, time.time() - t_start))
            if release_gpu:
                release_models(ctx, before)
    return {"status": status, "round": st.round, "steps": loop["steps"], "label_run": loop.get("label_run"),
            "report": loop.get("report"), "round_status": loop["status"], "videos": loop.get("videos"),
            **_jsonable(extra)}


def check_batch(loop: dict | None, batch: list[str], fresh_allowed: bool = True) -> None:
    """RoundConflict when the open round already has a label run for other videos than `batch`."""
    if not loop or (loop.get("status") == "done" and fresh_allowed) or not loop.get("label_run"):
        return
    have = loop.get("videos")
    if have is not None and sorted(set(have)) == sorted(set(batch)):
        return
    what = f"{len(have)} other video(s)" if have else "the whole pool"
    raise RoundConflict(
        f"round {loop.get('round')} ({loop.get('status')}) already labelled {what} in run {loop['label_run']}: "
        "finish that round first (review it, or resume it without videos), then label this batch")


def _set_batch(loop: dict, batch: list[str]) -> None:
    """Store the round's batch; a prepare done for another selection (no label run yet) is redone."""
    if sorted(set(loop.get("videos") or [])) == sorted(set(batch)):
        return
    loop["videos"] = sorted(set(batch))
    if _status(loop, "prepare") == "done":
        loop["steps"]["prepare"]["status"] = "stale"


def _run_step(ctx, st: LoopState, name: str, pos: str) -> None:
    prev = st.loop["steps"].get(name) or {}
    st.loop["steps"][name] = entry = {"status": "running", "started_at": now(), "attempt": prev.get("attempt", 0) + 1}
    _save(ctx, st.loop)
    _say(f"[loop {pos}] {name} ...")
    t0 = time.time()
    try:
        if name in HEAVY_STEPS and not (name == "bakeoff" and bakeoff_skipped(ctx, st)):
            resources.require_ram(ctx.cfg)
        result = STEPS[name](ctx, st)
    except WaitingForReview as w:
        _finish(ctx, st, name, pos, "waiting", t0, result=w.info)
        raise
    except (resources.Stopped, KeyboardInterrupt):
        _finish(ctx, st, name, pos, "stopped", t0)
        raise
    except BaseException as e:   # any other error (incl. SystemExit): recorded, then the driver decides
        entry["traceback"] = traceback.format_exc(limit=-8)[-4000:]
        _finish(ctx, st, name, pos, "failed", t0, error=f"{type(e).__name__}: {e}")
        raise
    _finish(ctx, st, name, pos, "done", t0, result=result)


def _finish(ctx, st: LoopState, name: str, pos: str, status: str, t0: float, result=None,
            error: str | None = None) -> None:
    dt = time.time() - t0
    entry = st.loop["steps"][name]
    entry.update(status=status, ts=now(), elapsed_s=round(dt, 3))
    if result is not None:
        entry["result"] = _compact(result)
    if error:
        entry["error"] = error
    _save(ctx, st.loop)
    ctx.store.log(ctx.concept, "loop_step", {"round": st.round, "step": name, "status": status,
                                             "elapsed_s": entry["elapsed_s"], "result": entry.get("result"),
                                             "error": error})
    tail = f": {error}" if error else (f" · {_brief(entry['result'])}" if "result" in entry else "")
    _say(f"[loop {pos}] {name} {status} in {_dur(dt)}{tail}")


def training_default(ctx) -> bool:
    """runtime.yaml loop.training (default False: label-only)."""
    return bool(((ctx.cfg or {}).get("loop") or {}).get("training", False))


def round_steps(training: bool) -> tuple[str, ...]:
    """The core steps of a round: label-only, or with the training steps."""
    return CORE_STEPS if training else LABEL_STEPS


def _status(loop: dict, name: str) -> str | None:
    return (loop["steps"].get(name) or {}).get("status")


def _mark_stale(loop: dict, first: str, ran: set[str]) -> None:
    """After an explicit re-run, every later step from the first one that was not re-run is out of date."""
    order = list(ALL_STEPS)
    gap = next((i for i in range(order.index(first) + 1, len(order)) if order[i] not in ran), None)
    for name in order[gap:] if gap is not None else []:
        if _status(loop, name) == "done":
            loop["steps"][name]["status"] = "stale"


def _new_round(n: int, history: list) -> dict:
    return {"round": n, "status": "running", "steps": {}, "label_run": None, "dataset": None, "student": None,
            "report": None, "videos": None, "started_at": now(), "history": history}   # "training" is set by run_loop


def _open_round(ctx, fresh_allowed: bool) -> dict:
    """Resume the current round, or start the next one when it is complete (explicit steps never do)."""
    loop = loop_state(ctx)
    if not loop:
        loop = _new_round(1, [])
    elif loop.get("status") == "done" and fresh_allowed:
        done = {k: loop.get(k) for k in ("round", "status", "label_run", "report", "started_at", "updated_at",
                                         "training", "videos")}
        rr = ((loop.get("steps") or {}).get("rerank") or {}).get("result") or {}
        if rr:
            done["rerank"] = {k: rr.get(k) for k in ("current_before", "current_after", "switched")}
        stu = loop.get("student") or {}
        done["student"] = {k: stu.get(k) for k in ("id", "dataset_id", "benchmark", "promotion")} if stu else None
        loop = _new_round(int(loop["round"]) + 1, [*loop.get("history", []), done][-HISTORY_KEEP:])
    loop["status"] = "running"
    _save(ctx, loop)
    return loop


def _save(ctx, loop: dict) -> None:
    loop["updated_at"] = now()
    ctx.store.set_state(ctx.concept, STATE_KEY, _jsonable(loop))


def running_services(ctx) -> set[str] | None:
    """The project's compose services running now (ModelManager.running_services), None when unknown."""
    try:
        from autolabel.models.manager import ModelManager

        return set(ModelManager(ctx).running_services())
    except Exception as e:   # no docker / a ModelManager without the call: unknown, so nothing will be stopped
        _say(f"[loop] note: cannot list the running model containers ({type(e).__name__}: {e})")
        return None


def release_models(ctx, before: set[str] | None) -> list[str]:
    """Stop the model containers this loop started: the services running now that were not running when it began
    (`before`, from running_services). Containers someone started before the loop (`autolabel models up`, another
    tool) keep running. `before` None (unknown) stops nothing. A failure here never masks the real error."""
    try:
        from autolabel.models.manager import ModelManager

        if before is None:
            _say("[loop] GPU not released: the containers running before the loop are unknown, so none is stopped "
                 "(`autolabel models down` stops them)")
            return []
        mgr = ModelManager(ctx)
        started = sorted(set(mgr.running_services()) - set(before) - keep_services(ctx))
        ids = []
        for svc in started:   # one registry id per service (ModelManager.down maps ids back to services)
            mid = next((m for m, e in sorted(ctx.registry.entries.items()) if e.docker_service == svc), None)
            if mid is not None:
                ids.append(mid)
        if not ids:
            _say("[loop] GPU released: this loop started no model containers that are still running")
            return []
        stopped = mgr.down(model_ids=ids)
        _say(f"[loop] GPU released: stopped {', '.join(stopped) if stopped else ', '.join(started)} (started by this "
             "loop)")
        return list(stopped or started)
    except Exception as e:
        _say(f"[loop] warning: could not stop the model containers ({type(e).__name__}: {e}); "
             "run `autolabel models down`")
        return []
    finally:
        _restore_evicted(ctx, before)


def keep_services(ctx) -> set[str]:
    """Compose services a loop never stops and always brings back (runtime resources.keep_services), e.g. the
    Qwen3-VL the chat agents also use as their LLM: it may have been down (restarting) when the loop began."""
    return set((ctx.cfg.get("resources") or {}).get("keep_services") or [])


def _restore_evicted(ctx, before: set[str] | None) -> None:
    """Restart the containers that ran before the loop and were stopped during it to make room (GPU eviction), and
    the keep_services: a model someone else relies on, e.g. the chat agents' LLM, is up again when the loop returns."""
    want = set(before or ()) | keep_services(ctx)
    if before is None or not want:
        return
    gone: list[str] = []
    try:
        from autolabel.models.manager import ModelManager

        mgr = ModelManager(ctx)
        gone = sorted(want - set(mgr.running_services()))
        ids = [next(m for m, e in sorted(ctx.registry.entries.items()) if e.docker_service == svc)
               for svc in gone if any(e.docker_service == svc for e in ctx.registry.entries.values())]
        if ids:
            _say(f"[loop] restarting {', '.join(ids)}: running before the loop, stopped during it to free GPU memory")
            mgr.up(ids, evict=False)
    except Exception as e:   # never masks the loop's result
        _say(f"[loop] warning: could not restart {', '.join(gone) or 'the stopped models'} ({type(e).__name__}: {e}); "
             "run `autolabel models up <model>`")


@contextmanager
def loop_lock(ctx):
    """One GPU job per data dir at a time, whatever its concept: the loop and the standalone GPU commands (label,
    bake-off, benchmark, rerank, prepare with managed models) share GPU1 and the compose project, and a loop's exit
    stops the containers it started (release_models), so a concurrent job would lose its models mid-step. A
    per-concept lock let exactly that happen."""
    path = ctx.paths.data / ".loop.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.seek(0)
        holder = f.read().strip() or "pid ?"
        f.close()
        raise RuntimeError(f"a loop or GPU command is already running on {ctx.paths.data} ({holder}); one per data "
                           f"dir, since they share GPU1 and the model containers: wait for it, or halt it with "
                           f"`touch {ctx.paths.stop_file}`") from None
    try:
        f.seek(0)
        f.truncate()
        try:
            who = ctx.concept
        except Exception:
            who = None
        f.write(f"pid {os.getpid()}, concept {who}")
        f.flush()
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


_loop_lock = loop_lock   # the old private name


# ---- helpers --------------------------------------------------------------------------------------------------
def _parse_names(x) -> list[str] | None:
    if x is None:
        return None
    names = x.split(",") if isinstance(x, str) else list(x)
    return [n.strip() for n in names if n and n.strip()] or None


def _jsonable(x: Any) -> Any:
    """JSON-safe copy (Paths, dataclasses, pydantic models, numpy values; NaN/inf -> None)."""
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in x]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _jsonable(dataclasses.asdict(x))
    if hasattr(x, "model_dump"):
        return _jsonable(x.model_dump(mode="json"))
    if hasattr(x, "tolist"):   # numpy arrays and scalars
        return _jsonable(x.tolist())
    return str(x)


def _compact(x: Any, max_items: int = 30, max_str: int = 2000) -> Any:
    """Small copy for the persisted state: long lists -> {"n", "head"}, many keys / long strings cut."""
    def c(v):
        if isinstance(v, str):
            return v if len(v) <= max_str else v[:max_str] + f"... ({len(v)} chars)"
        if isinstance(v, list):
            return [c(u) for u in v] if len(v) <= max_items else {"n": len(v), "head": [c(u) for u in v[:3]]}
        if isinstance(v, dict):
            keys = list(v)
            out = {k: c(v[k]) for k in keys[:2 * max_items]}
            if len(keys) > 2 * max_items:
                out["_more_keys"] = len(keys) - 2 * max_items
            return out
        return v

    return c(_jsonable(x))


def _brief(x: Any, n: int = 160) -> str:
    s = json.dumps(x, sort_keys=True, default=str)
    return s if len(s) <= n else s[:n - 3] + "..."


def _dur(s: float) -> str:
    if s < 10:
        return f"{s:.1f}s"
    h, r = divmod(int(round(s)), 3600)
    m, sec = divmod(r, 60)
    return f"{h}h{m:02d}m{sec:02d}s" if h else f"{m}m{sec:02d}s" if m else f"{sec}s"


def _summary_line(ctx, st: LoopState, status: str, extra: dict, dt: float) -> str:
    head = f"[loop] {ctx.concept} round {st.round} {status} after {_dur(dt)}"
    if status == "waiting_for_review":
        return f"{head}: {extra.get('message')}"
    if status == "stopped":
        return (f"{head} before/at {extra.get('next_step')!r} ({extra.get('reason')}); progress kept: "
                "remove the STOP file (`autolabel resume`) and re-run `autolabel run`")
    if status == "failed":
        return f"{head} at {extra.get('failed_step')!r}: {extra.get('error')}; fix it and re-run to resume there"
    return head + (f"; report {st.loop.get('report')}" if st.loop.get("report") else "")


def _say(msg: str) -> None:
    print(msg, flush=True)
