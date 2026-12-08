"""Feedback loop: every human verdict on a routed window pays back into GT, the QC band, measured silver quality,
model scores and the VLM prompt.

Why: in the trials silver labels alone (and silver from a weak teacher) hurt training, while seed GT + silver + the
human-fixed uncertain windows came close to full labelling. So each verdict
  (1) becomes GT (source 'review', annotator 'consensus'): one row set per window from the consolidated verdict
      of its reviewers, which dataset builds use before any silver;
  (2) moves the QC band: high = the lowest reviewed score >= 0.5 whose auto-accepted side reaches
      spec.qc.target_silver_precision, low = the highest reviewed score <= 0.5 whose auto-rejected side reaches the
      same NPV (each with weighted support >= min_support; otherwise the old value stays);
  (3) measures silver precision / NPV on the random audit, with a 95% Wilson interval;
  (4) scores every pipeline stage and the pipeline itself (AP vs the verdicts) into model_scores (source 'feedback');
  (5) turns a dominant look-alike confusion into a prompt note; notes change ctx.vlm_prompt(), which invalidates
      cached VLM outputs, so the next label run asks the improved question. Look-alikes are the spec's
      hard_negatives and the ones reviewers name (`other:<name>` verdicts: background with a name, see
      qc.reviewfile); every reviewer-named look-alike is also listed under "proposed_hard_negatives" (count,
      example windows) for a human to add to the concept YAML. configs/ is never edited here;
  (6) is summarised in data/reports/feedback-<run_id>.json and the event log.

Several reviewers on one window: majority verdict ('background' is a vote like any label, 'unsure' abstains);
ties and unsure-only windows are dropped everywhere, GT included. Reviewed windows are not a random sample
(uncertain ones are the band windows closest to 0.5, audits a small random share of each auto side), so (2) and
(4) weight each window by its region's population (route stats) over the windows of that region actually
answered (qc.router.region_weights; unrouted runs are unweighted). Note (2) uses aggregate precision / NPV: when
easy negatives dominate a run, NPV is reached easily and low can move up towards 0.5. Reviews of test-split
videos are dropped before any of this (the test split is frozen GT, never reviewed or fed back).

Re-running is safe: state f"feedback_gt:{run_id}" records the consensus written per window, so unchanged windows
are not written again, and a window whose consensus changed (or became a tie) has its earlier consensus GT
replaced (or retracted). Per-reviewer GT written before consensus GT existed (state f"feedback_applied:{run_id}")
is retracted on the next run.
"""
from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import average_precision_score

from autolabel.qc.router import (AUDIT, answered_by_region, current_band, frozen_test_videos, get_run,
                                 region_weights, review_weight, run_pipeline_id)
from autolabel.schema import BACKGROUND, UNSURE
from autolabel.store import now

log = logging.getLogger(__name__)

STAGE_ROLES = ("prefilter", "crops", "classifier")   # scoring order: a model in two roles keeps its classifier AP
CONSENSUS = "consensus"   # annotator of review GT: the consolidated verdict of all reviewers of a window


def apply_feedback(ctx, run_id: str, min_support: float = 5.0, note_min_count: int = 3,
                   note_min_share: float = 0.2) -> dict:
    """Apply all reviews of a run (see module docstring); returns the report (also written as JSON)."""
    store, spec, concept = ctx.store, ctx.spec, ctx.concept
    run = get_run(ctx, run_id)
    pipeline_id = run_pipeline_id(run)
    all_rows = store.reviews(run_id)
    stats = store.get_state(concept, f"qc_route:{run_id}")

    # route() refuses test videos, but reviews can still be imported into an unrouted run: drop them here
    test_vids = frozen_test_videos(ctx, {r["video_id"] for r in all_rows})
    skip = set(test_vids)
    rows = [r for r in all_rows if r["video_id"] not in skip]
    wins, no_consensus, unsure_only = _consolidate(rows)
    gt = _consensus_gt(ctx, run_id, wins, all_rows)
    answered = answered_by_region(stats, wins)
    weights = region_weights(stats, answered)
    for w in wins:
        w["weight"] = review_weight(stats, w["qc_reason"], w["score"], weights)
        w["is_pos"] = w["verdict"] == spec.positive_label

    report = {
        "run_id": run_id, "concept": concept, "pipeline_id": pipeline_id, "created_at": now(),
        "reviews": {"rows": len(rows), "windows": len(wins), "no_consensus": no_consensus, "unsure_only": unsure_only,
                    "test_split_dropped": len(all_rows) - len(rows), "test_split_videos": test_vids,
                    "reviewers": dict(Counter(r["reviewer"] for r in rows)),
                    "by_reason": dict(Counter(w["qc_reason"] or "unrouted" for w in wins)), "gt": gt},
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "lookalikes": dict(Counter(r["lookalike"] for r in rows if r.get("lookalike"))),
        **_confusion(wins),
        "weights": ({"source": "qc_route", **weights, "answered": answered} if stats
                    else {"source": "unweighted (run was not routed)"}),
        "thresholds": _update_thresholds(ctx, run_id, pipeline_id, wins, min_support),
        "silver": _silver_quality(spec, wins, stats),
        "model_scores": _model_scores(ctx, run["pipeline"], pipeline_id, wins),
        "prompt_notes": _prompt_notes(ctx, wins, note_min_count, note_min_share),
    }
    report["proposed_hard_negatives"] = _proposed_hard_negatives(spec, wins, report["prompt_notes"])
    path = ctx.paths.reports / f"feedback-{run_id}.json"
    report["report_path"] = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))

    th, sv = report["thresholds"], report["silver"]
    store.log(concept, "feedback", {
        "run_id": run_id, "pipeline_id": pipeline_id, "reviews": len(rows), "windows": len(wins), "gt": gt,
        "test_split_dropped": len(all_rows) - len(rows),
        "thresholds": {"old": [th["old"]["low"], th["old"]["high"]], "new": [th["new"]["low"], th["new"]["high"]],
                       "changed": th["changed"], "version": th.get("version")},
        "silver_precision": sv["auto_pos_precision"]["estimate"], "silver_npv": sv["auto_neg_npv"]["estimate"],
        "notes_added": report["prompt_notes"]["added"],
        "proposed_hard_negatives": [p["name"] for p in report["proposed_hard_negatives"]], "report": str(path)})
    report["memory_sync"] = sync_memory(ctx)
    return report


def sync_memory(ctx) -> dict | None:
    """Refresh the retrieval memory (autolabel.memory) with this round's verdicts so the next label run's VLM
    prompts can use them as few-shot examples. Temporal concepts only; skipped when memory or memory.sync is off
    (runtime.yaml, AUTOLABEL_MEMORY=0). compute=False: embeddings come from the per-video cache only and no model
    container is started here; windows still without a vector are embedded by the label step's own sync. Never
    fails the feedback step."""
    if ctx.spec.label_type != "temporal_segment":
        return None
    try:
        from autolabel.memory.fewshot import memory_config, sync

        cfg = memory_config(ctx)
        if not cfg.enabled or not cfg.sync:
            return {"skipped": "memory disabled" if not cfg.enabled else "memory.sync is off"}
        return sync(ctx, compute=False)
    except Exception as e:   # noqa: BLE001 - the memory is an optimisation: feedback itself has succeeded
        log.warning("feedback: memory sync failed (%s: %s)", type(e).__name__, e)
        return {"error": f"{type(e).__name__}: {e}"}


# ---- (1) reviews -> GT -------------------------------------------------------------------------------------------
def _consensus_gt(ctx, run_id: str, wins: list[dict], rows: list[dict]) -> dict:
    """Write each consolidated window's verdict as review GT (annotator 'consensus'; background = coverage only).

    wins: _consolidate output; rows: every review of the run (window geometry of retracted windows). A window whose
    consensus changed, became a tie / unsure-only or left the review set first loses its earlier consensus GT."""
    store, concept = ctx.store, ctx.concept
    key = f"feedback_gt:{run_id}"
    applied: dict[str, str] = dict(store.get_state(concept, key, {}) or {})   # prediction id -> verdict written
    want = {str(w["id"]): w["verdict"] for w in wins}
    legacy = store.get_state(concept, f"feedback_applied:{run_id}") or {}     # "pid|reviewer" -> verdict
    where = {str(r["id"]): (r["video_id"], r["t0"], r["t1"]) for r in rows}
    need = set(applied) | set(want) | {k.partition("|")[0] for k in legacy}
    if need - set(where):   # (reviews are never deleted, so this is only a fallback)
        where.update({str(p["id"]): (p["video_id"], p["t0"], p["t1"]) for p in store.predictions(run_id)})
    n = Counter()
    if legacy:
        n["legacy_retracted"] = _retract_legacy(ctx, run_id, legacy, where)
    batch: dict[str, dict] = defaultdict(lambda: {"segments": [], "coverage": []})
    dirty = False
    for pid in sorted(set(applied) | set(want), key=int):
        old, new = applied.get(pid), want.get(pid)
        if old == new:
            n["already_applied"] += 1
            continue
        dirty = True
        if pid not in where:   # its prediction is gone: nothing left to retract or write
            applied.pop(pid, None)
            continue
        vid, t0, t1 = where[pid]
        if old is not None:   # retract before any write, so the newest-row delete cannot hit the new row
            store.remove_gt(concept, vid, "review", CONSENSUS, t0, t1, label=None if old == BACKGROUND else old)
        if new is None:
            del applied[pid]
            n["retracted"] += 1
            continue
        g = batch[vid]
        if new != BACKGROUND:   # background = covered without a segment
            g["segments"].append({"t0": t0, "t1": t1, "label": new})
        g["coverage"].append((t0, t1))
        applied[pid] = new
        n["changed" if old is not None else "new"] += 1
    for vid, g in batch.items():
        store.add_gt(concept, vid, g["segments"], annotator=CONSENSUS, source="review", coverage=g["coverage"])
    if dirty:
        store.set_state(concept, key, applied)
    out = {k: n[k] for k in ("new", "changed", "retracted", "already_applied")}
    out["gt_written"] = n["new"] + n["changed"]
    if legacy:
        out["legacy_retracted"] = n["legacy_retracted"]
    return out


def _retract_legacy(ctx, run_id: str, legacy: dict[str, str], where: dict[str, tuple]) -> int:
    """Delete the per-reviewer review GT older versions wrote (one row set per window and reviewer, so a lone
    dissenting label outvoted a background majority), then retire their state; returns windows retracted."""
    store, concept, n = ctx.store, ctx.concept, 0
    for k, v in sorted(legacy.items()):
        pid, _, reviewer = k.partition("|")
        if v == UNSURE or pid not in where:   # unsure wrote no GT
            continue
        vid, t0, t1 = where[pid]
        store.remove_gt(concept, vid, "review", reviewer, t0, t1, label=None if v == BACKGROUND else v)
        n += 1
    store.set_state(concept, f"feedback_applied:{run_id}", {})
    return n


def _consolidate(rows: list[dict]) -> tuple[list[dict], int, int]:
    """One verdict per reviewed window: majority over reviewers (background is a vote, 'unsure' abstains).

    Returns (windows, ties, unsure-only windows); ties and unsure-only windows get no verdict."""
    by_window: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_window[r["id"]].append(r)
    wins, ties, unsure = [], 0, 0
    for rs in by_window.values():
        votes = Counter(r["verdict"] for r in rs if r["verdict"] != UNSURE).most_common()
        if not votes:
            unsure += 1
            continue
        if len(votes) > 1 and votes[0][1] == votes[1][1]:
            ties += 1
            continue
        w = {k: rs[0][k] for k in ("id", "video_id", "t0", "t1", "score", "label", "qc_reason", "stage_scores")}
        names = Counter(r.get("lookalike") for r in rs if r["verdict"] == votes[0][0] and r.get("lookalike"))
        w.update(verdict=votes[0][0], reviewers=sorted(r["reviewer"] for r in rs),
                 lookalike=min(names, key=lambda k: (-names[k], k)) if names else None)   # most named, then a-z
        wins.append(w)
    return wins, ties, unsure


def _confusion(wins: list[dict]) -> dict:
    """Model decision (score >= 0.5) and VLM activity label against the verdict, and the error types."""
    decision: dict[str, Counter] = defaultdict(Counter)
    activity: dict[str, Counter] = defaultdict(Counter)
    fp, fn = Counter(), Counter()
    for w in wins:
        side = "model_error" if w["score"] is None else "model_yes" if w["score"] >= 0.5 else "model_no"
        decision[side][w["verdict"]] += 1
        activity[w["label"] or "none"][w["verdict"]] += 1
        if side == "model_yes" and not w["is_pos"]:
            fp[w["verdict"]] += 1
        elif side == "model_no" and w["is_pos"]:
            fn[w["label"] or "none"] += 1
    return {"confusion": {k: dict(v) for k, v in decision.items()},
            "activity_confusion": {k: dict(v) for k, v in activity.items()},
            "errors": {"false_positives_by_verdict": dict(fp), "false_negatives_by_model_label": dict(fn)}}


# ---- (2) thresholds ----------------------------------------------------------------------------------------------
def _update_thresholds(ctx, run_id: str, pipeline_id: str, wins: list[dict], min_support: float) -> dict:
    target = ctx.spec.qc.target_silver_precision
    low0, high0, source = current_band(ctx, pipeline_id)
    scored = [w for w in wins if w["score"] is not None]
    s = np.array([w["score"] for w in scored], dtype=np.float64)
    y = np.array([w["is_pos"] for w in scored], dtype=bool)
    wt = np.array([w["weight"] for w in scored], dtype=np.float64)
    hi = _search(s, y, wt, "high", target, min_support)
    lo = _search(s, y, wt, "low", target, min_support)
    high = hi["t"] if hi["t"] is not None else high0
    low = lo["t"] if lo["t"] is not None else low0
    out = {"old": {"low": low0, "high": high0, "source": source}, "new": {"low": low, "high": high},
           "changed": abs(low - low0) > 1e-9 or abs(high - high0) > 1e-9, "target": target,
           "min_support": min_support, "high_search": hi, "low_search": lo}
    if out["changed"]:
        out["version"] = ctx.store.set_thresholds(ctx.concept, pipeline_id, low, high, info={
            "run_id": run_id, "previous": [low0, high0], "previous_source": source, "target": target,
            "min_support": min_support, "high": hi, "low": lo})
    return out


def _search(s: np.ndarray, y: np.ndarray, w: np.ndarray, side: str, target: float, min_support: float) -> dict:
    """Candidates are reviewed scores. 'high': the smallest t >= 0.5 such that windows with score >= t have weighted
    precision >= target; 'low': the largest t <= 0.5 such that windows with score <= t have weighted NPV >= target.
    Both need weighted support >= min_support; t None = no candidate qualifies."""
    metric = "precision" if side == "high" else "npv"
    m = s >= 0.5 if side == "high" else s <= 0.5
    if not m.any():
        return {"t": None, "why": "no reviewed window on this side of 0.5"}
    order = np.argsort(-s[m] if side == "high" else s[m], kind="stable")   # from the extreme towards 0.5
    ss, ww = s[m][order], w[m][order]
    good = (y[m] if side == "high" else ~y[m])[order]
    cw, cg = np.cumsum(ww), np.cumsum(ww * good)
    ends = np.flatnonzero(np.append(ss[1:] != ss[:-1], True))   # last index of each tie group = one candidate
    val, sup = cg[ends] / cw[ends], cw[ends]
    ok = (val >= target - 1e-12) & (sup >= min_support - 1e-12)
    if not ok.any():
        enough = sup >= min_support - 1e-12
        out = {"t": None, "why": f"no t reaches {metric} {target:g} with weighted support >= {min_support:g}",
               "max_support": float(sup.max())}
        if enough.any():
            out[f"best_{metric}"] = float(val[enough].max())
        return out
    j = ends[np.flatnonzero(ok)[-1]]   # the qualifying candidate closest to 0.5
    return {"t": float(ss[j]), metric: float(cg[j] / cw[j]), "support": float(cw[j]), "n": int(j + 1)}


# ---- (3) silver quality ------------------------------------------------------------------------------------------
def _wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def _silver_quality(spec, wins: list[dict], stats: dict | None) -> dict:
    """Precision of auto_pos and NPV of auto_neg from the audit (uniform within a side: plain proportions)."""
    target = spec.qc.target_silver_precision
    high = stats["band"][1] if stats else 0.5
    audit = [w for w in wins if w["qc_reason"] == AUDIT and w["score"] is not None]

    def side(ws: list[dict], correct, size) -> dict:
        k, n = sum(1 for w in ws if correct(w)), len(ws)
        est = k / n if n else None
        return {"n": n, "correct": k, "estimate": est, "ci95": _wilson(k, n), "side_size": size,
                "meets_target": None if est is None else est >= target,
                "errors": dict(Counter(w["verdict"] for w in ws if not correct(w)))}

    st = stats or {}
    return {"target": target,
            "auto_pos_precision": side([w for w in audit if w["score"] >= high], lambda w: w["is_pos"],
                                       st.get("N_auto_pos")),
            "auto_neg_npv": side([w for w in audit if w["score"] < high], lambda w: not w["is_pos"],
                                 st.get("N_auto_neg"))}


# ---- (4) model scores --------------------------------------------------------------------------------------------
def _num(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _ap(wins: list[dict], get) -> dict | None:
    pts = []
    for w in wins:
        v = _num(get(w))
        if v is not None:
            pts.append((v, w["is_pos"], w["weight"]))
    y = np.array([p[1] for p in pts], dtype=bool)
    if not len(pts) or y.all() or not y.any():   # AP needs both classes
        return None
    ap = average_precision_score(y, [p[0] for p in pts], sample_weight=[p[2] for p in pts])
    return {"ap": float(ap), "n": len(pts), "positives": int(y.sum())}


def _model_scores(ctx, pipeline: dict | None, pipeline_id: str, wins: list[dict]) -> dict:
    out = {}
    stages = [st for st in (pipeline or {}).get("stages") or [] if st.get("role") in STAGE_ROLES]
    for st in sorted(stages, key=lambda st: STAGE_ROLES.index(st["role"])):
        r = _ap(wins, lambda w: w["stage_scores"].get(st["role"]))
        if r:
            ctx.store.upsert_model_score(ctx.concept, st["model"], "ap", r["ap"], r["n"], "feedback")
            out[f"{st['role']}:{st['model']}"] = {"model": st["model"], "role": st["role"], **r}
    r = _ap(wins, lambda w: w["score"])
    if r:
        ctx.store.upsert_model_score(ctx.concept, pipeline_id, "ap", r["ap"], r["n"], "feedback")
        out[f"pipeline:{pipeline_id}"] = {"model": pipeline_id, "role": "pipeline", **r}
    return out


# ---- (5) prompt notes --------------------------------------------------------------------------------------------
def _lookalike_class(spec, w: dict) -> str | None:
    """The look-alike a window was judged to be: a hard_negative verdict, else the reviewers' named look-alike."""
    if w["verdict"] in spec.hard_negatives:
        return w["verdict"]
    return w.get("lookalike") if w["verdict"] == BACKGROUND else None


def words(name: str) -> str:
    """A snake_case look-alike name as prompt words: towel_hanging -> 'towel hanging'."""
    return " ".join(name.split("_")).strip()


def _note(spec, cls: str) -> str:
    return f"Important: {spec.hard_negatives.get(cls) or words(cls)} is NOT {spec.description} - answer no."


def _prompt_notes(ctx, wins: list[dict], min_count: int, min_share: float) -> dict:
    """A look-alike that dominates the false positives gets an explicit 'answer no' line in the VLM prompt.

    Look-alikes: the spec's hard_negatives (note text = their description) and reviewer-named ones (`other:<name>`,
    note text = the name in words). Share = count / all false positives of named look-alikes (both kinds)."""
    spec = ctx.spec
    fp = Counter(c for w in wins if w["score"] is not None and w["score"] >= 0.5
                 for c in [_lookalike_class(spec, w)] if c)
    total = sum(fp.values())
    notes = list(ctx.store.get_state(ctx.concept, "prompt_notes", []) or [])
    added = []
    for cls, c in sorted(fp.items(), key=lambda kv: (-kv[1], kv[0])):
        if c >= min_count and c / total >= min_share:
            note = _note(spec, cls)
            if note not in notes:
                notes.append(note)
                added.append(note)
    if added:
        ctx.store.set_state(ctx.concept, "prompt_notes", notes)
    return {"false_positives_by_class": dict(fp), "added": added, "notes": notes}


def _proposed_hard_negatives(spec, wins: list[dict], notes: dict, max_examples: int = 5) -> list[dict]:
    """Reviewer-named look-alikes that the spec does not list, most named first: a human decides whether to add
    them to the concept YAML's hard_negatives (with a one-line description); nothing edits configs/ here."""
    by: dict[str, list[dict]] = defaultdict(list)
    for w in wins:
        if w["verdict"] == BACKGROUND and w.get("lookalike"):
            by[w["lookalike"]].append(w)
    fp = notes.get("false_positives_by_class") or {}
    out = []
    for name, ws in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ws = sorted(ws, key=lambda w: -(w["score"] if w["score"] is not None else -1.0))   # highest score first
        out.append({"name": name, "words": words(name), "windows": len(ws), "false_positives": int(fp.get(name, 0)),
                    "prompt_note": _note(spec, name) in (notes.get("notes") or []),
                    "yaml": f"{name}: <one-line description of {words(name)}>",
                    "examples": [{"task_id": w["id"], "video_id": w["video_id"], "t0": w["t0"], "t1": w["t1"],
                                  "score": w["score"], "model_label": w["label"]} for w in ws[:max_examples]]})
    return out


# ---- reviewed windows for model ranking (orchestrator.ranker) -----------------------------------------------------
def consolidated_windows(ctx, run_id: str) -> list[dict]:
    """The consolidated per-window verdicts of a run, exactly as apply_feedback uses them: test-split reviews
    dropped, majority over reviewers (ties and unsure-only windows dropped), each window with its inverse-sampling
    `weight` (qc_route stats; 1.0 for an unrouted run), `is_pos` and `window_id` (from the prediction, else
    round(t0 / window_s)). Read-only: writes no GT, thresholds or scores."""
    run = get_run(ctx, run_id)
    all_rows = ctx.store.reviews(run["run_id"])
    skip = set(frozen_test_videos(ctx, {r["video_id"] for r in all_rows}))
    rows = [r for r in all_rows if r["video_id"] not in skip]
    wins, _, _ = _consolidate(rows)
    stats = ctx.store.get_state(ctx.concept, f"qc_route:{run_id}")
    weights = region_weights(stats, answered_by_region(stats, wins))
    wid = {r["id"]: r.get("window_id") for r in rows}
    for w in wins:
        w["weight"] = review_weight(stats, w["qc_reason"], w["score"], weights)
        w["is_pos"] = w["verdict"] == ctx.spec.positive_label
        i = wid.get(w["id"])
        w["window_id"] = int(i) if i is not None else int(round(float(w["t0"]) / float(ctx.window_s)))
    return wins
