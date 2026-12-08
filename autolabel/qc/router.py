"""QC router: per predicted window, keep the auto-label as silver or send the window to a human.

Why: in the trials the best VLM labeller still called 68% of beard-trimmer and 61% of barber-manikin windows
"shaving", yet reviewing only the uncertain ~11.5% of windows recovered ~85% of the benefit of labelling
everything, and training on unchecked silver hurt. So a fixed human budget goes where a verdict is most
informative, and a random audit of the windows the router trusts MEASURES silver quality instead of assuming it.

(status, reason) per window, in review-priority order:
  review    error              no score (model failure)
  review    activity_conflict  score and VLM activity disagree (score >= 0.5 + hard negative, < 0.5 + positive)
  review    uncertain          low < score < high, closest to 0.5 first
  deferred  <same reason>      needed review but the budget ceil(budgets.human_review_pct% of N) ran out.
                               Never silver: such windows wait for a later round (or a bigger budget).
  auto_pos  None               score >= high: silver positive
  auto_neg  None               score <= low: silver background
  review    audit              uniform random budgets.audit_pct% of each auto side (>= 1 per non-empty side), drawn
                               on top of the review budget; the reviewed audit estimates silver precision / NPV.

(low, high) is the latest store.thresholds(concept, pipeline id) (versioned by feedback.loop), else
spec.qc.initial_band. The review and audit shares come from orchestrator.selection.review_policy: spec.budgets,
except in the first zero-shot round (uncalibrated pipeline, no thresholds yet), which reviews budgets x
selection.zero_shot_review_factor because nothing about the pipeline has been measured on this concept. The stats, including the per-region population counts that give each reviewed window its
inverse-probability weight (review_weight: region population / windows of the region actually answered), are
logged and kept in concept_state f"qc_route:{run_id}". Windows already reviewed keep their status (and are not
counted in N): route a run once, before its reviews come back, or the weights no longer describe how those
reviews were sampled.

A run with windows on test-split videos is refused (nothing is routed): the test split is frozen GT that is never
auto-labelled, reviewed or fed back.
"""
from __future__ import annotations

import math
import random
from collections import Counter

REVIEW, DEFERRED, AUTO_POS, AUTO_NEG, REVIEWED = "review", "deferred", "auto_pos", "auto_neg", "reviewed"
ERROR, CONFLICT, UNCERTAIN, AUDIT = "error", "activity_conflict", "uncertain", "audit"
_PRIORITY = {ERROR: 0, CONFLICT: 1, UNCERTAIN: 2}


# ---- helpers shared by the QC and feedback modules ---------------------------------------------------------------
def get_run(ctx, run_id: str) -> dict:
    run = ctx.store.run(run_id)
    if run is None:
        raise KeyError(f"unknown run {run_id!r}")
    if run["concept"] != ctx.concept:
        raise ValueError(f"run {run_id} belongs to concept {run['concept']!r}, not {ctx.concept!r}")
    return run


def run_pipeline_id(run: dict) -> str:
    pid = (run.get("pipeline") or {}).get("id")
    if not pid:
        raise ValueError(f"run {run['run_id']} has no pipeline id; QC thresholds are kept per pipeline")
    return pid


def current_band(ctx, pipeline_id: str) -> tuple[float, float, str]:
    """(low, high, source): the latest feedback thresholds for this pipeline, else the spec's initial band."""
    t = ctx.store.thresholds(ctx.concept, pipeline_id)
    if t:
        return float(t["low"]), float(t["high"]), f"thresholds v{t['version']}"
    low, high = ctx.spec.qc.initial_band
    return float(low), float(high), "initial_band"


def triage(spec, score: float | None, label: str | None, low: float, high: float) -> tuple[str, str | None]:
    """(status, reason) of one window before the review budget and the audit are applied."""
    if score is None or math.isnan(score):
        return REVIEW, ERROR
    if low < score < high:
        return REVIEW, UNCERTAIN
    if spec.qc.review_on_activity_conflict and ((score >= 0.5 and label in spec.hard_negatives)
                                                or (score < 0.5 and label == spec.positive_label)):
        return REVIEW, CONFLICT
    return (AUTO_POS, None) if score >= high else (AUTO_NEG, None)


REGIONS = (UNCERTAIN, "audit_pos", "audit_neg")   # sampling regions whose reviews get inverse-sampling weights


def sampling_region(stats: dict | None, qc_reason: str | None, score: float | None) -> str | None:
    """The sampling region of a reviewed window (None: counts once, e.g. error / conflict, or an unrouted run)."""
    if not stats:
        return None
    if qc_reason == UNCERTAIN:
        return UNCERTAIN
    if qc_reason == AUDIT:   # auto_pos <=> score >= high of the band the run was routed with
        return "audit_pos" if score is not None and score >= stats["band"][1] else "audit_neg"
    return None


def answered_by_region(stats: dict | None, wins: list[dict]) -> dict[str, int]:
    """Answered windows per sampling region; wins = one consolidated review per window ({qc_reason, score})."""
    n = Counter(sampling_region(stats, w["qc_reason"], w["score"]) for w in wins)
    return {r: n[r] for r in REGIONS}


def region_weights(stats: dict | None, answered: dict[str, int] | None = None) -> dict[str, float]:
    """How many windows of its region one answered window stands for: the region's population (route stats) over
    the windows of the region actually answered (`answered`, see answered_by_region). Without `answered`, the
    windows routed to review stand in for it, which is only right once every one of them was answered."""
    if not stats:
        return {}
    if answered is None:
        answered = {UNCERTAIN: stats["n_band_reviewed"], "audit_pos": stats["n_audit_pos"],
                    "audit_neg": stats["n_audit_neg"]}

    def ratio(big: int, small: int) -> float:
        return big / small if small else 1.0

    return {UNCERTAIN: ratio(stats["N_band"], answered.get(UNCERTAIN, 0)),
            "audit_pos": ratio(stats["N_auto_pos"], answered.get("audit_pos", 0)),
            "audit_neg": ratio(stats["N_auto_neg"], answered.get("audit_neg", 0))}


def review_weight(stats: dict | None, qc_reason: str | None, score: float | None,
                  weights: dict[str, float] | None = None) -> float:
    """Inverse-sampling weight of a reviewed window, for population estimates (precision, NPV, AP) from reviews.

    `weights` = region_weights(stats, answered) (default: from the routed counts). The uncertain reviews are the
    band windows closest to 0.5, not a random draw, so N_band / answered is an approximation (the unanswered rest
    of the band is assumed to look like the answered part). error and activity_conflict windows, and windows of an
    unrouted run, count once."""
    r = sampling_region(stats, qc_reason, score)
    if r is None:
        return 1.0
    return (region_weights(stats) if weights is None else weights)[r]


def frozen_test_videos(ctx, video_ids) -> list[str]:
    """The given videos that are in the concept's frozen test split (sorted)."""
    return sorted(set(ctx.store.split_videos(ctx.concept, "test")) & set(video_ids))


def refuse_test_split(ctx, run_id: str, video_ids, what: str) -> None:
    """ValueError if any of the videos is in the test split: its GT is frozen and never reviewed or fed back."""
    bad = frozen_test_videos(ctx, video_ids)
    if bad:
        shown = ", ".join(bad[:5]) + (", ..." if len(bad) > 5 else "")
        raise ValueError(f"run {run_id} has windows on {len(bad)} test-split video(s) ({shown}): the test split is "
                         f"frozen GT and is never {what}; label pool videos only")


def _quota(pct: float, n: int) -> int:
    return max(0, math.ceil(pct * n / 100.0 - 1e-9))


def _rate(k: int, n: int) -> float | None:
    return k / n if n else None


# ---- routing -----------------------------------------------------------------------------------------------------
KNOWN = "known"   # a human verdict for this window already exists (earlier round); never re-reviewed


def _prior_review_ids(ctx, preds: list[dict]) -> set[int]:
    """Prediction ids whose window is already covered by review GT from an earlier round."""
    by_vid: dict[str, list[dict]] = {}
    for p in preds:
        if p["qc_status"] != REVIEWED:
            by_vid.setdefault(p["video_id"], []).append(p)
    out: set[int] = set()
    w = ctx.window_s
    for vid, ps in by_vid.items():
        n = int(round(max(p["t1"] for p in ps) / w))
        labels = ctx.store.gt_window_labels(ctx.concept, vid, n, w, sources=("review",))
        for p in ps:
            i = int(round(p["t0"] / w))
            if i < len(labels) and labels[i] is not None:
                out.add(p["id"])
    return out


def route(ctx, run_id: str, seed: int = 0) -> dict:
    """Route every not-yet-reviewed prediction of a run; returns (and stores) the routing stats."""
    store, spec = ctx.store, ctx.spec
    run = get_run(ctx, run_id)
    pipeline_id = run_pipeline_id(run)
    from autolabel.orchestrator.selection import review_policy

    policy = review_policy(ctx, run)
    low, high, band_source = current_band(ctx, pipeline_id)
    preds = store.predictions(run_id)
    refuse_test_split(ctx, run_id, {p["video_id"] for p in preds}, "routed, auto-labelled or reviewed")
    # Windows a human already judged in an earlier round keep that verdict (the dataset build reads review GT
    # first), so they are never sent to the labelling team again.
    known = _prior_review_ids(ctx, preds)
    if known:
        store.set_qc([(i, KNOWN, "prior_review") for i in sorted(known)])
    todo = [p for p in preds if p["qc_status"] != REVIEWED and p["id"] not in known]
    status: dict[int, str] = {}
    reason: dict[int, str | None] = {}
    for p in todo:
        status[p["id"]], reason[p["id"]] = triage(spec, p["score"], p["label"], low, high)

    # Review budget: errors, then activity conflicts, then the uncertain windows closest to 0.5.
    def priority(p: dict) -> tuple:
        r = reason[p["id"]]
        return _PRIORITY[r], 0.0 if r == ERROR else abs(p["score"] - 0.5), p["id"]

    need = sorted((p for p in todo if status[p["id"]] == REVIEW), key=priority)
    max_reviews = _quota(policy["human_review_pct"], len(todo))
    for p in need[max_reviews:]:
        status[p["id"]] = DEFERRED   # keeps its reason, so a later round knows why it needed a human

    # Audit: the same rate on both auto sides, at least one window per non-empty side. Seeded per run, so runs
    # get independent samples while re-routing a run with the same seed reproduces its sample.
    rng = random.Random(f"{run_id}:{seed}")
    sides = {s: sorted(i for i, st in status.items() if st == s) for s in (AUTO_POS, AUTO_NEG)}
    audited: dict[str, list[int]] = {}
    for s, ids in sides.items():
        k = min(len(ids), max(1, _quota(policy["audit_pct"], len(ids)))) if ids and policy["audit_pct"] > 0 else 0
        audited[s] = sorted(rng.sample(ids, k))
        for i in audited[s]:
            status[i], reason[i] = REVIEW, AUDIT

    if status:
        store.set_qc([(i, status[i], reason[i]) for i in sorted(status)])

    N = len(todo)

    def n_reason(r: str, st: str | None = None) -> int:
        return sum(1 for i in status if reason[i] == r and (st is None or status[i] == st))

    n_review = sum(1 for s in status.values() if s == REVIEW)
    stats = {
        "run_id": run_id, "pipeline_id": pipeline_id, "seed": seed, "band": [low, high], "band_source": band_source,
        "N": N, "already_reviewed": len(preds) - N - len(known), "prior_review": len(known),
        "max_reviews": max_reviews, "review_policy": policy,
        "by_status": {s: sum(1 for v in status.values() if v == s) for s in (REVIEW, DEFERRED, AUTO_POS, AUTO_NEG)},
        "by_reason": {st: dict(sorted(Counter(reason[i] for i in status if status[i] == st).items()))
                      for st in (REVIEW, DEFERRED)},
        "review_share": n_review / N if N else 0.0,
        "audit_share": (len(audited[AUTO_POS]) + len(audited[AUTO_NEG])) / N if N else 0.0,
        # sampling design (inverse weights for the feedback loop and anyone estimating silver quality)
        "N_error": n_reason(ERROR), "n_error_reviewed": n_reason(ERROR, REVIEW),
        "N_conflict": n_reason(CONFLICT), "n_conflict_reviewed": n_reason(CONFLICT, REVIEW),
        "N_band": n_reason(UNCERTAIN), "n_band_reviewed": n_reason(UNCERTAIN, REVIEW),
        "N_auto_pos": len(sides[AUTO_POS]), "n_audit_pos": len(audited[AUTO_POS]),
        "N_auto_neg": len(sides[AUTO_NEG]), "n_audit_neg": len(audited[AUTO_NEG]),
    }
    stats["sampling_rates"] = {"band": _rate(stats["n_band_reviewed"], stats["N_band"]),
                               "auto_pos": _rate(stats["n_audit_pos"], stats["N_auto_pos"]),
                               "auto_neg": _rate(stats["n_audit_neg"], stats["N_auto_neg"])}
    store.set_state(ctx.concept, f"qc_route:{run_id}", stats)
    store.log(ctx.concept, "qc_route", stats)
    return stats
