"""Exclusions: "X but not Y" concepts, e.g. a person handling a mop WITHOUT mopping.

Why a post-step instead of a better prompt: on the floor-cleaning interaction test (2026-11-05, our benchmark log 11.3) one VLM
question ("handling, not cleaning?") and the product of two simpler questions (P(handling) x (1 - P(cleaning))) each
reached about F1 0.35; taking the cleaning score of the neighbouring windows into account (handling happens right
before and after the cleaning, inside the same few seconds) added the most. The excluded concept is labelled by its
own pipeline (`autolabel label --concept <Y>` on the same videos); this step only combines the stored scores.

Spec:
  exclude:
    concepts: [floor_mopping]   # concepts whose positive windows this concept must NOT be
    neighbours_s: 4             # also look this far before / after the window (0: the window itself only)

Per window: e = max score of the excluded concepts' windows overlapping it, n = mean score of their windows within
neighbours_s around it; final = min(score x (1 - e), 1 - n) (just score x (1 - e) with neighbours_s 0). A video the
excluded concept has no scores for keeps its score unchanged and is listed in the stats.
"""
from __future__ import annotations

from collections import defaultdict


def excluded_scores(store, concept: str) -> dict[str, list[tuple[float, float, float]]]:
    """video -> [(t0, t1, score)] from the excluded concept's finished label runs, the latest run per video winning."""
    out: dict[str, dict[tuple[float, float], float]] = defaultdict(dict)
    for run in store.runs(concept, kind="label"):
        if (run or {}).get("status") != "done":
            continue
        latest: dict[str, dict[tuple[float, float], float]] = defaultdict(dict)
        for r in store.predictions(run["run_id"]):
            latest[r["video_id"]][(float(r["t0"]), float(r["t1"]))] = float(r["score"] or 0.0)
        out.update(latest)
    return {v: sorted((t0, t1, s) for (t0, t1), s in w.items()) for v, w in out.items()}


def apply_exclusions(ctx, rows: list[dict]) -> tuple[list[dict], dict]:
    """rows with score lowered where an excluded concept fires; (rows, stats). No-op without spec.exclude."""
    ex = getattr(ctx.spec, "exclude", None)
    if not ex or not ex.concepts or not rows:
        return rows, {}
    tables = {c: excluded_scores(ctx.store, c) for c in ex.concepts}
    nb = float(ex.neighbours_s or 0.0)
    missing: set[str] = set()
    changed = 0
    for r in rows:
        if r.get("score") is None:
            continue
        t0, t1, v = float(r["t0"]), float(r["t1"]), r["video_id"]
        here, near = 0.0, []
        have_any = False
        for c, tab in tables.items():
            wins = tab.get(v)
            if not wins:
                missing.add(f"{c}:{v}")
                continue
            have_any = True
            here = max([here] + [s for a, b, s in wins if b > t0 and a < t1])
            if nb > 0:
                near += [s for a, b, s in wins if b > t0 - nb and a < t1 + nb]
        if not have_any:
            continue
        before = float(r["score"])
        final = before * (1.0 - here)
        if nb > 0 and near:
            final = min(final, 1.0 - sum(near) / len(near))
        r["score"] = max(0.0, final)
        r.setdefault("stage_scores", {})["before_exclude"] = before
        r.setdefault("attributes", {})["excluded_by"] = round(here, 4)
        changed += final < before
    return rows, {"exclude_concepts": list(ex.concepts), "exclude_lowered": changed,
                  "exclude_missing_videos": sorted(missing)[:20], "exclude_n_missing": len(missing)}
