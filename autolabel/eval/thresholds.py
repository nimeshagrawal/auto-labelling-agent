"""Threshold grid and readiness verdict on held-out GT: is a pipeline trained (or chosen) well enough to label?

Why a grid on top of AP: AP says how well a model ranks windows, not what happens at the threshold the engine
actually uses. The grid shows precision / recall / F1 at every threshold step on the frozen test split, so a
reader sees where auto-accepting labels is safe and how much shaving it would still find. The same grid per data
source (videos.source: YouTube, the 2019 bathroom camera, ...) catches a model that is good on average but weak
on one kind of footage.

Verdict "ready" needs all of (spec.target):
  1. the target metric (AP) >= floor on the whole split
  2. some threshold with precision >= ready_precision keeps recall >= ready_recall (exact search on the PR curve)
  3. criterion 1 in every source with at least min_group_pos positive windows (smaller sources are reported only)
Scores are the calibrated window scores the benchmark computed; nothing is fitted on the split being scored.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from autolabel.schema import UNSURE

GRID = tuple(round(t, 2) for t in np.arange(0.05, 0.951, 0.05))
MD_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _flat(gt: dict, scores: dict, positive: str, videos=None) -> tuple[np.ndarray, np.ndarray]:
    ys, ss = [], []
    for v, labs in gt.items():
        if videos is not None and v not in videos:
            continue
        sc = scores.get(v) or []
        for i, lab in enumerate(labs):
            if lab in (None, UNSURE) or i >= len(sc) or sc[i] is None:
                continue
            ys.append(lab == positive)
            ss.append(float(sc[i]))
    return np.array(ys, dtype=bool), np.array(ss, dtype=np.float64)


def grid_rows(y: np.ndarray, s: np.ndarray, thresholds=GRID) -> list[dict]:
    """Precision / recall / F1 and counts at each threshold (a window is predicted positive when score >= thr)."""
    rows = []
    for t in thresholds:
        pred = s >= t
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * r / (p + r) if p is not None and r is not None and p + r > 0 else None
        rows.append({"thr": t, "precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
                     "predicted": int(pred.sum())})
    return rows


def recall_at_precision(y: np.ndarray, s: np.ndarray, target: float) -> dict:
    """The lowest threshold whose precision >= target, with its recall (max recall at that precision)."""
    if not (0 < y.sum() < len(y)):
        return {"thr": None, "recall": None, "precision": None}
    p, r, t = precision_recall_curve(y, s)
    ok = np.flatnonzero(p[:-1] >= target - 1e-12)
    if not len(ok):
        return {"thr": None, "recall": 0.0, "precision": float(p[:-1].max())}
    k = ok[int(np.argmax(r[ok]))]
    return {"thr": float(t[k]), "recall": float(r[k]), "precision": float(p[k])}


def _summary(y, s, target_precision) -> dict:
    out = {"n": int(len(y)), "pos": int(y.sum())}
    if 0 < y.sum() < len(y):
        out["ap"] = float(average_precision_score(y, s))
        rows = [r for r in grid_rows(y, s) if r["f1"] is not None]
        if rows:
            best = max(rows, key=lambda r: r["f1"])
            out["best_grid"] = {"thr": best["thr"], "f1": best["f1"], "precision": best["precision"],
                                "recall": best["recall"]}
        out["at_precision"] = recall_at_precision(y, s, target_precision)
    return out


def readiness(ctx, gt: dict, scores: dict, groups: dict[str, str]) -> dict:
    """Grid, per-source summaries and the verdict for one pipeline's scores on held-out GT.
    groups: video_id -> source name (videos.source)."""
    t, pos_label = ctx.spec.target, ctx.spec.positive_label
    y, s = _flat(gt, scores, pos_label)
    overall = _summary(y, s, t.ready_precision)
    by_group = {}
    for g in sorted(set(groups.values())):
        vids = {v for v, gg in groups.items() if gg == g}
        gy, gs = _flat(gt, scores, pos_label, vids)
        by_group[g] = {**_summary(gy, gs, t.ready_precision), "videos": len(vids & set(gt))}
    reasons, checks = [], {}
    value = overall.get(t.metric) if t.metric == "ap" else None
    checks["metric"] = value is not None and value >= t.floor
    if not checks["metric"]:
        reasons.append(f"{t.metric} {value if value is None else round(value, 4)} < floor {t.floor:g}")
    at = overall.get("at_precision") or {}
    checks["operating_point"] = (at.get("recall") or 0.0) >= t.ready_recall
    if not checks["operating_point"]:
        reasons.append(f"at precision >= {t.ready_precision:g} recall is {round(at.get('recall') or 0.0, 3)} "
                       f"< {t.ready_recall:g}")
    weak = [g for g, m in by_group.items() if m["pos"] >= t.min_group_pos and (m.get("ap") or 0.0) < t.floor]
    checks["every_source"] = not weak
    for g in weak:
        reasons.append(f"source {g}: ap {round(by_group[g].get('ap') or 0.0, 4)} < floor {t.floor:g}")
    return {"verdict": "ready" if all(checks.values()) else "not ready", "checks": checks, "reasons": reasons,
            "criteria": {"metric": t.metric, "floor": t.floor, "ready_precision": t.ready_precision,
                         "ready_recall": t.ready_recall, "min_group_pos": t.min_group_pos},
            "overall": overall, "by_source": by_group, "grid": grid_rows(y, s)}


def video_sources(ctx, video_ids) -> dict[str, str]:
    return {v: ((ctx.store.get_video(v) or {}).get("source") or "unknown") for v in video_ids}


def _f(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def readiness_markdown(rep: dict) -> list[str]:
    """Markdown lines: one verdict table for all pipelines, then each pipeline's grid (0.1 steps; JSON has 0.05)."""
    rows = [r for r in rep["pipelines"] if r.get("readiness")]
    if not rows:
        return []
    c = rows[0]["readiness"]["criteria"]
    srcs = sorted({g for r in rows for g in r["readiness"]["by_source"]})
    lines = ["", "## Readiness on held-out GT", "",
             f"Ready = AP >= {c['floor']:g}, recall >= {c['ready_recall']:g} at precision >= {c['ready_precision']:g}, "
             f"and AP >= {c['floor']:g} in every source with >= {c['min_group_pos']} positive windows.", "",
             "| pipeline | verdict | AP | recall @ P>=" + f"{c['ready_precision']:g}" + " (thr) | best grid F1 (thr) | "
             + " | ".join(f"AP {g}" for g in srcs) + " |",
             "|---|---|---|---|---|" + "---|" * len(srcs)]
    for r in rows:
        rd, o = r["readiness"], r["readiness"]["overall"]
        at, bg = o.get("at_precision") or {}, o.get("best_grid") or {}
        lines.append(f"| {r['id']} | **{rd['verdict']}** | {_f(o.get('ap'))} | {_f(at.get('recall'))} "
                     f"({_f(at.get('thr'))}) | {_f(bg.get('f1'))} ({bg.get('thr', '-')}) | "
                     + " | ".join(_f(rd["by_source"].get(g, {}).get("ap")) for g in srcs) + " |")
    for r in rows:
        rd = r["readiness"]
        lines += ["", f"### {r['id']}: {rd['verdict']}"]
        if rd["reasons"]:
            lines += [f"- {x}" for x in rd["reasons"]]
        lines += ["", "| threshold | precision | recall | F1 | predicted windows |", "|---|---|---|---|---|"]
        for g in rd["grid"]:
            if g["thr"] in MD_GRID:
                lines.append(f"| {g['thr']:.1f} | {_f(g['precision'])} | {_f(g['recall'])} | {_f(g['f1'])} | "
                             f"{g['predicted']} |")
    return lines
