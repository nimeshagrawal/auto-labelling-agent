"""Label vocabulary and conversions between time segments and fixed windows.

Every temporal label in the engine is a segment (video, t0, t1, label). Models score fixed windows
(window_s seconds, default 4 s); segments are rasterised onto that window grid and merged back.
"""
from __future__ import annotations

import math

BACKGROUND = "background"   # nothing of interest (implicit everywhere a GT video has no segment)
UNSURE = "unsure"           # annotator could not tell; excluded from scoring and training


def n_windows_from_frames(n_frames: int, fps: int, window_s: float) -> int:
    return int(n_frames // int(round(fps * window_s)))


def window_grid(n: int, window_s: float) -> list[tuple[float, float]]:
    return [(round(i * window_s, 3), round((i + 1) * window_s, 3)) for i in range(n)]


def window_index(t: float, window_s: float) -> int:
    return int(math.floor(t / window_s + 1e-9))


def segments_to_window_labels(segments: list[dict], n: int, window_s: float, default: str = BACKGROUND) -> list[str]:
    """Each window takes the label covering most of it in total (>= half the window), else `default`.
    Fragments of the same label add up; on a tie the label seen first wins."""
    acc: list[dict[str, float]] = [{} for _ in range(n)]
    for s in segments:
        t0, t1, lab = float(s["t0"]), float(s["t1"]), s["label"]
        for i in range(max(0, window_index(t0, window_s)), min(n, window_index(t1 - 1e-6, window_s) + 1)):
            w0, w1 = i * window_s, (i + 1) * window_s
            ov = min(w1, t1) - max(w0, t0)
            if ov > 0:
                acc[i][lab] = acc[i].get(lab, 0.0) + ov
    out = []
    for d in acc:
        lab, ov = max(d.items(), key=lambda kv: kv[1]) if d else (default, 0.0)
        out.append(lab if ov >= 0.5 * window_s - 1e-6 else default)
    return out


def window_labels_to_segments(labels: list[str], window_s: float, skip: tuple[str, ...] = (BACKGROUND,)) -> list[dict]:
    out: list[dict] = []
    for i, lab in enumerate(labels):
        if lab in skip:
            continue
        t0, t1 = i * window_s, (i + 1) * window_s
        if out and out[-1]["label"] == lab and abs(out[-1]["t1"] - t0) < 1e-6:
            out[-1]["t1"] = t1
        else:
            out.append({"t0": t0, "t1": t1, "label": lab})
    return out


def scores_to_segments(scores: list[float], window_s: float, thr: float = 0.5, min_windows: int = 1,
                       label: str = "positive") -> list[dict]:
    labs = [label if s >= thr else BACKGROUND for s in scores]
    segs = window_labels_to_segments(labs, window_s)
    return [s for s in segs if (s["t1"] - s["t0"]) >= min_windows * window_s - 1e-6]
