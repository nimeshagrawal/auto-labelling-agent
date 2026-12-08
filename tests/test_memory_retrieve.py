"""Retrieval: nearest reviewed windows, same-video and test-split exclusion, class balance, confusable negatives
first, recency tie-break."""
from __future__ import annotations

import numpy as np
import pytest

from autolabel.memory.retrieve import retrieve
from autolabel.memory.store import MemoryItem

POS = "shaving_face"
DIM = 8


def vec(*w) -> np.ndarray:
    v = np.zeros(DIM, np.float32)
    v[:len(w)] = w
    return v / np.linalg.norm(v)


def item(vid, wid, verdict, v, score=0.2, when="2026-10-01T00:00:00", label=None) -> MemoryItem:
    return MemoryItem(concept="c", video_id=vid, t0=4.0 * wid, t1=4.0 * wid + 4, window_id=wid, verdict=verdict,
                      model_score=score, model_label=label, reviewed_at=when, emb_model="m", vec=v)


def run(items, q, **kw):
    X = np.stack([i.vec for i in items])
    return retrieve(items, X, q, positive_label=POS, **kw)


def test_nearest_first_and_k():
    items = [item("a", 0, "background", vec(1, 0.1)), item("b", 0, "background", vec(1, 0.5)),
             item("c", 0, "background", vec(0, 1))]
    hits = run(items, vec(1), k=2)
    assert [h[0].id for h in hits] == ["a:0", "b:0"]
    assert hits[0][1] > hits[1][1] and hits[0][1] == pytest.approx(float(vec(1) @ vec(1, 0.1)))
    assert run(items, vec(1), k=0) == [] and run(items, np.zeros(DIM), k=3) == []


def test_excludes_same_video_and_test_split():
    items = [item("self", 0, "shaving_face", vec(1)), item("test", 0, "shaving_face", vec(1)),
             item("ok", 0, "shaving_face", vec(1, 0.5))]
    hits = run(items, vec(1), k=3, video_id="self", exclude_videos={"test"})
    assert [h[0].video_id for h in hits] == ["ok"]


def test_balanced_across_verdicts():
    # 6 near background windows, then a positive and a trimmer further away: k=3 must not be all background
    items = [item(f"bg{i}", 0, "background", vec(1, 0.01 * i)) for i in range(6)]
    items += [item("pos", 0, POS, vec(1, 0.8), score=0.9), item("trim", 0, "beard_trimmer", vec(1, 0.9), score=0.3)]
    hits = run(items, vec(1), k=3)
    assert sorted(h[0].verdict for h in hits) == ["background", "beard_trimmer", POS]
    assert hits[0][0].id == "bg0:0"                               # still ordered by similarity
    assert [h[1] for h in hits] == sorted((h[1] for h in hits), reverse=True)
    hits6 = run(items, vec(1), k=6)                                # once every class had a turn, background refills
    assert [h[0].verdict for h in hits6].count("background") == 4


def test_confusable_negative_always_included():
    # the model said yes (0.95) on a manikin; it is the least similar candidate but must be in the 2 examples
    items = [item("bg", 0, "background", vec(1, 0.05)), item("pos", 0, POS, vec(1, 0.1), score=0.9),
             item("pos2", 0, POS, vec(1, 0.12), score=0.9),
             item("man", 0, "manikin", vec(1, 0.7), score=0.95, label=POS),
             item("man2", 0, "manikin", vec(1, 0.6), score=0.1)]
    hits = run(items, vec(1), k=2)
    ids = [h[0].id for h in hits]
    assert "man:0" in ids and len(ids) == 2
    assert all(not h[0].confusable(POS) for h in run(items[:3], vec(1), k=2))


def test_recency_breaks_similarity_ties():
    old = item("old", 0, "background", vec(1), when="2026-09-01T00:00:00")
    new = item("new", 0, "background", vec(1), when="2026-10-05T00:00:00")
    assert [h[0].video_id for h in run([old, new], vec(1), k=1)] == ["new"]
    assert [h[0].video_id for h in run([new, old], vec(1), k=1)] == ["new"]


def test_min_sim_and_dimension_mismatch():
    items = [item("a", 0, "background", vec(1)), item("b", 0, "background", vec(0, 1))]
    assert [h[0].video_id for h in run(items, vec(1), k=2, min_sim=0.5)] == ["a"]
    assert run(items, np.ones(DIM + 1), k=2) == []
