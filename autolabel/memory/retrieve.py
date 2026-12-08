"""Retrieval: the k reviewed windows most similar to the window being labelled, as few-shot examples.

Rules (each one is a test in tests/test_memory_retrieve.py):
  * cosine similarity of L2-normalised window embeddings;
  * never the same video as the query (its own reviewed windows would leak the answer of neighbouring windows),
    never a test-split video (frozen GT, never used for labelling decisions);
  * balanced across verdict classes: classes take turns, each turn going to the class whose next item is the most
    similar, so one frequent class (usually background) cannot fill all k slots;
  * confusable negatives first: the most similar window where the model said yes but the reviewer said something
    else is always included when one is among the nearest candidates (these are the mistakes worth repeating);
  * ties in similarity go to the more recent review.
"""
from __future__ import annotations

import numpy as np

from autolabel.memory.store import MemoryItem

SIM_DECIMALS = 6   # similarities equal to this precision count as ties (recency decides)


def _order(sims: np.ndarray, items: list[MemoryItem], idx: np.ndarray) -> list[int]:
    """idx sorted by similarity (desc), then review time (newest first), then item id (stable)."""
    return sorted((int(i) for i in idx),
                  key=lambda i: (-round(float(sims[i]), SIM_DECIMALS), _neg_time(items[i].reviewed_at), items[i].id))


def _neg_time(ts: str) -> tuple:
    # ISO timestamps sort lexicographically; invert by negating code points so newest comes first
    return tuple(-ord(c) for c in (ts or ""))


def retrieve(items: list[MemoryItem], X: np.ndarray, query: np.ndarray, *, positive_label: str, k: int,
             video_id: str | None = None, exclude_videos=(), min_sim: float = -1.0,
             pool_size: int | None = None) -> list[tuple[MemoryItem, float]]:
    """Top-k (item, similarity) for one query vector (see module docstring), most similar first."""
    if k <= 0 or not items or X is None or len(X) == 0:
        return []
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    nq = float(np.linalg.norm(q))
    if nq == 0 or X.shape[1] != len(q):
        return []
    sims = X @ (q / nq)
    excluded = set(exclude_videos) | ({video_id} if video_id else set())
    ok = np.array([it.video_id not in excluded for it in items]) & (sims >= min_sim)
    cand = _order(sims, items, np.flatnonzero(ok))
    if not cand:
        return []
    pool = cand[:pool_size or max(4 * k, 24)]

    chosen: list[int] = []
    conf = [i for i in pool if items[i].confusable(positive_label)]
    if conf:
        chosen.append(conf[0])
    queues: dict[str, list[int]] = {}
    for i in pool:
        if i not in chosen:
            queues.setdefault(items[i].verdict, []).append(i)
    while len(chosen) < k and any(queues.values()):
        # one round: every class with items left takes one, the class with the most similar next item first
        for verdict in sorted((v for v in queues if queues[v]), key=lambda v: pool.index(queues[v][0])):
            if len(chosen) >= k:
                break
            chosen.append(queues[verdict].pop(0))
    chosen = _order(sims, items, np.array(chosen, dtype=int))
    return [(items[i], float(sims[i])) for i in chosen]
