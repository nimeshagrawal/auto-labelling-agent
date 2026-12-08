"""Per-window few-shot prompts for VLM classifiers (used by orchestrator.executor).

Config (defaults below) <- runtime.yaml `memory:` <- stage.params["memory"] (a dict, or a bool for enabled) <-
env AUTOLABEL_MEMORY=0 (off). Memory is on by default for VLM classifiers; it changes nothing while the memory is
empty or holds only same-video / test-split items, because a window without examples keeps the base prompt.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, fields

import numpy as np

from autolabel.memory.embed import window_embeddings
from autolabel.memory.prompt import Example, WindowPrompt, budget_for, build_prompt, token_counter
from autolabel.memory.retrieve import retrieve
from autolabel.memory.store import DEFAULT_EMB_MODEL, MemoryStore, memory_path, sync_from_reviews

log = logging.getLogger(__name__)


@dataclass
class MemoryConfig:
    enabled: bool = True
    k: int = 6                      # examples retrieved per window (before the token budget drops any)
    max_example_images: int = 0     # keyframes per prompt (text-only by default); also capped by the registry
    emb_model: str = DEFAULT_EMB_MODEL
    min_sim: float = 0.5            # ignore items less similar than this (cosine of mean SigLIP; untuned prior)
    sync: bool = True               # refresh the memory from the label store's reviews before first use


def memory_config(ctx, stage_params: dict | None = None) -> MemoryConfig:
    d: dict = dict(ctx.cfg.get("memory") or {}) if isinstance(ctx.cfg, dict) else {}
    sp = (stage_params or {}).get("memory")
    if isinstance(sp, bool):
        d["enabled"] = sp
    elif isinstance(sp, dict):
        d.update(sp)
    if os.environ.get("AUTOLABEL_MEMORY", "").strip().lower() in ("0", "off", "false", "no"):
        d["enabled"] = False
    names = {f.name for f in fields(MemoryConfig)}
    return MemoryConfig(**{k: v for k, v in d.items() if k in names})


class FewShot:
    """Retrieves examples and builds per-window prompts; one per Executor (memory matrix cached per signature)."""

    def __init__(self, ctx, ensure=None):
        self.ctx, self.ensure = ctx, ensure
        self._mem: MemoryStore | None = None
        self._synced: set[str] = set()
        self._matrix: dict[str, tuple] = {}

    @property
    def mem(self) -> MemoryStore:
        if self._mem is None:
            self._mem = MemoryStore(memory_path(self.ctx))
        return self._mem

    def sync(self, cfg: MemoryConfig, force: bool = False) -> dict | None:
        if cfg.emb_model in self._synced and not force:
            return None
        self._synced.add(cfg.emb_model)
        return sync_from_reviews(self.ctx, self.mem, emb_model=cfg.emb_model, ensure=self.ensure)

    def matrix(self, emb_model: str):
        sig = self.mem.signature(self.ctx.concept)
        hit = self._matrix.get(emb_model)
        if hit is None or hit[0] != sig:
            items, X = self.mem.matrix(self.ctx.concept, emb_model)
            hit = self._matrix[emb_model] = (sig, items, X)
        return hit[1], hit[2]

    def window_prompts(self, model_id: str, video_id: str, window_ids: list[int], grid: list, params: dict,
                       cfg: MemoryConfig) -> dict[int, WindowPrompt]:
        """{window_id: WindowPrompt} for the windows that got at least one example (others keep the base prompt)."""
        ctx, spec = self.ctx, self.ctx.spec
        if not cfg.enabled or cfg.k <= 0 or not window_ids or not params.get("prompt"):
            return {}
        if cfg.sync:
            self.sync(cfg)
        items, X = self.matrix(cfg.emb_model)
        test = set(ctx.store.split_videos(ctx.concept, "test"))
        if not any(it.video_id != video_id and it.video_id not in test for it in items):
            return {}   # nothing usable: do not even embed the query video
        Q = window_embeddings(ctx, video_id, [grid[i] for i in window_ids], cfg.emb_model, ensure=self.ensure)
        if Q is None:
            return {}
        entry = ctx.registry[model_id]
        budget = budget_for(entry, params, ctx.window_s, ctx.fps)
        count, header = token_counter(entry), spec.examples_header()
        out: dict[int, WindowPrompt] = {}
        for j, i in enumerate(window_ids):
            if not np.any(Q[j]):
                continue
            hits = retrieve(items, X, Q[j], positive_label=spec.positive_label, k=int(cfg.k), video_id=video_id,
                            exclude_videos=test, min_sim=float(cfg.min_sim))
            exs = [Example(id=it.id, text=spec.example_line(it.verdict, it.model_yes, it.model_label), sim=s,
                           keyframe=it.keyframe) for it, s in hits]
            wp = build_prompt(params["prompt"], exs, budget, header=header, count=count,
                              max_example_images=int(cfg.max_example_images))
            if wp.example_ids:
                out[i] = wp
        return out

    def close(self) -> None:
        if self._mem is not None:
            self._mem.close()
            self._mem = None


def preview(ctx, video_id: str, window_id: int, model_id: str | None = None, cfg: MemoryConfig | None = None) -> dict:
    """What a VLM classifier would be sent for one window (for `autolabel memory show`): prompt text, example ids,
    similarities, images, estimated tokens and the context budget."""
    from autolabel.orchestrator.executor import Executor
    from autolabel.orchestrator.pipeline import Stage

    model_id = model_id or ctx.cfg.get("llm", {}).get("model") or "qwen3vl-8b"
    cfg = cfg or memory_config(ctx)
    stage = Stage(model_id, "classify_windows", "classifier", {})
    params = Executor(ctx, manage_models=False).model_params(stage)
    grid = ctx.windows(video_id)
    fs = FewShot(ctx)
    try:
        wp = fs.window_prompts(model_id, video_id, [int(window_id)], grid, params, cfg).get(int(window_id))
    finally:
        fs.close()
    b = budget_for(ctx.registry[model_id], params, ctx.window_s, ctx.fps)
    out = {"model": model_id, "video_id": video_id, "window_id": int(window_id), "budget": vars(b),
           "memory": vars(cfg)}
    if wp is None:
        return {**out, "prompt": params["prompt"], "examples": [], "sims": [], "images": [], "prompt_hash": None}
    return {**out, "prompt": wp.text, "examples": wp.example_ids, "sims": wp.sims, "images": wp.images,
            "tokens": wp.tokens, "prompt_hash": wp.hash}


def memory_stats(ctx) -> dict:
    mem = MemoryStore(memory_path(ctx))
    try:
        return {"path": str(memory_path(ctx)), **mem.stats(ctx.concept)}
    finally:
        mem.close()


def sync(ctx, compute: bool = True) -> dict:
    """`autolabel memory sync`: refresh the memory from the label store's reviews (starts SigLIP if needed)."""
    from autolabel.orchestrator.executor import ensure_model

    cfg = memory_config(ctx)
    mem = MemoryStore(memory_path(ctx))
    try:
        return sync_from_reviews(ctx, mem, emb_model=cfg.emb_model, compute=compute,
                                 ensure=lambda m: ensure_model(ctx, m))
    finally:
        mem.close()
