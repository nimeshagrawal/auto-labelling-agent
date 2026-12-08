"""Feedback memory: reviewed windows become few-shot prompt examples (no training).

  store.py     MemoryStore (data/memory.sqlite): one item per reviewed window (consolidated verdict, model answer,
               reviewers, time, float16 window embedding); sync_from_reviews(ctx) fills it from the label store
  embed.py     window_embeddings(ctx, vid, windows): mean SigLIP frame embedding per window (emb cache, else
               embed_windows on the feature model)
  retrieve.py  retrieve(...): top-k nearest items, balanced across verdicts, confusable negatives first,
               same-video and test-split items excluded, recency tie-break
  prompt.py    Budget (registry params.context), estimate_tokens, build_prompt: base prompt + examples within the
               model's context length (lowest-similarity examples dropped first)
  fewshot.py   MemoryConfig + FewShot: per-window prompts for the executor
"""
from autolabel.memory.fewshot import FewShot, MemoryConfig, memory_config
from autolabel.memory.prompt import Budget, WindowPrompt, build_prompt, budget_for, estimate_tokens
from autolabel.memory.retrieve import retrieve
from autolabel.memory.store import MemoryItem, MemoryStore, memory_path, sync_from_reviews

__all__ = ["Budget", "FewShot", "MemoryConfig", "MemoryItem", "MemoryStore", "WindowPrompt", "build_prompt",
           "budget_for", "estimate_tokens", "memory_config", "memory_path", "retrieve", "sync_from_reviews"]
