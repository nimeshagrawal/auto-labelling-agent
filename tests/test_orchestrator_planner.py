"""Planner: candidate enumeration from the real registry, priors, LLM shortlist with fallback (no GPU)."""
from __future__ import annotations

import pytest

from autolabel.models.contract import InferResponse, WindowResult
from autolabel.models.registry import ModelEntry
from autolabel.orchestrator.planner import enumerate_candidates, llm_shortlist, prior_rank

ZS = ["zs:siglip-so400m", "zs:clip-vit-l14"]
VLMS = ["qwen3vl-8b", "internvl3.5-8b", "qwen2.5vl-7b", "tarsier2-7b", "reviso-9b"]
CASCADES = [f"cascade:{p}>{v}@r0.95" for p in ("siglip-so400m", "clip-vit-l14") for v in VLMS]
CROPS = [f"crops:gdino-base>{v}" for v in VLMS]
ALL = set(ZS + [f"vlm:{v}" for v in VLMS] + CASCADES + CROPS)


def student(mid: str, concept: str = "shaving_face") -> ModelEntry:
    return ModelEntry(id=mid, kind="inprocess", adapter="student", version="ds-v1", tasks=["classify_windows"],
                      roles=["classifier", "prefilter"], label_types=["temporal_segment"], concept=concept,
                      params={"weights": "head.npz", "feature_model": "siglip-so400m"})


def test_enumerate_from_real_registry(ctx):
    cands = enumerate_candidates(ctx)
    ids = [c.id for c in cands]
    assert set(ids) == ALL and len(ids) == len(ALL)
    by = {c.id: c for c in cands}
    c = by["cascade:siglip-so400m>qwen3vl-8b@r0.95"]
    assert [(s.model, s.task, s.role, s.params) for s in c.stages] == [
        ("siglip-so400m", "zero_shot_windows", "prefilter", {"recall": 0.95}),
        ("qwen3vl-8b", "classify_windows", "classifier", {})]
    assert [(s.model, s.task, s.role) for s in by["crops:gdino-base>qwen3vl-8b"].stages] == [
        ("gdino-base", "detect_boxes", "crops"), ("qwen3vl-8b", "classify_windows", "classifier")]
    assert [(s.model, s.task, s.role) for s in by["zs:clip-vit-l14"].stages] == [
        ("clip-vit-l14", "zero_shot_windows", "classifier")]
    assert all(c.label_type == "temporal_segment" and c.calibration is None for c in cands)
    assert ids.index("zs:clip-vit-l14") < ids.index("vlm:qwen3vl-8b") < ids.index(CASCADES[0]) < ids.index(CROPS[0])


def test_include_recall_targets_and_detect(ctx):
    ids = {c.id for c in enumerate_candidates(ctx, include=["siglip-so400m", "qwen3vl-8b"])}
    assert ids == {"zs:siglip-so400m", "vlm:qwen3vl-8b", "cascade:siglip-so400m>qwen3vl-8b@r0.95"}
    two = [c.id for c in enumerate_candidates(ctx, recall_targets=(0.9, 0.95)) if c.id.startswith("cascade:")]
    assert len(two) == 20 and "cascade:clip-vit-l14>qwen2.5vl-7b@r0.9" in two
    ctx.spec = ctx.spec.model_copy(update={"detect": None})        # no detector prompt -> no crops candidates
    assert not [c for c in enumerate_candidates(ctx) if c.id.startswith("crops:")]


def test_other_label_types_not_implemented(ctx):
    ctx.spec = ctx.spec.model_copy(update={"label_type": "caption"})
    with pytest.raises(NotImplementedError, match="caption"):
        enumerate_candidates(ctx)


def test_promoted_students_become_candidates(ctx):
    ctx.registry.add_overlay(student("student-shaving_face-v1"))
    ctx.registry.add_overlay(student("student-other-v1", concept="other_concept"))
    ids = [c.id for c in enumerate_candidates(ctx)]
    assert "student:student-shaving_face-v1" in ids
    assert {f"cascade:student-shaving_face-v1>{v}@r0.95" for v in VLMS} <= set(ids)
    assert not [i for i in ids if "student-other" in i]
    c = next(c for c in enumerate_candidates(ctx) if c.id == "cascade:student-shaving_face-v1>qwen3vl-8b@r0.95")
    assert (c.prefilter.model, c.prefilter.task, c.prefilter.params) == (
        "student-shaving_face-v1", "classify_windows", {"recall": 0.95})
    assert ctx.paths.registry_overlay.exists()


def test_prior_rank_source_priority_unknown_last_stable(ctx):
    s = ctx.store
    s.upsert_model_score(ctx.concept, "vlm:qwen3vl-8b", "ap", 0.86, 100, "bakeoff")
    s.upsert_model_score(ctx.concept, "qwen3vl-8b", "ap", 0.80, 500, "feedback")       # feedback beats bakeoff
    s.upsert_model_score(ctx.concept, "zs:siglip-so400m", "ap", 0.70, 100, "bakeoff")
    # frozen-test benchmark scores never steer the planner (it falls back to its classifier's bake-off 0.75)
    s.upsert_model_score(ctx.concept, "cascade:siglip-so400m>internvl3.5-8b@r0.95", "ap", 0.90, 80, "benchmark")
    s.upsert_model_score(ctx.concept, "internvl3.5-8b", "ap", 0.75, 100, "bakeoff")
    s.upsert_model_score(ctx.concept, "zs:clip-vit-l14", "auc", 0.99, 100, "feedback")  # other metric: ignored
    by = {c.id: c for c in enumerate_candidates(ctx)}
    order = ["zs:clip-vit-l14", "zs:siglip-so400m", "vlm:qwen3vl-8b", "vlm:internvl3.5-8b",
             "cascade:siglip-so400m>internvl3.5-8b@r0.95", "vlm:qwen2.5vl-7b"]
    ranked = [c.id for c in prior_rank(ctx, [by[i] for i in order])]
    assert ranked == ["vlm:qwen3vl-8b", "vlm:internvl3.5-8b", "cascade:siglip-so400m>internvl3.5-8b@r0.95",
                      "zs:siglip-so400m", "zs:clip-vit-l14", "vlm:qwen2.5vl-7b"]


class FakeLLM:
    def __init__(self, answer=None, error: Exception | None = None):
        self.answer, self.error, self.requests = answer, error, []

    def infer(self, req):
        self.requests.append(req)
        if self.error:
            raise self.error
        return InferResponse(model_id="qwen3vl-8b", version="t", task=req.task, results=[WindowResult(text="{}")],
                             artifacts={"json": self.answer})


def shortlist(ctx, monkeypatch, llm, max_n=6):
    monkeypatch.setattr(ctx, "client", lambda mid: {ctx.llm_model: llm}[mid])
    return [c.id for c in llm_shortlist(ctx, enumerate_candidates(ctx), max_n=max_n, manage_models=False)]


def test_llm_shortlist_uses_llm_pick_and_keeps_a_zero_shot(ctx, monkeypatch):
    ctx.store.upsert_model_score(ctx.concept, "zs:siglip-so400m", "ap", 0.7, 50, "bakeoff")
    llm = FakeLLM({"ids": ["vlm:qwen3vl-8b", "cascade:siglip-so400m>qwen3vl-8b@r0.95"], "reason": "trial winners"})
    ids = shortlist(ctx, monkeypatch, llm)
    assert ids == ["vlm:qwen3vl-8b", "cascade:siglip-so400m>qwen3vl-8b@r0.95", "zs:siglip-so400m"]
    req = llm.requests[0]
    assert req.task == "chat_json" and len(req.texts) == 1
    prompt = req.texts[0]
    assert "crops:gdino-base>qwen3vl-8b" in prompt and f"qwen3vl-8b ({ctx.registry['qwen3vl-8b'].gpu_mem_gb:g} GB)" in prompt
    assert "ap 0.7 (bakeoff, n=50)" in prompt and ctx.spec.question.strip()[:40] in prompt
    ev = ctx.store.events(ctx.concept, "planner")[-1]["payload"]
    assert ev["fallback"] is None and ev["reason"] == "trial winners" and ev["ids"] == ids


def test_llm_shortlist_caps_at_max_n_with_zero_shot(ctx, monkeypatch):
    many = ["vlm:qwen3vl-8b", "vlm:internvl3.5-8b", "vlm:qwen2.5vl-7b", "crops:gdino-base>qwen3vl-8b"]
    ids = shortlist(ctx, monkeypatch, FakeLLM({"ids": many}), max_n=3)
    assert len(ids) == 3 and ids[:2] == many[:2] and ids[2].startswith("zs:")


@pytest.mark.parametrize("llm", [
    FakeLLM({"ids": ["vlm:qwen3vl-8b", "vlm:made-up-model"]}),   # unknown id
    FakeLLM(None),                                               # unparseable answer
    FakeLLM({"ids": []}),
    FakeLLM(error=ConnectionError("llm container down")),
])
def test_llm_shortlist_falls_back_to_prior_rank(ctx, monkeypatch, llm):
    ctx.store.upsert_model_score(ctx.concept, "vlm:qwen2.5vl-7b", "ap", 0.9, 50, "bakeoff")
    ctx.store.upsert_model_score(ctx.concept, "vlm:internvl3.5-8b", "ap", 0.8, 50, "bakeoff")
    ids = shortlist(ctx, monkeypatch, llm, max_n=3)
    expected = [c.id for c in prior_rank(ctx, enumerate_candidates(ctx))][:2] + ["zs:clip-vit-l14"]
    assert ids == expected == ["vlm:qwen2.5vl-7b", "vlm:internvl3.5-8b", "zs:clip-vit-l14"]
    assert ctx.store.events(ctx.concept, "planner")[-1]["payload"]["fallback"]
