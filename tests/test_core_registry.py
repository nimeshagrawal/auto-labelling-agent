"""Model registry: base YAML + per-data-dir overlay for promoted students, and capability filters."""
from __future__ import annotations

import pytest
import yaml

from autolabel.config import DEFAULT_REGISTRY
from autolabel.models.contract import TASKS
from autolabel.models.registry import ModelEntry, Registry, health

SID = "student-shaving_face-v1"


def student(mid: str = SID, concept: str | None = "shaving_face", version: str = "v1") -> ModelEntry:
    return ModelEntry(id=mid, kind="inprocess", adapter="student", version=version, tasks=["classify_windows"],
                      roles=["classifier"], label_types=["temporal_segment"], concept=concept, metrics={"ap": 0.83},
                      params={"weights": "/w.npz", "feature_model": "siglip-so400m"})


def ids(entries) -> list[str]:
    return [e.id for e in entries]


def test_base_registry_loads_and_is_consistent():
    reg = Registry.load(DEFAULT_REGISTRY)
    assert {"siglip-so400m", "clip-vit-l14", "gdino-base", "qwen3vl-8b"} <= set(reg.entries)
    for e in reg.entries.values():
        assert set(e.tasks) <= set(TASKS), e.id
        assert e.kind in ("http", "openai_vlm", "inprocess", "external"), e.id
        assert e.kind == "inprocess" or (e.endpoint and e.docker_service), e.id
        assert e.concept is None, e.id                  # the base library is concept-agnostic
    assert reg["qwen3vl-8b"].params["fps"] >= 4         # vLLM samples video at 2 fps unless told otherwise
    assert reg["qwen3vl-8b"].manifest()["model_id"] == "qwen3vl-8b"


def test_find_filters(ctx):
    reg = ctx.registry
    assert ids(reg.find(task="detect_boxes")) == ["gdino-base", "mmgdino-large", "owlv2-base", "owlv2-large",
                                                  "sam3"]
    assert ids(reg.find(task="detect_boxes", role="crops")) == ["gdino-base"]   # temporal crops: unchanged
    assert ids(reg.find(task="segment_boxes")) == ["sam3"]
    assert ids(reg.find(role="prefilter")) == ["clip-vit-l14", "siglip-so400m"]
    assert ids(reg.find(label_type="bbox_track")) == ["gdino-base", "mmgdino-large", "owlv2-base", "owlv2-large",
                                                      "sam3"]
    assert ids(reg.find(label_type="mask")) == ["mmgdino-large", "owlv2-base", "owlv2-large", "sam3"]
    assert "qwen3vl-8b" in ids(reg.find(task="classify_windows", role="classifier"))
    assert reg.find(task="classify_windows", role="crops") == []


def test_add_overlay_persists_and_is_scoped_to_its_concept(ctx):
    base_before = DEFAULT_REGISTRY.read_text()
    ctx.registry.add_overlay(student())
    assert SID in ctx.registry
    data = yaml.safe_load(ctx.paths.registry_overlay.read_text())
    assert data["models"][SID]["concept"] == "shaving_face"
    assert DEFAULT_REGISTRY.read_text() == base_before                # configs/ is never written
    again = Registry.load(DEFAULT_REGISTRY, ctx.paths.registry_overlay)
    e = again[SID]
    assert (e.params["feature_model"], e.metrics, e.kind) == ("siglip-so400m", {"ap": 0.83}, "inprocess")

    def find(**kw):
        return ids(again.find(task="classify_windows", **kw))

    assert SID in find(concept="shaving_face")
    assert SID not in find()                                          # concept models need a concept
    assert SID not in find(concept="slicing_onion")
    assert "qwen3vl-8b" in find(concept="slicing_onion")              # generic models serve every concept


def test_overlay_accumulates_and_overrides_base_entries(ctx):
    reg = ctx.registry
    reg.add_overlay(student("s1"))
    reg.add_overlay(student("s2"))
    reg.add_overlay(student(SID, version="v1"))
    reg.add_overlay(student(SID, version="v2"))                       # re-promotion replaces the entry
    over = ModelEntry(**{**Registry.load(DEFAULT_REGISTRY)["siglip-so400m"].__dict__, "version": "local-build"})
    reg.add_overlay(over)
    again = Registry.load(DEFAULT_REGISTRY, ctx.paths.registry_overlay)
    assert {"s1", "s2", SID} <= set(again.entries) and again[SID].version == "v2"
    assert again["siglip-so400m"].version == "local-build"


def test_unknown_model_and_missing_overlay_path():
    reg = Registry.load(DEFAULT_REGISTRY)
    with pytest.raises(KeyError, match="not in the registry"):
        reg["nope"]
    assert "nope" not in reg and "gdino-base" in reg
    with pytest.raises(RuntimeError, match="overlay"):
        reg.add_overlay(student())


def test_health_without_network():
    assert health(student()) is True                                  # in-process models are always up
    e = ModelEntry(id="x", kind="http", adapter="dual_encoder", version="1", tasks=[], roles=[], label_types=[])
    assert health(e) is False                                         # no endpoint: unhealthy, no request made
