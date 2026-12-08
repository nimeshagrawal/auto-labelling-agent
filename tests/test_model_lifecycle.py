"""Model identity, data-directory isolation and crash-safe library updates, without GPU or network."""
import dataclasses
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from autolabel.config import Paths
from autolabel.models.client import HttpClient, client_for
from autolabel.models.contract import InferRequest
from autolabel.models.registry import Registry
from autolabel.spec import Target


@pytest.mark.parametrize("change", [{"version": "new-checkpoint"}, {"endpoint": "http://localhost:9999"},
                                   {"params": {"resolution": 512}}])
def test_serving_changes_reload_client(ctx, change):
    entry = ctx.registry["siglip-so400m"]
    first = client_for(entry, ctx.cfg, ctx.paths, ctx.registry)
    assert client_for(entry, ctx.cfg, ctx.paths, ctx.registry) is first
    changed = dataclasses.replace(entry, **change)
    assert client_for(changed, ctx.cfg, ctx.paths, ctx.registry) is not first
    metrics_only = dataclasses.replace(changed, metrics={"ap": 0.97})
    second = client_for(changed, ctx.cfg, ctx.paths, ctx.registry)
    assert client_for(metrics_only, ctx.cfg, ctx.paths, ctx.registry) is second


def test_local_adapter_does_not_reuse_another_dataset_or_registry(ctx, tmp_path, monkeypatch):
    from autolabel.models.adapters import base

    monkeypatch.setattr(base, "load_adapter", lambda entry, cfg, paths, registry: SimpleNamespace(paths=paths))
    entry = dataclasses.replace(ctx.registry["siglip-so400m"], kind="inprocess")
    first = client_for(entry, ctx.cfg, ctx.paths, ctx.registry)
    other = Paths(tmp_path / "other")
    second = client_for(entry, ctx.cfg, other, ctx.registry)
    assert second is not first and second.adapter.paths.data == other.data
    first = client_for(entry, ctx.cfg, ctx.paths, ctx.registry)
    assert client_for(entry, ctx.cfg, ctx.paths, Registry(dict(ctx.registry.entries))) is first   # same content
    changed = dict(ctx.registry.entries)
    changed["clip-vit-l14"] = dataclasses.replace(changed["clip-vit-l14"], version="other")
    assert client_for(entry, ctx.cfg, ctx.paths, Registry(changed)) is not first          # library changed
    cfg = {**ctx.cfg, "resources": {**ctx.cfg["resources"], "torch_threads": 1}}
    assert client_for(entry, cfg, ctx.paths, ctx.registry) is not first


@pytest.mark.parametrize("field,value", [("model_id", "other"), ("version", "old"), ("task", "detect_boxes")])
def test_http_response_must_match_requested_model(ctx, monkeypatch, field, value):
    client = HttpClient(ctx.registry["siglip-so400m"])
    body = {"model_id": client.entry.id, "version": client.entry.version, "task": "zero_shot_windows"}
    body[field] = value
    monkeypatch.setattr(client.session, "post", lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: body))
    with pytest.raises(RuntimeError, match="identity mismatch"):
        client.infer(InferRequest(task="zero_shot_windows"))


def test_failed_overlay_write_preserves_previous_library(ctx, monkeypatch):
    import autolabel.models.registry as module

    entry = ctx.registry["siglip-so400m"]
    ctx.registry.add_overlay(entry)
    before = ctx.paths.registry_overlay.read_bytes()

    def fail(data, stream, **kwargs):
        stream.write("partial")
        raise OSError("disk full")

    monkeypatch.setattr(module.yaml, "safe_dump", fail)
    with pytest.raises(OSError, match="disk full"):
        ctx.registry.add_overlay(dataclasses.replace(entry, id="new-model"))
    assert ctx.paths.registry_overlay.read_bytes() == before
    assert "new-model" not in ctx.registry
    assert not list(ctx.paths.data.glob(".registry.local.yaml.*"))


def test_concurrent_overlay_updates_keep_all_models(ctx):
    entry = ctx.registry["siglip-so400m"]

    def add(i):
        registry = Registry({}, ctx.paths.registry_overlay)
        registry.add_overlay(dataclasses.replace(entry, id=f"model-{i}"))

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(add, range(12)))
    saved = Registry.load(ctx.paths.registry_overlay)
    assert set(saved.entries) == {f"model-{i}" for i in range(12)}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01, 1.01])
@pytest.mark.parametrize("field", ["floor", "promote_margin"])
def test_invalid_promotion_policy_fails_at_configuration_time(field, value):
    with pytest.raises(ValueError):
        Target(**{field: value})


def test_fresh_registry_per_request_does_not_grow_the_cache(ctx):
    # the engine service loads a new Ctx (and Registry) per job: clients must be reused, not accumulated
    from autolabel.models import client as cl

    entry = ctx.registry["siglip-so400m"]
    clients = {id(client_for(entry, ctx.cfg, ctx.paths, Registry(dict(ctx.registry.entries)))) for _ in range(20)}
    assert len(clients) == 1 and sum(k[0] == entry.id for k in cl._CACHE) == 1
