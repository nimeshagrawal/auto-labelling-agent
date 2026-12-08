"""Executor + feedback memory: per-window few-shot prompts reach the VLM, and the stage cache re-asks only the
windows whose examples changed (no GPU: fake VLM client, embeddings written into the SigLIP cache)."""
from __future__ import annotations

import pytest

from autolabel.memory import fewshot
from autolabel.orchestrator.executor import Executor
from autolabel.orchestrator.pipeline import Pipeline, Stage
from test_memory_store import label_run, review, unit, write_emb

LT = "temporal_segment"
VLM = "qwen3vl-8b"


class Rec:
    def __init__(self, inner):
        self.inner, self.requests = inner, []

    @property
    def calls(self) -> int:
        return len(self.requests)

    def infer(self, req):
        self.requests.append(req)
        return self.inner.infer(req)


def pipe(memory=None) -> Pipeline:
    params = {} if memory is None else {"memory": memory}
    return Pipeline(f"vlm:{VLM}", LT, [Stage(VLM, "classify_windows", "classifier", params)])


@pytest.fixture
def world(ctx, media, fake_client, monkeypatch):
    """Query video q1 (4 windows) + memory video m1 (3 windows) + test video t1, all with SigLIP embeddings."""
    media("q1", 4, channel="a")
    media("m1", 3, channel="b")
    media("t1", 2, channel="c")
    write_emb(ctx, "q1", [unit(0), unit(1), unit(2), unit(3)])
    write_emb(ctx, "m1", [unit(0), unit(5), unit(2)])
    write_emb(ctx, "t1", [unit(1), unit(6)])
    ctx.store.set_splits(ctx.concept, {"q1": "pool", "m1": "pool", "t1": "test"})
    run, ids = label_run(ctx, [{"video_id": v, "window_id": i, "score": 0.9, "label": "shaving_face"}
                               for v, n in (("q1", 4), ("m1", 3), ("t1", 2)) for i in range(n)])
    q = Rec(fake_client(VLM, lambda v, i: 0.1 * (i + 1)))
    monkeypatch.setattr(ctx, "client", lambda mid: {VLM: q}[mid])
    return {"run": run, "ids": ids, "vlm": q}


MEM = {"min_sim": 0.5, "k": 4}


def test_examples_reach_only_similar_windows_and_cache(ctx, world):
    q, run, ids = world["vlm"], world["run"], world["ids"]
    # m1:0 (like q1 window 0) is a reviewed trimmer the model called shaving; q1:1 is the query video itself and
    # t1:0 is a test-split video: neither may become an example for q1 window 1
    review(ctx, run, ids, {("m1", 0): "beard_trimmer", ("q1", 1): "applying_lather", ("t1", 0): "manikin"})
    r1 = Executor(ctx, manage_models=False).run(pipe(MEM), ["q1"], write=False)
    assert q.calls == 1
    wps = q.requests[0].params["window_prompts"]
    assert [w is not None for w in wps] == [True, False, False, False]
    assert "memory" not in q.requests[0].params                              # orchestration-only
    assert "reviewer said beard_trimmer" in wps[0]["prompt"] and wps[0]["prompt"].endswith(ctx.vlm_prompt())
    assert wps[0]["examples"] == ["m1:0"] and wps[0]["images"] == []
    rows = {r["window_id"]: r for r in r1["rows"]}
    assert rows[0]["attributes"]["memory_examples"] == ["m1:0"] and "memory_examples" not in rows[1]["attributes"]
    assert r1["stats"]["memory_windows"] == 1

    ex = Executor(ctx, manage_models=False)
    ex.run(pipe(MEM), ["q1"], write=False)
    assert q.calls == 1                                                       # all cached, prompt hashes match

    review(ctx, run, ids, {("m1", 1): "background"})                          # similar to no q1 window
    Executor(ctx, manage_models=False).run(pipe(MEM), ["q1"], write=False)
    assert q.calls == 1

    review(ctx, run, ids, {("m1", 2): "shaving_face"})                        # similar to q1 window 2 only
    Executor(ctx, manage_models=False).run(pipe(MEM), ["q1"], write=False)
    assert q.calls == 2 and q.requests[1].window_ids == [2]
    assert q.requests[1].params["window_prompts"][0]["examples"] == ["m1:2"]

    Executor(ctx, manage_models=False).run(pipe(False), ["q1"], write=False)   # memory off: base prompt again
    assert q.calls == 3 and q.requests[2].window_ids == [0, 2]
    assert "window_prompts" not in q.requests[2].params


def test_empty_memory_changes_nothing(ctx, world):
    q = world["vlm"]
    ex = Executor(ctx, manage_models=False)
    ex.run(pipe(MEM), ["q1"], write=False)
    assert q.calls == 1 and "window_prompts" not in q.requests[0].params
    # the memory config is not part of the stage key: existing caches stay valid
    assert ex.stage_key(pipe(MEM).classifier) == ex.stage_key(pipe().classifier) == ex.stage_key(pipe(False).classifier)
    Executor(ctx, manage_models=False).run(pipe(), ["q1"], write=False)
    assert q.calls == 1


def test_memory_failure_falls_back_to_base_prompt(ctx, world, monkeypatch):
    review(ctx, world["run"], world["ids"], {("m1", 0): "beard_trimmer"})

    def boom(self, *a, **k):
        raise RuntimeError("siglip unavailable")
    monkeypatch.setattr(fewshot.FewShot, "window_prompts", boom)
    out = Executor(ctx, manage_models=False).run(pipe(MEM), ["q1"], write=False)
    assert world["vlm"].calls == 1 and "window_prompts" not in world["vlm"].requests[0].params
    assert len(out["rows"]) == 4


def test_memory_disabled_by_env(ctx, world, monkeypatch):
    review(ctx, world["run"], world["ids"], {("m1", 0): "beard_trimmer"})
    monkeypatch.setenv("AUTOLABEL_MEMORY", "0")
    Executor(ctx, manage_models=False).run(pipe(MEM), ["q1"], write=False)
    assert "window_prompts" not in world["vlm"].requests[0].params


def test_non_vlm_classifiers_get_no_memory(ctx, world, fake_client, monkeypatch):
    review(ctx, world["run"], world["ids"], {("m1", 0): "beard_trimmer"})
    s = Rec(fake_client("siglip-so400m", lambda v, i: 0.5))
    monkeypatch.setattr(ctx, "client", lambda mid: {"siglip-so400m": s}[mid])
    p = Pipeline("zs:siglip-so400m", LT, [Stage("siglip-so400m", "zero_shot_windows", "classifier", {})])
    Executor(ctx, manage_models=False).run(p, ["q1"], write=False)
    assert s.calls == 1 and "window_prompts" not in s.requests[0].params


def test_preview_and_stats(ctx, world):
    from autolabel.memory.fewshot import memory_stats, preview, sync

    review(ctx, world["run"], world["ids"], {("m1", 0): "beard_trimmer"})
    assert sync(ctx, compute=False)["upserted"] == 1
    st = memory_stats(ctx)
    assert st["items"] == 1 and st["verdicts"] == {"beard_trimmer": 1}
    p = preview(ctx, "q1", 0, VLM)
    assert p["examples"] == ["m1:0"] and p["sims"][0] == pytest.approx(1.0, abs=1e-3)
    assert p["tokens"] <= p["budget"]["max_model_len"] and p["prompt_hash"]
    assert preview(ctx, "q1", 1, VLM)["examples"] == []
    assert world["vlm"].calls == 0
