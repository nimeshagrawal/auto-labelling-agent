"""Second orchestrator fix round: box rerank unknown-box bias (R1), `boxes review-import --run` (R2), the rerank GPU
budget counting re-prompted VLM windows (R8), rerank scoring with the label run's prompt notes (R9), pooled AP on
one calibration scale (R10), frozen-test benchmark scores never steering the planner (R11), the global loop lock
for standalone GPU commands and releasing only the containers the loop started (F20), and the bake-off refusing
test-split videos even with allow_non_seed (F1gap). Fakes only: no GPU, no containers, no network."""
from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

from test_ranker_rerank import CURRENT, MODELS, POOL, T0, is_pos, world  # noqa: F401 - `world` is a fixture

from autolabel.orchestrator import agent, ranker
from autolabel.orchestrator.executor import Executor
from autolabel.orchestrator.pipeline import Pipeline, Stage


# ---- R1: box rerank must not reward false positives that fall on unreviewed boxes ----------------------------------
A = [10.0, 10.0, 50.0, 50.0]      # the real object: accepted by the reviewer
R = [100.0, 100.0, 140.0, 140.0]  # the current pipeline's false positive: rejected by the reviewer
U = [200.0, 200.0, 240.0, 240.0]  # a candidate's box nobody reviewed (the current pipeline never exported it)
BOX_VIDS = ["b0", "b1", "b2", "b3"]


def _reviews() -> list[dict]:
    out = []
    for v in BOX_VIDS:
        for f in (0, 4):
            out.append({"video_id": v, "frame": f, "label": "razor", "verdict": "accept", "pred_box": A, "box": A})
            out.append({"video_id": v, "frame": f, "label": "razor", "verdict": "reject", "pred_box": R, "box": None})
    return out


def _preds(boxes: list[tuple[list, float]]) -> dict:
    return {(v, f): [{"box": b, "score": s, "label": "razor"} for b, s in boxes] for v in BOX_VIDS for f in (0, 4)}


CUR_BOXES = [(A, 0.8), (R, 0.9)]   # its FP outranks its TP: AP50 0.5 on the verdicts


def _cfg(**kw):
    return {**ranker.DEFAULTS, "bootstrap": 50, "min_support": 1, "min_pos": 1, "min_neg": 0, **kw}


def test_r1_box_gain_lower_bound_counts_the_candidates_unknown_boxes_as_false_positives():
    reviews = _reviews()
    cand = _preds([(A, 0.8), (U, 0.9)])   # the same mistake, on a place nobody reviewed
    pg = ranker.box_paired_gain(cand, _preds(CUR_BOXES), reviews, 0.5, _cfg())
    assert pg["a"] == pytest.approx(1.0) and pg["b"] == pytest.approx(0.5)   # plain AP50 hides the unknown FP
    assert pg["gain"] == pytest.approx(0.5)
    assert pg["gain_pessimistic"] == pytest.approx(0.0)
    assert pg["lcb"] is not None and pg["lcb"] <= 0           # old code: lcb 0.5 > 0, a switch on a biased metric

    honest = _preds([(A, 0.9)])            # genuinely better: no unknown boxes at all
    pg = ranker.box_paired_gain(honest, _preds(CUR_BOXES), reviews, 0.5, _cfg())
    assert pg["gain"] == pytest.approx(0.5) and pg["lcb"] == pytest.approx(0.5)


@pytest.fixture
def box_rerank(ctx, monkeypatch):
    """rerank_boxes with the reviews, pool and shadow predictions faked (the switch rule itself is real)."""
    from autolabel.boxes.executor import BoxExecutor

    cur = Pipeline("box:owlv2-large", "bbox_track", [Stage("owlv2-large", "detect_boxes", "detector")])
    cand = Pipeline("box:mmgdino-large", "bbox_track", [Stage("mmgdino-large", "detect_boxes", "detector")])
    preds = {cur.id: _preds(CUR_BOXES)}
    reviews = _reviews()
    monkeypatch.setattr(ranker, "_box_reviews_pooled", lambda c, rounds: reviews)
    monkeypatch.setattr(ranker, "candidate_pool", lambda c, current, cfg, include=None, extra=None: ([cur, cand], {}))
    monkeypatch.setattr(ranker, "estimate_box_cost", lambda c, ex, p, frames: {"windows": 0, "gpu_s": 0.0,
                                                                                "unknown_cost": []})
    monkeypatch.setitem(ranker.SHADOW_SCORERS, "bbox_track", lambda c, ex, p, frames: preds[p.id])
    ex = object.__new__(BoxExecutor)
    ex.bs = types.SimpleNamespace(iou=0.5)
    ex.manage_models = False

    def run(cand_boxes, **cfg):
        preds[cand.id] = _preds(cand_boxes)
        return ranker.rerank_boxes(ctx, "label-x", cur, _cfg(**cfg), executor=ex, dry_run=True, t_now=T0)

    return run


def test_r1_box_switch_needs_a_comparable_share_of_unknown_boxes(box_rerank):
    # the candidate's unknown boxes score BELOW its true box: even counted as false positives its AP stays 1.0, so
    # only the unknown-share rule can tell that half of its boxes were never judged
    rep = box_rerank([(A, 0.9), (U, 0.5)])
    by = {r["id"]: r for r in rep["ranking"]}
    assert by["box:mmgdino-large"]["unknown_share"] == pytest.approx(0.5)
    assert by["box:owlv2-large"]["unknown_share"] == pytest.approx(0.0)
    d = rep["decision"]
    assert not d["switch"] and rep["current_after"] == "box:owlv2-large"   # old code: switched
    assert d["reasons"][0] == "keep box:owlv2-large" and "max_unknown_gap" in d["reasons"][1]
    assert d["unknown_share"] == {"candidate": 0.5, "current": 0.0, "max_gap": 0.1}
    assert rep["config"]["max_unknown_gap"] == 0.1

    loose = box_rerank([(A, 0.9), (U, 0.5)], max_unknown_gap=1.0)   # the tolerance is configurable
    assert loose["decision"]["switch"] and loose["current_after"] == "box:mmgdino-large"


def test_r1_box_switch_blocked_when_the_pessimistic_lower_bound_is_not_positive(box_rerank):
    rep = box_rerank([(A, 0.8), (U, 0.9)], max_unknown_gap=1.0)
    d = rep["decision"]
    assert d["gain"] == pytest.approx(0.5) and d["lcb"] <= 0 and not d["switch"]
    assert any("lower bound" in r for r in d["reasons"])
    assert box_rerank([(A, 0.9)])["decision"]["switch"]   # a real improvement still switches


def test_r1_unknown_stats_read_defensively():
    assert ranker._unknown_stats({"n_known": 3, "n_unknown": 1, "unknown_share": 0.25}) == (3, 1, 0.25)
    assert ranker._unknown_stats({"n_known_preds": 3, "n_unknown_preds": 1}) == (3, 1, 0.25)
    assert ranker._unknown_stats({}) == (0, 0, None)


# ---- R2: `boxes review-import --run RUN` imports into that run ------------------------------------------------------
def test_r2_boxes_review_import_passes_the_run(tmp_path, monkeypatch):
    from autolabel.cli import main
    from autolabel.context import Ctx

    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("AUTOLABEL_CONCEPT", raising=False)
    c = Ctx.load("razor_box")
    old = c.store.new_run("razor_box", "label", {"id": "box:owlv2-large"})
    c.store.finish_run(old, "done", {})
    newer = c.store.new_run("razor_box", "label", {"id": "box:owlv2-large"})
    c.store.finish_run(newer, "done", {})
    calls = []
    m = types.ModuleType("autolabel.boxes.review")
    m.import_review = lambda ctx, path, run_id=None, reviewer=None, **kw: calls.append((run_id, reviewer)) or {"n": 1}
    m.review_status = lambda ctx, r: {"answered": 1, "exported": 1, "pending": 0}
    monkeypatch.setitem(sys.modules, "autolabel.boxes.review", m)
    f = tmp_path / "answers.jsonl"
    f.write_text("{}\n")
    assert main(["boxes", "review-import", str(f), "--run", old, "--reviewer", "bob", "--concept", "razor_box"]) in (
        0, None)
    assert main(["boxes", "review-import", str(f), "--concept", "razor_box"]) in (0, None)
    assert calls == [(old, "bob"), (newer, None)]   # old code: run_id never reached import_review


# ---- R8: the GPU budget counts VLM windows the executor will re-ask -------------------------------------------------
def _stamp_prompt_hash(ctx, ex, stage, vid, ids):
    path = ex._cache_path(ex.stage_key(stage, "clips"), vid)
    d = json.loads(path.read_text())
    for i in ids:
        d["windows"][str(i)]["prompt_hash"] = "an-old-memory-prompt"
    path.write_text(json.dumps(d))


def test_r8_budget_counts_windows_answered_with_another_prompt(ctx, world, monkeypatch):
    monkeypatch.setenv("AUTOLABEL_MEMORY", "0")   # memory off now: every window wants the base prompt
    e = Executor(ctx, manage_models=False)
    e.run(CURRENT, POOL[:2], kind="label")
    by_vid = {v: list(range(10)) for v in POOL[:2]}
    assert ranker.estimate_cost(ctx, e, CURRENT, by_vid)["windows"] == 0        # fully cached on the base prompt
    _stamp_prompt_hash(ctx, e, CURRENT.classifier, "p0", [1, 2, 3])
    assert ranker.estimate_cost(ctx, e, CURRENT, by_vid)["windows"] == 3        # old code: 0 (re-asked for free)
    calls = world["qwen2.5vl-7b"].calls
    e.stage_outputs(CURRENT.classifier, "p0", list(range(10)))
    assert world["qwen2.5vl-7b"].calls == calls + 1                              # the executor does re-ask them


def test_r8_budget_counts_every_vlm_window_when_the_memory_can_prompt_it(ctx, world, monkeypatch):
    monkeypatch.setenv("AUTOLABEL_MEMORY", "1")
    e = Executor(ctx, manage_models=False)
    monkeypatch.setenv("AUTOLABEL_MEMORY", "0")
    e.run(CURRENT, POOL[:2], kind="label")
    monkeypatch.setenv("AUTOLABEL_MEMORY", "1")
    by_vid = {v: list(range(10)) for v in POOL[:2]}

    import autolabel.memory.fewshot as fewshot

    class FakeFewShot:   # a memory holding a reviewed window of another video: examples may be retrieved
        def __init__(self, c, ensure=None):
            self.mem = types.SimpleNamespace(items=lambda concept, *a, **k: [types.SimpleNamespace(video_id="p5")])

        def close(self):
            pass

    monkeypatch.setattr(fewshot, "FewShot", FakeFewShot)
    est = ranker.estimate_cost(ctx, e, CURRENT, by_vid)
    assert est["windows"] == 20 and est["gpu_s"] > 0   # old code: 0

    # a zero-shot stage never gets memory prompts: its cached windows stay free
    zs = Pipeline("zs:siglip-so400m", "temporal_segment", [Stage("siglip-so400m", "zero_shot_windows", "classifier")])
    assert ranker._memory_prompts(ctx, zs.classifier, ["p0"]) is None

    # memory with items of this video only (or the test split) prompts nothing: base prompt, cached
    FakeFewShot.__init__ = lambda self, c, ensure=None: setattr(self, "mem", types.SimpleNamespace(
        items=lambda concept, *a, **k: [types.SimpleNamespace(video_id="p0")]))
    assert ranker._memory_prompts(ctx, CURRENT.classifier, ["p0", "p1"]) == {"p0": "base", "p1": "all"}


def test_r8_rerank_used_budget_includes_the_re_asked_current_windows(ctx, world, monkeypatch):
    monkeypatch.setenv("AUTOLABEL_MEMORY", "0")
    from test_ranker_rerank import label_and_review

    rid = label_and_review(ctx)
    e = Executor(ctx, manage_models=False)
    _stamp_prompt_hash(ctx, e, CURRENT.classifier, "p0", [0, 1])
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=e, now_ts=T0, margin=10)
    assert rep["budget"]["used_windows"] == 60 + 2   # candidate 60 new + the current's 2 re-asked (old code: 60)


# ---- R9: rerank scores with the label run's prompt notes, not the ones feedback just added ---------------------------
class Recording:
    def __init__(self, inner):
        self.inner, self.prompts = inner, []

    @property
    def calls(self):
        return self.inner.calls

    @property
    def entry(self):
        return self.inner.entry

    def infer(self, req):
        self.prompts.append((req.params or {}).get("prompt"))
        return self.inner.infer(req)


def test_r9_rerank_uses_the_label_runs_prompt_notes(ctx, world, monkeypatch):
    from autolabel.orchestrator import executor as exmod

    monkeypatch.setenv("AUTOLABEL_MEMORY", "0")
    monkeypatch.setattr(exmod, "ensure_model", lambda *a, **k: None)
    world["qwen3vl-8b"] = Recording(world["qwen3vl-8b"])
    st = agent.LoopState({"round": 1, "steps": {}})
    agent.step_label(ctx, st)
    rid = st.loop["label_run"]
    assert ctx.store.run(rid)["params"]["prompt_notes"] == []
    assert ctx.store.get_state(ctx.concept, f"label_prompt:{rid}")["prompt_notes"] == []
    assert ranker.label_prompt_notes(ctx, rid) == []
    preds = ctx.store.predictions(rid)
    ctx.store.add_reviews([{"prediction_id": p["id"], "run_id": rid, "reviewer": "alice",
                            "verdict": "shaving_face" if is_pos(p["video_id"], p["window_id"]) else "background"}
                           for p in preds])
    note = "Important: trimming a beard is NOT shaving - answer no."
    ctx.store.set_state(ctx.concept, "prompt_notes", [note])   # what feedback adds from this round's FPs

    cur_calls = world["qwen2.5vl-7b"].calls
    rep = ranker.rerank(ctx, rid, include=MODELS, executor=Executor(ctx, manage_models=False), now_ts=T0)
    assert world["qwen2.5vl-7b"].calls == cur_calls   # old code: re-asked with the new note (in-sample tuning)
    assert world["qwen3vl-8b"].prompts and not any(note in (p or "") for p in world["qwen3vl-8b"].prompts)
    assert rep["prompt_notes"] == {"source": "label run", "notes": []}
    assert rep["budget"]["used_windows"] == 60
    assert ctx.prompt_notes() == [note] and "prompt_notes" not in vars(ctx)   # the live notes are untouched
    assert ctx.store.get_state(ctx.concept, f"ranking_shadow:{rid}")["prompt_notes"] == []

    # the next label run is answered with the note, and its own rerank scores with it
    snap = ranker.prompt_snapshot(ctx)
    assert snap["prompt_notes"] == [note]


def test_r9_cli_label_records_the_prompt(ctx, world, monkeypatch, capsys):
    from autolabel.cli import main
    from autolabel.orchestrator import executor as exmod

    monkeypatch.setenv("AUTOLABEL_MEMORY", "0")
    monkeypatch.setattr(exmod, "ensure_model", lambda *a, **k: None)
    monkeypatch.setattr("autolabel.context.Ctx.client", lambda self, mid: world[mid])
    ctx.store.set_state(ctx.concept, "prompt_notes", ["Important: N1"])
    assert main(["label", "--videos", "p0", "--concept", "shaving_face", "--no-manage-models"]) in (0, None)
    rid = ctx.store.latest_run(ctx.concept, "label")["run_id"]
    assert ctx.store.run(rid)["params"]["prompt_notes"] == ["Important: N1"]
    ctx.store.set_state(ctx.concept, "prompt_notes", ["Important: N1", "Important: N2"])
    assert ranker.label_prompt_notes(ctx, rid) == ["Important: N1"]


# ---- R10: pooled AP puts every round on the pipeline's current calibration ----------------------------------------
def test_r10_pooled_scores_are_recomputed_from_raw_with_the_current_calibration():
    from autolabel.eval.metrics import apply_platt

    cal = {"a": 4.0, "b": -2.0}
    p = Pipeline("vlm:x", "temporal_segment", [Stage("qwen3vl-8b", "classify_windows", "classifier")],
                 calibration=cal)
    raw1, raw2 = [0.9, 0.2, 0.6], [0.3, 0.8]
    wins = lambda vid, n: [{"video_id": vid, "window_id": i, "y": i % 2 == 0, "w": 1.0} for i in range(n)]
    rounds = [  # round 1 stored finals under an old calibration (a constant shift), round 2 under none
        {"run_id": "r1", "decay": 0.5, "shadow": {"windows": wins("v1", 3), "scores": {
            "vlm:x": [[0.99, r, True] for r in raw1]}}},
        {"run_id": "r2", "decay": 1.0, "shadow": {"windows": wins("v2", 3), "scores": {
            "vlm:x": [[0.01, raw2[0], True], [0.5, raw2[1], True], [None, None, False]]}}},   # last: not scored
    ]
    t = ranker._pooled(rounds, ["vlm:x"], {"vlm:x": p})["vlm:x"]
    want = [apply_platt(r, cal) for r in raw1 + raw2]
    assert np.allclose(t["s"], want)                 # old code: the stored 0.99 / 0.01 / 0.5 of two scales
    assert len(t["y"]) == 5

    stopped = {"run_id": "r3", "decay": 1.0, "shadow": {"windows": wins("v3", 1), "scores": {
        "vlm:x": [[0.0, None, False]]}}}            # prefilter-stopped: 0.0 under any calibration
    assert ranker._pooled([stopped], ["vlm:x"], {"vlm:x": p})["vlm:x"]["s"].tolist() == [0.0]
    failed = {"run_id": "r4", "decay": 1.0, "shadow": {"windows": wins("v4", 1), "scores": {
        "vlm:x": [[0.5, None, True]]}}}             # reached, no score: uncertain
    assert ranker._pooled([failed], ["vlm:x"], {"vlm:x": p})["vlm:x"]["s"].tolist() == [0.5]


# ---- R11: frozen-test benchmark scores never steer prior_rank or the LLM shortlist -----------------------------------
def test_r11_benchmark_scores_do_not_steer_the_planner(ctx):
    from autolabel.orchestrator import planner

    assert "benchmark" not in planner.SOURCE_PRIORITY
    by = {c.id: c for c in planner.enumerate_candidates(ctx)}
    ctx.store.upsert_model_score(ctx.concept, "zs:siglip-so400m", "ap", 0.6, 100, "bakeoff")
    ctx.store.upsert_model_score(ctx.concept, "vlm:qwen3vl-8b", "ap", 0.99, 100, "benchmark")
    ranked = [c.id for c in planner.prior_rank(ctx, [by["vlm:qwen3vl-8b"], by["zs:siglip-so400m"]])]
    assert ranked == ["zs:siglip-so400m", "vlm:qwen3vl-8b"]   # old code: the test-split 0.99 ranked first
    table = planner._score_table(ctx, "ap")
    assert not any(src == "benchmark" for _, src in table)
    rows = planner._candidate_rows(ctx, [by["vlm:qwen3vl-8b"], by["zs:siglip-so400m"]])
    assert "benchmark" not in rows and "0.99" not in rows and "0.6 (bakeoff" in rows


# ---- F20: one lock for the loop and the standalone GPU commands; release only what the loop started -----------------
def _exit(argv) -> int:
    from autolabel.cli import main

    try:
        return main(argv) or 0
    except SystemExit as e:
        return e.code


def test_f20_standalone_gpu_commands_wait_for_the_loop_lock(ctx, world, monkeypatch, capsys):
    from autolabel.cli import main

    rk = types.ModuleType("autolabel.orchestrator.ranker")
    seen = []
    rk.rerank = lambda *a, **k: seen.append("rerank") or {}
    rk.format_ranking = lambda rep: ""
    monkeypatch.setitem(sys.modules, "autolabel.orchestrator.ranker", rk)
    rid = ctx.store.new_run(ctx.concept, "label", CURRENT.to_dict())
    ctx.store.finish_run(rid, "done", {})
    ctx.store.set_splits(ctx.concept, {"s9": "seed"}, force=True)
    c = ["--concept", "shaving_face"]
    with agent.loop_lock(ctx):
        for argv in (["rerank", *c], ["label", "--videos", "p0", *c], ["bakeoff", "--videos", "s9", *c],
                     ["benchmark", *c]):
            capsys.readouterr()
            code = _exit(argv)
            err = capsys.readouterr().err
            assert code != 0 and "already running" in err, (argv, code, err)
    assert seen == []                                          # nothing ran beside the loop
    assert agent._loop_lock is agent.loop_lock
    assert _exit(["rerank", *c]) == 0 and seen == ["rerank"]   # free again


def test_f20_release_models_stops_only_the_containers_the_loop_started(ctx, monkeypatch):
    downs = []
    running = [{"gdino", "siglip"}]

    class FakeModelManager:
        def __init__(self, c):
            pass

        def running_services(self):
            return set(running[0])

        def down(self, model_ids=None):
            downs.append(model_ids)
            return ["qwen3vl"]

    monkeypatch.setitem(sys.modules, "autolabel.models.manager", types.SimpleNamespace(ModelManager=FakeModelManager))
    before = agent.running_services(ctx)
    assert before == {"gdino", "siglip"}
    running[0] = {"gdino", "siglip", "qwen3vl"}               # the loop started qwen3vl
    assert agent.release_models(ctx, before) == ["qwen3vl"]
    assert downs == [["qwen3vl-8b"]]                          # old code: down() = the whole compose project
    running[0] = {"gdino", "siglip"}
    assert agent.release_models(ctx, before) == [] and len(downs) == 1   # nothing of ours is up: nothing stopped
    assert agent.release_models(ctx, None) == [] and len(downs) == 1     # unknown baseline: stop nothing


def test_release_models_restarts_what_the_loop_evicted(ctx, monkeypatch):
    calls = []
    running = [{"gdino", "siglip"}]   # qwen3vl ran before the loop (the chat agents' LLM); the loop evicted it

    class FakeModelManager:
        def __init__(self, c):
            pass

        def running_services(self):
            return set(running[0])

        def down(self, model_ids=None):
            calls.append(("down", model_ids))
            running[0] -= {"siglip"}
            return ["siglip"]

        def up(self, model_ids, evict=True, wait=True):
            calls.append(("up", model_ids, evict))
            running[0] |= {"qwen3vl"}
            return model_ids

    monkeypatch.setitem(sys.modules, "autolabel.models.manager", types.SimpleNamespace(ModelManager=FakeModelManager))
    assert agent.release_models(ctx, {"gdino", "qwen3vl"}) == ["siglip"]
    assert calls == [("down", ["siglip-so400m"]), ("up", ["qwen3vl-8b"], False)]   # never evicts anything else
    assert running[0] == {"gdino", "qwen3vl"}
    calls.clear()
    assert agent.release_models(ctx, {"gdino", "qwen3vl"}) == [] and calls == []   # nothing started, nothing evicted


def test_keep_services_are_never_stopped_and_always_restored(ctx, monkeypatch):
    calls = []
    running = [{"siglip"}]   # qwen3vl (the chat LLM) was down when the loop began and is down again now

    class FakeModelManager:
        def __init__(self, c):
            pass

        def running_services(self):
            return set(running[0])

        def down(self, model_ids=None):
            calls.append(("down", model_ids))
            running[0] -= {"siglip"}
            return ["siglip"]

        def up(self, model_ids, evict=True, wait=True):
            calls.append(("up", model_ids, evict))
            running[0] |= {"qwen3vl"}
            return model_ids

    monkeypatch.setitem(sys.modules, "autolabel.models.manager", types.SimpleNamespace(ModelManager=FakeModelManager))
    ctx.cfg.setdefault("resources", {})["keep_services"] = ["qwen3vl"]
    assert agent.release_models(ctx, set()) == ["siglip"]
    assert calls == [("down", ["siglip-so400m"]), ("up", ["qwen3vl-8b"], False)]
    running[0] = {"qwen3vl"}   # the loop (re)started the chat LLM itself: it is kept, not stopped
    calls.clear()
    assert agent.release_models(ctx, set()) == [] and calls == []


def test_f20_run_loop_releases_only_what_it_started(ctx, monkeypatch):
    downs = []
    state = {"n": 0}

    class FakeModelManager:
        def __init__(self, c):
            pass

        def running_services(self):
            state["n"] += 1
            return {"internvl"} if state["n"] == 1 else {"internvl", "siglip"}

        def down(self, model_ids=None):
            downs.append(model_ids)
            return ["siglip"]

    monkeypatch.setitem(sys.modules, "autolabel.models.manager", types.SimpleNamespace(ModelManager=FakeModelManager))
    for name in agent.ALL_STEPS:
        monkeypatch.setitem(agent.STEPS, name, lambda c, st: {})
    monkeypatch.setattr(agent.resources, "require_ram", lambda cfg, need_gb=None: 64.0)
    agent.run_loop(ctx, steps=["splits"])
    assert downs == [["siglip-so400m"]]   # someone's internvl keeps running


# ---- F1gap: the bake-off never fits on the frozen test split -------------------------------------------------------
def test_f1gap_seed_guard_refuses_test_videos_even_when_non_seed_is_allowed(ctx):
    from autolabel.orchestrator import bakeoff

    ctx.store.set_splits(ctx.concept, {"s0": "seed", "p0": "pool", "t0": "test"})
    with pytest.raises(ValueError, match="frozen test split"):
        bakeoff._seed_guard(ctx, ["s0", "t0"], allow_non_seed=True)   # old code: allowed
    with pytest.raises(ValueError, match="frozen test split"):
        bakeoff.run_bakeoff(ctx, video_ids=["t0"], candidates=[], allow_non_seed=True)
    assert bakeoff._seed_guard(ctx, ["s0", "p0"], allow_non_seed=True) == (["s0", "p0"], ["p0"])
    with pytest.raises(ValueError, match="not in the seed split"):
        bakeoff._seed_guard(ctx, ["s0", "p0"], allow_non_seed=False)
    assert ctx.store.runs(ctx.concept, "bakeoff") == []
