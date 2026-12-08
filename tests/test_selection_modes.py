"""Selection modes end to end: a concept with zero GT is labelled (zero-shot) and the GT path stays (few-shot).

Covers: the loop from splits to the review wait for a zero-GT window concept and a zero-GT box concept, auto mode
resolving both ways and upgrading a zero-shot start once seed GT arrives, few_shot without GT failing clearly,
shaving_face unchanged, rerank after a zero-shot round (switch with a Platt refit, keep, and no switch to
uncalibrated dual-encoder logits), the larger first review sample, the CLI and the engine status. Fakes only: no GPU,
no containers, no network.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_ranker_rerank import T0, label_and_review, perfect, world  # noqa: F401 - world is a fixture
from test_selection import fresh  # noqa: F401 - fixture

from autolabel import bridge
from autolabel.cli import main
from autolabel.orchestrator import agent
from autolabel.orchestrator.bakeoff import current_pipeline, run_bakeoff
from autolabel.orchestrator.executor import Executor
from autolabel.orchestrator.selection import decision, review_pcts, review_policy, selection_mode, upgrade_due
from autolabel.spec import ConceptSpec, Selection, load_spec


def seed_gt(ctx, media, n_videos: int = 3, pos_s: float = 40, n_windows: int = 20, split: str = "seed") -> list[str]:
    """n_videos GT videos (own channels), positive for the first pos_s seconds and background after."""
    vids = []
    for i in range(n_videos):
        v = media(f"g{i}", n_windows, f"gch{i}")
        ctx.store.add_gt(ctx.concept, v, [{"t0": 0, "t1": pos_s, "label": ctx.spec.positive_label}], "tester", "gt",
                         [(0, n_windows * ctx.window_s)])
        ctx.store.set_splits(ctx.concept, {v: split})
        vids.append(v)
    return vids


def new_pool(ctx, media, names=("u1", "u2")) -> None:
    for k, v in enumerate(names):
        media(v, 20, f"new{k}")
        ctx.store.add_concept_video(ctx.concept, v, origin="sourced", status="downloaded")


# ---- spec defaults ------------------------------------------------------------------------------------------------
def test_defaults_and_shaving_face_unchanged(ctx):
    s = Selection()
    assert (s.mode, s.min_gt_videos, s.min_gt_pos_windows, s.zero_shot_pipeline, s.zero_shot_review_factor) == \
        ("auto", 3, 30, None, 2.0)
    bare = ConceptSpec(concept="x", description="d", question="q?", positive_label="x", prompts={"positive": ["p"]})
    assert bare.selection.mode == "auto"
    assert load_spec("shaving_face").selection.mode == "few_shot"
    # the drafts other work adds keep validating (initial_* floors stay accepted)
    for p in sorted(Path("configs/concepts/drafts").glob("*.yaml")):
        load_spec(str(p))


def test_shaving_face_like_seed_gt_resolves_few_shot_in_auto(ctx, media, fake_client, monkeypatch):
    """With the default auto mode, a concept with seed GT like shaving_face's still takes the measured bake-off."""
    ctx.spec.selection = Selection()
    seed_gt(ctx, media, n_videos=4, pos_s=48)
    choice = decision(ctx, ctx.store.split_videos(ctx.concept, "seed"))
    assert choice["mode"] == "few_shot" and choice["seed_support"]["positive"] == 48
    client = fake_client("qwen3vl-8b", lambda v, i: .9 if i < 12 else .1)
    monkeypatch.setattr(ctx, "client", lambda mid: client)
    rep = run_bakeoff(ctx, candidates=[{"id": "vlm:qwen3vl-8b", "label_type": "temporal_segment", "stages": [
        {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier"}]}],
        executor=Executor(ctx, manage_models=False))
    assert rep["mode"] == "few_shot" and rep["run_id"].startswith("bakeoff-") and rep["chosen"] == "vlm:qwen3vl-8b"
    assert current_pipeline(ctx).calibration is not None and selection_mode(ctx) == "few_shot"
    assert ctx.store.model_scores(ctx.concept)   # measured: scores written, unlike zero-shot


@pytest.mark.parametrize("n_videos,pos_s,n_windows,label_type,mode", [
    (3, 40, 20, "temporal_segment", "few_shot"),    # 3 videos, 30 positive / 30 negative windows
    (2, 40, 20, "temporal_segment", "zero_shot"),   # too few videos
    (3, 36, 20, "temporal_segment", "zero_shot"),   # 27 positive windows < 30
    (3, 76, 20, "temporal_segment", "zero_shot"),   # 57 positive, 3 negative windows < 30
])
def test_auto_resolves_both_ways(fresh, media, n_videos, pos_s, n_windows, label_type, mode):
    seed_gt(fresh, media, n_videos, pos_s, n_windows)
    assert decision(fresh, fresh.store.split_videos(fresh.concept, "seed"))["mode"] == mode
    assert decision(fresh, [], "few_shot")["mode"] == "few_shot"   # an explicit mode is taken as given


def test_auto_ignores_gt_outside_the_seed_split(fresh, media):
    seed_gt(fresh, media, split="pool")
    assert run_bakeoff(fresh)["mode"] == "zero_shot"


# ---- zero-GT window concept through the loop ------------------------------------------------------------------------
def test_zero_gt_window_concept_runs_the_loop_until_review(fresh, media, capsys, monkeypatch):
    new_pool(fresh, media)
    res = agent.run_loop(fresh, models="qwen3vl-8b")
    assert res["status"] == "waiting_for_review", res
    steps = res["steps"]
    assert [s for s in ("splits", "prepare", "bakeoff", "label", "qc_route", "qc_export")
            if steps[s]["status"] != "done"] == []
    assert steps["review"]["status"] == "waiting"
    rep = steps["bakeoff"]["result"]["report"]
    assert rep["mode"] == "zero_shot" and rep["chosen"] == "vlm:qwen3vl-8b" and rep["chosen_value"] is None
    assert rep["selection"]["requested_mode"] == "auto" and "below the few-shot minimum" in rep["reason"]
    # recorded like a bake-off: run kind bakeoff (mode zero_shot), zeroshot-<run> reports, state
    run = fresh.store.runs(fresh.concept, "bakeoff")[-1]
    assert run["status"] == "done" and run["params"]["mode"] == "zero_shot"
    assert Path(rep["paths"]["json"]).name == f"zeroshot-{run['run_id']}.json"
    md = Path(rep["paths"]["md"]).read_text()
    assert "| vlm:qwen3vl-8b |" in md and "uncalibrated" in md and "No GT was read" in md
    assert selection_mode(fresh) == "zero_shot" and current_pipeline(fresh).calibration is None
    assert fresh.store.model_scores(fresh.concept) == [] and fresh.store.gt_videos(fresh.concept) == []
    # QC: the spec's initial band and the doubled first review sample
    route = steps["qc_route"]["result"]
    assert route["band_source"] == "initial_band" and route["review_policy"]["first_zero_shot_round"]
    assert route["review_policy"]["human_review_pct"] == 24 and route["review_policy"]["audit_pct"] == 10
    assert route["max_reviews"] == 10   # ceil(24% of 40 windows)
    # status: the CLI and the engine report the mode
    capsys.readouterr()
    monkeypatch.setattr("autolabel.cli._ctx", lambda args: fresh)
    assert main(["status"]) == 0
    assert "selection: zero_shot" in capsys.readouterr().out
    st = bridge.concept_status(fresh)
    assert st["selection_mode"] == "zero_shot" and st["selection"]["calibrated"] is False


def test_zero_gt_box_concept_labels_with_the_fused_detectors(tmp_path, monkeypatch):
    from test_boxes_pipeline import FakeBoxModel, make_frames

    from autolabel.context import Ctx
    from autolabel.models.client import reset_clients
    from autolabel.orchestrator import executor

    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / "data"))
    reset_clients()
    ctx = Ctx.load("razor_box")
    assert ctx.spec.selection.mode == "auto" and ctx.spec.boxes.verifiers   # verifier listed, but one class: off
    clients = {m: FakeBoxModel(m, "good") for m in ("mmgdino-large", "sam3", "owlv2-base")}
    monkeypatch.setattr(ctx, "client", lambda mid: clients[mid])
    monkeypatch.setattr(executor, "ensure_model", lambda *a, **k: None)
    monkeypatch.setattr(agent.resources, "require_ram", lambda *a, **k: 64)
    monkeypatch.setattr(agent, "running_services", lambda c: set())
    monkeypatch.setattr(agent, "release_models", lambda *a, **k: [])
    for v in ("p1", "p2"):
        make_frames(ctx, v)
    ctx.store.set_splits(ctx.concept, {"p1": "pool", "p2": "pool"})
    res = agent.run_loop(ctx, steps="bakeoff,label,qc_route,qc_export,review")
    assert res["status"] == "waiting_for_review", res
    rep = res["steps"]["bakeoff"]["result"]["report"]
    assert rep["mode"] == "zero_shot" and rep["chosen"] == "box:fuse(sam3,owlv2-base,mmgdino-large)"
    assert all(not c.startswith("box:mmgdino-large+verify") for c in rep["values"])
    pipe = current_pipeline(ctx)
    assert pipe.calibration is None and [s.model for s in pipe.stages] == ["sam3", "owlv2-base", "mmgdino-large"]
    assert res["steps"]["label"]["result"]["rows"] == 2
    assert res["steps"]["qc_export"]["result"]["boxes_review"]["exported"] > 0
    assert selection_mode(ctx) == "zero_shot"


# ---- explicit modes, the named pipeline, the upgrade -----------------------------------------------------------------
def test_few_shot_without_gt_fails_clearly(fresh, capsys, monkeypatch):
    with pytest.raises(ValueError, match="zero_shot"):
        run_bakeoff(fresh, mode="few_shot")
    monkeypatch.setattr("autolabel.cli._ctx", lambda args: fresh)
    with pytest.raises(SystemExit):
        main(["bakeoff", "--mode", "few_shot"])
    assert "--mode zero_shot" in capsys.readouterr().err
    assert current_pipeline(fresh) is None


def test_cli_mode_overrides_the_spec(ctx, monkeypatch, capsys):
    """shaving_face is few_shot in its spec; --mode zero_shot starts it without GT."""
    monkeypatch.setattr("autolabel.cli._ctx", lambda args: ctx)
    assert main(["bakeoff", "--mode", "zero_shot", "--models", "qwen3vl-8b", "--no-manage-models"]) == 0
    out = capsys.readouterr().out
    assert "selection=zero_shot" in out and "zero_shot, uncalibrated" in out
    assert ctx.store.get_state(ctx.concept, "selection")["requested_mode"] == "zero_shot"


def test_named_zero_shot_pipeline(fresh):
    fresh.spec.selection.zero_shot_pipeline = "vlm:internvl3.5-8b"
    rep = run_bakeoff(fresh)
    assert rep["chosen"] == "vlm:internvl3.5-8b" and "selection.zero_shot_pipeline" in rep["reason"]
    fresh.spec.selection.zero_shot_pipeline = "vlm:nope"
    with pytest.raises(ValueError, match="not a candidate"):
        run_bakeoff(fresh)
    fresh.spec.selection.zero_shot_pipeline = "cascade:siglip-so400m>qwen3vl-8b@r0.95"
    with pytest.raises(ValueError, match="seed GT"):
        run_bakeoff(fresh)


def test_other_concepts_priors_choose_and_ties_go_cheaper(fresh):
    fresh.registry["qwen3vl-8b"].gpu_mem_gb, fresh.registry["internvl3.5-8b"].gpu_mem_gb = 25, 33   # scenario sizes
    fresh.store.upsert_model_score("other", "vlm:internvl3.5-8b", "ap", .90, 50, "bakeoff")
    fresh.store.upsert_model_score("other", "qwen3vl-8b", "ap", .80, 50, "feedback_ranked")
    rep = run_bakeoff(fresh)
    assert rep["chosen"] == "vlm:internvl3.5-8b" and "other_concepts" in rep["rule"]
    fresh.store.upsert_model_score("other", "qwen3vl-8b", "ap", .898, 50, "feedback_ranked")
    assert run_bakeoff(fresh)["chosen"] == "vlm:qwen3vl-8b"   # within 0.005: the 25 GB model beats the 33 GB one


def test_auto_upgrades_a_zero_shot_start_when_seed_gt_arrives(fresh, media, monkeypatch):
    assert run_bakeoff(fresh)["mode"] == "zero_shot"
    st = agent.LoopState({"round": 2, "steps": {}}, models=["qwen3vl-8b"])
    assert "reranking on review feedback" in agent.bakeoff_skipped(fresh, st)
    seed_gt(fresh, media)
    assert upgrade_due(fresh)
    st = agent.LoopState({"round": 3, "steps": {}}, models=["qwen3vl-8b"])
    assert agent.bakeoff_skipped(fresh, st) is None
    out = agent.step_bakeoff(fresh, st)
    assert out["upgrade"].startswith("zero_shot -> few_shot") and out["report"]["mode"] == "few_shot"
    assert selection_mode(fresh) == "few_shot" and current_pipeline(fresh).calibration is not None
    assert not upgrade_due(fresh)   # once few_shot, rerank chooses from here
    # mode zero_shot (explicit) never upgrades on its own
    fresh.store.set_state(fresh.concept, "selection_mode", "zero_shot")
    fresh.spec.selection.mode = "zero_shot"
    assert not upgrade_due(fresh)


def test_a_failed_upgrade_keeps_the_zero_shot_pipeline_labelling(fresh, media, monkeypatch):
    from autolabel.orchestrator import bakeoff

    run_bakeoff(fresh)
    seed_gt(fresh, media)

    def boom(*a, **k):
        raise ValueError("GPU1 is full")

    monkeypatch.setattr(bakeoff, "_run_few_shot", boom)
    out = agent.step_bakeoff(fresh, agent.LoopState({"round": 2, "steps": {}}, models=["qwen3vl-8b"]))
    assert out["skipped"] and out["upgrade"] == "failed" and "GPU1 is full" in out["reason"]
    assert current_pipeline(fresh).id == "vlm:qwen3vl-8b" and selection_mode(fresh) == "zero_shot"


# ---- review sample -------------------------------------------------------------------------------------------------
def test_first_review_sample_factor_floor_and_cap(fresh):
    assert review_pcts(fresh) == {"human_review_pct": 24.0, "audit_pct": 10.0}
    fresh.spec.selection = Selection(initial_review_pct=50, initial_audit_pct=50)   # the drafts' floors
    assert review_pcts(fresh) == {"human_review_pct": 50.0, "audit_pct": 50.0}
    fresh.spec.selection = Selection(zero_shot_review_factor=10)
    assert review_pcts(fresh) == {"human_review_pct": 100.0, "audit_pct": 50.0}
    # few-shot runs and calibrated pipelines use the plain budgets
    fresh.store.set_state(fresh.concept, "selection_mode", "few_shot")
    assert not review_policy(fresh, {"pipeline": {"id": "vlm:x"}})["first_zero_shot_round"]
    fresh.store.set_state(fresh.concept, "selection_mode", "zero_shot")
    assert review_policy(fresh, {"pipeline": {"id": "vlm:x"}})["first_zero_shot_round"]
    assert not review_policy(fresh, {"pipeline": {"id": "vlm:x", "calibration": {"a": 1, "b": 0}}})[
        "first_zero_shot_round"]


# ---- rerank after a zero-shot round --------------------------------------------------------------------------------
def zero_shot_start(ctx, pipeline_id: str) -> None:
    ctx.spec.selection = Selection(mode="zero_shot", zero_shot_pipeline=pipeline_id)
    rep = run_bakeoff(ctx, executor=Executor(ctx, manage_models=False))
    assert rep["mode"] == "zero_shot" and current_pipeline(ctx).calibration is None


def test_rerank_after_a_zero_shot_round_switches_with_a_platt_refit(ctx, world):
    from autolabel.orchestrator import ranker

    zero_shot_start(ctx, "vlm:qwen2.5vl-7b")   # the noisy model
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=["qwen3vl-8b", "qwen2.5vl-7b"], executor=Executor(ctx, manage_models=False),
                        now_ts=T0)
    assert rep["switched"] and rep["current_after"] == "vlm:qwen3vl-8b"
    cur = current_pipeline(ctx)
    assert cur.calibration is not None and rep["calibration"]["source"].startswith("Platt refit")
    assert not review_policy(ctx, {"pipeline": cur.to_dict()})["first_zero_shot_round"]


def test_rerank_after_a_zero_shot_round_keeps_a_good_start_uncalibrated(ctx, world):
    from autolabel.orchestrator import ranker

    zero_shot_start(ctx, "vlm:qwen3vl-8b")   # the perfect model
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=["qwen3vl-8b", "qwen2.5vl-7b"], executor=Executor(ctx, manage_models=False),
                        now_ts=T0)
    assert not rep["switched"] and rep["current_after"] == "vlm:qwen3vl-8b"
    assert current_pipeline(ctx).calibration is None   # QC thresholds from feedback are fitted on these raw scores


@pytest.mark.parametrize("calib_min,switched", [(10, True), (1000, False)])
def test_rerank_never_switches_to_uncalibrated_dual_encoder_logits(ctx, world, fake_client, calib_min, switched):
    from autolabel.orchestrator import ranker

    world["siglip-so400m"] = fake_client("siglip-so400m", lambda v, i: 4.0 if perfect(v, i) > .5 else -4.0)
    zero_shot_start(ctx, "vlm:qwen2.5vl-7b")
    rid = label_and_review(ctx)
    rep = ranker.rerank(ctx, rid, include=["qwen2.5vl-7b", "siglip-so400m"],
                        executor=Executor(ctx, manage_models=False), now_ts=T0, calib_min_per_class=calib_min)
    assert rep["switched"] is switched
    if switched:
        assert current_pipeline(ctx).id == "zs:siglip-so400m" and current_pipeline(ctx).calibration["x"] == "raw"
    else:
        assert current_pipeline(ctx).id == "vlm:qwen2.5vl-7b"
        assert "uncalibrated dual-encoder logits" in rep["decision"]["reasons"][-1]
    assert json.loads(Path(rep["report_path"]).read_text())["switched"] is switched
