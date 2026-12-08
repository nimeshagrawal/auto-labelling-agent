"""A new concept reaches human review without GT; selection never turns test accuracy into a training prior."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from autolabel import bridge
from autolabel.cli import main
from autolabel.orchestrator import agent, executor
from autolabel.orchestrator.bakeoff import current_pipeline, run_bakeoff
from autolabel.orchestrator.pipeline import Pipeline, Stage
from autolabel.orchestrator.selection import decision, review_policy, seed_support
from autolabel.qc.router import route
from autolabel.service.app import create_app
from autolabel.spec import Boxes, ConceptSpec, Selection
from test_service import submit


@pytest.fixture
def fresh(ctx, monkeypatch, fake_client):
    ctx.spec = ConceptSpec(concept="pouring_water", description="pouring water into a cup",
                           question="Is water being poured into a cup?", positive_label="pouring_water",
                           prompts={"positive": ["water being poured into a cup"]})
    ctx.cfg["memory"]["enabled"] = False
    ctx.cfg["ranking"]["manage_models"] = False
    # the selection mechanism is tested from a registry without priors; the shipped reviso-9b prior (the default
    # window labeller, our benchmark log s18) is tested in test_shipped_registry_prior_makes_reviso_the_zero_shot_pick
    monkeypatch.setattr(ctx.registry["reviso-9b"], "metrics", {})
    monkeypatch.setattr(executor, "ensure_model", lambda *a, **k: None)
    monkeypatch.setattr(agent.resources, "require_ram", lambda *a, **k: 64)
    monkeypatch.setattr(agent, "running_services", lambda c: set())
    monkeypatch.setattr(agent, "release_models", lambda *a, **k: [])
    clients = {}

    def client(mid):
        if mid not in clients:
            clients[mid] = fake_client(mid, lambda v, i: .95 if i % 2 else .05,
                                       label_fn=lambda v, i: ctx.spec.positive_label if i % 2 else "other")
        return clients[mid]

    monkeypatch.setattr(ctx, "client", client)
    return ctx


def vlm(mid="qwen3vl-8b"):
    return Pipeline(f"vlm:{mid}", "temporal_segment", [Stage(mid, "classify_windows", "classifier")])


@pytest.mark.parametrize("settings", [{"mode": "bad"}, {"min_gt_videos": 0}, {"min_gt_pos_windows": 0},
                                     {"initial_audit_pct": 101}, {"initial_review_pct": float("nan")},
                                     {"zero_shot_review_factor": 0.5}, {"min_seed_groups": 3}])
def test_invalid_selection_is_rejected(settings):
    with pytest.raises(ValidationError):
        Selection(**settings)


def test_no_gt_selection_reports_unknown_quality_and_does_not_fit(fresh, monkeypatch):
    monkeypatch.setattr(executor.Executor, "prepare", lambda *a: pytest.fail("must not extract media"))
    monkeypatch.setattr(fresh, "client", lambda *a: pytest.fail("deterministic selection must not infer"))
    rep = run_bakeoff(fresh)
    assert rep["mode"] == "zero_shot" and rep["chosen"] == "vlm:qwen3vl-8b"
    assert rep["selection"]["seed_support"]["positive"] == 0
    assert rep["chosen_value"] is None and rep["meets_floor"] is None
    assert current_pipeline(fresh).calibration is None
    assert fresh.store.model_scores(fresh.concept) == []
    assert json.load(open(rep["paths"]["json"])) == rep
    assert "unmeasured" in rep["reason"]
    assert not any(r["id"].startswith("cascade:") for r in rep["candidates"])


def test_auto_counts_only_seed_gt_videos(fresh, media):
    for i in range(3):
        v = media(f"s{i}", 20, f"ch{i}")
        fresh.store.add_gt(fresh.concept, v, [{"t0": 0, "t1": 40, "label": fresh.spec.positive_label}],
                           "tester", "gt", [(0, 80)])
        fresh.store.set_splits(fresh.concept, {v: "seed" if i < 2 else "test"})
    choice = decision(fresh, fresh.store.split_videos(fresh.concept, "seed"))
    assert choice["mode"] == "zero_shot" and choice["seed_support"]["videos"] == 2
    media("s3", 20, "ch3")
    fresh.store.add_gt(fresh.concept, "s3", [{"t0": 0, "t1": 40, "label": fresh.spec.positive_label}],
                       "tester", "gt", [(0, 80)])
    fresh.store.set_splits(fresh.concept, {"s3": "seed"})
    rep = run_bakeoff(fresh, candidates=[vlm()], executor=executor.Executor(fresh, manage_models=False))
    assert rep["mode"] == "few_shot" and rep["n_pos"] == rep["n_neg"] == 30
    assert current_pipeline(fresh).calibration is not None
    fresh.store.upsert_video("s3", channel_id="ch0")
    assert seed_support(fresh, ["s0", "s1", "s3"])["groups"] == 2


def test_explicit_zero_shot_never_reads_gt_and_few_shot_still_requires_it(fresh, monkeypatch):
    fresh.spec.selection.mode = "few_shot"
    with pytest.raises(ValueError, match="no GT videos"):
        run_bakeoff(fresh)
    fresh.spec.selection.mode = "zero_shot"
    monkeypatch.setattr(fresh.store, "gt_window_labels", lambda *a, **k: pytest.fail("no GT read"))
    assert run_bakeoff(fresh)["mode"] == "zero_shot"
    fresh.store.set_splits(fresh.concept, {"heldout": "test"})
    with pytest.raises(ValueError, match="frozen test"):
        run_bakeoff(fresh, video_ids=["heldout"], allow_non_seed=True)


def test_priors_exclude_this_concept_test_scores_and_unknown_sources(fresh):
    for concept, mid, value, source in [
        (fresh.concept, "internvl3.5-8b", 1, "feedback"),
        ("other", "internvl3.5-8b", 1, "benchmark"),
        ("other", "internvl3.5-8b", 1, "unknown"),
        ("other", "qwen3vl-8b", .8, "feedback"),
        ("other", "qwen3vl-8b", .9, "bakeoff"),
        ("another", "qwen2.5vl-7b", float("inf"), "feedback"),
    ]:
        fresh.store.upsert_model_score(concept, mid, "ap", value, 30, source)
    rep = run_bakeoff(fresh)
    assert rep["chosen"] == "vlm:qwen3vl-8b"
    row = next(r for r in rep["candidates"] if r["chosen"])
    assert row["prior"]["value"] == .8
    assert len(row["prior"]["evidence"]) == 1
    assert "other_concepts" in rep["reason"]


def test_registry_prior_needs_provenance_and_matching_type(fresh):
    entry = fresh.registry["internvl3.5-8b"]
    entry.metrics = {"selection_prior": {"metric": "ap", "value": .99, "source": "benchmark",
                                         "label_type": "temporal_segment"}}
    assert run_bakeoff(fresh)["chosen"] == "vlm:qwen3vl-8b"
    entry.metrics["selection_prior"]["source"] = "published"
    assert run_bakeoff(fresh)["chosen"] == "vlm:internvl3.5-8b"
    entry.metrics["selection_prior"]["label_type"] = "mask"
    assert run_bakeoff(fresh)["chosen"] == "vlm:qwen3vl-8b"
    # a dual encoder's prior never beats the preferred shape: its uncalibrated logits do not fit the QC band
    fresh.registry["clip-vit-l14"].metrics = {"selection_prior": {"metric": "ap", "value": 1.0, "source": "published",
                                                                  "label_type": "temporal_segment"}}
    assert run_bakeoff(fresh)["chosen"] == "vlm:qwen3vl-8b"


def test_shipped_registry_prior_makes_reviso_the_zero_shot_pick(fresh, monkeypatch):
    """configs/registry.yaml: reviso-9b's measured prior (pass-1 AP on hand-labelled GT) makes it a new window concept's
    zero-shot labeller; another VLM's better prior from other concepts' measured scores still wins."""
    from autolabel.models.registry import DEFAULT_REGISTRY, Registry

    shipped = Registry.load(DEFAULT_REGISTRY)["reviso-9b"].metrics
    monkeypatch.setattr(fresh.registry["reviso-9b"], "metrics", shipped)
    prior = shipped["selection_prior"]
    assert (prior["source"], prior["metric"], prior["label_type"]) == ("seed", "ap", "temporal_segment")
    rep = run_bakeoff(fresh)
    assert rep["mode"] == "zero_shot" and rep["chosen"] == "vlm:reviso-9b" and "registry" in rep["reason"]
    fresh.store.upsert_model_score("other", "qwen3vl-8b", "ap", .97, 30, "feedback")
    assert run_bakeoff(fresh)["chosen"] == "vlm:qwen3vl-8b"


def test_calibrated_pipeline_and_concept_student_are_not_zero_shot(fresh):
    fitted = vlm()
    fitted.calibration = {"a": 1, "b": 0}
    with pytest.raises(ValueError, match="calibration fitted elsewhere"):
        run_bakeoff(fresh, candidates=[fitted])
    fresh.registry["qwen3vl-8b"].concept = "some_training_concept"
    with pytest.raises(ValueError, match="pretrained models only"):
        run_bakeoff(fresh, candidates=[vlm()])


def test_llm_selection_is_advisory_and_invalid_ids_fall_back(fresh, monkeypatch):
    from types import SimpleNamespace

    calls, answer = [], {"ids": ["invented"], "reason": "wrong"}

    class Planner:
        def infer(self, req):
            calls.append(req)
            return SimpleNamespace(artifacts={"json": answer})

    monkeypatch.setattr(fresh, "client", lambda *a: Planner())
    rep = run_bakeoff(fresh, planner="llm", executor=executor.Executor(fresh, manage_models=False))
    assert rep["chosen"] == "vlm:qwen3vl-8b" and "vlm:qwen3vl-8b" in rep["shortlist"]
    assert fresh.spec.description in calls[0].texts[0]
    assert "unknown candidate ids" in fresh.store.events(fresh.concept, "planner")[-1]["payload"]["fallback"]
    # a valid shortlist narrows the choice; the deterministic rule still picks within it (VLM before zs:)
    answer.update(ids=["zs:siglip-so400m", "vlm:internvl3.5-8b"], reason="try internvl")
    rep = run_bakeoff(fresh, planner="llm", executor=executor.Executor(fresh, manage_models=False))
    assert rep["chosen"] == "vlm:internvl3.5-8b" and rep["dropped"]["vlm:qwen3vl-8b"].startswith("not in the LLM")


def test_zero_shot_review_budget_and_audit_increase_until_feedback(fresh):
    run_bakeoff(fresh)
    pipe = current_pipeline(fresh)
    rid = fresh.store.new_run(fresh.concept, "label", pipe.to_dict())
    rows = [{"video_id": "p", "t0": i * 4, "t1": (i + 1) * 4, "score": s}
            for i, s in enumerate([.5] * 50 + [.95] * 25 + [.05] * 25)]
    fresh.store.add_predictions(rid, fresh.concept, rows)
    stats = route(fresh, rid)
    assert stats["band"] == [.1, .9] and stats["band_source"] == "initial_band"
    # budgets x zero_shot_review_factor 2: review 24% of 100 windows, audit 10% of each 25-window confident side
    assert stats["review_policy"]["first_zero_shot_round"] and stats["max_reviews"] == 24
    assert stats["n_audit_pos"] == stats["n_audit_neg"] == 3 and stats["by_status"]["deferred"] == 26
    fresh.store.set_thresholds(fresh.concept, pipe.id, .2, .8)
    policy = review_policy(fresh, fresh.store.run(rid))
    assert not policy["first_zero_shot_round"] and policy["human_review_pct"] == 12 and policy["audit_pct"] == 5


def test_cli_bakeoff_with_no_seed_gt(fresh, monkeypatch, capsys):
    monkeypatch.setattr("autolabel.cli._ctx", lambda args: fresh)
    assert main(["bakeoff", "--models", "qwen3vl-8b"]) == 0
    out = capsys.readouterr().out
    assert "zero_shot, uncalibrated" in out and "unmeasured" in out


@pytest.mark.parametrize("label_type", ["bbox_track", "mask"])
def test_box_and_mask_select_without_gt(fresh, label_type):
    fresh.spec.label_type = label_type
    fresh.spec.boxes = Boxes(queries=["cup"])
    report = run_bakeoff(fresh)
    assert report["mode"] == "zero_shot" and report["chosen_pipeline"]["label_type"] == label_type
    assert current_pipeline(fresh).calibration is None
    pipe = current_pipeline(fresh)
    assert [s.model for s in pipe.stages if s.role == "detector"] == ["sam3", "owlv2-base", "mmgdino-large"]
    assert pipe.stage("verifier") is None   # zero-shot default: the fused detectors (boxes.fuse)
    if label_type == "mask":
        assert pipe.id == "box:fuse(sam3,owlv2-base,mmgdino-large)+seg:sam3"
    else:
        assert pipe.id == "box:fuse(sam3,owlv2-base,mmgdino-large)"


def test_auto_mask_support_requires_complete_masks_and_empty_frames(fresh, tmp_path):
    from autolabel.boxes.gt import import_box_jsonl
    fresh.spec.label_type = "mask"
    fresh.spec.boxes = Boxes(classes={"cup": ["a cup"]})
    fresh.spec.selection = Selection(min_gt_videos=1, min_gt_pos_windows=1, min_gt_neg_windows=1)
    rows = [{"kind": "frame", "video_id": "v", "frame": 1},
            {"kind": "box", "video_id": "v", "frame": 1, "box": [0, 0, 5, 5], "label": "cup"},
            {"kind": "frame", "video_id": "v", "frame": 2}]
    path = tmp_path / "gt.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    import_box_jsonl(fresh, path)
    assert decision(fresh, ["v"])["mode"] == "zero_shot"
    fresh.spec.label_type = "bbox_track"
    assert decision(fresh, ["v"])["mode"] == "few_shot"


def test_zero_shot_honors_stop(fresh):
    from autolabel.resources import Stopped, request_stop

    request_stop(fresh.paths)
    with pytest.raises(Stopped):
        run_bakeoff(fresh)
    assert current_pipeline(fresh) is None


def test_infer_url_selects_for_a_new_concept(fresh, media, monkeypatch):
    vid = "newvideo001"
    media(vid, 3)
    path = fresh.paths.media / f"{vid}.mp4"
    path.write_bytes(b"fake")
    fresh.store.upsert_video(vid, path=str(path))
    monkeypatch.setattr("autolabel.sourcing.local.probe_duration", lambda *a: 12)
    out = bridge.infer_url(fresh, f"https://www.youtube.com/watch?v={vid}")
    assert out["selection"]["mode"] == "zero_shot" and out["pipeline"] == "vlm:qwen3vl-8b"
    assert out["windows"] == 3


def test_cli_run_without_gt_stops_at_human_review(fresh, media, monkeypatch, capsys):
    media("local_clip", 20, "new_source")
    fresh.store.add_concept_video(fresh.concept, "local_clip", origin="sourced", status="downloaded")
    monkeypatch.setattr("autolabel.cli._ctx", lambda args: fresh)
    assert main(["run", "--models", "qwen3vl-8b"]) == 0
    state = agent.loop_state(fresh)
    assert state["status"] == "waiting_for_review"
    assert state["steps"]["bakeoff"]["result"]["report"]["mode"] == "zero_shot"
    assert fresh.store.gt_videos(fresh.concept) == []


def test_new_concept_http_label_review_feedback_and_rerank_without_gt(fresh, media, monkeypatch):
    from autolabel.datasets.splits import assign_splits

    media("unlabelled", 20, "new_source")
    video = fresh.paths.media / "unlabelled.mp4"
    video.write_bytes(b"fake")
    fresh.store.upsert_video("unlabelled", path=str(video))
    fresh.store.add_concept_video(fresh.concept, "unlabelled", origin="sourced", status="downloaded")
    assign_splits(fresh)
    monkeypatch.setattr(bridge, "load_ctx", lambda concept=None: fresh)
    assert fresh.store.gt_videos(fresh.concept) == []
    with TestClient(create_app(token="")) as client:
        job = submit(client, "/jobs/label", {"concept": fresh.concept, "video_ids": ["unlabelled"]})
        result = job["result"]
        assert result["status"] == "waiting_for_review", result
        assert result["selection"]["mode"] == "zero_shot"
        rid = result["label_run"]
        preds = fresh.store.predictions(rid)
        assert {p["score"] for p in preds} == {.95, .05}
        review = client.get(f"/runs/{rid}/review", params={"concept": fresh.concept}).json()
        answers = {str(w["task_id"]): "yes" if w["score"] > .5 else "no" for w in review["windows"]}
        finished = submit(client, "/jobs/review", {"concept": fresh.concept, "run_id": rid, "verdicts": answers})
        assert finished["result"]["status"] == "done", finished
        assert finished["result"]["steps"]["feedback"]["status"] == "done"
        assert finished["result"]["steps"]["rerank"]["status"] == "done"
        labels = client.get(f"/runs/{rid}/labels", params={"concept": fresh.concept}).json()
        assert labels["videos"][0]["video_id"] == "unlabelled"
        status = client.get(f"/concepts/{fresh.concept}/status").json()
        assert status["selection"]["mode"] == "zero_shot"
        # A new round reuses feedback state instead of selecting again or relabelling held-out data.
        again = submit(client, "/jobs/label", {"concept": fresh.concept, "video_ids": ["unlabelled"]})
        assert again["result"]["steps"]["bakeoff"]["result"]["skipped"]
    assert fresh.store.gt_videos(fresh.concept, "gt") == []
    assert fresh.store.gt_videos(fresh.concept, "review") == ["unlabelled"]


TWO_TYPES = {"commercial_dispenser": ["a wall-mounted paper towel dispenser"],
             "roll_holder": ["a paper towel roll holder"]}


@pytest.mark.parametrize("label_type,want", [("bbox_track", "box:mmgdino-large+verify:qwen3vl-8b"),
                                             ("mask", "box:mmgdino-large+verify:qwen3vl-8b+seg:sam3")])
def test_multi_class_box_concept_prefers_detector_plus_verifier(fresh, label_type, want):
    from autolabel.orchestrator.selection import zero_shot_choice

    fresh.spec.label_type = label_type
    fresh.spec.boxes = Boxes(classes=TWO_TYPES, verifiers=["qwen3vl-8b"])
    pick = zero_shot_choice(fresh)
    assert pick["chosen"]["id"] == want and pick["chosen"]["tier"] == 0
    assert "detectors alone confuse the classes" in pick["shape_reason"] and "87-88%" in pick["rule"]
    tiers = {r["id"]: r["tier"] for r in pick["rows"]}
    assert tiers.get("box:mmgdino-large", tiers.get("box:mmgdino-large+seg:sam3")) == 1   # detector alone: tier 1
    report = run_bakeoff(fresh)
    assert report["chosen"] == want and report["shape_reason"] == pick["shape_reason"]
    assert "Preferred shape: 2 box classes" in open(report["paths"]["md"]).read()
    assert current_pipeline(fresh).stage("verifier").model == "qwen3vl-8b"
    assert "type confusion" in fresh.store.get_state(fresh.concept, "selection")["reason"]


@pytest.mark.parametrize("boxes", [Boxes(classes=TWO_TYPES),                                # no verifier listed
                                   Boxes(classes={"cup": ["a cup"]}, verifiers=["qwen3vl-8b"])])   # one class
def test_detector_alone_without_verifier_or_with_one_class(fresh, boxes):
    from autolabel.orchestrator.selection import zero_shot_choice

    fresh.spec.label_type = "bbox_track"
    fresh.spec.boxes = boxes
    pick = zero_shot_choice(fresh)
    assert pick["chosen"]["id"] == "box:fuse(sam3,owlv2-base,mmgdino-large)" and pick["shape_reason"] is None
    fresh.spec.boxes = boxes.model_copy(update={"fuse": []})   # fusion off: the primary detector alone
    assert zero_shot_choice(fresh)["chosen"]["id"] == "box:mmgdino-large"
    assert all("verifier" in why for cid, why in pick["dropped"].items() if "+verify:" in cid)
