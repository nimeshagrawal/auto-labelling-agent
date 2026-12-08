"""Integration of the box path, the feedback ranker, the retrieval memory and the CLI: a box concept enumerates
candidates through the planner and the bake-off picks via boxes.rank.evaluate_candidates; the agent's label / QC /
review / feedback steps run the box path; rerank switches a box concept's pipeline on reviewer verdicts; the typed
`boxes:` spec block; memory sync after feedback; the new CLI commands and `status` steps. Fakes only: no GPU, no
containers, no network."""
from __future__ import annotations

import json
import sys
import types

import pytest
import yaml

from test_boxes_pipeline import POS, FakeBoxModel, gt_lines, make_frames, write_jsonl

from autolabel.cli import main
from autolabel.orchestrator.pipeline import Pipeline, Stage


@pytest.fixture
def bctx(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / "data"))
    from autolabel.context import Ctx
    from autolabel.models.client import reset_clients

    reset_clients()
    ctx = Ctx.load("razor_box")
    ctx.spec.selection.mode = "few_shot"   # these tests exercise fitted selection on intentionally tiny GT
    return ctx


@pytest.fixture
def bworld(bctx, monkeypatch):
    from autolabel.orchestrator import executor

    clients = {"mmgdino-large": FakeBoxModel("mmgdino-large", "good"),
               "owlv2-large": FakeBoxModel("owlv2-large", "bad")}
    monkeypatch.setattr(bctx, "client", lambda mid: clients[mid])
    monkeypatch.setattr(executor, "ensure_model", lambda *a, **k: None)   # never start a container
    return clients


def box_pipe(bctx, pid: str) -> Pipeline:
    from autolabel.orchestrator.planner import enumerate_candidates

    return next(p for p in enumerate_candidates(bctx) if p.id == pid)


# ---- planner + bake-off -----------------------------------------------------------------------------------------
def test_planner_enumerates_box_candidates_and_tolerates_box_pipelines(bctx):
    from autolabel.orchestrator.planner import enumerate_candidates, prior_rank

    cands = enumerate_candidates(bctx, include=["mmgdino-large", "owlv2-large", "sam3"])
    ids = [c.id for c in cands]
    assert "box:mmgdino-large" in ids and "box:mmgdino-large+seg:sam3" in ids
    assert all(c.is_box and c.stage("classifier") is None for c in cands)
    assert cands[0].main_stage.role == "detector"
    bctx.store.upsert_model_score(bctx.concept, "owlv2-large", "ap", 0.9, 10, "bakeoff")
    assert prior_rank(bctx, cands)[0].id == "box:owlv2-large"   # model-level prior via the detector stage


def test_bakeoff_on_a_box_concept_runs_evaluate_candidates_on_box_gt(bctx, bworld, tmp_path):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes.executor import BoxExecutor
    from autolabel.orchestrator.bakeoff import current_pipeline, run_bakeoff

    make_frames(bctx, "v1")
    bctx.store.set_splits(bctx.concept, {"v1": "seed"})
    boxgt.import_box_jsonl(bctx, write_jsonl(tmp_path / "gt.jsonl", gt_lines()))
    cands = [box_pipe(bctx, "box:owlv2-large"), box_pipe(bctx, "box:mmgdino-large")]
    rep = run_bakeoff(bctx, candidates=cands, executor=BoxExecutor(bctx, manage_models=False))
    assert rep["chosen"] == "box:mmgdino-large" and rep["primary"] == "ap50" and rep["meets_floor"]
    assert [c["id"] for c in rep["candidates"]] == ["box:owlv2-large", "box:mmgdino-large"]
    cur = current_pipeline(bctx)
    assert cur.id == "box:mmgdino-large" and cur.calibration["score_thr"] == 0.9
    assert bctx.store.get_state(bctx.concept, "bakeoff_report") == rep["paths"]["json"]
    assert "| box:mmgdino-large |" in open(rep["paths"]["md"]).read()
    scores = {(r["model_id"], r["metric"], r["source"]): r["value"] for r in bctx.store.model_scores(bctx.concept)}
    assert scores[("box:mmgdino-large", "ap", "bakeoff")] == pytest.approx(1.0)
    assert scores[("box:owlv2-large", "ap50", "bakeoff")] == 0.0
    with pytest.raises(ValueError, match="seed"):
        bctx.store.set_splits(bctx.concept, {"v2": "pool"})
        run_bakeoff(bctx, video_ids=["v2"], candidates=cands)


def test_box_bakeoff_ties_go_to_the_cheaper_candidate(bctx, monkeypatch):
    from autolabel.boxes import gt as boxgt
    from autolabel.boxes import rank
    from autolabel.orchestrator.bakeoff import run_bakeoff

    a, b = box_pipe(bctx, "box:mmgdino-large"), box_pipe(bctx, "box:owlv2-base")
    seen = {}

    def fake_eval(ctx, candidates=None, video_ids=None, executor=None, **kw):
        seen["videos"] = video_ids
        return [{"pipeline": a, "id": a.id, "primary": 0.80, "metrics": {"ap50": 0.80, "n_gt": 5, "n_frames": 4},
                 "cost_s": 4.0, "s_per_frame": 1.0, "n_frames": 4},
                {"pipeline": b, "id": b.id, "primary": 0.798, "metrics": {"ap50": 0.798, "n_gt": 5, "n_frames": 4},
                 "cost_s": 0.4, "s_per_frame": 0.1, "n_frames": 4}]

    monkeypatch.setattr(rank, "evaluate_candidates", fake_eval)
    monkeypatch.setattr(boxgt, "gt_videos", lambda ctx: ["v1"])
    bctx.store.set_splits(bctx.concept, {"v1": "seed"})
    rep = run_bakeoff(bctx, candidates=[a, b], tie_eps=0.005)
    assert rep["chosen"] == "box:owlv2-base" and seen["videos"] == ["v1"]
    assert run_bakeoff(bctx, candidates=[a, b], tie_eps=0.0)["chosen"] == "box:mmgdino-large"


# ---- the loop's steps on a box concept ------------------------------------------------------------------------
def answer(path):
    """Reviewer: boxes on a real object accepted, others rejected; objects nobody boxed added as missed; every
    reviewed frame marked complete."""
    from pathlib import Path

    path = Path(path)
    lines = [json.loads(x) for x in open(path).read().splitlines()]
    boxed = set()
    for x in lines:
        k = x["frame"]
        hit = k in POS and x["pred_box"] == [float(v) for v in POS[k]]
        x["verdict"] = "accept" if hit else "reject"
        x["frame_complete"] = True
        if hit:
            boxed.add((x["video_id"], k))
    for vid in sorted({x["video_id"] for x in lines}):
        for k in sorted({x["frame"] for x in lines if x["video_id"] == vid}):
            if k in POS and (vid, k) not in boxed:
                lines.append({"kind": "review", "video_id": vid, "frame": k, "label": "razor", "verdict": "missed",
                              "box": POS[k], "frame_complete": True, "run_id": lines[0]["run_id"]})
    write_jsonl(path, lines)
    return lines


def test_agent_box_steps_label_export_wait_import_feedback(bctx, bworld):
    from autolabel.boxes.review import import_review
    from autolabel.orchestrator import agent

    for v in ("p1", "p2"):
        make_frames(bctx, v)
    bctx.store.set_splits(bctx.concept, {"p1": "pool", "p2": "pool"})
    bctx.store.set_state(bctx.concept, "current_pipeline", box_pipe(bctx, "box:mmgdino-large").to_dict())
    st = agent.LoopState({"round": 1, "steps": {}})
    out = agent.step_label(bctx, st)
    run_id = st.loop["label_run"]
    assert out["pipeline"] == "box:mmgdino-large" and out["rows"] == 2
    rows = bctx.store.predictions(run_id)
    assert rows[0]["score"] == 0.9 and len(rows[0]["attributes"]["frames"]) == 4
    exp = agent.step_qc_export(bctx, st)["boxes_review"]
    assert exp["exported"] == 14 and exp["path"].endswith("-boxes-review.jsonl")
    with pytest.raises(agent.WaitingForReview) as w:
        agent.step_review(bctx, st)
    assert w.value.info["pending"] == 14 and "boxes review-import" in w.value.info["message"]
    with pytest.raises(RuntimeError, match="not available for box"):
        agent.step_review(bctx, agent.LoopState(st.loop, simulate_review=True))
    answer(exp["path"])
    import_review(bctx, exp["path"], reviewer="bob")
    assert agent.step_review(bctx, st)["pending"] == 0
    fb = agent.step_feedback(bctx, st)
    assert fb["verdicts"]["accept"] == 6 and fb["verdicts"]["reject"] == 8 and fb["summary"]["precision"] == 6 / 14


# ---- rerank on a box concept ------------------------------------------------------------------------------------
def test_rerank_switches_a_box_concept_on_reviewer_verdicts(bctx, bworld):
    from autolabel.boxes.executor import BoxExecutor, label_run
    from autolabel.boxes.review import export_run, import_review
    from autolabel.orchestrator import ranker
    from autolabel.orchestrator.bakeoff import current_pipeline

    vids = ["p1", "p2", "p3", "p4"]
    for v in vids:
        make_frames(bctx, v)
    bctx.store.set_splits(bctx.concept, {v: "pool" for v in vids})
    bad = box_pipe(bctx, "box:owlv2-large")
    bctx.store.set_state(bctx.concept, "current_pipeline", bad.to_dict())
    ex = BoxExecutor(bctx, manage_models=False)
    run_id = label_run(bctx, bad, vids, executor=ex)["run_id"]
    path = bctx.paths.qc / f"{run_id}-boxes-review.jsonl"
    export_run(bctx, run_id, path)
    answer(path)
    import_review(bctx, path, reviewer="bob")

    assert ranker.SHADOW_SCORERS["bbox_track"] is ranker.shadow_score_boxes
    kw = dict(include=["owlv2-large", "mmgdino-large"], executor=ex, min_support=1, min_pos=1, min_neg=1,
              bootstrap=50)
    dry = ranker.rerank(bctx, run_id, dry_run=True, **kw)
    assert dry["current_after"] == "box:mmgdino-large" and not dry["switched"]
    assert current_pipeline(bctx).id == "box:owlv2-large"
    rep = ranker.rerank(bctx, run_id, **kw)
    assert rep["switched"] and rep["current_after"] == "box:mmgdino-large" and rep["metric"] == "ap50_reviewed"
    top = rep["ranking"][0]
    assert top["id"] == "box:mmgdino-large" and top["value"] == pytest.approx(1.0) and top["pos"] == 12
    assert rep["decision"]["gain"] == pytest.approx(1.0) and rep["decision"]["lcb"] > 0
    assert current_pipeline(bctx).id == "box:mmgdino-large"
    hist = ranker.ranking_history(bctx)
    assert hist[-1]["switched"] and "SWITCHED" in ranker.format_ranking(hist[-1])
    scores = {(r["model_id"], r["source"]): r["value"] for r in bctx.store.model_scores(bctx.concept)}
    assert scores[("box:mmgdino-large", "feedback_ranked")] == pytest.approx(1.0)
    assert bctx.store.get_state(bctx.concept, f"ranking_shadow:{run_id}")["scored"] == sorted(
        ["box:mmgdino-large", "box:owlv2-large"])
    # a second rerank costs nothing new (cached stages) and keeps the new pipeline
    calls = bworld["mmgdino-large"].calls
    again = ranker.rerank(bctx, run_id, **kw)
    assert not again["switched"] and bworld["mmgdino-large"].calls == calls
    assert again["budget"]["used_windows"] == 0


def test_rerank_box_budget_and_no_reviews(bctx, bworld):
    from autolabel.boxes.executor import BoxExecutor, label_run
    from autolabel.orchestrator import ranker

    make_frames(bctx, "p1")
    bctx.store.set_splits(bctx.concept, {"p1": "pool"})
    bad = box_pipe(bctx, "box:owlv2-large")
    bctx.store.set_state(bctx.concept, "current_pipeline", bad.to_dict())
    ex = BoxExecutor(bctx, manage_models=False)
    run_id = label_run(bctx, bad, ["p1"], executor=ex)["run_id"]
    rep = ranker.rerank(bctx, run_id, include=["owlv2-large", "mmgdino-large"], executor=ex)
    assert not rep["switched"] and "no box reviews" in rep["decision"]["reasons"][0]
    est = ranker.estimate_box_cost(bctx, ex, box_pipe(bctx, "box:mmgdino-large"), {"p1": [0, 4]})
    assert est["windows"] == 2 and est["unknown_cost"] == ["mmgdino-large"]
    assert ranker.estimate_box_cost(bctx, ex, bad, {"p1": [0, 4]})["windows"] == 0   # labelled: cached


# ---- spec + memory --------------------------------------------------------------------------------------------
def test_spec_boxes_block_is_typed_and_round_trips(bctx, tmp_path):
    from autolabel.boxes.spec import box_spec
    from autolabel.spec import ConceptSpec, dump_spec, load_spec

    spec = bctx.spec
    assert spec.boxes.classes["razor"][0] == "a razor" and spec.boxes.verifiers == ["qwen3vl-8b"]
    path = dump_spec(spec, tmp_path / "razor_box.yaml")
    assert yaml.safe_load(path.read_text())["boxes"]["det_fps"] == 1.0
    assert load_spec(str(path)).boxes == spec.boxes and box_spec(bctx).queries == spec.boxes.classes["razor"]
    d = yaml.safe_load(path.read_text())
    d["boxes"]["det_fps"] = 0.5
    with pytest.raises(ValueError, match=">= 1"):
        ConceptSpec.model_validate(d)
    d["boxes"] = {"classes": {"razor": ["a razor"]}, "thresh": 1}
    with pytest.raises(ValueError):
        ConceptSpec.model_validate(d)
    no_boxes = load_spec("shaving_face")
    no_boxes.boxes = None
    plain = dump_spec(no_boxes, tmp_path / "sf.yaml")
    assert "boxes" not in yaml.safe_load(plain.read_text())
    assert yaml.safe_load(dump_spec(load_spec("shaving_face"), tmp_path / "sf2.yaml").read_text())["boxes"]["verifiers"]


def test_feedback_syncs_the_memory_for_temporal_concepts_only(ctx, bctx, monkeypatch):
    from autolabel.feedback.loop import sync_memory
    from autolabel.memory import fewshot

    calls = []
    monkeypatch.setattr(fewshot, "sync", lambda c, compute=True: calls.append(compute) or {"windows": 3})
    monkeypatch.delenv("AUTOLABEL_MEMORY", raising=False)
    assert sync_memory(ctx) == {"windows": 3} and calls == [False]
    assert sync_memory(bctx) is None
    monkeypatch.setenv("AUTOLABEL_MEMORY", "0")
    assert sync_memory(ctx) == {"skipped": "memory disabled"} and len(calls) == 1
    monkeypatch.delenv("AUTOLABEL_MEMORY")
    monkeypatch.setattr(fewshot, "sync", lambda c, compute=True: 1 / 0)
    assert "ZeroDivisionError" in sync_memory(ctx)["error"]


def test_runtime_yaml_has_the_memory_block(ctx):
    from autolabel.memory.fewshot import memory_config

    assert ctx.cfg["memory"] == {"enabled": True, "k": 6, "max_example_images": 0, "emb_model": "siglip-so400m",
                                 "min_sim": 0.5, "sync": True}
    cfg = memory_config(ctx)
    assert cfg.k == 6 and cfg.emb_model == "siglip-so400m"


# ---- CLI --------------------------------------------------------------------------------------------------------
@pytest.fixture
def module(monkeypatch):
    def make(name: str, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    return make


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("AUTOLABEL_CONCEPT", raising=False)
    monkeypatch.delenv("AUTOLABEL_RUNTIME", raising=False)
    monkeypatch.setenv("AUTOLABEL_MEMORY", "1")   # restored after tests that pass --no-memory


def _exit(argv) -> int:
    try:
        return main(argv)
    except SystemExit as e:
        return e.code


def _label_run(c, concept="shaving_face") -> str:
    rid = c.store.new_run(concept, "label", {"id": "zs:siglip-so400m"})
    c.store.add_predictions(rid, concept, [{"video_id": "v", "t0": 0.0, "t1": 4.0, "score": 0.5}])
    c.store.finish_run(rid, "done", {})
    return rid


def test_cli_rerank_and_ranking(ctx, module, capsys):
    rid = _label_run(ctx)
    calls = []
    entry = {"run_id": rid, "metric": "ap", "current_before": "a", "current_after": "b", "switched": True,
             "decision": {"reasons": ["switch a -> b"]}, "ranking": [{"id": "b", "value": 0.9, "support": 40,
                                                                     "pos": 10, "neg": 30, "eligible": True}],
             "report_path": "/r.json"}

    def rerank(c, run_id, include=None, dry_run=False, **kw):
        calls.append((run_id, include, dry_run, kw))
        return entry

    from autolabel.orchestrator.ranker import format_ranking

    hist = []
    module("autolabel.orchestrator.ranker", rerank=rerank, format_ranking=format_ranking,
           ranking_history=lambda c: hist)
    assert _exit(["rerank", "--models", "siglip-so400m", "--dry-run", "--max-windows", "10", "--max-gpu-s", "5",
                  "--margin", "0.05", "--no-manage-models"]) == 0
    assert calls == [(rid, ["siglip-so400m"], True, {"max_new_windows": 10, "max_gpu_s": 5.0, "margin": 0.05,
                                                      "manage_models": False})]
    out = capsys.readouterr().out
    assert "a -> b (SWITCHED)" in out and "dry run" in out
    assert _exit(["rerank", "--run", "nope"]) == 1
    assert _exit(["ranking"]) == 0 and "no re-rank yet" in capsys.readouterr().out
    hist.append(entry)
    assert _exit(["ranking", "--n", "1"]) == 0 and "switch a -> b" in capsys.readouterr().out


def test_cli_memory_commands(ctx, module, capsys):
    calls = []
    module("autolabel.memory.fewshot",
           sync=lambda c, compute=True: calls.append(("sync", compute)) or {"windows": 2},
           memory_stats=lambda c: {"items": 2},
           preview=lambda c, v, w, model_id=None: calls.append(("show", v, w, model_id)) or {
               "model": model_id or "qwen3vl-8b", "prompt": "PROMPT TEXT", "examples": ["x"], "tokens": 40})
    assert _exit(["memory", "sync", "--no-compute"]) == 0
    assert _exit(["memory", "stats"]) == 0
    assert _exit(["memory", "show", "vid1", "3", "--model", "qwen3vl-8b"]) == 0
    assert calls == [("sync", False), ("show", "vid1", 3, "qwen3vl-8b")]
    out = capsys.readouterr().out
    assert "items: 2" in out and "PROMPT TEXT" in out and "1 example(s)" in out
    assert _exit(["memory", "show", "vid1", "3", "--model", "no-such-model"]) == 1


def test_cli_boxes_commands(bctx, module, tmp_path, capsys):
    rid = _label_run(bctx, "razor_box")
    calls = []
    module("autolabel.boxes.gt", import_box_jsonl=lambda c, p, replace=True: calls.append(("gt", replace)) or
           {"boxes": 3})
    module("autolabel.boxes.review",
           export_run=lambda c, r, p, budget=None: calls.append(("export", r, str(p), budget)) or {"exported": 7},
           import_review=lambda c, p, run_id=None, reviewer=None: calls.append(("import", run_id, reviewer))
           or {"reviews": 7},
           review_status=lambda c, r: {"answered": 7, "exported": 7, "pending": 0},
           feedback=lambda c, r: {"verdicts": {"accept": 7}, "summary": {}, "report_path": "/f.json"})
    f = tmp_path / "in.jsonl"
    f.write_text("{}\n")
    c = ["--concept", "razor_box"]
    assert _exit(["boxes", "gt-import", str(f), *c]) == 0
    assert _exit(["boxes", "gt-import", str(f), "--append", *c]) == 0
    assert _exit(["boxes", "review-export", "--budget", "50", *c]) == 0
    assert _exit(["boxes", "review-import", str(f), "--reviewer", "bob", *c]) == 0
    assert _exit(["qc", "export", *c]) == 0            # a box concept's QC export / import use boxes.review
    assert _exit(["qc", "import", str(f), *c]) == 0
    assert _exit(["feedback", *c]) == 0
    qc = str(bctx.paths.qc / f"{rid}-boxes-review.jsonl")
    assert calls == [("gt", True), ("gt", False), ("export", rid, qc, 50), ("import", rid, "bob"),
                     ("export", rid, qc, None), ("import", rid, None)]
    out = capsys.readouterr().out
    assert "exported 7 boxes" in out and "7 of 7 exported boxes answered" in out and "box feedback" in out


def test_cli_no_memory_and_run_options(ctx, module, monkeypatch):
    import os

    seen = []

    def run_loop(c, **kw):
        seen.append((kw, os.environ.get("AUTOLABEL_MEMORY")))
        return {"status": "done", "round": 1, "round_status": "done"}

    module("autolabel.orchestrator.agent", run_loop=run_loop)
    assert _exit(["run", "--training", "--force-bakeoff", "--no-memory"]) == 0
    kw, mem = seen[-1]
    assert kw["training"] is True and kw["force_bakeoff"] is True and mem == "0"
    monkeypatch.setenv("AUTOLABEL_MEMORY", "1")
    assert _exit(["run"]) == 0
    kw, mem = seen[-1]
    assert kw["training"] is None and kw["force_bakeoff"] is False and mem == "1"
    from autolabel.cli import build_parser

    for cmd in (["label"], ["bakeoff"], ["benchmark"], ["run"]):
        assert build_parser().parse_args([*cmd, "--no-memory"]).no_memory is True


def test_cli_status_lists_the_round_steps(ctx, capsys):
    from autolabel.orchestrator import agent

    ctx.store.set_state(ctx.concept, "loop", {"round": 2, "status": "running", "steps": {"label": {"status": "done"}},
                                              "training": False})
    assert _exit(["status"]) == 0
    out = capsys.readouterr().out
    assert "label-only" in out and "rerank" in out and "train " not in out and "benchmark" not in out
    ctx.store.set_state(ctx.concept, "loop", {"round": 2, "status": "running", "steps": {}, "training": True})
    assert _exit(["status"]) == 0
    out = capsys.readouterr().out
    assert "label + training" in out and "benchmark" in out and "promote" in out
    assert agent.round_steps(False) == agent.LABEL_STEPS and "train" in agent.round_steps(True)
