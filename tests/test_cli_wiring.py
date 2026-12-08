"""CLI wiring against the step-module contract: step modules are replaced by recording fakes (sys.modules), so
these tests pin what each command passes and prints, never start a container and need no GPU or network."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import yaml

from autolabel.cli import main
from autolabel.orchestrator.pipeline import Pipeline, Stage

C = "shaving_face"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("AUTOLABEL_CONCEPT", raising=False)
    monkeypatch.delenv("AUTOLABEL_RUNTIME", raising=False)


@pytest.fixture
def module(monkeypatch):
    def make(name: str, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    return make


def _exit(argv) -> int:
    try:
        return main(argv)
    except SystemExit as e:
        return e.code


def _label_run(ctx) -> str:
    rid = ctx.store.new_run(C, "label", {"id": "zs:siglip-so400m"})
    ctx.store.add_predictions(rid, C, [{"video_id": "v", "t0": 0.0, "t1": 4.0, "score": 0.5}])
    ctx.store.finish_run(rid, "done", {})
    return rid


def test_run_passes_options_and_maps_the_loop_status_to_the_exit_code(ctx, module, capsys):
    calls, status = [], {}

    def run_loop(c, **kw):
        calls.append(kw)
        return {"status": status["s"], "round": 1, "round_status": "incomplete", "review_csv": "/qc/r-review.csv"}

    module("autolabel.orchestrator.agent", run_loop=run_loop)
    argv = ["run", "--simulate-review", "--models", "siglip-so400m", "--steps", "label,qc_route", "--keep-models"]
    for s, code in (("done", 0), ("waiting_for_review", 0), ("stopped", 3), ("failed", 1), ("unheard_of", 1)):
        status["s"] = s
        assert _exit(argv) == code, s
    assert calls[0] == {"steps": ["label", "qc_route"], "simulate_review": True, "approve_gb": None,
                        "models": ["siglip-so400m"], "planner": "deterministic", "with_sourcing": False,
                        "release_gpu": False, "accept_partial": False, "training": None,
                        "force_bakeoff": False}
    out = capsys.readouterr().out
    assert "loop status: waiting_for_review" in out and "/qc/r-review.csv" in out
    assert _exit(["run", "--models", "no-such-model"]) == 1


def test_a_step_stopped_by_the_stop_file_exits_3(ctx, module, capsys):
    from autolabel.resources import Stopped

    def assign_splits(c, force=False):
        raise Stopped("STOP file present")

    module("autolabel.datasets.splits", assign_splits=assign_splits)
    assert _exit(["splits"]) == 3
    assert capsys.readouterr().err.startswith("stopped: STOP file present")


def test_a_missing_step_module_is_a_one_line_error(ctx, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "autolabel.sourcing.gcs", None)   # import fails as if the file were absent
    assert _exit(["import-gcs", "gs://bucket/videos/"]) == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "autolabel.sourcing.gcs is not available yet" in err[0]


def test_fetch_prints_the_plan_ranked_like_fetch_accepted_and_logs_the_approval(ctx, module, capsys):
    st = ctx.store
    for vid, dur, score in (("a", 600, 0.9), ("b", 1200, 0.5), ("c", None, 0.7), ("d", 300, 0.1)):
        st.upsert_video(vid, source="youtube", duration=dur)
        st.add_concept_video(C, vid, "sourced", "screened_in", {"screen_score": score})
    st.upsert_video("e", duration=60.0)
    st.add_concept_video(C, "e", "sourced", "screened_out")
    calls = []

    def fetch_accepted(c, approve_gb=None):
        calls.append(approve_gb)
        return {"downloaded": 1, "gb": 0.0176, "already_local": 0, "failed": [], "skipped": ["b", "d"],
                "halt": "budget", "reason": "run cap reached"}

    module("autolabel.sourcing.youtube", fetch_accepted=fetch_accepted)
    assert main(["fetch", "--approve-gb", "0.03"]) == 0
    out = capsys.readouterr().out
    # 35 min at 1.8 MB/min ~ 63 MB; the 0.03 GB cap admits the best video (18 MB) and stops at the next (36 MB)
    assert "fetch plan: 3 videos, 35.0 min, ~0.06 GB at 360p vs run cap 0.03 GB (approved)" in out
    assert "1 accepted videos have no known duration" in out
    assert "only the best 1 videos (~0.02 GB) fit the caps" in out
    assert "fetched 1 videos (0.018 GB), 0 already local, 0 failed, 2 skipped; stopped: run cap reached" in out
    assert calls == [0.03]
    assert st.events(C, "net_approval")[-1]["payload"]["approve_gb"] == 0.03


def test_screen_never_downloads_videos_and_no_fetch_means_no_network(ctx, module, capsys):
    seen = []

    def run_screen(c, video_ids=None, fetch=True, sb_model="siglip-so400m"):
        seen.append(fetch)
        return {"counts": {"accept": 2, "text_reject": 5}, "warnings": ["LLM down: keywords only"],
                "report": "/reports/screen.json", "decisions": {}}

    def fetch_accepted(*a, **k):
        raise AssertionError("screen must not download videos")

    module("autolabel.screening.funnel", run_screen=run_screen)
    module("autolabel.sourcing.youtube", fetch_accepted=fetch_accepted)
    assert main(["screen"]) == 0
    assert main(["screen", "--no-fetch"]) == 0
    assert seen == [True, False]
    out = capsys.readouterr().out
    assert "screened: accept 2, text_reject 5" in out and "warning: LLM down: keywords only" in out


def test_qc_export_never_overwrites_a_review_file(ctx, module, capsys):
    rid = _label_run(ctx)

    def export_csv(c, run_id, path):
        Path(path).write_text("task_id,verdict\n1,\n")
        return 1

    module("autolabel.qc.reviewfile", export_csv=export_csv)
    assert main(["qc", "export"]) == 0
    path = ctx.paths.qc / f"{rid}-review.csv"
    assert f"exported 1 windows of {rid} for review: {path}" in capsys.readouterr().out
    path.write_text("task_id,verdict\n1,shaving_face\n")   # the team's answers
    assert _exit(["qc", "export"]) == 1
    assert "pass --force or --out" in capsys.readouterr().err
    assert path.read_text().endswith("1,shaving_face\n")
    assert main(["qc", "export", "--force"]) == 0


def test_qc_import_takes_the_format_from_the_extension(ctx, module, tmp_path, capsys):
    rid = _label_run(ctx)
    calls = []

    def import_csv(c, run_id, path, reviewer=None):
        calls.append(("csv", run_id, Path(path).name, reviewer))
        return 3

    def import_annotations(c, run_id, path, reviewer=None):
        calls.append(("labelstudio", run_id, Path(path).name, reviewer))
        return 2

    module("autolabel.qc.reviewfile", import_csv=import_csv)
    module("autolabel.qc.labelstudio", import_annotations=import_annotations)
    for name in ("answers.csv", "export.json"):
        (tmp_path / name).write_text("")
    assert main(["qc", "import", str(tmp_path / "answers.csv")]) == 0
    assert main(["qc", "import", str(tmp_path / "export.json"), "--reviewer", "bob", "--run", rid]) == 0
    assert calls == [("csv", rid, "answers.csv", None), ("labelstudio", rid, "export.json", "bob")]
    assert "imported 3 reviews (csv)" in capsys.readouterr().out
    assert _exit(["qc", "import", str(tmp_path / "answers.csv"), "--run", "label-nope"]) == 1
    assert "unknown run 'label-nope'" in capsys.readouterr().err


def test_qc_simulate_uses_its_own_files_and_the_simulated_reviewer(ctx, module, capsys):
    rid = _label_run(ctx)
    calls = {}

    def export_csv(c, run_id, path):
        calls["export"] = Path(path)
        return 1

    def simulate_review_csv(c, run_id, in_csv, out_csv):
        calls["simulate"] = (Path(in_csv), Path(out_csv))
        return 1

    def import_csv(c, run_id, path, reviewer=None):
        calls["import"] = (Path(path), reviewer)
        return 1

    module("autolabel.qc.reviewfile", export_csv=export_csv, import_csv=import_csv)
    module("autolabel.qc.simulate", REVIEWER="simulated_gt", simulate_review_csv=simulate_review_csv)
    assert main(["qc", "simulate"]) == 0
    sim = ctx.paths.qc / f"{rid}-review-simulated.csv"
    assert calls["export"] == ctx.paths.qc / f"{rid}-review-simulate-in.csv"   # never the team's review file
    assert calls["simulate"] == (calls["export"], sim) and calls["import"] == (sim, "simulated_gt")
    pid = ctx.store.predictions(rid)[0]["id"]
    ctx.store.add_reviews([{"prediction_id": pid, "run_id": rid, "reviewer": "alice", "verdict": "shaving_face"}])
    assert _exit(["qc", "simulate"]) == 1
    assert "already has 1 human reviews" in capsys.readouterr().err
    assert main(["qc", "simulate", "--force"]) == 0


def test_bakeoff_hands_over_an_unmanaged_executor_only_when_asked(ctx, module, capsys):
    ctx.store.set_splits(C, {"s1": "seed", "p1": "pool"})
    seen = {}

    class Executor:
        def __init__(self, c, manage_models=True):
            self.manage_models = manage_models

    def run_bakeoff(c, video_ids=None, candidates=None, planner="deterministic", executor=None):
        seen.update(video_ids=video_ids, candidates=candidates, planner=planner, executor=executor)
        return {"chosen": "zs:siglip-so400m", "metric": "ap", "chosen_value": 0.9, "floor": 0.85, "meets_floor": True}

    module("autolabel.orchestrator.executor", Executor=Executor)
    module("autolabel.orchestrator.planner", enumerate_candidates=lambda c, include=None: [f"cands:{include}"])
    module("autolabel.orchestrator.bakeoff", run_bakeoff=run_bakeoff)
    assert main(["bakeoff", "--models", "siglip-so400m", "--no-manage-models", "--planner", "llm"]) == 0
    assert seen["video_ids"] == ["s1"] and seen["candidates"] == ["cands:['siglip-so400m']"]
    assert seen["planner"] == "llm" and seen["executor"].manage_models is False
    assert main(["bakeoff", "--videos", "s1"]) == 0
    assert seen["video_ids"] == ["s1"] and seen["executor"] is None   # run_bakeoff manages models itself
    assert "chosen: zs:siglip-so400m (ap 0.9, meets the floor 0.85)" in capsys.readouterr().out


def test_label_runs_a_pipeline_on_the_chosen_videos(ctx, module, tmp_path, capsys, monkeypatch):
    seen = {}
    import autolabel.cli as cli

    monkeypatch.setattr(cli, "_preflight_models", lambda c, ids: seen.setdefault("checked", []).extend(ids))

    class Executor:
        def __init__(self, c, manage_models=True):
            seen["manage"] = manage_models

        def run(self, pipeline, video_ids, kind="label"):
            seen.update(pipeline=pipeline, vids=list(video_ids), kind=kind)
            return {"run_id": "label-x", "rows": [{}] * 6, "cost": {}, "stats": {"n_windows": 6}}

    module("autolabel.orchestrator.executor", Executor=Executor)
    ctx.store.set_splits(C, {"a": "pool", "b": "pool"})   # label runs only pool videos
    pf = tmp_path / "pipeline.json"
    stage = {"model": "qwen3vl-8b", "task": "classify_windows", "role": "classifier", "params": {}}
    pf.write_text(json.dumps({"id": "vlm:qwen3vl-8b", "label_type": "temporal_segment", "stages": [stage]}))
    assert main(["label", "--videos", "a,b", "--pipeline", str(pf)]) == 0
    assert seen["vids"] == ["a", "b"] and seen["kind"] == "label" and seen["manage"] is True
    assert seen["pipeline"].id == "vlm:qwen3vl-8b"
    assert "label run label-x: 6 windows on 2 videos" in capsys.readouterr().out

    cur = Pipeline("zs:siglip-so400m", "temporal_segment", [Stage("siglip-so400m", "zero_shot_windows", "classifier")])
    module("autolabel.orchestrator.bakeoff", current_pipeline=lambda c: cur)
    ctx.store.set_splits(C, {"p1": "pool", "s1": "seed"})
    assert main(["label", "--no-manage-models"]) == 0   # defaults: pool split, current pipeline
    assert seen["vids"] == ["a", "b", "p1"] and seen["pipeline"] is cur and seen["manage"] is False
    assert seen["checked"] == ["siglip-so400m"]   # --no-manage-models: the models must already answer

    pf.write_text(json.dumps({"id": "x", "label_type": "temporal_segment",
                              "stages": [{"model": "nope", "task": "classify_windows", "role": "classifier"}]}))
    assert _exit(["label", "--videos", "a", "--pipeline", str(pf)]) == 1
    module("autolabel.orchestrator.bakeoff", current_pipeline=lambda c: None)
    assert _exit(["label"]) == 1
    assert "run `autolabel bakeoff` first" in capsys.readouterr().err


def test_train_hands_the_frozen_manifest_to_the_trainer(ctx, module, capsys):
    ctx.store.add_dataset(C, 1, "/d/v1/manifest.json", "a" * 64, {})
    ctx.store.add_dataset(C, 2, "/d/v2/manifest.json", "b" * 64, {})
    seen = {}

    class Trainer:
        name = "student"

        def train(self, c, manifest_path, config_path):
            seen["train"] = (manifest_path, config_path)
            return {"model_id": "student-shaving_face-v1", "model_yaml": "/m/student-v1/model.yaml",
                    "metrics": {"summary": {"ap": 0.9}}, "n_train": 10, "n_test": 5}

    def generate_config(c, manifest_path, trainer, out_dir):
        seen["config"] = (manifest_path, trainer.name, Path(out_dir))
        return Path(out_dir) / "train_config.yaml"

    module("autolabel.training", get_trainer=lambda name: Trainer(), generate_config=generate_config)
    assert main(["train"]) == 0
    out_dir = ctx.paths.models / C / "train-shaving_face-v2-student"
    assert seen["config"] == ("/d/v2/manifest.json", "student", out_dir)
    assert seen["train"] == ("/d/v2/manifest.json", out_dir / "train_config.yaml")
    assert "trained student-shaving_face-v1: ap=0.9" in capsys.readouterr().out
    assert main(["train", "--dataset", "shaving_face-v1"]) == 0
    assert seen["train"][0] == "/d/v1/manifest.json"
    assert _exit(["train", "--dataset", "v9"]) == 1


def _student(ctx, n: int) -> str:
    sid = f"student-{C}-v{n}"
    d = ctx.paths.models / C / f"student-v{n}"
    d.mkdir(parents=True)
    (d / "model.yaml").write_text(yaml.safe_dump({
        "id": sid, "kind": "inprocess", "adapter": "student", "version": f"{C}-v{n}", "tasks": ["classify_windows"],
        "roles": ["classifier", "prefilter"], "label_types": ["temporal_segment"], "concept": C,
        "params": {"weights": "/m/head.npz", "feature_model": "siglip-so400m"}}))
    return sid


def test_benchmark_compares_the_loops_student_pipelines_and_promotes(ctx, module, capsys):
    agent = pytest.importorskip("autolabel.orchestrator.agent")
    if not hasattr(agent, "student_pipelines") or not hasattr(agent, "register_student"):
        pytest.skip("orchestrator.agent has no student helpers yet")
    cur = Pipeline("vlm:qwen3vl-8b", "temporal_segment", [Stage("qwen3vl-8b", "classify_windows", "classifier")],
                   calibration={"a": 2.0, "b": -1.0})
    module("autolabel.orchestrator.bakeoff", current_pipeline=lambda c: cur)
    v2, v10 = _student(ctx, 2), _student(ctx, 10)
    seen = {}

    def benchmark(c, pipelines, split="test", executor=None):
        seen.update(pipes={p.id: p for p in pipelines}, split=split, executor=executor,
                    registered=[s for s in (v2, v10) if s in c.registry])
        return {"pipelines": [], "paths": {}}

    def promote_student(c, model_id, report):
        seen["promote"] = model_id
        return {"promoted": True, "reason": "first promoted student"}

    module("autolabel.eval.benchmark", benchmark=benchmark, promote_student=promote_student)
    assert main(["benchmark", "--promote"]) == 0
    cascade = f"cascade:{v10}>qwen3vl-8b@r0.95"
    assert list(seen["pipes"]) == [cur.id, f"student:{v10}", cascade]   # latest = highest version, not name order
    assert seen["registered"] == [v10] and seen["split"] == "test" and seen["executor"] is None
    pre = seen["pipes"][cascade].prefilter
    assert pre.model == v10 and pre.params.get("recall") == 0.95 and "thr" not in pre.params   # fitted on seed GT
    assert seen["pipes"][cascade].classifier.model == "qwen3vl-8b"
    assert seen["promote"] == v10
    assert f"PROMOTED {v10}: first promoted student" in capsys.readouterr().out

    assert main(["benchmark", "--student", "student-v2", "--split", "seed", "--no-manage-models"]) == 0
    assert f"student:{v2}" in seen["pipes"] and seen["split"] == "seed"
    assert seen["executor"].manage_models is False
    assert _exit(["benchmark", "--student", "student-v7"]) == 1
    module("autolabel.orchestrator.bakeoff", current_pipeline=lambda c: None)
    assert _exit(["benchmark"]) == 1
    assert "run `autolabel bakeoff` first" in capsys.readouterr().err


def test_status_prints_the_loop_progress(ctx, module, capsys):
    loop = {"round": 2, "status": "waiting_for_review", "started_at": "t0", "updated_at": "t1",
            "label_run": "label-x", "dataset": {"dataset_id": "shaving_face-v1"},
            "steps": {"splits": {"status": "done", "attempt": 1, "elapsed_s": 0.4, "ts": "t"},
                      "review": {"status": "waiting", "attempt": 1,
                                 "result": {"message": "3 window(s) of label-x await human review"}}}}
    module("autolabel.orchestrator.agent", loop_state=lambda c: loop, ALL_STEPS=("discover", "splits", "review", "train"),
           CORE_STEPS=("splits", "review", "train"))
    assert main(["status"]) == 0
    out = capsys.readouterr().out
    rows = {line.split()[0]: line.split()[1] for line in out.splitlines()
            if line and line.split()[0] in ("discover", "splits", "review", "train")}
    assert "loop round 2: waiting_for_review" in out and "dataset: shaving_face-v1" in out
    assert rows == {"splits": "done", "review": "waiting", "train": "pending"}   # sourcing step not in this round
    assert "waiting: 3 window(s) of label-x await human review" in out
    module("autolabel.orchestrator.agent", loop_state=lambda c: None)
    assert main(["status"]) == 0
    assert "no loop has run for shaving_face yet" in capsys.readouterr().out


def test_models_and_gpu_go_through_the_manager(ctx, module, monkeypatch, capsys):
    calls = []

    class ModelManager:
        def __init__(self, c):
            pass

        def status(self):
            return {"gpu": {"index": 1, "used_mb": 100, "total_mb": 46068, "free_mb": 45968},
                    "models": [{"id": "siglip-so400m", "running": True, "healthy": True, "gpu_mem_gb": 4}]}

        def up(self, ids, evict=True):
            calls.append(("up", ids, evict))
            return list(ids)

        def down(self, ids=None):
            calls.append(("down", ids))
            return ["siglip"]

    module("autolabel.models.manager", ModelManager=ModelManager)
    monkeypatch.setattr("autolabel.resources.gpu_status", lambda i: {
        "index": i, "used_mb": 100, "total_mb": 46068, "free_mb": 45968, "util": 3,
        "processes": [{"pid": 42, "used_mb": 100, "name": "python3"}]})
    assert main(["models", "status"]) == 0
    assert main(["models", "up", "siglip-so400m", "--no-evict"]) == 0
    assert main(["models", "down"]) == 0
    assert main(["gpu"]) == 0
    assert calls == [("up", ["siglip-so400m"], False), ("down", None)]
    out = capsys.readouterr().out
    assert "GPU1: 100/46068 MB used, 45968 MB free" in out and "started: siglip-so400m" in out
    assert "stopped (whole project): siglip" in out and "pid       42" in out and "siglip-so400m  True" in out
