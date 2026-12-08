"""Agent step wiring: each real step function calls its module with the documented arguments.

Every step module is replaced in sys.modules by a recording fake (no GPU, no docker, no network), so these tests
check the agent's side of each interface whether or not the real module is importable yet.
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from autolabel.orchestrator import agent
from autolabel.orchestrator.pipeline import Pipeline, Stage

SID = "student-shaving_face-v1"
MODELS = ["siglip-so400m", "gdino-base", "qwen3vl-8b"]
CURRENT = Pipeline(id="cur-qwen", label_type="temporal_segment", stages=[
    Stage("siglip-so400m", "zero_shot_windows", "prefilter", {"thr": 0.03}),
    Stage("gdino-base", "detect_boxes", "crops", {"focus": "face"}),
    Stage("qwen3vl-8b", "classify_windows", "classifier", {"mode": "video", "fps": 4})],
    calibration={"a": 3.0, "b": -1.5})
STUDENT_ENTRY = {"id": SID, "kind": "inprocess", "adapter": "student", "version": "shaving_face-v1",
                 "tasks": ["classify_windows"], "roles": ["classifier", "prefilter"],
                 "label_types": ["temporal_segment"], "gpu_mem_gb": 0.0, "concept": "shaving_face",
                 "params": {"weights": "/x/head.npz", "feature_model": "siglip-so400m", "pooling": "mean"},
                 "metrics": {"ap": 0.81, "best_thr": 0.42}}


class Fakes:
    """Recorded calls [(name, args, kwargs)] plus knobs that make single fakes misbehave."""

    def __init__(self):
        self.calls: list[tuple[str, tuple, dict]] = []
        self.fail: dict[str, Exception] = {}
        self.current = CURRENT
        self.seen: dict = {}

    def rec(self, name: str, *a, **k) -> None:
        self.calls.append((name, a, k))
        if name in self.fail:
            raise self.fail.pop(name)

    def names(self) -> list[str]:
        return [n for n, _, _ in self.calls]

    def call(self, name: str) -> tuple[tuple, dict]:
        return next((a, k) for n, a, k in self.calls if n == name)


@pytest.fixture
def fakes(ctx, monkeypatch, tmp_path):
    f = Fakes()
    monkeypatch.setattr(agent.resources, "require_ram", lambda cfg, need_gb=None: 64.0)

    def module(name: str, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)

    def discover(c):
        f.rec("discover", c)
        return 3

    def fetch_accepted(c, approve_gb=None):
        f.rec("fetch_accepted", c, approve_gb=approve_gb)
        return {"downloaded": 2, "gb": 0.1}

    module("autolabel.sourcing.youtube", discover=discover, fetch_accepted=fetch_accepted)

    def run_screen(c, video_ids=None, fetch=True):
        f.rec("run_screen", c, video_ids=video_ids)
        return {"run_id": "screen-1", "counts": {"screened_in": 2, "screened_out": 1},
                "decisions": {"y1": "accept", "y2": "accept", "y3": "reject"}, "warnings": []}

    module("autolabel.screening.funnel", run_screen=run_screen)

    def assign_splits(c, force=False):
        f.rec("assign_splits", c, force=force)
        c.store.set_splits(c.concept, {"s1": "seed", "p1": "pool", "p2": "pool", "t1": "test"})
        return {"seed": 1, "pool": 2, "test": 1}

    module("autolabel.datasets.splits", assign_splits=assign_splits)

    class Executor:
        def __init__(self, c, manage_models=True):
            f.rec("Executor", c, manage_models=manage_models)
            self.ctx = c

        def prepare(self, vids):
            f.rec("prepare", list(vids))
            return {"prepared": len(vids)}

        def run(self, pipeline, vids, kind="label", write=True, params=None):
            f.rec("run", pipeline, list(vids), kind=kind, params=params)
            c = self.ctx
            rid = c.store.new_run(c.concept, kind, pipeline=pipeline.to_dict())
            rows = [{"video_id": v, "t0": 4.0 * i, "t1": 4.0 * i + 4, "score": 0.5} for v in vids for i in range(2)]
            c.store.add_predictions(rid, c.concept, rows)
            return {"run_id": rid, "rows": rows, "cost": {"gpu_s": 1.5}, "stats": {"windows": len(rows)}}

    module("autolabel.orchestrator.executor", Executor=Executor)

    def enumerate_candidates(c, include=None, recall_targets=(0.95,)):
        f.rec("enumerate_candidates", c, include=include)
        return ["cand-a", "cand-b"]

    module("autolabel.orchestrator.planner", enumerate_candidates=enumerate_candidates)

    def run_bakeoff(c, video_ids=None, candidates=None, planner="deterministic"):
        f.rec("run_bakeoff", c, video_ids, candidates, planner)
        return {"winner": f.current.id, "n_candidates": len(candidates)}

    def current_pipeline(c):
        f.rec("current_pipeline", c)
        return copy.deepcopy(f.current)

    module("autolabel.orchestrator.bakeoff", run_bakeoff=run_bakeoff, current_pipeline=current_pipeline)

    def route(c, run_id):
        f.rec("route", c, run_id)
        preds = c.store.predictions(run_id)
        c.store.set_qc([(p["id"], "review" if p["video_id"] == "p1" else "auto_neg", None) for p in preds])
        return {"by_status": {"review": 2, "auto_neg": len(preds) - 2}}

    module("autolabel.qc.router", REVIEW="review", route=route)

    def export_csv(c, run_id, path):
        f.rec("export_csv", c, run_id, path)
        Path(path).write_text("task_id,video_id,t0,t1,verdict,reviewer\n"
                              + "".join(f"{p['id']},{p['video_id']},{p['t0']},{p['t1']},,\n"
                                        for p in c.store.predictions(run_id, qc_status="review")))
        return 2

    def import_csv(c, run_id, path, reviewer=None):
        f.rec("import_csv", c, run_id, path, reviewer=reviewer)
        rows = [{"prediction_id": p["id"], "run_id": run_id, "reviewer": "simulated_gt", "verdict": "shaving_face"}
                for p in c.store.predictions(run_id, qc_status="review")]
        return c.store.add_reviews(rows)

    module("autolabel.qc.reviewfile", export_csv=export_csv, import_csv=import_csv)

    def export_tasks(c, run_id, out_dir):
        f.rec("export_tasks", c, run_id, out_dir)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return {"config": Path(out_dir) / "labeling_config.xml", "tasks": Path(out_dir) / "tasks.json"}

    module("autolabel.qc.labelstudio", export_tasks=export_tasks)

    def simulate_review_csv(c, run_id, in_csv, out_csv):
        f.rec("simulate_review_csv", c, run_id, in_csv, out_csv)
        shutil.copy(in_csv, out_csv)
        return 2

    module("autolabel.qc.simulate", REVIEWER="simulated_gt", simulate_review_csv=simulate_review_csv)

    def apply_feedback(c, run_id):
        f.rec("apply_feedback", c, run_id)
        return {"band": [0.2, 0.8], "reviews": len(c.store.reviews(run_id))}

    module("autolabel.feedback.loop", apply_feedback=apply_feedback)

    def rerank(c, run_id, include=None):
        f.rec("rerank", c, run_id, include=include)
        return {"run_id": run_id, "metric": "ap", "current_before": f.current.id, "current_after": f.current.id,
                "switched": False, "decision": {"reasons": ["current pipeline ranks first"]},
                "ranking": [{"id": f.current.id, "value": 0.9, "support": 2.0}], "budget": {"used_windows": 0}}

    module("autolabel.orchestrator.ranker", rerank=rerank)

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")

    def build_dataset(c, label_run_ids=None, silver_weight=0.5):
        f.rec("build_dataset", c, label_run_ids)
        return {"dataset_id": "shaving_face-v1", "version": 1, "manifest": str(manifest), "sha256": "abc",
                "stats": {"train": {"n": 10}}}

    module("autolabel.datasets.build", build_dataset=build_dataset)

    class Trainer:
        name = "student"

        def train(self, c, manifest_path, config_path=None):
            f.rec("train", c, manifest_path, config_path)
            return {"model_id": SID, "model_yaml": "/x/model.yaml", "entry": dict(STUDENT_ENTRY),
                    "metrics": {"summary": {"ap": 0.81}}, "n_train": 10, "n_test": 4}

    def get_trainer(name):
        f.rec("get_trainer", name)
        return Trainer()

    def generate_config(c, manifest_path, trainer, out_dir):
        f.rec("generate_config", c, manifest_path, trainer, out_dir)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "train_config.yaml").write_text("trainer: student\n")
        return Path(out_dir) / "train_config.yaml"

    module("autolabel.training", get_trainer=get_trainer, generate_config=generate_config)

    def benchmark(c, pipelines, split="test"):   # report shaped like eval.benchmark's
        f.rec("benchmark", c, list(pipelines), split=split)
        f.seen["student_registered"] = SID in c.registry
        path = c.paths.reports / "benchmark-test.json"
        rep = {"split": split, "metric": "ap", "paths": {"json": str(path)},
               "pipelines": [{"id": p.id, "value": v, "pipeline": p.to_dict()}
                             for v, p in zip((0.8, 0.81, 0.82), pipelines)]}
        path.write_text(json.dumps(rep))
        f.seen["report"] = rep
        return rep

    def promote_student(c, model_id, report):
        f.rec("promote_student", c, model_id, report)
        f.seen["student_registered_at_promote"] = model_id in c.registry
        row = next(r for r in report["pipelines"] if r["id"] == f"student:{model_id}")   # what promotion looks up
        return {"promoted": True, "model_id": model_id, "value": row["value"]}

    module("autolabel.eval.benchmark", benchmark=benchmark, promote_student=promote_student)

    def concept_report(c):
        f.rec("concept_report", c)
        p = c.paths.reports / f"{c.concept}.html"
        p.write_text("<html></html>")
        return p

    module("autolabel.report", concept_report=concept_report)

    class ModelManager:
        def __init__(self, c):
            pass

        def running_services(self):   # nothing before the loop; gdino, qwen3vl, siglip started by it
            f.svc = getattr(f, "svc", 0) + 1
            return set() if f.svc % 2 else {"gdino", "qwen3vl", "siglip"}

        def down(self, model_ids=None):
            f.rec("down", model_ids)
            return ["gdino", "qwen3vl", "siglip"]

    module("autolabel.models.manager", ModelManager=ModelManager)
    return f


def test_full_loop_calls_every_module_with_the_documented_arguments(ctx, fakes):
    res = agent.run_loop(ctx, simulate_review=True, with_sourcing=True, approve_gb=0.15, models=",".join(MODELS),
                         training=True)
    assert res["status"] == "done", res
    assert fakes.names() == [
        "discover", "run_screen", "fetch_accepted", "assign_splits", "Executor", "prepare",
        "enumerate_candidates", "run_bakeoff", "current_pipeline", "Executor", "run", "route", "export_csv",
        "export_tasks", "simulate_review_csv", "import_csv", "apply_feedback", "rerank", "build_dataset",
        "get_trainer",
        "generate_config", "train", "current_pipeline", "benchmark", "promote_student", "concept_report", "down"]

    assert fakes.call("fetch_accepted")[1] == {"approve_gb": 0.15}
    assert fakes.call("prepare")[0] == (["s1", "p1", "p2", "t1"],)   # seed + pool + test
    assert fakes.call("enumerate_candidates")[1] == {"include": MODELS}
    assert fakes.call("run_bakeoff")[0][1:] == (None, ["cand-a", "cand-b"], "deterministic")
    pipe, vids = fakes.call("run")[0]
    assert pipe.id == "cur-qwen" and vids == ["p1", "p2"] and fakes.call("run")[1]["kind"] == "label"

    run_id = res["label_run"]
    assert ctx.store.run(run_id)["kind"] == "label"
    assert fakes.call("route")[0][1] == run_id
    qc = ctx.paths.qc
    assert fakes.call("export_csv")[0][1:] == (run_id, qc / f"{run_id}-review.csv")
    assert fakes.call("export_tasks")[0][1:] == (run_id, qc / f"{run_id}-labelstudio")
    assert fakes.call("simulate_review_csv")[0][1:] == (run_id, qc / f"{run_id}-review.csv",
                                                       qc / f"{run_id}-review-simulated.csv")
    a, k = fakes.call("import_csv")
    assert a[1:] == (run_id, qc / f"{run_id}-review-simulated.csv") and k == {"reviewer": "simulated_gt"}
    assert fakes.call("apply_feedback")[0][1] == run_id
    assert fakes.call("rerank")[0][1] == run_id and fakes.call("rerank")[1] == {"include": MODELS}
    rr = ctx.store.get_state(ctx.concept, "loop")["steps"]["rerank"]["result"]
    assert rr["switched"] is False and rr["reasons"] == ["current pipeline ranks first"]
    assert fakes.call("build_dataset")[0][1] == [run_id]

    a, _ = fakes.call("generate_config")
    assert a[1] == res["steps"]["dataset"]["result"]["manifest"] and a[2].name == "student"
    assert a[3] == ctx.paths.models / "shaving_face" / "runs" / "shaving_face-v1-student"
    assert fakes.call("train")[0][1:] == (a[1], a[3] / "train_config.yaml")

    pipes = fakes.call("benchmark")[0][1]
    assert [p.id for p in pipes] == ["cur-qwen", f"student:{SID}", f"cascade:{SID}>qwen3vl-8b@r0.95"]
    alone, cascade = pipes[1], pipes[2]
    assert [(s.model, s.role) for s in alone.stages] == [(SID, "classifier")]
    assert [(s.model, s.role) for s in cascade.stages] == [(SID, "prefilter"), ("gdino-base", "crops"),
                                                           ("qwen3vl-8b", "classifier")]
    assert cascade.stages[0].params == {"recall": 0.95}   # the benchmark fits thr on seed GT
    assert cascade.stages[2].params == CURRENT.classifier.params and cascade.calibration == CURRENT.calibration
    assert fakes.seen["student_registered"] and ctx.registry[SID].adapter == "student"

    a, _ = fakes.call("promote_student")
    assert a[1] == SID and a[2] is fakes.seen["report"]   # same process: the benchmark's report object itself
    assert fakes.call("down")[0] == (["gdino-base", "qwen3vl-8b", "siglip-so400m"],)   # only what the loop started

    st = ctx.store.get_state(ctx.concept, "loop")
    assert st["status"] == "done" and st["label_run"] == run_id
    assert st["dataset"]["dataset_id"] == "shaving_face-v1"
    assert st["student"]["id"] == SID and st["student"]["entry"]["params"]["feature_model"] == "siglip-so400m"
    assert st["student"]["promotion"] == {"promoted": True, "model_id": SID, "value": 0.81}
    assert st["student"]["benchmark"] == str(ctx.paths.reports / "benchmark-test.json")   # the benchmark's own file
    bm = st["steps"]["benchmark"]["result"]
    assert bm["values"] == {"cur-qwen": 0.8, f"student:{SID}": 0.81, f"cascade:{SID}>qwen3vl-8b@r0.95": 0.82}
    sc = st["steps"]["screen"]["result"]
    assert "decisions" not in sc and sc["counts"] == {"screened_in": 2, "screened_out": 1}
    assert res["report"] == str(ctx.paths.reports / "shaving_face.html") == st["report"]
    rv = st["steps"]["review"]["result"]
    assert rv["reviews"] == 2 and rv["pending"] == 0 and rv["reviewers"] == {"simulated_gt": 2}
    assert st["steps"]["qc_export"]["result"]["labelstudio"] == str(qc / f"{run_id}-labelstudio")
    assert st["steps"]["label"]["result"]["rows"] == 4


def test_promote_after_a_restart_uses_the_saved_benchmark_report(ctx, fakes):
    fakes.fail["promote_student"] = RuntimeError("registry overlay locked")
    res = agent.run_loop(ctx, simulate_review=True, training=True)
    assert res["status"] == "failed" and res["failed_step"] == "promote"
    report = fakes.call("benchmark")
    # a new process: the in-memory student registration and report are gone
    ctx.registry.entries.pop(SID)
    fakes.calls.clear()
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done" and fakes.names() == ["promote_student", "concept_report", "down"]
    a, _ = fakes.call("promote_student")
    assert a[1] == SID and [r["id"] for r in a[2]["pipelines"]] == [p.id for p in report[0][1]]
    assert fakes.seen["student_registered_at_promote"]


def test_label_studio_failure_does_not_stop_the_loop(ctx, fakes, monkeypatch, capsys):
    def broken(c, run_id, out_dir):
        raise OSError("disk quota")

    monkeypatch.setattr(sys.modules["autolabel.qc.labelstudio"], "export_tasks", broken)
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done"
    out = res["steps"]["qc_export"]["result"]
    assert out["labelstudio_error"] == "OSError: disk quota" and out["csv_export"] == 2
    assert "Label Studio export failed" in capsys.readouterr().out


def test_existing_human_reviews_are_never_overwritten_by_simulation(ctx, fakes):
    res = agent.run_loop(ctx)   # no simulation: the round pauses at review
    assert res["status"] == "waiting_for_review"
    run_id = res["label_run"]
    pid = ctx.store.predictions(run_id, qc_status="review")[0]["id"]
    ctx.store.add_reviews([{"prediction_id": pid, "run_id": run_id, "reviewer": "alice", "verdict": "manikin"}])
    fakes.calls.clear()
    res = agent.run_loop(ctx, simulate_review=True)
    assert res["status"] == "done" and res["label_run"] == run_id
    assert "simulate_review_csv" not in fakes.names() and "import_csv" not in fakes.names()
    assert res["steps"]["review"]["result"]["reviewers"] == {"alice": 1}


def test_waiting_for_review_without_simulation(ctx, fakes):
    res = agent.run_loop(ctx)
    assert res["status"] == "waiting_for_review" and res["pending"] == 2
    assert "apply_feedback" not in fakes.names() and fakes.names()[-1] == "down"
    assert Path(res["review_csv"]).exists()


def test_cascade_falls_back_to_a_library_vlm_when_the_current_classifier_is_not_one(ctx, fakes, monkeypatch):
    student = agent.register_student(ctx, {"entry": dict(STUDENT_ENTRY)})
    siglip_only = Pipeline(id="siglip-zs", label_type="temporal_segment",
                           stages=[Stage("siglip-so400m", "zero_shot_windows", "classifier")],
                           calibration={"a": 9.0, "b": -2.0})
    alone, cascade = agent.student_pipelines(ctx, siglip_only, student, models=["siglip-so400m", "internvl3.5-8b"])
    assert alone.id == f"student:{SID}"
    assert [(s.model, s.role) for s in cascade.stages] == [(SID, "prefilter"), ("internvl3.5-8b", "classifier")]
    assert cascade.calibration is None   # the bake-off calibration belongs to another model's scores

    _, cascade = agent.student_pipelines(ctx, siglip_only, student)
    assert cascade.classifier.model == ctx.llm_model == "qwen3vl-8b"

    monkeypatch.setitem(ctx.cfg["llm"], "model", "siglip-so400m")
    assert [p.id for p in agent.student_pipelines(ctx, siglip_only, student)] == [f"student:{SID}"]   # no VLM
