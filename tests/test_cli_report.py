"""`autolabel report`: builds from the store alone, on an empty store and on one where every step left data."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from autolabel.cli import main

SECTIONS = ["## Spec", "## Videos", "## GT", "## Splits", "## Runs", "## Latest bake-off", "## Current pipeline",
            "## Label runs", "## QC routing (latest label run)", "## Reviews", "## Feedback", "## Model scores",
            "## Datasets", "## Students and promotions", "## Latest benchmark", "## Network", "## GPU",
            "## Recent events"]
C = "shaving_face"


@pytest.fixture(autouse=True)
def _no_nvidia(monkeypatch):
    def gpu_status(i):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("autolabel.resources.gpu_status", gpu_status)
    monkeypatch.delenv("AUTOLABEL_CONCEPT", raising=False)


def _report(capsys) -> tuple[Path, str]:
    assert main(["report"]) == 0
    path = Path(capsys.readouterr().out.strip().splitlines()[-1])
    return path, path.read_text()


def test_report_on_an_empty_store(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path))
    path, text = _report(capsys)
    assert path == tmp_path / "reports" / f"{C}-report.md"
    pos = [text.index(s) for s in SECTIONS]
    assert pos == sorted(pos)
    assert text.count("_not run yet_") >= 12
    assert "no downloads recorded yet" in text and "GPU1 status unavailable (FileNotFoundError" in text
    assert "section failed" not in text and "gold" not in text.lower()
    assert "**shaving_face** v1" in text and "`holding_razor` (just holding or showing a razor)" in text


def _populate(ctx, media):
    st = ctx.store
    for vid, ch in (("s1", "chA"), ("s2", "chB"), ("t1", "chC"), ("p1", "chA")):
        media(vid, 10, ch)
    segs = [{"t0": 8, "t1": 24, "label": "shaving_face"}, {"t0": 24, "t1": 32, "label": "manikin"}]
    for vid in ("s1", "s2", "t1"):
        st.add_gt(C, vid, segs, "ann", "gt", [(0, 40)])
    st.upsert_video("x9", channel_id="chD", duration=12.0)   # GT without extracted frames, label outside the spec
    st.add_gt(C, "x9", [{"t0": 0, "t1": 8, "label": "other_thing"}], "ann", "gt", [(0, 12)])
    st.set_splits(C, {"s1": "seed", "s2": "seed", "t1": "test", "p1": "pool"})
    st.add_concept_video(C, "p1", "sourced", "downloaded")

    pipe = {"id": "zs:siglip-so400m", "label_type": "temporal_segment", "notes": "zero-shot",
            "stages": [{"model": "siglip-so400m", "task": "zero_shot_windows", "role": "classifier", "params": {}}],
            "calibration": {"a": 2.0, "b": -1.0}}
    st.set_state(C, "current_pipeline", pipe)
    st.set_thresholds(C, pipe["id"], 0.05, 0.95, {"source": "feedback"})
    rid = st.new_run(C, "label", pipe)
    st.add_predictions(rid, C, [{"video_id": "p1", "t0": i * 4.0, "t1": i * 4.0 + 4, "score": 0.1 * i,
                                 "stage_scores": {"classifier": None if i < 2 else 0.1 * i}} for i in range(10)])
    st.finish_run(rid, "done", {"pipeline": pipe["id"], "gpu_sec_per_video_min": 12.5})
    preds = st.predictions(rid)
    st.set_qc([(p["id"], "review" if k < 2 else "auto_neg", "band") for k, p in enumerate(preds)])
    st.add_reviews([{"prediction_id": preds[0]["id"], "run_id": rid, "reviewer": "alice", "verdict": "shaving_face"}])
    st.set_state(C, f"qc_route:{rid}", {"band": [0.1, 0.9], "band_source": "initial_band", "N": 10, "max_reviews": 2,
                                        "by_status": {"review": 2, "auto_neg": 8}, "by_reason": {"review": {"band": 2}},
                                        "review_share": 0.2, "audit_share": 0.0})
    st.set_state(C, "prompt_notes", ["Holding a razor still is not shaving."])
    st.upsert_model_score(C, "siglip-so400m", "ap", 0.81, 120, "bakeoff")
    st.upsert_model_score(C, "qwen3vl-8b", "ap", 0.86, 120, "bakeoff")
    st.add_dataset(C, 1, "/data/datasets/v1/manifest.json", "ab" * 32,
                   {"train": {"n": 100, "positives": 30}, "test": {"n": 40, "positives": 10}})

    reports = ctx.paths.reports
    bid = st.new_run(C, "bakeoff")
    st.finish_run(bid, "done")
    (reports / f"bakeoff-{bid}.md").write_text(
        "# Bake-off\n\n| candidate | AP |\n|---|---|\n| vlm:qwen3vl-8b | 0.860 |\n")
    st.set_state(C, "bakeoff_report", str(reports / f"bakeoff-{bid}.json"))
    (reports / f"feedback-{rid}.json").write_text(json.dumps({
        "run_id": rid, "concept": C, "reviews": {"windows": 1, "reviewers": {"alice": 1}},
        "verdicts": {"shaving_face": 1}, "thresholds": {"old": {"low": 0.1, "high": 0.9},
                                                       "new": {"low": 0.05, "high": 0.95}, "changed": True},
        "silver": {"target": 0.95, "auto_neg_npv": {"n": 8, "estimate": 0.875, "ci95": [0.53, 0.98],
                                                     "meets_target": False}},
        "prompt_notes": {"added": ["Holding a razor still is not shaving."]}}))
    (reports / "benchmark-20261002-010101.md").write_text(
        "# Benchmark b1 (shaving_face, split test)\n\n| pipeline | AP |\n|---|---|\n| zs:siglip-so400m | 0.800 |\n")
    st.log(C, "benchmark", {"report": str(reports / "benchmark-20261002-010101.json")})   # what eval.benchmark logs
    decoy = reports / "benchmark-29991231-000000.md"   # newer file, but not the recorded report
    decoy.write_text("# Benchmark decoy\n")
    os.utime(decoy, (time.time() + 60, time.time() + 60))
    st.set_state(C, "students", [{"id": "student-shaving_face-v1", "metric": 0.9, "metric_name": "ap", "ts": "t"}])
    st.set_state(C, "champion", pipe)
    st.log(C, "promotion", {"model_id": "student-shaving_face-v1", "promoted": True})
    (ctx.paths.models / C / "student-v1").mkdir(parents=True)
    (ctx.paths.models / C / "student-v1" / "model.yaml").write_text("id: student-shaving_face-v1\n")
    fid = st.new_run(C, "fetch")
    st.add_net(fid, "p1", "video", 50 * 2**20)
    st.log(C, "custom_event", {"x": 1})
    return rid


def test_report_summarises_every_step(ctx, media, capsys):
    rid = _populate(ctx, media)
    _, text = _report(capsys)
    assert "section failed" not in text and "gold" not in text.lower()
    expected = [
        "- 4 GT videos; 33 labelled 4 s windows",                       # 3 x 10 windows + 3 estimated for x9
        "| shaving_face | 8 | 4 | 0 | 12 |",                           # seed / test / unassigned / total
        "| other_thing (not in spec) | 0 | 0 | 2 | 2 |",
        "1 GT videos have no extracted frames yet",
        "| seed | 2 | 2 | 2 |", "WARNING: 1 channels span several splits: chA",
        "| vlm:qwen3vl-8b | 0.860 |",                                    # bake-off markdown table
        "- id: `zs:siglip-so400m`", "- QC band: (0.050, 0.950) v1",
        f"| {rid} | done | zs:siglip-so400m | 1 | 10 | 80.0% | 50.0% | 12.50 |",
        "- band (0.100, 0.900) from initial_band; 10 windows; review share 0.200",
        "| review | 1 | 10.0% |", "| reviewed | 1 | 10.0% |",
        "- 1 reviews on 1 runs; reviewers: `alice` (1)",
        "- QC band (0.100, 0.900) -> (0.050, 0.950)",
        "- auto-rejected windows: NPV 0.875 on 8 audited windows, CI95 [0.53, 0.98], target 0.950: NOT met",
        "- Holding a razor still is not shaving.",
        "| qwen3vl-8b | bakeoff | 0.860 | 120 |",
        "train 100 (30 positive), test 40 (10 positive)",
        "| student-shaving_face-v1 | 0.900 | ap | t |", "trained students on disk: student-v1",
        "### Benchmark b1 (shaving_face, split test)",
        "| 50 MB |", "0.05 GB of the 5 GB daily cap", "| custom_event |"]
    for line in expected:
        assert line in text, line
    assert text.index("| qwen3vl-8b | bakeoff") < text.index("| siglip-so400m | bakeoff")   # best AP first
    assert "decoy" not in text


def test_a_broken_input_fails_only_its_section(ctx, media, capsys):
    _populate(ctx, media)
    bad = ctx.paths.reports / "feedback-zzz.json"
    bad.write_text("{not json")
    t = time.time() + 60
    os.utime(bad, (t, t))   # the newest feedback report is the one summarised
    _, text = _report(capsys)
    feedback = text[text.index("## Feedback"):text.index("## Model scores")]
    assert "_section failed: JSONDecodeError" in feedback
    assert text.count("section failed") == 1 and "train 100 (30 positive)" in text


def test_standalone_gpu_command_releases_the_models_it_started(ctx, monkeypatch):
    # a CLI bake-off left Qwen3-VL holding 25 GB of the shared GPU1 after it finished (2026-10-15)
    from autolabel import cli
    from autolabel.orchestrator import agent

    calls = []
    monkeypatch.setattr(agent, "running_services", lambda c: {"qwen35-elsewhere"})
    monkeypatch.setattr(agent, "release_models", lambda c, before: calls.append(before) or [])
    with cli._gpu_lock(ctx):
        assert calls == []                       # nothing stopped while the command runs
    assert calls == [{"qwen35-elsewhere"}]      # on exit: stop only what was not running before

    calls.clear()
    with pytest.raises(RuntimeError):
        with cli._gpu_lock(ctx):
            raise RuntimeError("command failed")
    assert calls == [{"qwen35-elsewhere"}]      # also after a failure
