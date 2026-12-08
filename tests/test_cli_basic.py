"""CLI smoke tests: help for every command, spec commands, STOP/resume and one-line errors (no GPU, no network)."""
from __future__ import annotations

import argparse

import pytest
import yaml

from autolabel.cli import build_parser, main
from autolabel.config import CONCEPTS_DIR

EXPECTED_COMMANDS = {
    "spec validate", "spec show", "spec draft", "models status", "models up", "models down", "gpu", "gt import",
    "gt export", "gt stats", "splits", "discover", "screen", "fetch", "import-local", "import-gcs", "prepare",
    "bakeoff", "label", "qc route", "qc export", "qc import", "qc simulate", "feedback", "dataset build",
    "dataset list", "train", "benchmark", "run", "status", "report", "stop", "resume"}

DRAFT = {"concept": "brushing_teeth", "description": "a person brushing their teeth",
         "question": "is a person brushing their teeth with a toothbrush in their mouth?",
         "positive_label": "brushing_teeth",
         "hard_negatives": {"rinsing_mouth": "rinsing the mouth with water", "holding_toothbrush": "just holding it"},
         "attributes": {"brush": ["manual", "electric"]},
         "prompts": {"positive": ["a person brushing their teeth"], "negative": ["a person rinsing their mouth"]},
         "detect": {"prompt": "a human face. a toothbrush.", "focus": "face", "context": ["toothbrush"]},
         "keywords": ["toothbrush", "brushing"], "youtube_queries": ["how to brush your teeth"]}


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOLABEL_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("AUTOLABEL_CONCEPT", raising=False)
    monkeypatch.delenv("AUTOLABEL_RUNTIME", raising=False)


def _leaves(parser: argparse.ArgumentParser, prefix: tuple = ()):
    subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not subs:
        yield prefix
        return
    for name, sp in subs[0].choices.items():
        yield from _leaves(sp, prefix + (name,))


def _exit(argv) -> int:
    try:
        return main(argv)
    except SystemExit as e:
        return e.code


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "usage: autolabel" in out and "typical loop" in out


def test_every_command_is_registered_and_has_help(capsys):
    leaves = {" ".join(x) for x in _leaves(build_parser())}
    assert EXPECTED_COMMANDS <= leaves, EXPECTED_COMMANDS - leaves
    for cmd in sorted(leaves):
        assert _exit([*cmd.split(), "--help"]) == 0, cmd
        assert "usage: autolabel" in capsys.readouterr().out


def test_missing_command_is_a_usage_error(capsys):
    assert _exit([]) == 2
    assert _exit(["qc"]) == 2
    assert "required" in capsys.readouterr().err


def test_spec_validate(capsys):
    assert main(["spec", "validate"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("OK ") and "shaving_face v1" in out and "labels: shaving_face" in out
    assert main(["spec", "validate", str(CONCEPTS_DIR / "shaving_face.yaml")]) == 0


def test_spec_validate_reports_every_error(tmp_path, capsys):
    d = yaml.safe_load((CONCEPTS_DIR / "shaving_face.yaml").read_text())
    d.update(fps=2, positive_label="Shaving Face")
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(d))
    assert _exit(["spec", "validate", str(bad)]) == 1
    out = capsys.readouterr().out
    assert out.startswith(f"INVALID {bad}: 2 error(s)")
    assert "fps:" in out and "positive_label:" in out


def test_spec_validate_missing_spec_is_one_line(capsys):
    assert _exit(["spec", "validate", "no_such_concept"]) == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("error: spec not found") and "Traceback" not in err[0]


def test_spec_show_is_valid_yaml_with_prompt(capsys):
    assert main(["spec", "show"]) == 0
    out = capsys.readouterr().out
    data = yaml.safe_load(out)   # labels and the VLM prompt are YAML comments
    assert data["concept"] == "shaving_face" and data["fps"] == 4
    assert "# VLM window prompt (0 feedback notes):" in out and "Format exactly" in out


def test_spec_draft_saves_for_review_and_never_overwrites(tmp_path, monkeypatch, capsys):
    from autolabel.context import Ctx
    from autolabel.models.contract import InferResponse

    prompts = []

    class FakeLLM:
        def infer(self, req):
            assert req.task == "chat_json"
            prompts.append(req.texts[0])
            return InferResponse(model_id="fake", version="t", task=req.task, artifacts={"json": dict(DRAFT)})

    monkeypatch.setattr(Ctx, "client", lambda self, mid: FakeLLM())
    monkeypatch.setattr("autolabel.models.registry.health", lambda entry, timeout=3.0: True)
    out = tmp_path / "brushing_teeth.yaml"
    assert main(["spec", "draft", "people brushing their teeth", "--out", str(out)]) == 0
    assert "people brushing their teeth" in prompts[0]
    printed = capsys.readouterr().out
    assert "concept: brushing_teeth" in printed and f"draft saved to {out}" in printed
    assert yaml.safe_load(out.read_text())["sources"]["youtube"]["queries"] == ["how to brush your teeth"]
    assert main(["spec", "validate", str(out)]) == 0
    out.write_text("# edited by a human\n" + out.read_text())
    assert _exit(["spec", "draft", "something else", "--out", str(out)]) == 1
    assert "pass --force" in capsys.readouterr().err
    assert out.read_text().startswith("# edited by a human")   # untouched
    assert len(prompts) == 1                                   # refused before calling the LLM
    assert main(["spec", "draft", "something else", "--out", str(out), "--force"]) == 0
    assert not out.read_text().startswith("# edited")


def test_spec_draft_needs_the_llm_running(monkeypatch, capsys):
    monkeypatch.setattr("autolabel.models.registry.health", lambda entry, timeout=3.0: False)
    assert _exit(["spec", "draft", "people brushing their teeth"]) == 1
    err = capsys.readouterr().err
    assert "is not running" in err and "autolabel models up qwen3vl-8b" in err


def test_stop_and_resume(tmp_path, capsys):
    from autolabel.context import Ctx
    from autolabel.resources import Stopped

    stop = tmp_path / "data" / "STOP"
    assert main(["stop"]) == 0
    assert stop.exists()
    ctx = Ctx.load("shaving_face")
    with pytest.raises(Stopped):
        ctx.check_stop()
    assert [e["kind"] for e in ctx.store.events("shaving_face")] == ["stop_requested"]
    assert main(["resume"]) == 0
    assert not stop.exists()
    ctx.check_stop()
    assert main(["resume"]) == 0   # nothing to resume is not an error
    assert "nothing to resume" in capsys.readouterr().out


def test_expected_failures_are_one_line_errors(capsys):
    cases = [(["--concept", "nope", "spec", "show"], "nope.yaml"),
             (["qc", "route"], "no finished label run for shaving_face"),
             (["models", "up", "no-such-model"], "not in the registry"),
             (["bakeoff"], "no shaving_face videos in split 'seed'"),
             (["gt", "import", "/no/such/file.jsonl"], "no such file"),
             (["dataset", "list", "--concept", "nope"], "nope.yaml")]
    for argv, needle in cases:
        assert _exit(argv) == 1, argv
        err = capsys.readouterr().err.strip().splitlines()
        assert len(err) == 1 and err[0].startswith("error:") and needle in err[0], (argv, err)


def test_debug_prints_the_traceback(capsys):
    assert _exit(["qc", "route", "--debug"]) == 1
    err = capsys.readouterr().err
    assert "Traceback" in err and err.strip().splitlines()[-1].startswith("error: no finished label run")


def test_global_options_work_after_the_command(capsys):
    assert main(["spec", "show", "--concept", str(CONCEPTS_DIR / "shaving_face.yaml")]) == 0
    assert "concept: shaving_face" in capsys.readouterr().out


def test_concept_defaults_to_env(monkeypatch, capsys):
    monkeypatch.setenv("AUTOLABEL_CONCEPT", "nope")
    assert _exit(["spec", "validate"]) == 1
    assert "nope.yaml" in capsys.readouterr().err
