"""Training config generation: train_config.yaml sections and the sft.jsonl / window CSV exports."""
from __future__ import annotations

import csv
import json

import pytest
import yaml

from autolabel.datasets.build import build_dataset
from autolabel.training import ExternalTrainer, StudentTrainer, generate_config, get_trainer
from autolabel.training.config_gen import CSV_COLUMNS

C = "shaving_face"
NOTE = "A razor resting on the sink does not count."


@pytest.fixture
def dataset(ctx, media):
    media("seed1", 4, "c_seed")
    media("test1", 3, "c_test")
    ctx.store.add_gt(C, "seed1", [{"t0": 0, "t1": 4, "label": C}, {"t0": 8, "t1": 12, "label": "applying_lather"}],
                     "ann", "gt", [(0, 16)])
    ctx.store.add_gt(C, "test1", [{"t0": 4, "t1": 8, "label": C}], "ann", "gt", [(0, 12)])
    ctx.store.set_splits(C, {"seed1": "seed", "test1": "test"})
    ctx.store.set_state(C, "prompt_notes", [NOTE])
    return build_dataset(ctx)


def test_config_sections(ctx, dataset, tmp_path):
    path = generate_config(ctx, dataset["manifest"], "external", tmp_path / "run")
    assert path == (tmp_path / "run" / "train_config.yaml").absolute()
    cfg = yaml.safe_load(path.read_text())
    assert cfg["trainer"] == "external" and cfg["task"] == "temporal_window_classification"
    assert cfg["dataset"]["manifest"] == dataset["manifest"] and cfg["dataset"]["sha256"] == dataset["sha256"]
    assert (cfg["dataset"]["dataset_id"], cfg["dataset"]["version"]) == (dataset["dataset_id"], 1)
    assert cfg["labels"] == {"positive": C, "negatives": list(ctx.spec.hard_negatives), "background": "background"}
    assert (cfg["window_s"], cfg["fps"]) == (4, 4)
    assert cfg["student"] == {"features": "siglip-so400m", "pooling": "mean", "head": "logistic", "C": 0.5,
                              "class_weight": "balanced"}
    ext = cfg["external"]
    assert ext["framework"] == ctx.cfg["training"]["external"]["name"]
    assert (ext["base_model"], ext["method"], ext["fps"]) == ("Qwen3-VL-8B-Instruct", "lora", 4)
    assert ext["base_model_path"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert ext["data"] == {"sft_jsonl": str(path.parent / "sft.jsonl"),
                           "windows_csv": str(path.parent / "train_windows.csv")}
    assert ext["eval"] == {"test_windows_csv": str(path.parent / "test_windows.csv")}
    # a Trainer instance works as well as a name
    cfg2 = yaml.safe_load(generate_config(ctx, dataset["manifest"], get_trainer("student"), tmp_path / "s").read_text())
    assert cfg2["trainer"] == "student"


def test_sft_jsonl_and_window_csvs(ctx, dataset, tmp_path):
    path = generate_config(ctx, dataset["manifest"], "external", tmp_path)
    recs = [json.loads(line) for line in (tmp_path / "sft.jsonl").read_text().splitlines()]
    assert len(recs) == dataset["stats"]["train"]["n"] == 4
    prompt = ctx.spec.vlm_prompt([NOTE])          # prompt notes frozen with the dataset
    for r in recs:
        user, assistant = r["messages"]
        assert (user["role"], assistant["role"]) == ("user", "assistant")
        assert user["content"] == "<video>" + prompt and NOTE in user["content"]
        assert len(r["videos"]) == 1 and r["videos"][0].endswith(".mp4")
    answers = {r["videos"][0].rsplit("/", 1)[1]: r["messages"][1]["content"] for r in recs}
    assert answers == {"00000.mp4": f"yes; {C}", "00001.mp4": "no; other", "00002.mp4": "no; applying_lather",
                       "00003.mp4": "no; other"}
    yes, activity, _ = ctx.spec.parse_vlm_answer(answers["00002.mp4"])   # answers parse like VLM output
    assert (yes, activity) == (False, "applying_lather")

    with open(tmp_path / "train_windows.csv") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == CSV_COLUMNS and len(rows) == 4
    assert rows[0]["label"] == C and rows[0]["target"] == "1" and float(rows[0]["weight"]) == 1.0
    with open(tmp_path / "test_windows.csv") as f:
        test_rows = list(csv.DictReader(f))
    assert [(r["window_id"], r["label"], r["source"]) for r in test_rows] == \
        [("0", "background", "gt"), ("1", C, "gt"), ("2", "background", "gt")]
    assert yaml.safe_load(path.read_text())["dataset"]["n_test"] == 3


def test_get_trainer():
    assert isinstance(get_trainer("student"), StudentTrainer) and get_trainer("student").name == "student"
    assert isinstance(get_trainer("external"), ExternalTrainer) and get_trainer("external").name == "external"
    with pytest.raises(KeyError, match="unknown trainer"):
        get_trainer("nope")


def test_training_model_choices_come_from_runtime(ctx, dataset, tmp_path):
    ctx.cfg["training"]["student"] = {"features": "clip-vit-l14", "C": 1.25}
    ctx.cfg["training"]["external"].update(base_model="my-pinned-model", base_model_path="/models/my-model",
                                           method="full")
    cfg = yaml.safe_load(generate_config(ctx, dataset["manifest"], "external", tmp_path).read_text())
    assert cfg["student"]["features"] == "clip-vit-l14" and cfg["student"]["C"] == 1.25
    assert cfg["student"]["pooling"] == "mean"
    assert cfg["external"]["base_model"] == "my-pinned-model"
    assert cfg["external"]["base_model_path"] == "/models/my-model" and cfg["external"]["method"] == "full"
