"""Box crop checker (autolabel/boxes/crop_checker.py): the question, logprob parsing, candidates, the keep rule,
thresholds at a target precision and the LoRA dataset."""
from __future__ import annotations

import json
import math

import pytest

from autolabel.boxes import crop_checker as cc

BMD = ["broom", "mop", "dustpan"]


def test_prompt_is_the_one_the_bmd_lora_learned():
    # the merged LoRA of 2026-11-12 was trained on exactly this text: changing it silently breaks that checker
    assert cc.prompt(BMD) == (
        "This image is a crop around one detected object (with a little context). Which object is in the centre of "
        "the crop?\nA) a broom\nB) a mop\nC) a dustpan\nD) none of these (something else, or only part of the scene)\n"
        "Answer with the letter only.")
    assert "B) a paper towel" in cc.prompt(["mop", "paper_towel"])
    with pytest.raises(ValueError):
        cc.prompt([f"c{i}" for i in range(10)])


def test_probs_renormalise_over_the_option_letters():
    lp = [(" B", math.log(0.6)), ("A)", math.log(0.2)), ("the", math.log(0.15)), ("E", math.log(0.05))]
    p = cc.probs(lp, BMD)
    assert p["mop"] == pytest.approx(0.75) and p["broom"] == pytest.approx(0.25)
    assert p["dustpan"] == 0 and p["none"] == 0   # E is not an option with 3 classes
    assert cc.probs([("yes", 0.0)], BMD) is None


def test_candidates_fuse_then_class_agnostic_nms_top_k():
    a = [{"label": "broom", "box": [0, 0, 10, 100], "score": 0.9}, {"label": "mop", "box": [1, 0, 11, 100], "score": 0.5}]
    b = [{"label": "broom", "box": [0, 1, 10, 101], "score": 0.7}, {"label": "dustpan", "box": [50, 50, 60, 60], "score": 0.06}]
    out = cc.candidates({"a": a, "b": b})
    assert [o["label"] for o in out] == ["broom"]   # mop box suppressed by the overlapping broom; dustpan 0.03 < 0.05
    assert out[0]["score"] == pytest.approx(0.8)
    many = {"a": [{"label": "mop", "box": [20 * i, 0, 20 * i + 10, 10], "score": 0.5 + i / 100} for i in range(10)]}
    assert len(cc.candidates(many, top_k=6)) == 6


def test_keep_boxes_scores_det_times_p_and_flags_the_uncertain_band():
    thr = {"broom": 0.2, "mop": 0.2, "dustpan": 0.2}
    rows = [{"crop": "a.jpg", "box": [0, 0, 1, 1], "score": 0.5}]
    kept, unsure, top = cc.keep_boxes(rows, {"a.jpg": {"broom": 0.8, "mop": 0.1, "dustpan": 0.0, "none": 0.1}}, BMD, thr)
    assert [b["label"] for b in kept] == ["broom"] and not unsure and top == pytest.approx(0.4)
    _, unsure, _ = cc.keep_boxes(rows, {"a.jpg": {"broom": 0.8, "mop": 0.3, "dustpan": 0.0, "none": 0.0}}, BMD, thr)
    assert unsure   # mop 0.15 is in [0.1, 0.2)
    kept, _, _ = cc.keep_boxes(rows, {}, BMD, thr)
    assert kept == []   # unchecked crops never become labels


def test_threshold_at_precision_is_the_lowest_threshold_that_holds():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5]
    tp = [True, True, False, True, False]
    assert cc.threshold_at_precision(scores, tp, 4, 0.75) == (0.6, 0.75)   # 3 of 4 at 0.6
    assert cc.threshold_at_precision(scores, tp, 4, 1.0) == (0.8, 0.5)
    assert cc.threshold_at_precision([0.5], [False], 1, 0.5) is None


def test_lora_dataset_keeps_every_positive_and_caps_negatives(tmp_path):
    rows = [{"crop": f"p{i}.jpg", "gt": "mop"} for i in range(4)] + [{"crop": f"n{i}.jpg", "gt": "none"} for i in range(50)]
    counts = cc.lora_dataset(tmp_path, rows, BMD, "/models/qwen3vl", neg_x=3)
    assert counts == {"broom": 0, "mop": 4, "dustpan": 0, "none": 12}
    lines = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert len(lines) == 16 and {x["conversations"][1]["value"] for x in lines} == {"B", "D"}
    assert lines[0]["conversations"][0]["value"] == "<image>" + cc.prompt(BMD)
    assert "flash_attn: sdpa" in (tmp_path / "train.yaml").read_text()
    assert f"export_dir: {tmp_path / 'merged'}" in (tmp_path / "export.yaml").read_text()
    assert json.loads((tmp_path / "dataset_info.json").read_text())["crop_checker"]["formatting"] == "sharegpt"


def test_yes_prob_and_image_threshold():
    assert cc.yes_prob([(" Yes", math.log(0.6)), ("no", math.log(0.2)), ("maybe", math.log(0.2))]) == pytest.approx(0.75)
    assert cc.yes_prob([("ok", 0.0)]) is None
    scores = {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6}
    pos = {"a": True, "b": True, "c": False, "d": True}
    assert cc.image_threshold(scores, pos, 0.75) == (0.6, 1.0)        # 3 of 4 at 0.6
    assert cc.image_threshold(scores, pos, 1.0) == (0.8, 2 / 3)
