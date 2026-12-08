"""Box geometry (IoU, NMS, RLE) and box metrics (AP50, mean IoU, best-F1 threshold, mask AP) on synthetic boxes."""
from __future__ import annotations

import numpy as np
import pytest

from autolabel.boxes.geometry import (iou, iou_matrix, mask_iou, mask_polygons, nms, rle_area, rle_box, rle_decode,
                                      rle_encode)
from autolabel.boxes.metrics import average_precision, best_f1_threshold, evaluate, primary


def test_iou_and_matrix():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    m = iou_matrix([[0, 0, 10, 10], [5, 0, 15, 10]], [[0, 0, 10, 10]])
    assert m.shape == (2, 1) and m[1, 0] == pytest.approx(1 / 3)


def test_nms_is_class_aware():
    boxes = [[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]]
    assert nms(boxes, [0.9, 0.8, 0.7], 0.5) == [0]
    assert nms(boxes, [0.9, 0.8, 0.7], 0.5, labels=["a", "a", "b"]) == [0, 2]


def test_rle_roundtrip_is_coco_column_major():
    m = np.zeros((4, 5), bool)
    m[1:3, 2:4] = True
    r = rle_encode(m)
    assert r["size"] == [4, 5] and sum(r["counts"]) == 20 and r["counts"][0] == 9   # 2 columns of 4 zeros + 1
    assert (rle_decode(r) == m).all()
    assert rle_area(r) == 4 and rle_box(r) == [2.0, 1.0, 4.0, 3.0]
    full = np.ones((2, 2), bool)
    assert rle_encode(full)["counts"][0] == 0 and (rle_decode(rle_encode(full)) == full).all()
    assert rle_box(rle_encode(np.zeros((3, 3), bool))) is None
    assert mask_iou(r, r) == 1.0
    big = np.zeros((20, 20), bool)
    big[5:15, 4:12] = True
    poly = mask_polygons(big)   # cv2 is on the host
    assert len(poly) == 1 and len(poly[0]) >= 8


def test_average_precision_and_threshold():
    assert average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0)
    assert average_precision([0.9, 0.8], [False, True], 2) == pytest.approx(0.25)
    assert average_precision([], [], 3) == 0.0 and average_precision([0.5], [True], 0) is None
    thr, f1 = best_f1_threshold([0.9, 0.6, 0.3], [True, True, False], 2)
    assert thr == 0.6 and f1 == pytest.approx(1.0)


def _gt():
    return {("v", 0): [{"box": [10, 10, 30, 30], "label": "razor"}],
            ("v", 4): [{"box": [10, 10, 30, 30], "label": "razor"}],
            ("v", 8): []}


def test_evaluate_perfect_and_fp_and_miss():
    gt = _gt()
    perfect = {("v", 0): [{"box": [10, 10, 30, 30], "score": 0.9, "label": "razor"}],
               ("v", 4): [{"box": [11, 10, 30, 30], "score": 0.8, "label": "razor"}],
               ("v", 8): [{"box": [40, 40, 50, 50], "score": 0.2, "label": "razor"}]}
    m = evaluate(perfect, gt)
    assert m["ap50"] == pytest.approx(1.0) and m["n_gt"] == 2 and m["n_pred"] == 3
    assert m["score_thr"] == 0.8 and m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["mean_iou"] == pytest.approx((1 + 19 / 20) / 2)
    assert m["frame_ap"] == pytest.approx(1.0) and m["missing_frames"] == 0
    assert primary(m) == m["ap50"]
    # the FP outranks a TP; one frame missing entirely
    worse = {("v", 0): [{"box": [10, 10, 30, 30], "score": 0.5, "label": "razor"}],
             ("v", 8): [{"box": [40, 40, 50, 50], "score": 0.9, "label": "razor"}]}
    w = evaluate(worse, gt)
    assert w["missing_frames"] == 1 and w["ap50"] == pytest.approx(0.25) and w["recall_any"] == 0.5
    # fixed operating threshold
    assert evaluate(perfect, gt, score_thr=0.1)["precision"] == pytest.approx(2 / 3)


def test_evaluate_class_aware_and_rescaled_gt():
    gt = {("v", 0): [{"box": [20, 20, 60, 60], "label": "razor", "W": 128, "H": 96}]}
    pred = {("v", 0): [{"box": [10, 10, 30, 30], "score": 0.9, "label": "razor", "W": 64, "H": 48}]}
    assert evaluate(pred, gt)["ap50"] == pytest.approx(1.0)          # GT drawn at 2x resolution
    other = {("v", 0): [{"box": [10, 10, 30, 30], "score": 0.9, "label": "hand", "W": 64, "H": 48}]}
    assert evaluate(other, gt)["ap50"] == 0.0
    assert evaluate(other, gt, class_aware=False)["ap50"] == pytest.approx(1.0)


def test_mask_metrics():
    m = np.zeros((20, 20), bool)
    m[2:10, 2:10] = True
    half = np.zeros((20, 20), bool)
    half[2:10, 2:5] = True
    gt = {("v", 0): [{"box": [2, 2, 10, 10], "label": "razor", "mask": rle_encode(m)}]}
    good = {("v", 0): [{"box": [2, 2, 10, 10], "score": 0.9, "label": "razor", "mask": rle_encode(m)}]}
    bad = {("v", 0): [{"box": [2, 2, 10, 10], "score": 0.9, "label": "razor", "mask": rle_encode(half)}]}
    assert evaluate(good, gt, use_masks=True)["mask_ap50"] == pytest.approx(1.0)
    r = evaluate(bad, gt, use_masks=True)
    assert r["mask_ap50"] == 0.0 and r["mask_mean_best_iou"] == pytest.approx(0.375)
    assert primary({**r, "ap50": 1.0}, "mask") == 0.0
