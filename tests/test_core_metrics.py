"""Window and segment metrics (unsure / uncovered windows never count) and Platt calibration."""
from __future__ import annotations

import numpy as np
import pytest

from autolabel.eval.metrics import apply_platt, fit_platt, segment_metrics, window_metrics

P, N = "shaving_face", "background"


def test_known_auc_ap_f1():
    m = window_metrics([P, N, P, N], [0.9, 0.8, 0.3, 0.1], P, thr=0.5)
    assert (m["n"], m["pos"]) == (4, 2)
    assert m["auc"] == pytest.approx(0.75)                  # 3 of the 4 positive/negative pairs ranked right
    assert m["ap"] == pytest.approx((1 + 2 / 3) / 2)        # precision 1 at the first hit, 2/3 at the second
    assert (m["precision"], m["recall"], m["f1"]) == pytest.approx((0.5, 0.5, 0.5))
    assert m["best_f1"] == pytest.approx(0.8) and m["best_thr"] == pytest.approx(0.3)


def test_perfect_and_inverted_ranking():
    m = window_metrics([P, N, P, N], [0.9, 0.2, 0.8, 0.1], P)
    assert (m["auc"], m["ap"], m["f1"]) == pytest.approx((1.0, 1.0, 1.0))
    assert window_metrics([P, N], [0.1, 0.9], P)["auc"] == 0.0


def test_unsure_unlabelled_and_unscored_windows_are_excluded():
    base = window_metrics([P, N, P, N], [0.9, 0.8, 0.3, 0.1], P)
    m = window_metrics([P, "unsure", N, None, P, N, P], [0.9, 0.99, 0.8, 0.99, 0.3, 0.1, None], P)
    assert (m["n"], m["pos"]) == (4, 2)
    for k in ("auc", "ap", "precision", "recall", "f1"):
        assert m[k] == pytest.approx(base[k])
    assert "unsure" not in m["fp_rate_by_class"]


def test_fp_rate_by_class():
    labels = [P, P, "applying_lather", "applying_lather", "manikin", N, N]
    m = window_metrics(labels, [0.9, 0.8, 0.7, 0.2, 0.6, 0.1, 0.1], P)
    assert m["fp_rate_by_class"] == {"applying_lather": 0.5, "manikin": 1.0, N: 0.0}


def test_single_class_and_empty_inputs():
    m = window_metrics([N, N], [0.2, 0.9], P)
    assert m["pos"] == 0 and "auc" not in m and "ap" not in m and m["precision"] == 0.0
    assert window_metrics([], [], P) == {"n": 0, "pos": 0}
    assert window_metrics(["unsure"], [0.5], P) == {"n": 0, "pos": 0}


def test_weights_reach_ranking_metrics():
    # dropping the easy negative (weight 0) leaves one right and one wrong pair
    assert window_metrics([P, N, P, N], [0.9, 0.8, 0.3, 0.1], P, weights=[1, 1, 1, 0])["auc"] == pytest.approx(0.5)


def test_weights_reach_threshold_metrics():
    m = window_metrics([P, N, N], [0.9, 0.8, 0.1], P, thr=0.5, weights=[1.0, 9.0, 1.0])
    assert m["precision"] == pytest.approx(0.1)            # weighted: 1 TP against 9 FP


def test_segment_metrics_iou_matching():
    gt = {"v": [P, P, N, N, P, P, P, P]}                    # GT segments [0, 8) and [16, 32)
    sc = {"v": [0.9, 0.9, 0.0, 0.0, 0.9, 0.9, 0.0, 0.0]}    # predicted [0, 8) (IoU 1) and [16, 24) (IoU 0.5)
    m = segment_metrics(gt, sc, P, 4.0, thr=0.5, iou=0.5)
    assert (m["n_gt_segments"], m["n_pred_segments"], m["seg_f1"]) == (2, 2, pytest.approx(1.0))
    m = segment_metrics(gt, sc, P, 4.0, thr=0.5, iou=0.6)
    assert (m["seg_precision"], m["seg_recall"], m["seg_f1"]) == pytest.approx((0.5, 0.5, 0.5))


def test_segment_metrics_one_prediction_matches_at_most_one_gt():
    m = segment_metrics({"v": [P, N, P]}, {"v": [0.9, 0.9, 0.9]}, P, 4.0, iou=0.3)   # IoU 1/3 with each GT
    assert (m["n_gt_segments"], m["n_pred_segments"], m["seg_precision"], m["seg_recall"]) == (2, 1, 1.0, 0.5)


def test_segment_metrics_uncovered_windows_split_gt_and_unscored_videos_are_skipped():
    m = segment_metrics({"v": [P, None, P], "w": [P]}, {"v": [0.9, 0.0, 0.9]}, P, 4.0)
    assert (m["n_gt_segments"], m["n_pred_segments"], m["seg_f1"]) == (2, 2, pytest.approx(1.0))


def test_segment_metrics_ignores_predictions_on_unsure_windows():
    m = segment_metrics({"v": [N, "unsure", "unsure", N]}, {"v": [0.0, 0.9, 0.9, 0.0]}, P, 4.0)
    assert m["n_pred_segments"] == 0


def test_platt_calibration_is_monotone_and_recovers_the_link():
    rng = np.random.default_rng(0)
    s = rng.normal(size=4000)
    y = rng.random(4000) < 1 / (1 + np.exp(-(2.0 * s - 0.5)))
    cal = fit_platt(s.tolist(), y.tolist())
    assert cal["a"] == pytest.approx(2.0, abs=0.25) and cal["b"] == pytest.approx(-0.5, abs=0.25)
    p = [apply_platt(float(x), cal) for x in np.linspace(-3, 3, 25)]
    assert all(b > a for a, b in zip(p, p[1:])) and all(0 < x < 1 for x in p)


def test_platt_never_reverses_order_on_vlm_like_scores():
    rng = np.random.default_rng(1)
    y = rng.random(500) < 0.3
    s = np.clip(np.where(y, rng.normal(0.8, 0.15, 500), rng.normal(0.25, 0.2, 500)), 0, 1)
    cal = fit_platt(s.tolist(), y.tolist())
    assert cal["a"] > 0
    assert apply_platt(0.2, cal) < apply_platt(0.5, cal) < apply_platt(0.9, cal)


def test_apply_platt_without_calibration():
    assert apply_platt(0.3, None) == 0.3 and apply_platt(None, {"a": 1.0, "b": 0.0}) is None
    assert apply_platt(2.0, None) == pytest.approx(1 / (1 + np.exp(-2.0)))   # a raw logit becomes a probability


def test_fit_platt_single_class_fallback_is_a_noop():
    cal = fit_platt([0.05, 0.2, 0.4], [False, False, False])
    assert apply_platt(0.05, cal) == pytest.approx(0.05)    # today: 0.51, so every window crosses thr 0.5
    assert fit_platt([0.05, 0.2, 0.4], [True, True, True], x="logit") is None


def vlm_like(seed: int = 3, n: int = 2000):
    """VLM p_yes: saturated near 0/1, some hard 0/1 (no logprobs), and look-alike negatives near 1."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.25
    look = ~y & (rng.random(n) < 0.12)                       # manikin / lather / trimmer windows the VLM says yes to
    p = np.where(y, 1 - rng.beta(0.4, 8, n), rng.beta(0.4, 8, n))
    p = np.where(look, 1 - rng.beta(0.6, 6, n), p)
    p[:20] = np.where(y[:20], 1.0, 0.0)                      # text-only fallback answers
    return p, y


def test_vlm_probabilities_calibrate_in_logit_space_and_reach_the_qc_band():
    p, y = vlm_like()
    cal = fit_platt(p.tolist(), y.tolist())
    assert cal["x"] == "logit" and cal["eps"] == pytest.approx(1e-4) and cal["a"] > 0
    grid = np.linspace(0, 1, 201)
    c = [apply_platt(float(x), cal) for x in grid]
    assert all(b >= a for a, b in zip(c, c[1:])) and all(0 < x < 1 for x in c)   # monotone, finite at 0 and 1
    assert max(apply_platt(float(x), cal) for x in p) > 0.95                        # a QC high of 0.9 is reachable
    assert min(apply_platt(float(x), cal) for x in p) < 0.05

    # the bug this replaces: on raw p the fit is bounded to [sigmoid(b), sigmoid(a + b)]
    raw = fit_platt(p.tolist(), y.tolist(), x="raw")
    assert raw["x"] == "raw"
    top = 1 / (1 + np.exp(-(raw["a"] + raw["b"])))
    assert apply_platt(1.0, raw) == pytest.approx(top) and top < 0.9
    # the shaving_face bake-off's real fit, stored without "x": tops out at 0.869
    assert apply_platt(1.0, {"a": 5.737, "b": -3.840}) == pytest.approx(0.8696, abs=1e-3)


def test_zero_shot_logits_stay_in_raw_space():
    rng = np.random.default_rng(4)
    s = rng.normal(-4.0, 2.0, 1000)                          # SigLIP-style logits: mostly negative
    y = rng.random(1000) < 1 / (1 + np.exp(-(1.5 * s + 4.0)))
    cal = fit_platt(s.tolist(), y.tolist())
    assert cal["x"] == "raw" and cal["a"] == pytest.approx(1.5, abs=0.3)
    assert apply_platt(-4.0, cal) == pytest.approx(1 / (1 + np.exp(-(cal["a"] * -4.0 + cal["b"]))))
    assert fit_platt([0.1, 1.5, 0.2, 2.0], [False, True, False, True])["x"] == "raw"   # one value outside [0, 1]


def test_old_calibration_dicts_apply_as_raw_and_logit_input_is_clipped():
    old = {"a": 2.0, "b": -1.0}
    assert apply_platt(0.7, old) == pytest.approx(1 / (1 + np.exp(-(2.0 * 0.7 - 1.0))))
    assert apply_platt(0.7, {**old, "x": None}) == apply_platt(0.7, {**old, "x": "raw"}) == apply_platt(0.7, old)
    lg = {"a": 1.0, "b": 0.0, "x": "logit", "eps": 1e-4}
    assert apply_platt(0.7, lg) == pytest.approx(0.7)       # a=1, b=0 in logit space is the identity
    assert apply_platt(1.0, lg) == pytest.approx(1 - 1e-4) and apply_platt(0.0, lg) == pytest.approx(1e-4)
    assert apply_platt(None, lg) is None
    with pytest.raises(ValueError, match="transform"):
        apply_platt(0.5, {"a": 1.0, "b": 0.0, "x": "probit"})


def test_apply_platt_does_not_overflow():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert apply_platt(-50.0, {"a": 1e3, "b": 0.0, "x": "raw"}) == 0.0
        assert apply_platt(50.0, {"a": 1e3, "b": 0.0}) == 1.0
        assert apply_platt(-800.0, None) == pytest.approx(0.0)
