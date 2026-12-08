"""Segments <-> fixed windows: the conversions every temporal label in the engine goes through."""
from __future__ import annotations

import random

import pytest

from autolabel.schema import (BACKGROUND, n_windows_from_frames, scores_to_segments, segments_to_window_labels,
                              window_grid, window_index, window_labels_to_segments)

W = 4.0


def seg(t0, t1, label):
    return {"t0": t0, "t1": t1, "label": label}


def test_window_grid_and_index():
    assert window_grid(3, W) == [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0)]
    assert window_grid(2, 2.5) == [(0.0, 2.5), (2.5, 5.0)]
    assert [window_index(t, W) for t in (0.0, 3.999, 4.0, 7.9999999999)] == [0, 0, 1, 2]


def test_n_windows_from_frames_drops_the_partial_window():
    assert n_windows_from_frames(599, 4, 4.0) == 37      # 149.75 s of 4 fps frames -> 37 full windows
    assert (n_windows_from_frames(15, 4, 4.0), n_windows_from_frames(16, 4, 4.0)) == (0, 1)


def test_window_labels_segments_round_trip():
    labels = [BACKGROUND, "s", "s", "lather", "s", "unsure", "unsure", BACKGROUND]
    segs = window_labels_to_segments(labels, W)
    assert segs == [seg(4.0, 12.0, "s"), seg(12.0, 16.0, "lather"), seg(16.0, 20.0, "s"), seg(20.0, 28.0, "unsure")]
    assert segments_to_window_labels(segs, len(labels), W) == labels


def test_round_trip_random_label_sequences():
    rng = random.Random(0)
    for _ in range(200):
        labels = [rng.choice([BACKGROUND, "a", "b", "unsure"]) for _ in range(rng.randint(0, 40))]
        assert segments_to_window_labels(window_labels_to_segments(labels, W), len(labels), W) == labels


@pytest.mark.parametrize("t0, t1, want", [
    (0.0, 2.0, "x"),          # exactly half the window -> labelled
    (0.0, 1.9, BACKGROUND),   # less than half -> default
    (2.0, 4.0, "x"),
    (2.1, 4.0, BACKGROUND),
    (1.0, 3.0, "x"),          # half, in the middle of the window
    (-1.0, 2.0, "x"),         # clipped at the start of the video
])
def test_half_window_rule(t0, t1, want):
    assert segments_to_window_labels([seg(t0, t1, "x")], 1, W) == [want]


def test_spanning_segments_majority_and_grid_bounds():
    assert segments_to_window_labels([seg(2.0, 10.0, "x")], 4, W) == ["x", "x", "x", BACKGROUND]   # 2, 4, 2, 0 s
    assert segments_to_window_labels([seg(0.0, 1.5, "a"), seg(1.5, 4.0, "b")], 1, W) == ["b"]      # b covers more
    assert segments_to_window_labels([seg(8.0, 20.0, "x")], 2, W) == [BACKGROUND, BACKGROUND]      # beyond the grid
    assert segments_to_window_labels([], 2, W, default="") == ["", ""]


def test_window_labels_to_segments_skip():
    labels = ["a", "", "a", "a"]
    assert window_labels_to_segments(labels, W, skip=("",)) == [seg(0.0, 4.0, "a"), seg(8.0, 16.0, "a")]
    assert window_labels_to_segments([BACKGROUND] * 3, W) == []


def test_scores_to_segments():
    sc = [0.1, 0.9, 0.8, 0.2, 0.7, 0.1]
    assert scores_to_segments(sc, W, thr=0.5, label="s") == [seg(4.0, 12.0, "s"), seg(16.0, 20.0, "s")]
    assert scores_to_segments(sc, W, thr=0.5, min_windows=2, label="s") == [seg(4.0, 12.0, "s")]
    assert scores_to_segments(sc, W, thr=0.95) == []


def test_fragmented_same_label_segments_count_together():
    # 3 s of a 4 s window carry label x, split in two pieces of 1.5 s (each below the half-window rule alone)
    assert segments_to_window_labels([seg(0.0, 1.5, "x"), seg(1.5, 3.0, "x")], 1, W) == ["x"]
