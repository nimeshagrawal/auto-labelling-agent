"""Prompt budget: base prompt + examples never exceed the model's context length; lowest-similarity examples are
dropped first; keyframes only when the model takes images and the budget allows; registry context params."""
from __future__ import annotations

import random

import pytest

from autolabel.memory.prompt import (CLIP_MARKER, IMAGE_MARKER, Budget, Example, budget_for, build_prompt,
                                     estimate_tokens)

HEADER = "Reviewed examples:"


def exs(n, keyframe=None, length=120):
    return [Example(id=f"v{i}:0", text=f"example {i} " + "x" * length, sim=1.0 - 0.01 * i, keyframe=keyframe)
            for i in range(n)]


def budget(max_len=12288, media=2000, out=24, margin=256, img=256, max_images=16):
    return Budget(max_model_len=max_len, media_tokens=media, output_tokens=out, margin=margin, image_tokens=img,
                  max_images=max_images)


def test_estimate_tokens():
    assert estimate_tokens("") == 0 and estimate_tokens("abc") == 1 and estimate_tokens("a" * 35) == 10


def test_all_examples_fit_and_text_layout(ctx):
    base = ctx.vlm_prompt()
    wp = build_prompt(base, exs(3), budget(), header=HEADER)
    assert wp.example_ids == ["v0:0", "v1:0", "v2:0"] and wp.images == [] and not wp.over_budget
    assert wp.text.startswith(HEADER + "\n1. example 0") and wp.text.endswith("\n\n" + base)
    assert wp.tokens == 2000 + 24 + 256 + estimate_tokens(wp.text) and wp.hash and len(wp.hash) == 16
    assert wp.request() == {"prompt": wp.text, "images": [], "examples": wp.example_ids}


def test_drops_lowest_similarity_first():
    base = "BASE " * 40
    ex = exs(10, length=700)                 # ~200 tokens each
    random.Random(0).shuffle(ex)
    b = budget(max_len=2000 + 24 + 256 + estimate_tokens(base) + 700)
    wp = build_prompt(base, ex, b, header=HEADER)
    assert 0 < len(wp.example_ids) < 10
    assert wp.example_ids == [f"v{i}:0" for i in range(len(wp.example_ids))]   # the most similar ones survive
    assert wp.tokens <= b.max_model_len


def test_no_room_keeps_base_prompt_only():
    base = "BASE " * 40
    wp = build_prompt(base, exs(3), budget(max_len=2000 + 24 + 256 + estimate_tokens(base) + 5), header=HEADER)
    assert wp.text == base and wp.example_ids == [] and wp.hash is None and not wp.over_budget
    wp = build_prompt(base, exs(3), budget(max_len=100), header=HEADER)
    assert wp.text == base and wp.over_budget


@pytest.mark.parametrize("seed", range(40))
def test_budget_never_exceeded(tmp_path, seed):
    rng = random.Random(seed)
    kf = tmp_path / "kf.jpg"
    kf.write_bytes(b"jpg")
    base = "Q " * rng.randint(10, 400)
    ex = [Example(id=f"v{i}:{i}", text="w " * rng.randint(5, 300), sim=rng.random(),
                  keyframe=str(kf) if rng.random() < 0.7 else None) for i in range(rng.randint(0, 20))]
    b = budget(max_len=rng.choice([4096, 8192, 12288, 16384]), media=rng.choice([0, 2000, 4096]),
               out=rng.choice([24, 64]), margin=rng.choice([0, 256]), img=rng.choice([256, 1024]),
               max_images=rng.randint(0, 16))
    wp = build_prompt(base, ex, b, header=HEADER, max_example_images=rng.randint(0, 6))
    full = (b.media_tokens + b.output_tokens + b.margin + estimate_tokens(wp.text)
            + sum(b.image_tokens + estimate_tokens(i["marker"]) for i in wp.images)
            + (estimate_tokens(CLIP_MARKER) if wp.images else 0))
    assert full == wp.tokens
    if wp.example_ids:
        assert wp.tokens <= b.max_model_len
    assert len(wp.images) <= b.max_images and len(wp.images) <= len(wp.example_ids)
    kept = [e.sim for e in ex if e.id in wp.example_ids]
    dropped = [e.sim for e in ex if e.id not in wp.example_ids]
    assert not kept or not dropped or min(kept) >= max(dropped)


def test_images_only_when_allowed(tmp_path):
    kf = tmp_path / "kf.jpg"
    kf.write_bytes(b"jpg")
    ex = exs(3, keyframe=str(kf))
    assert build_prompt("B", ex, budget(), header=HEADER).images == []                       # text by default
    wp = build_prompt("B", ex, budget(), header=HEADER, max_example_images=2)
    assert [i["path"] for i in wp.images] == [str(kf)] * 2
    assert wp.images[0]["marker"] == IMAGE_MARKER.format(j=1, n=1)
    assert "1. example 0" in wp.text and wp.text.split("\n")[1].endswith("(reference image 1)")
    assert "(reference image" not in wp.text.split("\n")[3]
    assert build_prompt("B", ex, budget(max_images=0), header=HEADER, max_example_images=2).images == []
    tight = budget(max_len=2000 + 24 + 256 + estimate_tokens(build_prompt("B", ex, budget(), header=HEADER).text) + 50)
    assert build_prompt("B", ex, tight, header=HEADER, max_example_images=2).images == []   # no room for 256
    missing = [Example(id="m", text="t", sim=1.0, keyframe=str(tmp_path / "gone.jpg"))]
    assert build_prompt("B", missing, budget(), header=HEADER, max_example_images=2).images == []
    assert wp.hash != build_prompt("B", ex, budget(), header=HEADER).hash


def test_budget_from_registry(ctx):
    q = budget_for(ctx.registry["qwen3vl-8b"], {}, ctx.window_s, ctx.fps)
    assert (q.max_model_len, q.media_tokens, q.output_tokens, q.max_images) == (12288, 2000, 24, 16)
    iv = budget_for(ctx.registry["internvl3.5-8b"], {}, ctx.window_s, ctx.fps)
    assert iv.max_model_len == 16384 and iv.media_tokens == 16 * 256 and iv.max_images == 0
    q25 = budget_for(ctx.registry["qwen2.5vl-7b"], {"max_tokens": 64})
    assert q25.max_images == 0 and q25.output_tokens == 64 and q25.text_tokens == 16384 - 2000 - 64 - 256


def test_spec_example_line(ctx):
    s = ctx.spec
    line = s.example_line("beard_trimmer", True, "shaving_face")
    assert line == ("A similar clip was reviewed: model answered yes/shaving_face, reviewer said beard_trimmer "
                    "(trimming a beard with a guarded trimmer); correct answer: no; beard_trimmer.")
    assert "answered no/other" in s.example_line("shaving_face", False, None)
    assert "correct answer: yes; shaving_face" in s.example_line("shaving_face", False, None)
    assert "gave no answer" in s.example_line("background", None, None)
    assert "correct answer: no; other" in s.example_line("background", None, None)
