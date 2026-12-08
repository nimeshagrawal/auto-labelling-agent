"""VLM adapter with per-window prompts from the feedback memory: example keyframes before the clip, base prompt
for windows without examples (fake AsyncOpenAI)."""
from __future__ import annotations

import pytest

from autolabel.memory.prompt import CLIP_MARKER
from test_models_vlm import adapter, classify, content_of, fake_openai, make_clips, yes_no  # noqa: F401


def test_video_content_with_example_images(ctx, tmp_path, fake_openai):  # noqa: F811
    cd = make_clips(ctx.clips_dir("v1"), [0, 1])
    kf = tmp_path / "kf" / "000009.jpg"
    kf.parent.mkdir()
    kf.write_bytes(b"jpg")
    f = fake_openai(lambda kw: yes_no(0.2, "no; beard_trimmer; trimmer"))
    wp = {"prompt": "EXAMPLES\n\nBASE", "examples": ["m1:0"],
          "images": [{"path": str(kf), "marker": "Reference image 1 (example 1):"}]}
    resp = adapter(ctx, tmp_path).infer(classify(ctx, cd, [0, 1], window_prompts=[wp, None]))
    calls = sorted(f.calls, key=lambda c: [x for x in content_of(c) if x["type"] == "video_url"][0]["video_url"]["url"])
    c0, c1 = content_of(calls[0]), content_of(calls[1])
    assert c0 == [{"type": "text", "text": "Reference image 1 (example 1):"},
                  {"type": "image_url", "image_url": {"url": "file://" + str(kf.resolve())}},
                  {"type": "text", "text": CLIP_MARKER},
                  {"type": "video_url", "video_url": {"url": "file://" + str((cd / "00000.mp4").resolve())}},
                  {"type": "text", "text": "EXAMPLES\n\nBASE"}]
    assert [x["type"] for x in c1] == ["video_url", "text"] and c1[1]["text"] == ctx.vlm_prompt()
    assert all(c["extra_body"] == {"mm_processor_kwargs": {"fps": 4}} for c in f.calls)
    assert resp.artifacts["n_window_prompts"] == 1 and resp.results[0].label == "beard_trimmer"


def test_text_only_examples_keep_two_part_content(ctx, tmp_path, fake_openai):  # noqa: F811
    cd = make_clips(ctx.clips_dir("v1"), [0])
    f = fake_openai(lambda kw: yes_no(0.7, "yes; shaving_face; none"))
    adapter(ctx, tmp_path).infer(classify(ctx, cd, [0], window_prompts=[{"prompt": "P2", "images": []}]))
    assert [x["type"] for x in content_of(f.calls[0])] == ["video_url", "text"]
    assert content_of(f.calls[0])[1]["text"] == "P2"


def test_images_mode_examples_before_frames(ctx, tmp_path, fake_openai):  # noqa: F811
    from autolabel.models.contract import InferRequest

    fd = ctx.frames_dir("v1")
    fd.mkdir(parents=True)
    for k in range(1, 17):
        (fd / f"{k:06d}.jpg").write_bytes(b"jpg")
    f = fake_openai(lambda kw: yes_no(0.3, "no; manikin; none"))
    wp = {"prompt": "FEWSHOT", "images": [{"path": str(fd / "000001.jpg"), "marker": "M1"}]}
    req = InferRequest(task="classify_windows", video_id="v1", frames_dir=str(fd), fps=4, windows=[(0.0, 4.0)],
                       window_ids=[0], params={"prompt": "BASE", "vocab": ctx.vlm_vocab(), "mode": "images",
                                               "window_prompts": [wp]})
    adapter(ctx, tmp_path, n_frames=16).infer(req)
    c = content_of(f.calls[0])
    assert c[0] == {"type": "text", "text": "M1"} and c[2] == {"type": "text", "text": CLIP_MARKER}
    assert sum(x["type"] == "image_url" for x in c) == 17
    assert c[-1]["text"].endswith("\nFEWSHOT")


def test_example_image_outside_media_root_is_a_window_error(ctx, tmp_path, fake_openai):  # noqa: F811
    cd = make_clips(ctx.clips_dir("v1"), [0])
    fake_openai(lambda kw: yes_no(0.7, "yes"))
    wp = {"prompt": "P", "images": [{"path": "/etc/hostname", "marker": "M"}]}
    r = adapter(ctx, tmp_path).infer(classify(ctx, cd, [0], window_prompts=[wp])).results[0]
    assert r.score is None and r.text.startswith("ERR")


def test_window_prompts_length_must_match(ctx, tmp_path, fake_openai):  # noqa: F811
    cd = make_clips(ctx.clips_dir("v1"), [0, 1])
    fake_openai(lambda kw: yes_no(0.7, "yes"))
    with pytest.raises(ValueError, match="window_prompts"):
        adapter(ctx, tmp_path).infer(classify(ctx, cd, [0, 1], window_prompts=[None]))
