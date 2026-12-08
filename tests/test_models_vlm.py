"""VLM adapter: answer parsing, p(yes) from logprobs, clip/fallback selection, fps forwarding (fake AsyncOpenAI)."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from autolabel.models.adapters import vlm
from autolabel.models.contract import InferRequest
from autolabel.models.registry import ModelEntry


# ---- fakes ----------------------------------------------------------------------------------------------
def tok(token: str, top: list[tuple[str, float]]):
    """One generated token with its top logprobs given as (token, probability)."""
    return SimpleNamespace(token=token, logprob=math.log(top[0][1]),
                           top_logprobs=[SimpleNamespace(token=t, logprob=math.log(p)) for t, p in top])


def completion(text: str, tokens=None, prompt_tokens: int = 1836, completion_tokens: int = 9):
    lp = SimpleNamespace(content=tokens) if tokens is not None else None
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), logprobs=lp)],
                           usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens))


def yes_no(p_yes: float, text: str):
    return completion(text, [tok("Yes" if p_yes >= 0.5 else "No", [("Yes", p_yes), ("No", 1 - p_yes)]),
                             tok(";", [(";", 1.0)])])


class FakeOpenAI:
    """Replaces vlm.AsyncOpenAI: records constructor kwargs and every create() call."""

    def __init__(self, responder, delay: float = 0.0):
        self.responder, self.delay = responder, delay
        self.calls, self.init_kw, self.closed = [], None, 0
        self.inflight = self.max_inflight = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def __call__(self, **kw):
        self.init_kw = kw
        return self

    async def _create(self, **kw):
        self.calls.append(kw)
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            r = self.responder(kw)
        finally:
            self.inflight -= 1
        if isinstance(r, BaseException):
            raise r
        return r

    async def close(self):
        self.closed += 1


@pytest.fixture
def fake_openai(monkeypatch):
    def install(responder, delay: float = 0.0) -> FakeOpenAI:
        f = FakeOpenAI(responder, delay)
        monkeypatch.setattr(vlm, "AsyncOpenAI", f)
        return f
    return install


def entry(root, **params) -> ModelEntry:
    p = {"served_name": "qwen3vl", "mode": "video", "fps": 4, "concurrency": 4, "max_tokens": 24,
         "media_root": str(root), "retry_wait_s": 0}
    p.update(params)
    return ModelEntry(id="qwen3vl-8b", kind="openai_vlm", adapter="vlm", version="test",
                      tasks=["classify_windows", "text_yesno", "chat_json"], roles=["classifier", "llm"],
                      label_types=["temporal_segment"], endpoint="http://localhost:8021/v1", params=p)


def adapter(ctx, tmp_path, **params) -> vlm.VLMAdapter:
    return vlm.VLMAdapter(entry(tmp_path, **params), ctx.cfg, ctx.paths, ctx.registry)


def make_clips(d, ids, empty=()):
    d.mkdir(parents=True, exist_ok=True)
    for i in ids:
        (d / f"{i:05d}.mp4").write_bytes(b"" if i in empty else b"\x00mp4")
    return d


def content_of(call) -> list:
    return call["messages"][0]["content"]


def url_of(call) -> str:
    item = content_of(call)[0]
    return item["video_url"]["url"] if item["type"] == "video_url" else item["image_url"]["url"]


def classify(ctx, clips_dir, ids, **params):
    return InferRequest(task="classify_windows", video_id="v1", clips_dir=str(clips_dir) if clips_dir else None,
                        fps=4, windows=[(4.0 * i, 4.0 * i + 4) for i in ids], window_ids=list(ids),
                        params={"prompt": ctx.vlm_prompt(), "vocab": ctx.vlm_vocab(), **params})


# ---- parsing ---------------------------------------------------------------------------------------------
ANSWERS = ["yes; shaving_face; straight_razor", "Yes; shaving face; straight razor.", "no; applying_lather; none",
           "No; beard_trimmer; trimmer", "no; talking; none", "yes", "maybe; shaving_face; electric shaver",
           "yes;\nshaving_face\nsafety_razor", "", "no; holding razor; cartridge razor",
           "yes; the person is shaving_face; an electric_shaver", "no; manikin; unknown tool"]


@pytest.mark.parametrize("text", ANSWERS)
def test_parse_answer_matches_concept_spec(ctx, text):
    assert vlm.parse_answer(text, ctx.vlm_vocab()) == ctx.spec.parse_vlm_answer(text)


@pytest.mark.parametrize("text,yes", [("Not sure; other; none", None), ("nope; other", None), ("No, other", False),
                                      ("yes!; shaving_face", True), ("yesterday; other", None)])
def test_yes_no_must_be_a_whole_word(ctx, text, yes):
    assert vlm.parse_answer(text, ctx.vlm_vocab())[0] is yes


def test_parse_answer_examples(ctx):
    v = ctx.vlm_vocab()
    assert vlm.parse_answer("Yes; shaving face; straight razor.", v) == (True, "shaving_face",
                                                                         {"tool": "straight_razor"})
    assert vlm.parse_answer("no; talking; none", v) == (False, "other", {"tool": "none"})
    assert vlm.parse_answer("no", None) == (False, None, {})
    no_attr = {**v, "attribute": None, "attribute_values": []}
    assert vlm.parse_answer("yes; shaving_face; straight_razor", no_attr) == (True, "shaving_face", {})


def test_p_yes_from_logprobs():
    assert vlm.p_yes_from_logprobs([tok(" Yes", [(" Yes", 0.9), ("No", 0.1)])]) == pytest.approx(0.9)
    # case/space variants of yes and no are summed
    assert vlm.p_yes_from_logprobs([tok("Yes", [("Yes", 0.6), ("yes", 0.2), (" NO", 0.1), ("Maybe", 0.1)])]) \
        == pytest.approx(0.8 / 0.9)
    # first token puts only 3% on yes/no: skipped, the next token decides
    toks = [tok("Sure", [("Sure", 0.97), ("yes", 0.02), ("no", 0.01)]), tok(" no", [(" no", 0.7), (" yes", 0.3)])]
    assert vlm.p_yes_from_logprobs(toks) == pytest.approx(0.3)
    assert vlm.p_yes_from_logprobs([tok("The", [("The", 1.0)])]) is None
    assert vlm.p_yes_from_logprobs(None) is None and vlm.p_yes_from_logprobs([]) is None
    as_dicts = [{"token": "no", "top_logprobs": [{"token": "no", "logprob": math.log(0.75)},
                                                 {"token": "yes", "logprob": math.log(0.25)}]}]
    assert vlm.p_yes_from_logprobs(as_dicts) == pytest.approx(0.25)


def test_extract_json():
    raw = 'Here:\n```json\n{"concept": "x", "nested": {"a": "}{"}, "list": [1, 2]}\n```\nand {not json}'
    assert vlm.extract_json(raw) == {"concept": "x", "nested": {"a": "}{"}, "list": [1, 2]}
    assert vlm.extract_json('{"a": 1} then {"b": 2}') == {"a": 1}
    assert vlm.extract_json('{broken {"b": "x\\"}"}') == {"b": 'x"}'}
    assert vlm.extract_json("no json here") is None and vlm.extract_json("") is None


def test_subsample():
    xs = list(range(16))
    assert vlm.subsample(xs, 16) == xs and vlm.subsample(xs[:5], 16) == xs[:5]
    s = vlm.subsample(xs, 8)
    assert len(s) == 8 and s[0] == 0 and s[-1] == 15 and s == sorted(set(s))
    assert vlm.subsample(xs, 1) == [8]


# ---- classify_windows --------------------------------------------------------------------------------------
def test_classify_video_sends_clip_prompt_and_fps(ctx, tmp_path, fake_openai):
    cd = make_clips(ctx.clips_dir("v1"), [3, 4, 5])
    f = fake_openai(lambda kw: yes_no(0.92, "yes; shaving_face; straight_razor") if "00004" in url_of(kw)
                    else yes_no(0.1, "no; applying_lather; none"))
    resp = adapter(ctx, tmp_path).infer(classify(ctx, cd, [3, 4, 5]))

    assert f.init_kw["base_url"] == "http://localhost:8021/v1" and f.init_kw["max_retries"] == 0 and f.closed == 1
    assert len(f.calls) == 3
    for call, i in zip(sorted(f.calls, key=url_of), [3, 4, 5]):
        assert call["model"] == "qwen3vl" and call["temperature"] == 0 and call["max_tokens"] == 24
        assert call["logprobs"] is True and call["top_logprobs"] == 10
        assert call["extra_body"] == {"mm_processor_kwargs": {"fps": 4}}       # never vLLM's silent 2 fps
        c = content_of(call)
        assert c[0] == {"type": "video_url", "video_url": {"url": "file://" + str((cd / f"{i:05d}.mp4").resolve())}}
        assert c[1] == {"type": "text", "text": ctx.vlm_prompt()}
    r = resp.results
    assert [x.score for x in r] == pytest.approx([0.1, 0.92, 0.1])
    assert r[1].label == "shaving_face" and r[1].text == "yes; shaving_face; straight_razor"
    assert r[1].attributes == {"tool": "straight_razor", "clip_source": "primary"}
    assert r[0].label == "applying_lather" and r[0].attributes["tool"] == "none"
    assert (r[2].t0, r[2].t1) == (20.0, 24.0)
    a = resp.artifacts
    assert a["fps"] == 4 and a["mode"] == "video" and a["n_errors"] == 0 and a["prompt_tokens"] == [1836] * 3
    assert resp.model_id == "qwen3vl-8b" and resp.n_items == 3


def test_fps_override_entry_default_and_minimum(ctx, tmp_path, fake_openai):
    cd = make_clips(ctx.clips_dir("v1"), [0])
    f = fake_openai(lambda kw: yes_no(0.8, "yes; shaving_face; none"))
    adapter(ctx, tmp_path).infer(classify(ctx, cd, [0], fps=8))
    assert f.calls[-1]["extra_body"] == {"mm_processor_kwargs": {"fps": 8}}
    no_fps = adapter(ctx, tmp_path)
    no_fps.entry.params.pop("fps")
    no_fps.infer(classify(ctx, cd, [0]))                                      # falls back to req.fps (4)
    assert f.calls[-1]["extra_body"] == {"mm_processor_kwargs": {"fps": 4}}
    with pytest.raises(ValueError, match=">= 4 fps"):
        adapter(ctx, tmp_path).infer(classify(ctx, cd, [0], fps=2))


def test_fps_kwarg_false_sends_none_and_needs_4fps_clips(ctx, tmp_path, fake_openai):
    # Tarsier2 on vLLM 0.12: the processor reads every frame of the (4 fps) clip and fails on an fps kwarg
    cd = make_clips(ctx.clips_dir("v1"), [0])
    f = fake_openai(lambda kw: yes_no(0.8, "yes; shaving_face; none"))
    a = adapter(ctx, tmp_path)
    a.entry.params["fps_kwarg"] = False
    a.infer(classify(ctx, cd, [0]))
    assert "extra_body" not in f.calls[-1]
    with pytest.raises(ValueError, match="reads the clip's own frame rate"):
        a.infer(classify(ctx, cd, [0], fps=4).model_copy(update={"fps": 2}))   # clips cut at 2 fps

def test_fallback_clip_selection(ctx, tmp_path, fake_openai):
    crops = make_clips(tmp_path / "crops" / "v1", [1, 3], empty={3})        # 2 missing, 3 is a failed (empty) crop
    whole = make_clips(ctx.clips_dir("v1"), [1, 2, 3])
    f = fake_openai(lambda kw: yes_no(0.7, "yes; shaving_face; safety_razor"))
    resp = adapter(ctx, tmp_path).infer(classify(ctx, crops, [1, 2, 3], fallback_clips_dir=str(whole)))
    assert [r.attributes["clip_source"] for r in resp.results] == ["primary", "fallback", "fallback"]
    assert sorted(url_of(c) for c in f.calls) == sorted(
        "file://" + str(p.resolve()) for p in (crops / "00001.mp4", whole / "00002.mp4", whole / "00003.mp4"))
    assert resp.artifacts["n_fallback"] == 2 and all(r.score == pytest.approx(0.7) for r in resp.results)

    # no fallback: the missing window errors on its own, the others still run
    f = fake_openai(lambda kw: yes_no(0.7, "yes; shaving_face; safety_razor"))
    resp = adapter(ctx, tmp_path).infer(classify(ctx, crops, [1, 2]))
    assert len(f.calls) == 1
    assert resp.results[0].score == pytest.approx(0.7)
    bad = resp.results[1]
    assert bad.score is None and bad.text.startswith("ERR ") and "00002.mp4" in bad.text
    assert bad.attributes == {"clip_source": "missing"} and resp.artifacts["n_errors"] == 1


def test_score_from_text_when_logprobs_missing(ctx, tmp_path, fake_openai):
    cd = make_clips(ctx.clips_dir("v1"), [0, 1, 2])
    texts = {"00000": "yes; shaving_face; electric_shaver", "00001": "no; beard_trimmer; trimmer", "00002": "unclear"}
    fake_openai(lambda kw: completion(next(t for k, t in texts.items() if k in url_of(kw))))
    r = adapter(ctx, tmp_path).infer(classify(ctx, cd, [0, 1, 2])).results
    assert [x.score for x in r] == [1.0, 0.0, None]
    assert [x.label for x in r] == ["shaving_face", "beard_trimmer", "other"]
    assert r[2].text == "unclear"


def test_connection_errors_retried_twice(ctx, tmp_path, fake_openai):
    cd = make_clips(ctx.clips_dir("v1"), [0])
    conn_err = openai.APIConnectionError(request=httpx.Request("POST", "http://localhost:8021/v1/chat/completions"))
    attempts = []

    def flaky(kw):
        attempts.append(1)
        return conn_err if len(attempts) <= 2 else yes_no(0.9, "yes; shaving_face; none")

    fake_openai(flaky)
    r = adapter(ctx, tmp_path).infer(classify(ctx, cd, [0])).results[0]
    assert len(attempts) == 3 and r.score == pytest.approx(0.9)

    f = fake_openai(lambda kw: conn_err)                                       # down for good: 1 + 2 retries
    r = adapter(ctx, tmp_path).infer(classify(ctx, cd, [0])).results[0]
    assert len(f.calls) == 3 and r.score is None and r.text.startswith("ERR APIConnectionError")

    f = fake_openai(lambda kw: RuntimeError("bad video"))                     # other errors are not retried
    r = adapter(ctx, tmp_path).infer(classify(ctx, cd, [0])).results[0]
    assert len(f.calls) == 1 and r.text == "ERR RuntimeError: bad video"


def test_media_outside_allowed_root(ctx, tmp_path, fake_openai):
    cd = make_clips(ctx.clips_dir("v1"), [0])
    f = fake_openai(lambda kw: yes_no(0.9, "yes"))
    r = adapter(ctx, tmp_path, media_root=str(tmp_path / "elsewhere")).infer(classify(ctx, cd, [0])).results[0]
    assert not f.calls and r.score is None and "outside" in r.text


def test_media_root_follows_autolabel_mount(ctx, tmp_path, monkeypatch):
    """No media_root param: the container's mount (AUTOLABEL_MOUNT, as in docker-compose.models.yml), else /data."""
    monkeypatch.setenv("AUTOLABEL_MOUNT", str(tmp_path))
    assert adapter(ctx, tmp_path, media_root=None).media_root == tmp_path.resolve()
    monkeypatch.delenv("AUTOLABEL_MOUNT")
    assert adapter(ctx, tmp_path, media_root=None).media_root == Path("/data").resolve()


def test_concurrency_limit_and_window_ids_from_grid(ctx, tmp_path, fake_openai):
    cd = make_clips(ctx.clips_dir("v1"), range(8))
    f = fake_openai(lambda kw: yes_no(0.6, "yes; shaving_face; none"), delay=0.02)
    req = classify(ctx, cd, range(8))
    req.window_ids = []                                                        # derived from t0 / window length
    resp = adapter(ctx, tmp_path, concurrency=2).infer(req)
    assert f.max_inflight == 2 and len(f.calls) == 8
    assert sorted(url_of(c)[-9:] for c in f.calls) == [f"{i:05d}.mp4" for i in range(8)]
    assert all(r.score == pytest.approx(0.6) for r in resp.results)


def test_images_mode_subsamples_frames(ctx, tmp_path, fake_openai):
    fd = ctx.frames_dir("v1")
    fd.mkdir(parents=True)
    for k in range(1, 41):                                                     # 5 s at 8 fps
        (fd / f"{k:06d}.jpg").write_bytes(b"jpg")
    f = fake_openai(lambda kw: yes_no(0.3, "no; holding_razor; cartridge_razor"))
    req = InferRequest(task="classify_windows", video_id="v1", frames_dir=str(fd), fps=8, windows=[(0.0, 4.0)],
                       window_ids=[0], params={"prompt": "PROMPT", "vocab": ctx.vlm_vocab(), "mode": "images"})
    r = adapter(ctx, tmp_path, n_frames=16).infer(req).results[0]   # 32 frames in the window -> 16 (4 fps)
    c = content_of(f.calls[0])
    imgs = [x["image_url"]["url"] for x in c if x["type"] == "image_url"]
    assert len(imgs) == 16 and imgs[0].endswith("000001.jpg") and imgs[-1].endswith("000032.jpg")
    assert all(u.startswith("file://" + str(tmp_path)) for u in imgs)
    assert c[-1]["text"] == "These are 16 consecutive frames (4 per second) from a 4-second clip.\nPROMPT"
    assert "extra_body" not in f.calls[0]
    assert (r.score, r.label, r.attributes) == (pytest.approx(0.3), "holding_razor",
                                                {"tool": "cartridge_razor", "clip_source": "frames"})


def test_classify_requires_prompt(ctx, tmp_path, fake_openai):
    fake_openai(lambda kw: yes_no(0.5, "yes"))
    with pytest.raises(ValueError, match="prompt"):
        adapter(ctx, tmp_path).infer(InferRequest(task="classify_windows", clips_dir=str(tmp_path), windows=[(0, 4)],
                                                  window_ids=[0]))


def test_infer_inside_running_event_loop(ctx, tmp_path, fake_openai):
    cd = make_clips(ctx.clips_dir("v1"), [0])
    fake_openai(lambda kw: yes_no(0.9, "yes; shaving_face; none"))

    async def caller():
        return adapter(ctx, tmp_path).infer(classify(ctx, cd, [0]))

    assert asyncio.run(caller()).results[0].score == pytest.approx(0.9)


# ---- text tasks ------------------------------------------------------------------------------------------------
def test_text_yesno(ctx, tmp_path, fake_openai):
    f = fake_openai(lambda kw: yes_no(0.85, "Yes") if "razor" in kw["messages"][-1]["content"] else yes_no(0.05, "No"))
    resp = adapter(ctx, tmp_path).infer(InferRequest(task="text_yesno", texts=["razor video?", "cooking video?"],
                                                     params={"system": "Answer yes or no."}))
    assert [r.score for r in resp.results] == pytest.approx([0.85, 0.05])
    assert [r.text for r in resp.results] == ["Yes", "No"]
    call = next(c for c in f.calls if "razor" in c["messages"][-1]["content"])
    assert call["max_tokens"] == 3 and call["logprobs"] is True and call["messages"][0]["role"] == "system"
    assert call["messages"][-1] == {"role": "user", "content": "razor video?"}


def test_chat_json(ctx, tmp_path, fake_openai):
    raw = 'Sure! {"concept": "shaving_face", "keywords": ["shave"]} Hope this helps.'
    f = fake_openai(lambda kw: completion(raw))
    resp = adapter(ctx, tmp_path).infer(InferRequest(task="chat_json", texts=["draft a spec"]))
    assert resp.results[0].text == raw
    assert resp.artifacts["json"] == {"concept": "shaving_face", "keywords": ["shave"]}
    assert "logprobs" not in f.calls[0] and f.calls[0]["temperature"] == 0
    fake_openai(lambda kw: completion("I cannot answer that."))
    assert adapter(ctx, tmp_path).infer(InferRequest(task="chat_json", texts=["x"])).artifacts["json"] is None
    fake_openai(lambda kw: RuntimeError("server gone"))
    resp = adapter(ctx, tmp_path).infer(InferRequest(task="chat_json", texts=["x"]))
    assert resp.artifacts["json"] is None and resp.results[0].text.startswith("ERR RuntimeError")


def test_entry_validation(ctx, tmp_path):
    e = entry(tmp_path)
    e.params.pop("served_name")
    with pytest.raises(ValueError, match="served_name"):
        vlm.VLMAdapter(e, ctx.cfg, ctx.paths, ctx.registry)


def test_undecided_prose_answer_is_asked_once_more(ctx, tmp_path, monkeypatch):
    """Free prose without yes/no (no logprob mass either) gets one follow-up turn; its p(yes) is the score."""
    a = adapter(ctx, tmp_path)
    calls = []

    def run_all(jobs):
        calls.append(jobs)
        if len(calls) == 1:
            return [{"text": "Based on the frames, the person is opening the dishwasher.", "p_yes": None},
                    {"text": "yes; rinse", "p_yes": 0.9}, {"error": "boom"}]
        return [{"text": "Yes", "p_yes": 0.8}]
    monkeypatch.setattr(a, "_run_all", run_all)
    jobs = [{"messages": [{"role": "user", "content": "q"}], "max_tokens": 32}] * 2 + [ValueError("x")]
    outs = a._follow_up(jobs, run_all(jobs), {"positive_label": "x"})
    assert len(calls) == 2 and len(calls[1]) == 1                         # only the undecided one is re-asked
    assert calls[1][0]["messages"][-1]["content"] == vlm.FOLLOW_UP and calls[1][0]["max_tokens"] == 3
    assert outs[0]["p_yes"] == 0.8 and outs[0]["follow_up"] and outs[1]["p_yes"] == 0.9 and "error" in outs[2]
