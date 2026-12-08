"""Text screen: metadata + transcript extraction, keyword fallback, LLM batching with a fake text_yesno client."""
from __future__ import annotations

import json
import re

import pytest

from autolabel.screening.text_screen import keyword_score, screen_text, video_text, vtt_text

ROLLING_VTT = """WEBVTT
Kind: captions
Language: en

NOTE this block is a comment
and is skipped

00:00:00.140 --> 00:00:03.350 align:start position:0%

Hi <00:00:00.855><c>everyone, </c><00:00:01.570><c>I&#39;m </c>Yiyi

00:00:03.350 --> 00:00:03.360 align:start position:0%
Hi everyone, I'm Yiyi


cue-7
00:00:03.360 --> 00:00:06.769 align:start position:0%
Hi everyone, I'm Yiyi
let&nbsp;me <c>shave</c> my face &gt;&gt;
"""


def write_info(ctx, vid, title="Straight razor shave", tags=("shave", "razor"), desc="line1\nline2", vtts=None):
    d = ctx.paths.media / vid
    d.mkdir(parents=True, exist_ok=True)
    info = {"id": vid, "title": title, "channel": "Barber Bob", "duration": 321, "tags": list(tags), "description": desc}
    (d / f"{vid}.info.json").write_text(json.dumps(info))
    for lang, text in (vtts or {}).items():
        (d / f"{vid}.{lang}.vtt").write_text(text)
    return d / f"{vid}.info.json"


def test_vtt_text_strips_timing_tags_and_rolling_duplicates(tmp_path):
    p = tmp_path / "a.en.vtt"
    p.write_text(ROLLING_VTT)
    assert vtt_text(p) == "Hi everyone, I'm Yiyi let me shave my face >>"


def test_video_text_fields_and_best_vtt(ctx):
    info = write_info(ctx, "v1", tags=[f"t{i}" for i in range(30)], desc="x" * 900 + "\nmore",
                      vtts={"en": "WEBVTT\n\n00:00.000 --> 00:01.000\ntranslated\n", "en-orig": ROLLING_VTT})
    m = video_text(info)
    assert m["title"] == "Straight razor shave" and m["channel"] == "Barber Bob" and m["duration"] == 321
    assert m["tags"] == ", ".join(f"t{i}" for i in range(25))          # first 25 tags
    assert len(m["description"]) == 800 and "\n" not in m["description"]
    assert m["transcript"].startswith("Hi everyone")                     # original ASR track preferred
    long = write_info(ctx, "v2", vtts={"en": "WEBVTT\n\n" + "".join(
        f"00:00:{i:02d}.000 --> 00:00:{i:02d}.500\nword{i} " * 1 + "padding " * 20 + "\n\n" for i in range(60))})
    assert len(video_text(long)["transcript"]) == 1500
    assert video_text(write_info(ctx, "v3"))["transcript"] == ""


def test_keyword_score(ctx):
    spec = ctx.spec
    assert keyword_score({"title": "Cooking pasta", "tags": ""}, spec) == 0.0
    assert keyword_score({"title": "Morning SHAVE"}, spec) == 0.5            # one title hit
    both = keyword_score({"title": "shave", "tags": "razor", "transcript": "barber talk"}, spec)
    assert both == pytest.approx(1 - 0.5 ** 1.75, abs=1e-4) and 0.5 < both < 1.0   # 1 + 0.5 + 0.25 hits


def text_client(fake_client, p_by_title, fail_batches=()):
    """Fake LLM for text_yesno: p looked up by the title inside each prompt; listed batches raise."""
    from autolabel.models.contract import InferResponse, WindowResult

    class TextClient(fake_client):
        def infer(self, req):
            self.calls += 1
            assert req.task == "text_yesno"
            if self.calls in fail_batches:
                raise RuntimeError("vLLM 503")
            titles = [re.search(r"Title: (.*)", t).group(1) for t in req.texts]
            return InferResponse(model_id=self.entry.id, version="test", task=req.task,
                                 results=[WindowResult(score=p_by_title.get(t)) for t in titles])
    return TextClient("qwen3vl-8b", lambda v, w: 0.0)


def test_screen_text_batches_and_falls_back(ctx, fake_client, monkeypatch):
    for i in range(4):
        write_info(ctx, f"v{i}", title=f"title {i}")
    ctx.store.upsert_video("nometa", source="youtube", title="title store", duration=100)   # no info.json
    client = text_client(fake_client, {"title 0": 0.9, "title 1": 1.7, "title 2": 0.1, "title 3": None,
                                       "title store": 0.8}, fail_batches=(2,))
    monkeypatch.setattr(ctx, "client", lambda mid: client)
    out = screen_text(ctx, ["v0", "v1", "v2", "v3", "nometa"], batch=2)
    assert client.calls == 3
    assert out["v0"]["llm"] == 0.9 and out["v1"]["llm"] == 1.0          # clipped to [0, 1]
    assert out["v2"]["llm"] is None and out["v3"]["llm"] is None and "error" in out["v2"]   # batch 2 failed
    assert out["nometa"]["llm"] == 0.8                                   # title from the store
    assert all(0.0 <= o["kw"] <= 1.0 for o in out.values())


def test_screen_text_without_llm_keeps_keywords(ctx, monkeypatch):
    write_info(ctx, "v0", title="razor shave")

    def no_llm(mid):
        raise KeyError(mid)
    monkeypatch.setattr(ctx, "client", no_llm)
    assert screen_text(ctx, ["v0"]) == {"v0": {"llm": None, "kw": keyword_score(video_text(
        ctx.paths.media / "v0" / "v0.info.json"), ctx.spec)}}
