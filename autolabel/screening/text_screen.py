"""Text screen: does a video's metadata (title, tags, description, transcript excerpt) say it shows the concept?

The local LLM (ctx.llm_model, task text_yesno) reached AUC 0.84 in the trials and, at p >= 0.5, rejected 13% of
videos without losing a positive; keyword rules alone reached only AUC 0.59, so keywords are just the fallback
when the LLM is down. Metadata comes from the yt-dlp info.json and the best .vtt next to it (data/media/<id>/);
without an info.json the store row (title from the search) is all the LLM sees. Field limits match the trials:
25 tags, description[:800], transcript[:1500], "-orig" (the original ASR track) preferred over translations.
"""
from __future__ import annotations

import html
import json
import logging
import re
from pathlib import Path

from autolabel.models.contract import InferRequest
from autolabel.sourcing.youtube import info_json

log = logging.getLogger(__name__)

_TAG = re.compile(r"<[^>]+>")
_KW_WEIGHTS = (("title", 1.0), ("tags", 0.5), ("description", 0.25), ("transcript", 0.25))


def best_vtt(files: list[Path]) -> Path | None:
    """Original-language track first (en-orig), then the shortest language code (en before en-GB)."""
    files = [f for f in files if f.suffix == ".vtt"]
    return min(files, key=lambda f: ("orig" not in f.name, len(f.name), f.name)) if files else None


def vtt_text(path: str | Path) -> str:
    """Plain transcript: no WEBVTT header/NOTE/STYLE blocks, cue ids, timing lines or inline tags; YouTube's
    rolling auto-captions repeat each line 2-3 times, so consecutive duplicates are dropped."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    skip_block, block_start = False, True
    for i, raw in enumerate(lines):
        s = raw.strip().lstrip("﻿")
        if not s:
            skip_block, block_start = False, True
            continue
        first, block_start = block_start, False
        if skip_block or "-->" in s:
            continue
        if first and s.split(" ", 1)[0].rstrip(":") in ("WEBVTT", "NOTE", "STYLE", "REGION"):
            skip_block = True   # header / comment / style block: runs until the next blank line
            continue
        if first and i + 1 < len(lines) and "-->" in lines[i + 1]:
            continue            # cue identifier
        s = " ".join(html.unescape(_TAG.sub("", s)).split())
        if s and (not out or out[-1] != s):
            out.append(s)
    return " ".join(out)


def video_text(info_path: str | Path) -> dict:
    """Screen metadata from an info.json: title, channel, duration, tags, description, transcript excerpt."""
    info_path = Path(info_path)
    info = json.loads(info_path.read_text())
    prefix = info_path.name[: -len(".info.json")] if info_path.name.endswith(".info.json") else info_path.stem
    vtt = best_vtt([p for p in info_path.parent.glob("*.vtt") if p.name.startswith(prefix + ".")]
                   or list(info_path.parent.glob("*.vtt")))
    return {"title": info.get("title") or "", "channel": info.get("channel") or info.get("uploader") or "",
            "duration": info.get("duration"), "tags": ", ".join(str(t) for t in (info.get("tags") or [])[:25]),
            "description": (info.get("description") or "")[:800].replace("\n", " "),
            "transcript": vtt_text(vtt)[:1500] if vtt else ""}


def keyword_score(meta: dict, spec) -> float:
    """Saturating keyword evidence in [0, 1): each spec keyword found in the title counts 1, in tags 0.5, in the
    description or transcript 0.25; score = 1 - 0.5 ** total (one title hit -> 0.5)."""
    kws = [k.lower() for k in spec.keywords if k.strip()]
    hits = sum(w * sum(k in str(meta.get(field) or "").lower() for k in kws) for field, w in _KW_WEIGHTS)
    return round(1.0 - 0.5 ** hits, 4)


def _meta(ctx, vid: str) -> dict:
    p = info_json(ctx, vid)
    if p.exists():
        try:
            return video_text(p)
        except (OSError, ValueError) as e:
            log.warning("%s: unreadable info.json (%s); screening the title only", vid, e)
    v = ctx.store.get_video(vid) or {}
    return {"title": v.get("title") or "", "channel": (v.get("meta") or {}).get("channel") or "",
            "duration": v.get("duration"), "tags": "", "description": "", "transcript": ""}


def screen_text(ctx, video_ids: list[str], batch: int = 32) -> dict:
    """vid -> {"llm": p(yes) or None, "kw": keyword score}. LLM errors leave llm None (callers fall back to kw)."""
    spec = ctx.spec
    metas = {vid: _meta(ctx, vid) for vid in dict.fromkeys(video_ids)}
    out = {vid: {"llm": None, "kw": keyword_score(m, spec)} for vid, m in metas.items()}
    try:
        client = ctx.client(ctx.llm_model)
    except Exception as e:
        log.warning("text screen LLM %s unavailable (%s); keyword scores only", ctx.llm_model, e)
        return out
    ids = list(metas)
    for i in range(0, len(ids), batch):
        ctx.check_stop()
        chunk = ids[i:i + batch]
        try:
            resp = client.infer(InferRequest(task="text_yesno", texts=[spec.text_screen_prompt(metas[v]) for v in chunk]))
            if len(resp.results) != len(chunk):
                raise ValueError(f"{len(resp.results)} answers for {len(chunk)} prompts")
        except Exception as e:
            log.warning("text screen LLM batch %d failed: %s", i // batch, e)
            for v in chunk:
                out[v]["error"] = str(e)[:200]
            continue
        for v, r in zip(chunk, resp.results):
            out[v]["llm"] = None if r.score is None else min(1.0, max(0.0, float(r.score)))
    return out
