"""Storyboard screen: rank videos by YouTube's own thumbnail sheets before any video byte is downloaded.

A storyboard costs median 0.3 MB per video (~49x less than the 360p file) and, scored with zero-shot SigLIP,
ranked videos as well as full frames in the trials (video-level AUC 0.85 vs 0.85). It is weak for
localisation, so it is only used to accept/rank whole videos.

yt-dlp saves a storyboard format (sb0 = 320x180 tiles in 3x3 sheets, sb1 = 160x90 in 5x5, ...) as an mhtml whose
parts are the sheet images (raw WEBP/JPEG, or base64), each with the fragment URL (Content-location) and its
duration (X.yt-dlp.Duration). The format is found by matching those URLs against the info.json formats (sheet size
alone is ambiguous: 5x5 x 160x90 and 10x10 x 80x45 are both 800x450), tiles are cut from the actual sheet size
(format widths are rounded), and tile j of a sheet starting at t0 with duration d and n tiles is at
t0 + (j + 0.5) * d / n. Sheets hold columns*rows tiles except the last, n = round(d * fps) with the format's
fps = tiles per second. Undecodable sheets are skipped without shifting the time of the others.
"""
from __future__ import annotations

import email
import io
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from autolabel.models.contract import InferRequest
from autolabel.sourcing.youtube import find_mhtml, info_json

log = logging.getLogger(__name__)

TOP_K = 3                     # video score = mean of the best TOP_K tile scores
TILES_JSON = "tiles.json"     # cache: source mhtml + timestamps
CUT_VERSION = 2               # bump when the tile cutting changes, so cached tiles are re-cut
_FRAG = re.compile(r"/M(\d+)\.\w+$")   # fragment index in a sheet URL (.../storyboard3_L2/M7.jpg)


@dataclass
class Sheet:
    image: Image.Image | None   # None = undecodable part (its time span still counts)
    duration: float | None      # X.yt-dlp.Duration
    location: str               # fragment URL


def read_sheets(path: str | Path) -> list[Sheet]:
    msg = email.message_from_bytes(Path(path).read_bytes())
    sheets = []
    for part in msg.walk():
        if part.get_content_maintype() != "image":
            continue
        try:
            img = Image.open(io.BytesIO(part.get_payload(decode=True) or b""))
            img = img.convert("RGB")
        except Exception:
            img = None
        try:
            dur = float(part.get("X.yt-dlp.Duration"))
        except (TypeError, ValueError):
            dur = None
        sheets.append(Sheet(img, dur, str(part.get("Content-location") or "")))
    return sheets


def storyboard_format(info: dict, sheets: list[Sheet], name: str = "") -> dict | None:
    """The info.json format the sheets came from: fragment URL match, then the format id in the file name
    (<id>.<format_id>.mhtml), then a grid that fits the sheet size (preferring the right number of fragments)."""
    fmts = [f for f in info.get("formats") or [] if str(f.get("format_id", "")).startswith("sb")
            and f.get("columns") and f.get("rows")]
    locs = {urlsplit(s.location).path for s in sheets if s.location}
    for f in fmts:
        if locs & {urlsplit(x.get("url") or "").path for x in f.get("fragments") or []}:
            return f
    for f in fmts:
        if f["format_id"] in name.split("."):
            return f
    img = next((s.image for s in sheets if s.image is not None), None)
    if img is None:
        return None
    w, h = img.size
    for f in sorted(fmts, key=lambda f: (len(f.get("fragments") or []) != len(sheets), f["format_id"])):
        if abs(f["columns"] * (f.get("width") or 0) - w) <= f["columns"] and \
                abs(f["rows"] * (f.get("height") or 0) - h) <= f["rows"]:
            return f
    return None


def cut_tiles(sheets: list[Sheet], fmt: dict, duration: float | None = None) -> list[tuple[Image.Image, float]]:
    """(tile image, timestamp s) for every tile of every decodable sheet, in time order."""
    cols, rows = int(fmt["columns"]), int(fmt["rows"])
    per = cols * rows
    frag = [float(x.get("duration") or 0.0) for x in fmt.get("fragments") or []]
    starts = np.concatenate([[0.0], np.cumsum(frag)]) if frag else np.zeros(1)
    known = [s.duration for s in sheets if s.duration] or [d for d in frag if d]
    fps = float(fmt.get("fps") or 0.0)
    dt = 1.0 / fps if fps > 0 else (max(known) / per if known else 0.0)   # seconds per tile
    spans = []   # (sheet, start, duration, tiles in it)
    t = 0.0
    for i, s in enumerate(sheets):
        m = _FRAG.search(urlsplit(s.location).path)
        j = int(m.group(1)) if m else i
        d = s.duration or (frag[j] if j < len(frag) else (duration / len(sheets) if duration else 0.0))
        t0 = float(starts[j]) if m and j < len(frag) else t
        t = t0 + d
        spans.append((s, t0, d, min(per, max(1, round(d / dt))) if dt > 0 else per))
    # Cell size from a full sheet: the last sheet is often shorter (800x180 holding 9 tiles of 160x90) and the
    # format's width can be off by a pixel (159 vs 160); without a full sheet use the format's size, clamped.
    full = next((s.image.size for s, _, d, n in spans if s.image is not None and n == per and d > 0), None)
    tw, th = (full[0] // cols, full[1] // rows) if full else (int(fmt.get("width") or 0), int(fmt.get("height") or 0))
    out: list[tuple[Image.Image, float]] = []
    for s, t0, d, n in spans:
        if s.image is None or d <= 0:
            continue
        w, h = s.image.size
        cw, ch = (tw, th) if tw and th else (w // min(n, cols), h // -(-n // cols))
        for k in range(n):
            x, y = (k % cols) * cw, (k // cols) * ch
            if x >= w or y + ch // 2 > h:   # tile not (mostly) in this sheet
                break
            out.append((s.image.crop((x, y, min(x + cw, w), min(y + ch, h))), t0 + (k + 0.5) * d / n))
    return out


def storyboard_tiles(ctx, video_id: str) -> tuple[list[Path], list[float]]:
    """Tiles of the video's storyboard as JPEGs in data/cache/tiles/<id>/ (+ their timestamps); cached."""
    mh = find_mhtml(ctx, video_id)
    if mh is None:
        return [], []
    out_dir = ctx.paths.tiles / video_id
    key = {"source": mh.name, "bytes": mh.stat().st_size, "cut": CUT_VERSION}
    try:
        c = json.loads((out_dir / TILES_JSON).read_text())
        paths = [out_dir / f"{k:05d}.jpg" for k in range(len(c["timestamps"]))]
        if {k: c.get(k) for k in key} == key and all(p.exists() for p in paths):
            return paths, list(c["timestamps"])
    except (OSError, ValueError, KeyError):
        pass
    ij = info_json(ctx, video_id)
    info = json.loads(ij.read_text()) if ij.exists() else {}
    sheets = read_sheets(mh)
    fmt = storyboard_format(info, sheets, mh.name)
    if fmt is None:
        log.warning("%s: cannot tell the storyboard grid of %s (no matching info.json format)", video_id, mh.name)
        return [], []
    tiles = cut_tiles(sheets, fmt, info.get("duration"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    paths, ts = [], []
    for k, (img, t) in enumerate(tiles):
        p = out_dir / f"{k:05d}.jpg"
        img.save(p, quality=92)
        paths.append(p)
        ts.append(round(t, 3))
    (out_dir / TILES_JSON).write_text(json.dumps({**key, "format": fmt["format_id"], "timestamps": ts}))
    return paths, ts


def screen_storyboards(ctx, video_ids: list[str], model_id: str = "siglip-so400m") -> dict:
    """vid -> {"score": mean of the top-3 tile scores (raw model scale) or None, "n_tiles", "top_t"}.
    Errors never raise (score None + "error"); after 3 model failures in a row the model is not called again."""
    prompts = list(ctx.spec.prompts.positive)
    out: dict[str, dict] = {}
    client, fails = None, 0
    try:
        client = ctx.client(model_id)
    except Exception as e:
        log.warning("storyboard model %s unavailable: %s", model_id, e)
        fails = 3
    for vid in video_ids:
        ctx.check_stop()
        try:
            paths, ts = storyboard_tiles(ctx, vid)
        except Exception as e:
            out[vid] = {"score": None, "n_tiles": 0, "error": f"tiles: {e}"[:300]}
            continue
        if not paths:
            out[vid] = {"score": None, "n_tiles": 0}
            continue
        if fails >= 3:
            out[vid] = {"score": None, "n_tiles": len(paths), "error": f"model {model_id} unavailable"}
            continue
        try:
            resp = client.infer(InferRequest(task="zero_shot_images", video_id=vid, images=[str(p) for p in paths],
                                             params={"prompts": prompts}))
            if len(resp.results) != len(paths):
                raise ValueError(f"{len(resp.results)} scores for {len(paths)} tiles")
            fails = 0
        except Exception as e:
            fails += 1
            out[vid] = {"score": None, "n_tiles": len(paths), "error": str(e)[:300]}
            continue
        scored = sorted(((r.score, t) for r, t in zip(resp.results, ts) if r.score is not None), reverse=True)[:TOP_K]
        out[vid] = {"score": float(np.mean([s for s, _ in scored])) if scored else None, "n_tiles": len(paths),
                    "top_t": [t for _, t in scored]}
    return out
