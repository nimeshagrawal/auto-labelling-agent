"""Storyboard parsing on synthetic yt-dlp mhtml files + scoring with a fake dual-encoder client."""
from __future__ import annotations

import base64
import io
import json

import pytest
from PIL import Image

from autolabel.screening import storyboard as sb_mod
from autolabel.screening.storyboard import read_sheets, screen_storyboards, storyboard_format, storyboard_tiles

COLS, ROWS, TW, TH = 3, 3, 32, 18
LOC = "https://i.ytimg.com/sb/{vid}/storyboard3_L{lvl}/M{j}.jpg?sqp=abc&sigh=rs$x"


def red(k: int) -> int:   # tile k of the video is filled with this red value
    return 15 * k + 10


def sheet_bytes(first: int, n_valid: int, fmt: str = "JPEG", short: bool = False) -> bytes:
    """A sheet; `short` = only as tall as its used rows, as YouTube serves partial last sheets (800x180 for 9 tiles)."""
    img = Image.new("RGB", (COLS * TW, (-(-n_valid // COLS) if short else ROWS) * TH), (0, 0, 0))
    for k in range(n_valid):
        img.paste((red(first + k), 100, 200), ((k % COLS) * TW, (k // COLS) * TH, (k % COLS + 1) * TW, (k // COLS + 1) * TH))
    buf = io.BytesIO()
    img.save(buf, fmt, quality=95)
    return buf.getvalue()


def mhtml(parts: list[dict]) -> bytes:
    """yt-dlp layout: text/html part, then one image part per sheet (base64 or raw bytes)."""
    b = "5913d0a0902c46b18f412dca4051aa98"
    out = [f'MIME-Version: 1.0\r\nContent-type: multipart/related; boundary="{b}"; type="text/html"\r\n\r\n'.encode(),
           f"--{b}\r\nContent-Type: text/html; charset=utf-8\r\n\r\n<html><body></body></html>\r\n".encode()]
    for i, p in enumerate(parts):
        hdr = f"--{b}\r\nContent-ID: <{i}.{b}@yt-dlp.github.io.invalid>\r\nContent-type: {p.get('ctype', 'image/jpeg')}\r\n"
        if p.get("loc"):
            hdr += f"Content-location: {p['loc']}\r\n"
        if p.get("dur") is not None:
            hdr += f"X.yt-dlp.Duration: {p['dur']:f}\r\n"
        data = p["data"]
        if p.get("b64", True):
            hdr += "Content-Transfer-Encoding: base64\r\n"
            data = base64.encodebytes(data)
        out.append(hdr.encode() + b"\r\n" + data + b"\r\n")
    out.append(f"--{b}--\r\n".encode())
    return b"".join(out)


def info_for(vid: str) -> dict:
    """sb1 = the real 3x3 grid (L3 URLs); sb0 = a decoy 6x6 grid with the SAME sheet size and fragment count, so
    only the fragment URLs can tell them apart (sheet size is ambiguous for 51 of 165 trial videos)."""
    frag = lambda lvl, durs: [{"url": LOC.format(vid=vid, lvl=lvl, j=j).replace("abc", "zzz"), "duration": d}
                              for j, d in enumerate(durs)]
    return {"id": vid, "duration": 70, "formats": [
        {"format_id": "sb0", "columns": 6, "rows": 6, "width": 16, "height": 9, "fps": 0.2,
         "fragments": frag(2, [45.0, 25.0])},
        {"format_id": "sb1", "columns": COLS, "rows": ROWS, "width": TW, "height": TH, "fps": 14 / 70,
         "fragments": frag(3, [45.0, 25.0])}]}


def write_video(ctx, vid: str, parts: list[dict], name: str | None = None) -> None:
    d = ctx.paths.media / vid
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{vid}.info.json").write_text(json.dumps(info_for(vid)))
    (d / (name or f"{vid}.sb.mhtml")).write_bytes(mhtml(parts))


def two_sheets(vid: str, first_ok: bool = True) -> list[dict]:
    """14 tiles over 70 s: sheet 0 full (9 tiles, 45 s) as base64 JPEG, sheet 1 partial (5 tiles, 25 s) as raw WEBP."""
    return [{"data": sheet_bytes(0, 9) if first_ok else b"\xba\x04\x99 not an image", "dur": 45.0,
             "loc": LOC.format(vid=vid, lvl=3, j=0)},
            {"data": sheet_bytes(9, 5, "WEBP", short=True), "ctype": "image/webp", "b64": False, "dur": 25.0,
             "loc": LOC.format(vid=vid, lvl=3, j=1)}]


EXPECTED_T = [2.5 + 5 * k for k in range(14)]


def test_tiles_and_timestamps_from_two_sheets(ctx):
    write_video(ctx, "v1", two_sheets("v1"))
    paths, ts = storyboard_tiles(ctx, "v1")
    assert ts == pytest.approx(EXPECTED_T)
    assert [p.name for p in paths] == [f"{k:05d}.jpg" for k in range(14)]
    assert all(p.parent == ctx.paths.tiles / "v1" for p in paths)
    for k, p in enumerate(paths):   # tile order and crop: each tile is its own solid colour
        im = Image.open(p)
        assert im.size == (TW, TH) and abs(im.getpixel((TW // 2, TH // 2))[0] - red(k)) <= 8


def test_format_found_by_fragment_url_not_sheet_size(ctx):
    write_video(ctx, "v2", two_sheets("v2"))
    sheets = read_sheets(ctx.paths.media / "v2" / "v2.sb.mhtml")
    assert len(sheets) == 2 and all(s.image is not None for s in sheets) and sheets[1].duration == 25.0
    assert storyboard_format(info_for("v2"), sheets, "v2.sb.mhtml")["format_id"] == "sb1"
    no_loc = [sb_mod.Sheet(s.image, s.duration, "") for s in sheets]
    assert storyboard_format(info_for("v2"), no_loc, "v2.sb1.mhtml")["format_id"] == "sb1"   # file name
    assert storyboard_format(info_for("v2"), no_loc, "v2.sb.mhtml")["format_id"] == "sb0"    # size: ambiguous


def test_undecodable_and_missing_sheets_keep_their_time(ctx):
    write_video(ctx, "bad", two_sheets("bad", first_ok=False))
    paths, ts = storyboard_tiles(ctx, "bad")
    assert len(paths) == 5 and ts == pytest.approx(EXPECTED_T[9:])
    write_video(ctx, "gap", two_sheets("gap")[1:])   # sheet M0 never downloaded
    assert storyboard_tiles(ctx, "gap")[1] == pytest.approx(EXPECTED_T[9:])


def test_single_partial_sheet_uses_the_format_tile_size(ctx):
    sheets = [sb_mod.Sheet(Image.open(io.BytesIO(sheet_bytes(0, 5, short=True))).convert("RGB"), 25.0, "")]
    fmt = {"format_id": "sb0", "columns": COLS, "rows": ROWS, "width": TW, "height": TH, "fps": 0.2,
           "fragments": [{"duration": 25.0}]}
    tiles = sb_mod.cut_tiles(sheets, fmt, 25)
    assert [round(t, 3) for _, t in tiles] == [2.5, 7.5, 12.5, 17.5, 22.5]
    assert all(im.size == (TW, TH) and abs(im.getpixel((TW // 2, TH // 2))[0] - red(k)) <= 8
               for k, (im, _) in enumerate(tiles))


def test_tiles_are_cached(ctx, monkeypatch):
    write_video(ctx, "v3", two_sheets("v3"))
    first = storyboard_tiles(ctx, "v3")
    monkeypatch.setattr(sb_mod, "read_sheets", lambda p: pytest.fail("re-parsed a cached storyboard"))
    assert storyboard_tiles(ctx, "v3") == first
    assert storyboard_tiles(ctx, "missing") == ([], [])


def image_client(fake_client, fn, fail=False):
    """Fake dual encoder for zero_shot_images: score = fn(tile path)."""
    from autolabel.models.contract import InferResponse, WindowResult

    class ImageClient(fake_client):
        def infer(self, req):
            self.calls += 1
            assert req.task == "zero_shot_images" and req.params["prompts"]
            if fail:
                raise RuntimeError("connection refused")
            return InferResponse(model_id=self.entry.id, version="test", task=req.task,
                                 results=[WindowResult(score=fn(p)) for p in req.images])
    return ImageClient("siglip-so400m", lambda v, w: 0.0)


def test_screen_storyboards_top3_mean(ctx, fake_client, monkeypatch):
    write_video(ctx, "v4", two_sheets("v4"))
    client = image_client(fake_client, lambda p: -float(p.rsplit("/", 1)[1][:5]))   # tile k scores -k
    monkeypatch.setattr(ctx, "client", lambda mid: client)
    out = screen_storyboards(ctx, ["v4", "none"])
    assert out["v4"]["score"] == pytest.approx(-1.0) and out["v4"]["n_tiles"] == 14
    assert out["v4"]["top_t"] == pytest.approx([2.5, 7.5, 12.5])
    assert out["none"] == {"score": None, "n_tiles": 0} and client.calls == 1


def test_screen_storyboards_model_errors_do_not_raise(ctx, fake_client, monkeypatch):
    for v in "abcde":
        write_video(ctx, v, two_sheets(v))
    client = image_client(fake_client, None, fail=True)
    monkeypatch.setattr(ctx, "client", lambda mid: client)
    out = screen_storyboards(ctx, list("abcde"))
    assert all(o["score"] is None and o["error"] for o in out.values())
    assert client.calls == 3   # gives up on the model after 3 failures in a row
