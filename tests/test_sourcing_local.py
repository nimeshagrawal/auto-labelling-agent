"""Local import: recursive *.mp4 registration, yt-dlp sidecars (trial layout), idempotency, id collisions."""
from __future__ import annotations

import json

import pytest

from autolabel.sourcing import local
from autolabel.sourcing.local import import_local_dir


@pytest.fixture
def drop(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "probe_duration", lambda cfg, p: 12.5)
    src = tmp_path / "drop"
    (src / "sub").mkdir(parents=True)
    (src / "plain.mp4").write_bytes(b"\0" * 10)
    (src / "sub" / "Upper Case.MP4").write_bytes(b"\0")
    (src / "notes.txt").write_text("not a video")
    vid = "-abcDEF1234"   # the trials saved <id>.v360.mp4 next to <id>.info.json, subtitles and storyboard
    (src / "sub" / f"{vid}.v360.mp4").write_bytes(b"\0")
    (src / "sub" / f"{vid}.info.json").write_text(json.dumps(
        {"id": vid, "title": "Barber shave", "channel_id": "UCbob", "channel": "Bob", "duration": 99,
         "webpage_url": f"https://www.youtube.com/watch?v={vid}"}))
    (src / "sub" / f"{vid}.en-orig.vtt").write_text("WEBVTT\n")
    (src / "sub" / f"{vid}.sb.mhtml").write_bytes(b"mhtml")
    return src


def test_import_registers_videos_and_sidecars(ctx, drop):
    assert import_local_dir(ctx, drop) == 3
    rows = {r["video_id"]: r for r in ctx.store.concept_videos(ctx.concept)}
    assert set(rows) == {"plain", "Upper_Case", "-abcDEF1234"}
    assert all(r["status"] == "downloaded" and r["origin"] == "sourced" and r["info"]["via"] == "local" for r in rows.values())
    v = ctx.store.get_video("-abcDEF1234")
    assert v["path"] == str(drop / "sub" / "-abcDEF1234.v360.mp4") and v["duration"] == 12.5
    assert v["title"] == "Barber shave" and v["channel_id"] == "UCbob" and v["uri"].endswith("v=-abcDEF1234")
    media = ctx.paths.media / "-abcDEF1234"
    assert sorted(p.name for p in media.iterdir()) == ["-abcDEF1234.en-orig.vtt", "-abcDEF1234.info.json",
                                                       "-abcDEF1234.sb.mhtml"]
    p = ctx.store.get_video("plain")
    assert p["source"] == "local" and p["title"] == "plain" and p["channel_id"] is None and p["uri"].startswith("file://")


def test_reimport_is_idempotent_and_collisions_get_a_suffix(ctx, drop, tmp_path):
    import_local_dir(ctx, drop, channel_id="batch1")
    assert import_local_dir(ctx, drop, channel_id="batch1") == 3
    assert len(ctx.store.concept_videos(ctx.concept)) == 3
    assert ctx.store.events(ctx.concept, "import_local")[-1]["payload"]["new"] == 0
    other = tmp_path / "other"
    other.mkdir()
    (other / "plain.mp4").write_bytes(b"\0")
    import_local_dir(ctx, other)
    ids = {r["video_id"] for r in ctx.store.concept_videos(ctx.concept)}
    clash = [i for i in ids if i.startswith("plain-")]
    assert len(clash) == 1 and ctx.store.get_video(clash[0])["path"] == str(other / "plain.mp4")
    assert ctx.store.get_video("plain")["channel_id"] == "batch1"


def test_local_copy_of_a_sourced_video_marks_it_downloaded(ctx, drop):
    ctx.store.upsert_video("-abcDEF1234", source="youtube", title="from search", duration=99)
    ctx.store.add_concept_video(ctx.concept, "-abcDEF1234", origin="sourced", status="screened_in")
    import_local_dir(ctx, drop)
    row = next(r for r in ctx.store.concept_videos(ctx.concept) if r["video_id"] == "-abcDEF1234")
    assert row["status"] == "downloaded" and row["origin"] == "sourced"
    v = ctx.store.get_video("-abcDEF1234")
    assert v["source"] == "youtube" and v["path"].endswith(".v360.mp4")


def test_missing_dir_raises(ctx, tmp_path):
    with pytest.raises(NotADirectoryError):
        import_local_dir(ctx, tmp_path / "nope")
