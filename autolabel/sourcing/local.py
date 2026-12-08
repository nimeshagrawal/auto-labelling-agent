"""Register videos that are already on disk: GT batches, external drops, GCS imports.

Files stay where they are; the store row points at them and the concept row says 'downloaded'. When a yt-dlp
sidecar sits next to a video (<id>.info.json, as the trials saved them: <id>.v360.mp4 + <id>.info.json), its
YouTube id becomes the video id, so GT imported by YouTube id lines up with the media, and the sidecars
(info.json, .vtt, storyboard .mhtml) are copied to data/media/<id>/, where the screening funnel reads the
metadata of GT videos to calibrate its thresholds. Splits group videos by channel: pass channel_id for a batch
without sidecars that comes from one source. A known channel is never overwritten (GT splits are grouped by it);
a missing one is filled from the sidecar's real channel, else from channel_id.

A file is the same as a row's file when os.path.samefile says so (a GT video's media symlink and the trial file it
points at are one file). A file some row already points at is that row's video, whatever its name (a trial file
without a sidecar, <id>.v360.mp4, is GT video <id>, not a new video '<id>.v360'). A different file under an
existing name gets a suffixed id of its own, except when the id is a sidecar's YouTube id or the video has GT:
then it is a second copy of that video, and forking it would put a GT (even frozen test) video into the pool a
second time; the row keeps its file.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from autolabel.media.video import probe_duration
from autolabel.sourcing.youtube import media_dir

SIDECARS = (".info.json", ".vtt", ".mhtml")
PRE_DOWNLOAD = ("discovered", "screened_in", "screened_out")   # statuses a local copy moves to 'downloaded'


def safe_id(s: str) -> str:
    """Video ids name directories: keep [A-Za-z0-9_.-]. Only dots are trimmed at the ends (no hidden or relative
    names): a leading "_" or "-" is part of real YouTube ids (_G7NTJBYqAk), and stripping it renamed the video so
    commands given the real id refused it."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip(".") or "video"


def _sidecar_info(mp4: Path) -> tuple[Path | None, dict]:
    stem = mp4.name[: -len(mp4.suffix)]
    for cand in dict.fromkeys((stem, stem.split(".")[0])):
        p = mp4.with_name(f"{cand}.info.json")
        if p.exists():
            try:
                return p, json.loads(p.read_text())
            except (OSError, ValueError):
                return None, {}
    return None, {}


def _same_file(a: str | Path, b: str | Path) -> bool:
    try:
        return os.path.samefile(a, b)   # follows symlinks
    except OSError:
        return False


def _key(p: str | Path) -> tuple[int, int] | None:
    try:
        st = os.stat(p)   # follows symlinks
    except OSError:
        return None
    return st.st_dev, st.st_ino


def file_index(store) -> dict[tuple[int, int], str]:
    """(device, inode) of every registered video file -> its video id (first registered wins)."""
    out: dict[tuple[int, int], str] = {}
    for r in store.q("SELECT video_id, path FROM videos WHERE path IS NOT NULL ORDER BY added_at, video_id"):
        k = _key(r["path"])
        if k is not None:
            out.setdefault(k, r["video_id"])
    return out


def _has_gt(store, vid: str) -> bool:
    """GT member of any concept (origin 'gt' or GT coverage)."""
    return bool(store.q("SELECT 1 FROM concept_videos WHERE video_id=? AND origin='gt' UNION ALL "
                        "SELECT 1 FROM gt_coverage WHERE video_id=? AND source='gt' LIMIT 1", (vid, vid)))


def _held(cur: dict | None) -> bool:
    return bool(cur and cur.get("path") and Path(cur["path"]).exists())


def register_file(ctx, path: str | Path, origin: str = "local", channel_id: str | None = None,
                  uri: str | None = None, root: str | Path | None = None,
                  index: dict[tuple[int, int], str] | None = None) -> tuple[str, bool]:
    """Register one mp4 as a video + concept video ('downloaded'); returns (video_id, newly added to the concept).
    `index` (file_index(store), kept up to date here) saves a batch import from re-reading every row per file."""
    store, concept = ctx.store, ctx.concept
    f = Path(path).resolve()
    side, info = _sidecar_info(f)
    vid = safe_id(str(info["id"])) if info.get("id") else safe_id(f.name[: -len(f.suffix)])
    cur = store.get_video(vid)
    if _held(cur) and not _same_file(cur["path"], f) and not info.get("id") and not _has_gt(store, vid):
        vid = f"{vid}-{hashlib.sha1(str(f).encode()).hexdigest()[:6]}"   # another file already has this name
        cur = store.get_video(vid)
    k = _key(f)
    if cur is None and k is not None:   # a file a row already points at is that row's video, whatever its name
        known = (file_index(store) if index is None else index).get(k)
        row = store.get_video(known) if known else None
        if row and _same_file(row.get("path") or "", f):
            vid, cur = known, row
    held = _held(cur)
    own = not held or _same_file(cur["path"], f)   # False: a second copy of a video whose row keeps its own file
    src_info = {"imported_from": str(root or f.parent)}
    fields: dict = {}
    if own:
        fields["meta"] = {**src_info, "file": f.name}
        if not held:
            fields["path"] = str(f)   # a row already pointing at this file (e.g. via a symlink) keeps its path
        dur = probe_duration(ctx.cfg, f) or float(info.get("duration") or 0.0)
        if dur:
            fields["duration"] = dur
    chan = info.get("channel_id") or channel_id   # a sidecar's real channel beats a batch-wide guess
    if not cur:
        fields.update(source=origin, uri=uri or info.get("webpage_url") or f.as_uri(),
                      title=info.get("title") or f.stem, channel_id=chan)
        if info.get("channel"):
            fields["meta"]["channel"] = info["channel"]
    elif chan and not cur.get("channel_id"):
        fields["channel_id"] = chan   # fill a missing channel, never overwrite a known one
    if fields:
        store.upsert_video(vid, **fields)
    if index is not None and k is not None and "path" in fields:
        index.setdefault(k, vid)

    row = store.q("SELECT status FROM concept_videos WHERE concept=? AND video_id=?", (concept, vid))
    if not row:
        # concept membership is "gt" vs "sourced"; the provenance (local / gcs / youtube) lives in videos.source.
        # assign_splits puts every "sourced" video in the pool.
        store.add_concept_video(concept, vid, origin="sourced", status="downloaded", info={**src_info, "via": origin})
    elif row[0]["status"] in PRE_DOWNLOAD:
        store.set_concept_video(concept, vid, "downloaded", info=src_info)

    if side is not None:   # metadata for screening calibration
        src = side.name[: -len(".info.json")]
        dest = media_dir(ctx, vid)
        for p in sorted(side.parent.iterdir()):
            if p.is_file() and p.name.startswith(src + ".") and p.name.endswith(SIDECARS):
                target = dest / f"{vid}{p.name[len(src):]}"
                if not target.exists():
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, target)
    return vid, not row


def import_local_dir(ctx, path: str | Path, origin: str = "local", channel_id: str | None = None) -> int:
    """Register every *.mp4 under `path` (recursive) for the concept; returns the number of files registered
    (re-importing is idempotent). The log counts the videos that kept a channel other than `channel_id`."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".mp4" and p.is_file())
    new = kept = 0
    index = file_index(ctx.store)
    for f in files:
        ctx.check_stop()
        vid, added = register_file(ctx, f, origin=origin, channel_id=channel_id, root=root, index=index)
        new += added
        kept += bool(channel_id) and (ctx.store.get_video(vid) or {}).get("channel_id") != channel_id
    ctx.store.log(ctx.concept, f"import_{origin}", {"root": str(root), "videos": len(files), "new": new,
                                                    "channel_kept": kept})
    return len(files)
