"""Scraper tool: YouTube search. Metadata only, nothing is downloaded."""
import time

import yt_dlp

# ponytail: yt-dlp search needs no API key; swap in YouTube Data API v3 (official, 100 quota units/search)
# behind this same function when we have a key or scraping gets blocked.
_OPTS = {"extract_flat": "in_playlist", "quiet": True, "skip_download": True, "no_warnings": True}
PAUSE_S = 1.0  # rate cap between searches


def search_youtube(query: str, limit: int = 20) -> list[dict]:
    """Return up to `limit` videos for `query` as flat dicts."""
    with yt_dlp.YoutubeDL(_OPTS) as ydl:
        info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
    time.sleep(PAUSE_S)
    return [
        {
            "video_id": e["id"],
            "url": f"https://www.youtube.com/watch?v={e['id']}",
            "title": e.get("title") or "",
            "description": e.get("description") or "",
            "channel": e.get("channel") or "",
            "channel_id": e.get("channel_id") or "",
            "duration_s": e.get("duration"),
            "view_count": e.get("view_count"),
            "query": query,
        }
        for e in info.get("entries") or []
        if e.get("id") and e.get("live_status") not in ("is_live", "is_upcoming")
    ]
