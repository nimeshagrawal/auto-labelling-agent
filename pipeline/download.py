"""Step 2: download the approved videos with yt-dlp into <run>/videos/<id>.mp4 (already downloaded ones are kept)."""
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BLOCKED_MARKERS = ("confirm you", "not a bot")   # YouTube's "Sign in to confirm you're not a bot"


class Blocked(Exception):
    """YouTube refuses this machine: every further download would fail the same way."""


def yt_dlp_cmd(d: dict, video_id: str, out_dir: Path, cookies: str = "") -> list:
    cmd = [d.get("yt_dlp", "yt-dlp"), "--ignore-config", "--no-playlist", "--no-progress", "--retries", "3",
           "-f", d["format"], "--remux-video", "mp4", "-o", str(out_dir / "%(id)s.%(ext)s")]
    if d.get("rate_limit"):
        cmd += ["--limit-rate", str(d["rate_limit"])]
    if cookies:
        cmd += ["--cookies", cookies]
    if d.get("proxy"):
        cmd += ["--proxy", d["proxy"]]
    return cmd + ["--", f"https://www.youtube.com/watch?v={video_id}"]


def fetch(d: dict, video_id: str, out_dir: Path, cookies: str = "") -> Path:
    r = subprocess.run(yt_dlp_cmd(d, video_id, out_dir, cookies), capture_output=True, text=True, timeout=3600)
    path = out_dir / f"{video_id}.mp4"
    if r.returncode == 0 and path.is_file():
        return path
    err = (r.stderr.strip().splitlines() or ["yt-dlp failed"])[-1]
    if any(m in err for m in BLOCKED_MARKERS):
        raise Blocked(err)
    raise RuntimeError(err[:300])


def run(video_ids: list, out_dir: Path, d: dict) -> tuple:
    """({video_id: path or "ERROR ..."}, blocked message or ""). A YouTube block stops the remaining downloads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cookies = ""
    if d.get("cookies"):   # yt-dlp writes the cookie jar back at exit: give it a private copy (container /tmp)
        cookies = "/tmp/cookies.txt"
        shutil.copy(d["cookies"], cookies)
    res = {v: out_dir / f"{v}.mp4" for v in video_ids if (out_dir / f"{v}.mp4").is_file()}
    todo = [v for v in video_ids if v not in res]
    cap = float(d.get("max_gb", 5)) * 1e9
    used = [sum(p.stat().st_size for p in res.values())]
    blocked = []

    def one(v):
        if blocked:
            return v, "ERROR skipped: YouTube blocked this machine"
        if used[0] >= cap:
            return v, f"ERROR skipped: download.max_gb ({d.get('max_gb', 5)} GB) reached"
        try:
            p = fetch(d, v, out_dir, cookies)
            used[0] += p.stat().st_size
            print(f"  downloaded {v} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)
            return v, p
        except Blocked as e:
            blocked.append(str(e))
            return v, f"ERROR blocked: {e}"
        except Exception as e:  # noqa: BLE001 -- one video never stops the others
            print(f"  failed {v}: {e}", flush=True)
            return v, f"ERROR {e}"

    with ThreadPoolExecutor(max(1, int(d.get("workers", 2)))) as ex:
        res.update(dict(ex.map(one, todo)))
    if cookies:
        Path(cookies).unlink(missing_ok=True)
    return res, (blocked[0] if blocked else "")
