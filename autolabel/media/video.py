"""Media preparation with ffmpeg (CPU-capped): 4 fps frames, fixed-window clips, detector crops."""
from __future__ import annotations

import glob
import os
import subprocess
from pathlib import Path

from autolabel.config import tool

DONE = ".done"


def probe_duration(cfg: dict, path: str | Path) -> float:
    out = subprocess.run([tool(cfg, "ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def n_frames(frames_dir: str | Path) -> int:
    return len(glob.glob(os.path.join(str(frames_dir), "*.jpg")))


def extract_frames(cfg: dict, src: str | Path, out_dir: str | Path, fps: int = 4, height: int = 360) -> int:
    """All frames at `fps` (never below 4 fps), native height capped at 360p. Idempotent (done marker)."""
    out_dir = Path(out_dir)
    if (out_dir / DONE).exists():
        return n_frames(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = cfg["resources"]
    subprocess.run([tool(cfg, "ffmpeg"), "-v", "error", "-threads", str(r["ffmpeg_threads"]), "-i", str(src),
                    "-vf", f"fps={fps},scale=-2:'min({height},ih)'", "-q:v", "3", str(out_dir / "%06d.jpg")], check=True)
    (out_dir / DONE).touch()
    return n_frames(out_dir)


def cut_clips(cfg: dict, src: str | Path, out_dir: str | Path, window_s: float = 4, fps: int = 4) -> int:
    """One clip per window ({i:05d}.mp4 covers [i*w, (i+1)*w)), re-encoded at `fps` in a single ffmpeg pass."""
    out_dir = Path(out_dir)
    if (out_dir / DONE).exists():
        return len(glob.glob(str(out_dir / "*.mp4")))
    out_dir.mkdir(parents=True, exist_ok=True)
    r = cfg["resources"]
    subprocess.run([tool(cfg, "ffmpeg"), "-v", "error", "-threads", str(r["ffmpeg_threads"]), "-i", str(src), "-an",
                    "-vf", f"fps={fps},scale=-2:'min(360,ih)'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-g", str(int(fps * window_s)), "-force_key_frames", f"expr:gte(t,n_forced*{window_s})",
                    "-f", "segment", "-segment_time", str(window_s), "-reset_timestamps", "1",
                    str(out_dir / "%05d.mp4")], check=True)
    (out_dir / DONE).touch()
    return len(glob.glob(str(out_dir / "*.mp4")))


def clip_path(clips_dir: str | Path, idx: int) -> Path:
    return Path(clips_dir) / f"{idx:05d}.mp4"


def window_frames(frames_dir: str | Path, fps: int, t0: float, t1: float) -> list[str]:
    files = sorted(glob.glob(os.path.join(str(frames_dir), "*.jpg")))
    a, b = int(round(t0 * fps)), int(round(t1 * fps))
    return files[a:b]


def crop_clip(cfg: dict, src: str | Path, out: str | Path, t0: float, dur: float, box: tuple[int, int, int],
              fps: int = 4, size: int = 448, frame_size: tuple[int, int] | None = None) -> bool:
    """Square crop (x, y, side) of [t0, t0+dur) at `fps`, scaled to `size`.

    The box is in the pixel space of the frames the detector saw, so the source is first scaled to exactly
    `frame_size` (W, H); without it the source is scaled like extract_frames (height capped at 360). A failed
    ffmpeg run leaves no file behind, so the VLM falls back to the whole-frame clip and a re-run retries."""
    out = Path(out)
    if out.exists() and out.stat().st_size > 0:
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    x, y, s = box
    scale = f"scale={int(frame_size[0])}:{int(frame_size[1])}" if frame_size else "scale=-2:'min(360,ih)'"
    tmp = out.with_name(out.stem + ".part.mp4")
    p = subprocess.run([tool(cfg, "ffmpeg"), "-v", "error", "-y", "-threads", "1", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                        "-i", str(src), "-an", "-vf", f"fps={fps},{scale},crop={s}:{s}:{x}:{y},scale={size}:{size}",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(tmp)], capture_output=True, text=True)
    if p.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        os.replace(tmp, out)
        return True
    tmp.unlink(missing_ok=True)
    out.unlink(missing_ok=True)
    return False
