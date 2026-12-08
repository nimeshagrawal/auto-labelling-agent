"""Step 3: label every window of every downloaded video with the labeller VLM (pipeline.yaml use.labeller).

Each video is cut into window_s clips at `fps` (the engine's cut, autolabel.media.video.cut_clips). The VLM sees one
clip and answers yes/no to "does it show <definition>?" (hard negatives named as not counting); the score is p(yes)
from the first answer token's logprobs, as the engine reads it (autolabel.models.adapters.vlm). Windows with
p >= threshold are positive; neighbouring positive windows merge into segments. Clips are sent inline (base64), so
the model container needs no access to the run folder.
"""
import base64
import csv
import json
import math
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = ("Look at this {w:g}-second clip. Answer yes or no: does it show {definition}?{negatives}\n"
          "Answer with one word: yes or no.")
MIN_MASS = 0.05   # yes+no logprob mass needed for the first token to count as the answer


def prompt_for(plan: dict, window_s: float) -> str:
    definition = plan["definition"].strip().rstrip(".")
    if definition[:1].isupper() and not definition[1:2].isupper():   # "A person ..." -> "a person ...", keep "TV"
        definition = definition[0].lower() + definition[1:]
    neg = "; ".join(plan.get("hard_negatives") or [])
    return PROMPT.format(w=window_s, definition=definition, negatives=f" These do NOT count: {neg}." if neg else "")


def p_yes(choice) -> float | None:
    """p(yes) from the first token's top logprobs; the answer text when they carry no yes/no mass; None if neither."""
    lp = getattr(choice, "logprobs", None)
    first = (getattr(lp, "content", None) or [None])[0]
    if first is not None:
        y = n = 0.0
        for t in first.top_logprobs or []:
            w = t.token.strip().lower()
            if w == "yes":
                y += math.exp(t.logprob)
            elif w == "no":
                n += math.exp(t.logprob)
        if y + n > MIN_MASS:
            return y / (y + n)
    text = (choice.message.content or "").strip().lower()
    return 1.0 if text.startswith("yes") else 0.0 if text.startswith("no") else None


def duration(video: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def cut_clips(video: Path, out_dir: Path, window_s: float, fps: int) -> list:
    """One clip per window ({i:05d}.mp4 covers [i*w, (i+1)*w)), 360p at `fps`, in one ffmpeg pass."""
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(video), "-an",
                    "-vf", f"fps={fps},scale=-2:'min(360,ih)'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-g", str(int(fps * window_s)), "-force_key_frames", f"expr:gte(t,n_forced*{window_s})",
                    "-f", "segment", "-segment_time", str(window_s), "-reset_timestamps", "1",
                    str(out_dir / "%05d.mp4")], check=True)
    return sorted(out_dir.glob("*.mp4"))


def ask(client, model: str, clip: Path, prompt: str, fps: int) -> float | None:
    url = "data:video/mp4;base64," + base64.b64encode(clip.read_bytes()).decode()
    r = client.chat.completions.create(
        model=model, temperature=0, max_tokens=1, logprobs=True, top_logprobs=10,
        extra_body={"chat_template_kwargs": {"enable_thinking": False},   # no <think> before the answer
                    "mm_processor_kwargs": {"fps": fps}},                 # vLLM 0.12; >= 0.19 reads --media-io-kwargs
        messages=[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}},
                                               {"type": "text", "text": prompt}]}])
    return p_yes(r.choices[0])


def segments(windows: list, threshold: float) -> list:
    """[[t0, t1, p], ...] (scored windows in time order) -> merged positive runs [[t0, t1, max p], ...]."""
    out = []
    for t0, t1, p in windows:
        if p is None or p < threshold:
            continue
        if out and abs(out[-1][1] - t0) < 1e-6:
            out[-1][1], out[-1][2] = t1, max(out[-1][2], p)
        else:
            out.append([t0, t1, p])
    return out


def label_video(client, model: str, video: Path, work: Path, prompt: str, lab: dict) -> dict:
    """{"windows": [[t0, t1, p or None], ...], "errors": n}; the clips are deleted afterwards."""
    w, fps = float(lab.get("window_s", 8)), int(lab.get("fps", 4))
    dur = duration(video)
    clips = cut_clips(video, work, w, fps)

    def one(clip):
        try:
            return ask(client, model, clip, prompt, fps)
        except Exception as e:  # noqa: BLE001 -- a failed window is reported, never guessed
            print(f"    window {clip.stem}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return None

    with ThreadPoolExecutor(int(lab.get("concurrency", 16))) as ex:
        scores = list(ex.map(one, clips))
    shutil.rmtree(work, ignore_errors=True)
    wins = [[round(i * w, 3), round(min((i + 1) * w, dur), 3), None if p is None else round(p, 4)]
            for i, p in enumerate(scores)]
    return {"windows": wins, "errors": sum(p is None for p in scores)}


def save_clips(video: Path, segs: list, out_dir: Path) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for t0, t1, _ in segs:
        p = out_dir / f"{video.stem}_{t0:07.1f}-{t1:07.1f}.mp4"
        if not p.is_file():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t0), "-i", str(video), "-t", str(t1 - t0), "-an",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(p)], check=True)
        paths.append(p)
    return paths


def run(rows: list, videos: dict, run_dir: Path, plan: dict, cfg: dict) -> list:
    """rows: approved CSV rows; videos: {video_id: Path or "ERROR ..."}. Writes windows.csv, labels.csv and
    segments/; per-video results are cached in labels/<id>.json, so a resumed run labels only the new videos."""
    from openai import OpenAI

    lab, ep = cfg["label"], cfg["endpoints"]["labeller"]
    client = OpenAI(base_url=ep["url"], api_key="EMPTY", timeout=600, max_retries=2)
    prompt, thr = prompt_for(plan, float(lab.get("window_s", 8))), float(lab.get("threshold", 0.5))
    (run_dir / "labels").mkdir(exist_ok=True)
    (run_dir / "label_prompt.txt").write_text(prompt + "\n")
    out = []
    for i, r in enumerate(rows, 1):
        vid, src = r["video_id"], videos.get(r["video_id"], "ERROR not downloaded")
        row = {"video_id": vid, "url": r.get("url", ""), "title": r.get("title", ""), "positive": "",
               "max_score": "", "positive_seconds": "", "segments": "", "clips": "", "error": ""}
        if not isinstance(src, Path):
            out.append({**row, "error": str(src).removeprefix("ERROR ")})
            continue
        cache = run_dir / "labels" / f"{vid}.json"
        if cache.is_file():
            res = json.loads(cache.read_text())
        else:
            print(f"  labelling {i}/{len(rows)} {vid} ...", flush=True)
            try:
                res = label_video(client, ep["model"], src, run_dir / "work" / vid, prompt, lab)
            except Exception as e:  # noqa: BLE001 -- e.g. a broken video file
                out.append({**row, "error": f"{type(e).__name__}: {str(e)[:200]}"})
                continue
            cache.write_text(json.dumps(res))
        segs = segments(res["windows"], thr)
        clips = save_clips(src, segs, run_dir / "segments") if lab.get("save_clips", True) and segs else []
        scored = [p for _, _, p in res["windows"] if p is not None]
        out.append({**row, "positive": bool(segs), "max_score": max(scored) if scored else "",
                    "positive_seconds": round(sum(t1 - t0 for t0, t1, _ in segs), 1),
                    "segments": json.dumps([[t0, t1, round(p, 3)] for t0, t1, p in segs]), "clips": len(clips),
                    "error": f"{res['errors']} windows not answered" if res["errors"] else ""})
    shutil.rmtree(run_dir / "work", ignore_errors=True)
    _write(run_dir / "labels.csv", out)
    _write(run_dir / "windows.csv", [
        {"video_id": vid, "t0": t0, "t1": t1, "p_yes": "" if p is None else p}
        for vid in (o["video_id"] for o in out) if (run_dir / "labels" / f"{vid}.json").is_file()
        for t0, t1, p in json.loads((run_dir / "labels" / f"{vid}.json").read_text())["windows"]])
    return out


def _write(path: Path, rows: list) -> None:
    with open(path, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
