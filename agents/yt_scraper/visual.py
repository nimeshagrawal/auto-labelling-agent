"""Visual check after the text screen: does the video actually show hands doing something?

Titles and descriptions cannot tell a demo from a talking head, a TV ad, a product showcase or an animation. On a
reviewer-approved scrape of 148 cleaning-action videos (2026-11-25), the text screen's confidence ranked them no
better than chance (AUC 0.51) against labels made from frames, and only 47% showed hands-on footage.

YouTube serves three auto-generated frames of every video (hq1-3.jpg, spread through it) without sign-in, ~15 KB
each, so nothing is downloaded and yt-dlp's bot check is not involved. The LLM sees one frame at a time and answers
one letter; p(letter) comes from the first token's logprobs:
    A real hands-on task   B talking / presenting   C product shot, logo or text screen
    D animation or CGI     E close-up with no hand   F other
Video score = the highest p(A) over its frames. Measured on those 148 videos (our benchmark log s19): AUC 0.93 with
Reviso-9B, 0.86 with Qwen3-VL-8B; at the default 0.9 the kept set went from 47% hands-on to 72-73%, keeping 91-96%
of the good videos.

Fail-safe: a frame that cannot be fetched or judged (endpoint without vision, no letter in the answer) does not
count against the video; a video with no judged frame keeps its text verdict and says "not checked". After
MAX_ERRORS failed requests in a row the check stops for the run.

    SCRAPER_VISUAL=0                turn it off
    SCRAPER_VISUAL_MIN=0.9          minimum score to keep a video
    VISION_LLM_BASE_URL / VISION_LLM_MODEL   another OpenAI-compatible VLM (default: LLM_BASE_URL / LLM_MODEL)
"""
import base64
import logging
import math
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger(__name__)

FRAMES = ("hq1", "hq2", "hq3")
THUMB_URL = "https://i.ytimg.com/vi/{video_id}/{name}.jpg"
LETTERS = "ABCDEF"
NAMES = {"A": "hands-on", "B": "talking", "C": "product/graphic", "D": "animation", "E": "close-up, no hands",
         "F": "other"}
WORKERS = 8
MAX_ERRORS = 5

PROMPT = """This is one frame of a YouTube video found when searching for this action:
{definition}

Which best describes the frame? Answer with one letter only.
A: real footage of a person's hands or body doing a hands-on task (cleaning, washing, wiping, pouring, handling the item)
B: a person talking to the camera or presenting, not doing a task with their hands
C: a product shot, packaging held up to the camera, a logo, or a text/graphic screen
D: animation, a cartoon, or computer graphics
E: a close-up of objects or a surface with no hand or person visible
F: something else"""


def enabled() -> bool:
    return os.getenv("SCRAPER_VISUAL", "1").strip().lower() not in ("0", "false", "off", "no", "")


def min_score() -> float:
    return float(os.getenv("SCRAPER_VISUAL_MIN", "0.9"))


def _client():
    from openai import OpenAI

    base = os.getenv("VISION_LLM_BASE_URL") or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    model = os.getenv("VISION_LLM_MODEL") or os.getenv("LLM_MODEL", "qwen3.5:2b")
    return OpenAI(base_url=base, api_key=os.getenv("LLM_API_KEY", "EMPTY"),
                  timeout=float(os.getenv("LLM_TIMEOUT_S", "300"))), model


def fetch_frame(video_id: str, name: str, timeout: float = 15.0) -> bytes:
    with urllib.request.urlopen(THUMB_URL.format(video_id=video_id, name=name), timeout=timeout) as r:
        return r.read()


def letter_probs(choice) -> dict | None:
    """{letter: p} from the first answer token's top logprobs; one-hot from the text when the server returns no
    logprobs; None when the answer holds no letter A-F (e.g. a model that starts with <think>)."""
    lp = getattr(choice, "logprobs", None)
    first = (getattr(lp, "content", None) or [None])[0]
    if first is not None:
        p = {k: 0.0 for k in LETTERS}
        for t in first.top_logprobs or []:
            k = t.token.strip().upper()[:1]
            if k in p and t.token.strip().upper() == k:
                p[k] += math.exp(t.logprob)
        s = sum(p.values())
        if s > 0:
            return {k: v / s for k, v in p.items()}
    text = (choice.message.content or "").strip().upper()[:1]
    return {k: float(k == text) for k in LETTERS} if text in LETTERS else None


def judge_frame(client, model: str, image: bytes, definition: str) -> dict | None:
    r = client.chat.completions.create(
        model=model, temperature=0, max_tokens=1, logprobs=True, top_logprobs=20,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},   # as common/llm.py: no <think> first
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode()}},
            {"type": "text", "text": PROMPT.format(definition=definition)}]}])
    return letter_probs(r.choices[0])


class _Breaker:
    """Stops calling the model after MAX_ERRORS failed requests in a row (endpoint down or without vision)."""

    def __init__(self):
        self.errors, self.last = 0, ""

    @property
    def open(self) -> bool:
        return self.errors >= MAX_ERRORS


def check_video(client, model: str, video_id: str, definition: str, breaker: _Breaker) -> dict:
    """{"score": max p(A) or None, "frames": "hands-on 0.99, talking, product/graphic"}."""
    probs = []
    for name in FRAMES:
        if breaker.open:
            break
        try:
            p = judge_frame(client, model, fetch_frame(video_id, name), definition)
            breaker.errors = 0
        except Exception as e:   # noqa: BLE001 -- one frame never fails the video
            breaker.errors += 1
            breaker.last = f"{type(e).__name__}: {e}"[:200]
            p = None
        if p is not None:
            probs.append(p)
    if not probs:
        return {"score": None, "frames": ""}
    labels = []
    for p in probs:
        top = max(p, key=p.get)
        labels.append(f"{NAMES[top]} {p[top]:.2f}" if top == "A" else NAMES[top])
    return {"score": max(p["A"] for p in probs), "frames": ", ".join(labels)}


def screen(rows: list[dict], definition: str) -> tuple[list[dict], dict]:
    """Check the text-relevant rows not checked yet; rows below min_score() become relevant=False.
    Returns (rows, {"checked", "dropped", "unchecked", "error"})."""
    todo = [r for r in rows if r.get("relevant") and "visual_score" not in r]
    stats = {"checked": 0, "dropped": 0, "unchecked": 0, "error": ""}
    if not todo:
        return rows, stats
    client, model = _client()
    breaker, thr = _Breaker(), min_score()
    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(lambda r: check_video(client, model, r["video_id"], definition, breaker), todo))
    for r, res in zip(todo, results):
        r["visual_frames"] = res["frames"]
        if res["score"] is None:
            r["visual_score"] = ""
            r["reason"] = f"{r.get('reason', '')} (visual: not checked)".strip()
            stats["unchecked"] += 1
            continue
        r["visual_score"] = round(res["score"], 3)
        stats["checked"] += 1
        if res["score"] < thr:
            r.update(relevant=False, reason=f"visual: no hands-on frame ({res['frames']})")
            stats["dropped"] += 1
    stats["error"] = breaker.last if breaker.open or stats["unchecked"] else ""
    if stats["unchecked"]:
        log.warning("visual check skipped %d videos (%s)", stats["unchecked"], stats["error"] or "no letter answered")
    return rows, stats
