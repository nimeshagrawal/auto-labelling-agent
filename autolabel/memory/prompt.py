"""Few-shot prompt building within each model's context length.

prompt = examples header + one line per retrieved example (+ optional keyframe image per example) + base spec
prompt (question, look-alikes, the feedback loop's prompt notes, answer format).

Budget (registry entry params.context, all in tokens):
  max_model_len   the server's --max-model-len
  clip_tokens     one window clip in video mode (Qwen3-VL, 4 s at 4 fps, 360p: ~1.8k measured, 2000 configured)
  image_tokens    one image (a frame in images mode, or an example keyframe)
  max_images      images the server accepts per prompt (--limit-mm-per-prompt); in images mode the window's own
                  frames use them first
  margin          safety margin for chat template tokens and estimator error (default 256)
  tokenizer       optional local tokenizer dir (loaded offline only); else chars / 3.5
Text budget = max_model_len - media (clip or frames) - output tokens (params.max_tokens) - margin. Examples are
dropped lowest-similarity first until the text fits; images are added to the most similar kept examples while they
fit and the per-prompt image limit allows. The base prompt is never cut: if it alone does not fit, the window gets
no examples (and is flagged over_budget when even that does not fit).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

CHARS_PER_TOKEN = 3.5
DEFAULT_CONTEXT = {"max_model_len": 8192, "clip_tokens": 2000, "image_tokens": 256, "max_images": 0, "margin": 256}
IMAGE_MARKER = "Reference image {j} (example {n}):"
CLIP_MARKER = "Clip to label:"
_TOKENIZERS: dict[str, object] = {}


def estimate_tokens(text: str) -> int:
    """Cheap upper-ish estimate: chars / 3.5 (English prompt text runs ~4 chars per token)."""
    return int(math.ceil(len(text or "") / CHARS_PER_TOKEN))


def token_counter(entry):
    """Token counter for a registry entry: its local tokenizer (offline only) if configured, else the estimate."""
    path = ((entry.params or {}).get("context") or {}).get("tokenizer") if entry is not None else None
    if not path:
        return estimate_tokens
    if path not in _TOKENIZERS:
        try:
            from transformers import AutoTokenizer

            _TOKENIZERS[path] = AutoTokenizer.from_pretrained(path, local_files_only=True)
        except Exception as e:  # noqa: BLE001 - offline and optional: fall back to the estimate
            log.warning("tokenizer %s unavailable offline (%s); estimating chars/%.1f", path, e, CHARS_PER_TOKEN)
            _TOKENIZERS[path] = None
    tok = _TOKENIZERS[path]
    if tok is None:
        return estimate_tokens
    return lambda text: len(tok.encode(text or "", add_special_tokens=False))


@dataclass
class Budget:
    max_model_len: int
    media_tokens: int        # the window being labelled: one clip, or its frames
    output_tokens: int
    margin: int
    image_tokens: int        # one example keyframe
    max_images: int          # example images the server still accepts in this prompt

    @property
    def text_tokens(self) -> int:
        return self.max_model_len - self.media_tokens - self.output_tokens - self.margin


def budget_for(entry, params: dict | None = None, window_s: float = 4.0, fps: int = 4) -> Budget:
    """Budget of one classify_windows prompt for a registry entry (params: request params, override the entry's)."""
    p = {**(entry.params or {}), **(params or {})}
    c = {**DEFAULT_CONTEXT, **((entry.params or {}).get("context") or {})}
    img = int(c["image_tokens"])
    limit = int(c["max_images"])
    if p.get("mode", "video") == "images":
        n = int(p.get("n_frames", 16)) or int(round(window_s * fps))
        media, limit = n * img, max(0, limit - n)
    else:   # clip_tokens is measured on a 16-frame clip (4 s at 4 fps); denser / longer windows cost more
        media = int(round(int(c["clip_tokens"]) * max(1.0, window_s * fps / 16)))
    return Budget(max_model_len=int(c["max_model_len"]), media_tokens=media,
                  output_tokens=int(p.get("max_tokens", 24)), margin=int(c["margin"]), image_tokens=img,
                  max_images=limit)


@dataclass
class Example:
    id: str
    text: str
    sim: float
    keyframe: str | None = None


@dataclass
class WindowPrompt:
    text: str
    images: list[dict] = field(default_factory=list)   # [{"path", "marker"}] in content order, before the clip
    example_ids: list[str] = field(default_factory=list)
    sims: list[float] = field(default_factory=list)
    tokens: int = 0             # estimated whole-request tokens (media + text + images + output + margin)
    over_budget: bool = False

    @property
    def hash(self) -> str | None:
        """Identity of the per-window request (None = the plain base prompt, which the stage key already covers)."""
        if not self.example_ids:
            return None
        blob = {"text": self.text, "images": [i["path"] for i in self.images]}
        return hashlib.sha1(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]

    def request(self) -> dict:
        """What the VLM adapter receives per window (params.window_prompts[i])."""
        return {"prompt": self.text, "images": [dict(i) for i in self.images], "examples": list(self.example_ids)}


def compose(base: str, lines: list[str], header: str, image_of: dict[int, int]) -> str:
    if not lines:
        return base
    body = [header]
    for n, line in enumerate(lines, 1):
        tag = f" (reference image {image_of[n - 1]})" if (n - 1) in image_of else ""
        body.append(f"{n}. {line}{tag}")
    return "\n".join(body) + "\n\n" + base


def build_prompt(base: str, examples: list[Example], budget: Budget, *, header: str, count=estimate_tokens,
                 max_example_images: int = 0) -> WindowPrompt:
    """Base prompt + as many examples as fit (most similar first), then keyframes while they fit."""
    fixed = budget.media_tokens + budget.output_tokens + budget.margin
    ex = sorted(examples, key=lambda e: -e.sim)

    def total(n: int, image_of: dict[int, int]) -> int:
        t = fixed + count(compose(base, [e.text for e in ex[:n]], header, image_of))
        for k, j in image_of.items():
            t += budget.image_tokens + count(IMAGE_MARKER.format(j=j, n=k + 1))
        if image_of:
            t += count(CLIP_MARKER)
        return t

    n = len(ex)
    while n > 0 and total(n, {}) > budget.max_model_len:
        n -= 1   # drop the lowest-similarity example first
    if n == 0:
        t = fixed + count(base)
        return WindowPrompt(text=base, tokens=t, over_budget=t > budget.max_model_len)
    image_of: dict[int, int] = {}
    room = min(int(max_example_images), budget.max_images)
    for k in range(n):
        if len(image_of) >= room:
            break
        kf = ex[k].keyframe
        if not kf or not Path(kf).is_file():
            continue
        trial = {**image_of, k: len(image_of) + 1}
        if total(n, trial) <= budget.max_model_len:
            image_of = trial
        else:
            break
    text = compose(base, [e.text for e in ex[:n]], header, image_of)
    images = [{"path": ex[k].keyframe, "marker": IMAGE_MARKER.format(j=j, n=k + 1)}
              for k, j in sorted(image_of.items(), key=lambda kv: kv[1])]
    return WindowPrompt(text=text, images=images, example_ids=[e.id for e in ex[:n]], sims=[e.sim for e in ex[:n]],
                        tokens=total(n, image_of))
