"""VLM adapter: a vLLM container (OpenAI API) classifies windows and answers text prompts.

Why an in-process adapter instead of a model-server container: vLLM already does the batching, KV cache and
HTTP serving, so all that is left is building the multimodal message and reading the answer. Three details
matter (all measured in the shaving trials):
  * vLLM samples video at 2 fps unless `mm_processor_kwargs.fps` is passed, so every video request carries it
    (project rule: >= 4 fps; a 4 s 360p clip costs ~1.8k prompt tokens at 4 fps vs ~0.9k at 2 fps). Exception,
    params.fps_kwarg false (Tarsier2): the model reads every frame of the clip, cut at the concept's fps. Images
    mode obeys the same rule: an n_frames too small for the window is refused, a sparse window is an ERR.
  * The score is p(yes) from the first answer token whose top-10 logprobs put > 5% mass on yes/no, a continuous
    signal for thresholds and calibration; the yes/no text is only the fallback when logprobs are missing.
  * The container reads media only under --allowed-local-media-path (AUTOLABEL_MOUNT, default /data), so clips and frames are sent as
    absolute file:// URLs and anything elsewhere is rejected here with a clear error.
Per-window prompts (feedback memory, autolabel.memory): params.window_prompts, aligned with the windows, holds
None (use params.prompt) or {"prompt", "images": [{"path", "marker"}]} per window. Example keyframes go before the
window's own media, each after its marker text ("Reference image 1 (example 2):"), then "Clip to label:"; the
prompt text names which example each image belongs to. The executor's token budget already fits them into the
model's context length and the server's per-prompt image limit.
Answers follow "<yes|no>; <activity>; <attribute>" (ConceptSpec.vlm_prompt) and are parsed against the vocab
dict from Ctx.vlm_vocab() with the same rules as ConceptSpec.parse_vlm_answer, so no spec object is needed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import APIConnectionError, AsyncOpenAI

from autolabel.media.video import clip_path, window_frames
from autolabel.memory.prompt import CLIP_MARKER
from autolabel.models.adapters.base import Adapter
from autolabel.models.contract import WindowResult

log = logging.getLogger(__name__)

MIN_FPS = 4             # project rule: never sample video below 4 fps
YESNO_MIN_MASS = 0.05   # a token "answers" yes/no once its top logprobs give yes+no more than this
# An answer with neither a yes/no word nor yes/no mass in its first tokens (free prose such as "Based on the frames,
# the person is opening the dishwasher", seen on 9% of RS clip windows, 2026-11-06) is asked once more in the same
# conversation for one word; its p(yes) becomes the window score instead of a failed window.
FOLLOW_UP = "Answer with one word: yes or no."


def _get(o, key: str, default=None):
    """Field access for both OpenAI response objects and plain dicts."""
    if o is None:
        return default
    return o.get(key, default) if isinstance(o, dict) else getattr(o, key, default)


def _num(x) -> int | float:
    x = float(x)
    return int(x) if x.is_integer() else x


def p_yes_from_logprobs(tokens, min_mass: float = YESNO_MIN_MASS) -> float | None:
    """y / (y + n) at the first generated token whose top logprobs put more than `min_mass` on yes + no."""
    for t in tokens or []:
        y = n = 0.0
        for c in _get(t, "top_logprobs") or []:
            word = str(_get(c, "token", "")).strip().lower()
            if word == "yes":
                y += math.exp(_get(c, "logprob"))
            elif word == "no":
                n += math.exp(_get(c, "logprob"))
        if y + n > min_mass:
            return y / (y + n)
    return None


def parse_answer(text: str, vocab: dict | None) -> tuple[bool | None, str | None, dict]:
    """'<yes|no>; <activity>; <attr>' -> (yes, activity, {attr: value}), same rules as ConceptSpec.parse_vlm_answer
    except that yes/no must be a whole word ("Not sure" is undecided, not a no).

    vocab = {"positive_label", "hard_negatives": [...], "attribute": name | None, "attribute_values": [...]};
    without a vocab only yes/no is parsed (activity None).
    """
    parts = [p.strip().strip(".").lower() for p in (text or "").replace("\n", ";").split(";") if p.strip()]
    yes = None
    if parts:
        word = re.match(r"(yes|no)\b", parts[0])
        yes = None if word is None else word.group(1) == "yes"
    if vocab is None:
        return yes, None, {}
    activity = "other"
    if len(parts) > 1:
        act = parts[1].replace(" ", "_")
        known = [k for k in [vocab.get("positive_label"), *(vocab.get("hard_negatives") or [])] if k]
        activity = act if act in known else next((k for k in known if k in act), "other")
    attrs: dict = {}
    name, vals = vocab.get("attribute"), list(vocab.get("attribute_values") or [])
    if name and len(parts) > 2:
        v = parts[2].replace(" ", "_")
        attrs[name] = v if v in vals else next((x for x in vals if x in v), None)
    return yes, activity, attrs


def extract_json(text: str) -> dict | None:
    """First balanced {...} block in `text` that parses as a JSON object (prose and ``` fences around it are fine)."""
    text = text or ""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
        start = text.find("{", start + 1)
    return None


def subsample(items: list, n: int) -> list:
    """At most n items spread uniformly over the list (first and last kept)."""
    if n <= 0 or len(items) <= n:
        return list(items)
    if n == 1:
        return [items[len(items) // 2]]
    return [items[round(k * (len(items) - 1) / (n - 1))] for k in range(n)]


def _run_sync(coro):
    """asyncio.run, also from code that already runs an event loop (notebooks, async callers)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


class VLMAdapter(Adapter):
    """Registry entries of kind openai_vlm. params: served_name, mode (video|images), fps, n_frames, concurrency,
    max_tokens; optional timeout_s, retries, retry_wait_s, unreachable_after, media_root, api_key."""

    def __init__(self, entry, cfg, paths, registry=None):
        super().__init__(entry, cfg, paths, registry)
        p = entry.params
        if not entry.endpoint:
            raise ValueError(f"{entry.id}: openai_vlm entries need an endpoint (e.g. http://localhost:8021/v1)")
        if "served_name" not in p:
            raise ValueError(f"{entry.id}: params.served_name (vLLM --served-model-name) is required")
        self.served = p["served_name"]
        self.concurrency = int(p.get("concurrency", 8))
        self.timeout_s = float(p.get("timeout_s", 600))
        self.retries = int(p.get("retries", 2))               # connection errors only; HTTP errors are final
        self.retry_wait_s = float(p.get("retry_wait_s", 2.0))
        # this many jobs in a row failing on connection errors = the server is down (e.g. vLLM shut itself down after
        # a CUDA out-of-memory): the remaining jobs of the request fail at once instead of each retrying, so a label
        # run stops in seconds instead of grinding through hours of retries (seen on GPU1, 2026-11-03)
        self.unreachable_after = int(p.get("unreachable_after", 8))
        # = the vLLM container's --allowed-local-media-path: the compose file mounts AUTOLABEL_MOUNT (default /data)
        self.media_root = Path(p.get("media_root") or os.environ.get("AUTOLABEL_MOUNT") or "/data").resolve()

    # ---- OpenAI plumbing -------------------------------------------------------------------------------
    def _client(self) -> AsyncOpenAI:
        # one client per call: httpx connections are bound to the event loop that opened them
        return AsyncOpenAI(base_url=self.entry.endpoint, api_key=self.entry.params.get("api_key", "EMPTY"),
                           timeout=self.timeout_s, max_retries=0)

    async def _complete(self, client, sem, messages: list, max_tokens: int, logprobs: bool = True,
                        extra_body: dict | None = None) -> dict:
        kw: dict = dict(model=self.served, messages=messages, max_tokens=max_tokens, temperature=0)
        if logprobs:
            kw.update(logprobs=True, top_logprobs=10)
        if extra_body:
            kw["extra_body"] = extra_body
        async with sem:
            for attempt in range(self.retries + 1):
                try:
                    r = await client.chat.completions.create(**kw)
                    break
                except APIConnectionError as e:
                    if attempt >= self.retries:
                        raise
                    log.warning("%s: connection error (%s), retry %d/%d", self.entry.id, e, attempt + 1, self.retries)
                    await asyncio.sleep(self.retry_wait_s * (attempt + 1))
        ch = r.choices[0]
        usage = _get(r, "usage")
        return {"text": (_get(_get(ch, "message"), "content") or "").strip(),
                "p_yes": p_yes_from_logprobs(_get(_get(ch, "logprobs"), "content")) if logprobs else None,
                "prompt_tokens": _get(usage, "prompt_tokens"), "completion_tokens": _get(usage, "completion_tokens")}

    def _run_all(self, jobs: list) -> list[dict]:
        """Run chat jobs concurrently (semaphore = params.concurrency). A job is a kwargs dict for _complete or an
        Exception prepared while building it; every failure becomes {"error": msg} for that job only."""
        async def main():
            client, sem = self._client(), asyncio.Semaphore(self.concurrency)
            down = {"run": 0}   # consecutive jobs that failed on connection errors

            async def one(job):
                if isinstance(job, Exception):
                    return {"error": str(job)}
                if self.unreachable_after and down["run"] >= self.unreachable_after:
                    return {"error": f"{self.entry.id} unreachable at {self.entry.endpoint}: "
                                     f"{down['run']} requests in a row failed to connect"}
                try:
                    out = await self._complete(client, sem, **job)
                    down["run"] = 0
                    return out
                except APIConnectionError as e:
                    down["run"] += 1
                    return {"error": f"{type(e).__name__}: {e}"}
                except Exception as e:  # per-window failure must not sink the batch
                    return {"error": f"{type(e).__name__}: {e}"}

            try:
                return await asyncio.gather(*(one(j) for j in jobs))
            finally:
                await client.close()

        return list(_run_sync(main())) if jobs else []

    # ---- media -------------------------------------------------------------------------------------------
    def _url(self, path: str | Path) -> str:
        p = Path(path).resolve()
        if p != self.media_root and self.media_root not in p.parents:
            raise ValueError(f"{p} is outside {self.media_root}: the vLLM container only reads "
                             f"--allowed-local-media-path {self.media_root}")
        return "file://" + str(p)

    @staticmethod
    def _pick_clip(clips_dir: str | None, fallback_dir: str | None, wid: int) -> tuple[Path | None, str]:
        """Primary clip (e.g. the detector crop) if it exists and is non-empty, else the fallback (whole frame)."""
        for d, src in ((clips_dir, "primary"), (fallback_dir, "fallback")):
            if d:
                c = clip_path(d, wid)
                if c.is_file() and c.stat().st_size > 0:
                    return c, src
        return None, "missing"

    @staticmethod
    def _window_ids(req) -> list[int]:
        if req.window_ids:
            if len(req.window_ids) != len(req.windows):
                raise ValueError(f"{len(req.window_ids)} window_ids for {len(req.windows)} windows")
            return list(req.window_ids)
        # grid convention: window i covers [i*w, (i+1)*w)
        return [int(round(t0 / (t1 - t0))) if t1 > t0 else 0 for t0, t1 in req.windows]

    def _example_content(self, wp: dict | None) -> list[dict]:
        """Example keyframes (marker text + image each) and the clip marker; [] without example images."""
        imgs = (wp or {}).get("images") or []
        if not imgs:
            return []
        out: list[dict] = []
        for j, im in enumerate(imgs, 1):
            out.append({"type": "text", "text": im.get("marker") or f"Reference image {j}:"})
            out.append({"type": "image_url", "image_url": {"url": self._url(im["path"])}})
        out.append({"type": "text", "text": CLIP_MARKER})
        return out

    @staticmethod
    def _window_prompts(req) -> list:
        wps = req.params.get("window_prompts")
        if wps is None:
            return [None] * len(req.windows)
        if len(wps) != len(req.windows):
            raise ValueError(f"{len(wps)} window_prompts for {len(req.windows)} windows")
        return list(wps)

    @staticmethod
    def _score(p_yes: float | None, yes: bool | None) -> float | None:
        return p_yes if p_yes is not None else (None if yes is None else float(yes))

    @staticmethod
    def _text_messages(text: str, system: str | None = None) -> list[dict]:
        return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]

    # ---- tasks -------------------------------------------------------------------------------------------
    def classify_windows(self, req):
        p = {**self.entry.params, **req.params}
        prompt = req.params.get("prompt")
        if not prompt:
            raise ValueError("classify_windows needs params.prompt (Ctx.vlm_prompt())")
        mode, vocab = p.get("mode", "video"), req.params.get("vocab")
        max_tokens = int(p.get("max_tokens", 24))
        fallback = req.params.get("fallback_clips_dir")
        wps = self._window_prompts(req)
        jobs: list = []
        sources: list[str] = []
        fps = None
        if mode == "video":
            # stage param first; else the denser of the registry default and the concept's frame rate, so a
            # short-action concept at fps 8 is not sampled at the entry's 4 fps
            fps = _num(req.params.get("fps") or max(float(self.entry.params.get("fps") or 0), float(req.fps or 0)))
            if fps < MIN_FPS:
                raise ValueError(f"fps={fps} < {MIN_FPS}: video must be sampled at >= {MIN_FPS} fps")
            if not req.clips_dir and not fallback:
                raise ValueError("classify_windows (mode video) needs clips_dir")
            extra = {"mm_processor_kwargs": {"fps": fps}}   # vLLM silently uses 2 fps without it
            if p.get("fps_kwarg", True) is False:
                # Qwen2-VL-family processors (Tarsier2) read every frame of the clip, which the executor cuts at the
                # concept's fps, and vLLM 0.12's Tarsier2 processor fails (HTTP 500) on an fps kwarg: send none
                if float(req.fps or 0) < MIN_FPS:
                    raise ValueError(f"clips at {req.fps} fps < {MIN_FPS}: this model reads the clip's own frame rate")
                extra = None
            for wid, wp in zip(self._window_ids(req), wps):
                clip, src = self._pick_clip(req.clips_dir, fallback, wid)
                sources.append(src)
                try:
                    if clip is None:
                        raise FileNotFoundError(f"no clip {wid:05d}.mp4 in {req.clips_dir}"
                                                + (f" or {fallback}" if fallback else ""))
                    content = self._example_content(wp) + [
                        {"type": "video_url", "video_url": {"url": self._url(clip)}},
                        {"type": "text", "text": (wp or {}).get("prompt") or prompt}]
                except (OSError, ValueError) as e:
                    jobs.append(e)
                    continue
                jobs.append({"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                             "extra_body": extra})
        elif mode == "images":
            if not req.frames_dir:
                raise ValueError("classify_windows (mode images) needs frames_dir")
            n = int(p.get("n_frames", 16))
            longest = max((t1 - t0 for t0, t1 in req.windows), default=0.0)
            if n > 0 and n < MIN_FPS * longest - 1e-9:   # a config error: every window would break the rule
                raise ValueError(f"n_frames={n} samples a {longest:g}s window at {n / longest:.3g} fps < {MIN_FPS}: "
                                 f"set params.n_frames >= {math.ceil(MIN_FPS * longest - 1e-9)} (or 0 = every frame)")
            for (t0, t1), wp in zip(req.windows, wps):
                frames = subsample(window_frames(req.frames_dir, req.fps, t0, t1), n)
                sources.append("frames")
                try:
                    if not frames:
                        raise FileNotFoundError(f"no frames for [{t0:g}, {t1:g}) s in {req.frames_dir}")
                    rate = len(frames) / (t1 - t0)
                    if rate < MIN_FPS - 1e-9:   # e.g. frames extracted below 4 fps or missing: ERR, never a guess
                        raise ValueError(f"{len(frames)} frames for a {t1 - t0:g}s window = {rate:.3g} fps "
                                         f"(< {MIN_FPS}) in {req.frames_dir}")
                    # same preamble as the trials: the prompt says "clip", the model sees separate images
                    head = (f"These are {len(frames)} consecutive frames ({rate:g} per second) "
                            f"from a {t1 - t0:g}-second clip.\n")
                    content = self._example_content(wp)
                    content += [{"type": "image_url", "image_url": {"url": self._url(f)}} for f in frames]
                    content.append({"type": "text", "text": head + ((wp or {}).get("prompt") or prompt)})
                except (OSError, ValueError) as e:
                    jobs.append(e)
                    continue
                jobs.append({"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens})
        else:
            raise ValueError(f"unknown mode {mode!r} (video | images)")

        outs = self._run_all(jobs)
        outs = self._follow_up(jobs, outs, vocab)
        results = []
        for (t0, t1), src, o in zip(req.windows, sources, outs):
            if "error" in o:
                results.append(WindowResult(t0=t0, t1=t1, score=None, text=f"ERR {o['error'][:300]}",
                                            attributes={"clip_source": src}))
                continue
            yes, activity, attrs = parse_answer(o["text"], vocab)
            results.append(WindowResult(t0=t0, t1=t1, score=self._score(o["p_yes"], yes), label=activity,
                                        attributes={**attrs, "clip_source": src}, text=o["text"]))
        artifacts = {"mode": mode, "fps": fps, "n_errors": sum("error" in o for o in outs),
                     "n_follow_up": sum(bool(o.get("follow_up")) for o in outs),
                     "n_fallback": sources.count("fallback"), "n_window_prompts": sum(w is not None for w in wps),
                     "prompt_tokens": [o.get("prompt_tokens") for o in outs],   # per window: shows the real fps cost
                     "completion_tokens": sum(o.get("completion_tokens") or 0 for o in outs)}
        return results, artifacts

    def _follow_up(self, jobs: list, outs: list[dict], vocab) -> list[dict]:
        """Re-ask the undecided answers (no yes/no word, no yes/no logprob mass) for one word, in the same chat."""
        idx = [i for i, (j, o) in enumerate(zip(jobs, outs)) if isinstance(j, dict) and "error" not in o
               and o.get("p_yes") is None and parse_answer(o.get("text", ""), vocab)[0] is None]
        if not idx:
            return outs
        more = self._run_all([{**jobs[i], "max_tokens": 3,
                               "messages": jobs[i]["messages"] + [{"role": "assistant", "content": outs[i]["text"]},
                                                                  {"role": "user", "content": FOLLOW_UP}]}
                              for i in idx])
        outs = list(outs)
        for i, o in zip(idx, more):
            if "error" not in o:
                yes = parse_answer(o["text"], None)[0]
                if o.get("p_yes") is not None or yes is not None:
                    outs[i] = {**outs[i], "p_yes": o.get("p_yes") if o.get("p_yes") is not None else float(yes),
                               "text": f"{o['text']}; {outs[i]['text']}", "follow_up": True}
        return outs

    def text_yesno(self, req):
        if not req.texts:
            raise ValueError("text_yesno needs texts")
        max_tokens, system = int(req.params.get("max_tokens", 3)), req.params.get("system")
        outs = self._run_all([{"messages": self._text_messages(t, system), "max_tokens": max_tokens}
                              for t in req.texts])
        results = []
        for o in outs:
            if "error" in o:
                results.append(WindowResult(score=None, text=f"ERR {o['error'][:300]}"))
                continue
            yes, _, _ = parse_answer(o["text"], None)
            results.append(WindowResult(score=self._score(o["p_yes"], yes), text=o["text"]))
        return results, {"n_errors": sum("error" in o for o in outs),
                         "prompt_tokens": sum(o.get("prompt_tokens") or 0 for o in outs)}

    def chat_json(self, req):
        if not req.texts:
            raise ValueError("chat_json needs texts[0]")
        job = {"messages": self._text_messages(req.texts[0], req.params.get("system")),
               "max_tokens": int(req.params.get("max_tokens", 2048)), "logprobs": False}
        o = self._run_all([job])[0]
        if "error" in o:
            return [WindowResult(text=f"ERR {o['error'][:300]}")], {"json": None}
        return [WindowResult(text=o["text"])], {"json": extract_json(o["text"]),
                                                "prompt_tokens": o.get("prompt_tokens"),
                                                "completion_tokens": o.get("completion_tokens")}
