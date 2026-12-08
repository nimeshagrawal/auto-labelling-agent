"""Crop checker: a second opinion on every candidate box, from a VLM that sees a crop around it.

Zero-shot detectors find most objects of a new class but flood false boxes on images without it and confuse
look-alike classes (broom / mop / dustpan). The checker crops each candidate box (25% context, at most 448 px) and
asks a multiple-choice question: which of the classes, or none, is in the centre of the crop? The answer letter's
probability comes from the first token's logprobs, and a box's score per class becomes det_score x p(class), so a
box can also change class.

Measured on a 5,363-image GT set (broom / mop / dustpan, scored on held-out recording sessions, our benchmark log s15):
box F1 at IoU >= 0.5 of the candidates as detected 0.39, x zero-shot Qwen3-VL 0.43, x SigLIP head 0.57, x Qwen3-VL
LoRA fine-tuned on the seed half's crops 0.62 (13 min training on GPU1). Candidates: weighted box fusion of the
zero-shot detectors (SAM3, OWLv2-base, mm-GDINO-large) and a YOLO trained on the seed half, class-agnostic NMS, top 6
per image (they cover 91% of the GT boxes); the YouTube run dropped mm-GDINO (AP 0.07 on these classes).

The checker is served like the base model (the qwen3vl service with QWEN3VL_MODEL = the merged LoRA dir, OpenAI API on
:8021)."""
from __future__ import annotations

import asyncio
import base64
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from autolabel.boxes.geometry import fuse_boxes, nms

LETTERS = "ABCDEFGHIJ"
PAD, MAX_SIDE = 0.25, 448          # crop context (share of the box size) and the crop's longest side
NONE = "none"


def options(classes: list[str]) -> list[str]:
    return list(classes) + [NONE]


def prompt(classes: list[str]) -> str:
    """The question; must be the same at training and at checking time (the LoRA learns these letters)."""
    if len(classes) + 1 > len(LETTERS):
        raise ValueError(f"at most {len(LETTERS) - 1} classes per checker")
    lines = [f"{LETTERS[i]}) a {c.replace('_', ' ')}" for i, c in enumerate(classes)]
    lines.append(f"{LETTERS[len(classes)]}) none of these (something else, or only part of the scene)")
    return ("This image is a crop around one detected object (with a little context). Which object is in the centre "
            "of the crop?\n" + "\n".join(lines) + "\nAnswer with the letter only.")


def candidates(dets: dict[str, list[dict]], top_k: int = 6, nms_iou: float = 0.5, min_score: float = 0.05) -> list[dict]:
    """One image's candidate boxes: weighted box fusion (per class) of every detector's boxes ({label, box, score}),
    boxes below min_score dropped, class-agnostic NMS (a box may hold the wrong class: the checker fixes it), the
    top_k by fused score."""
    boxes = [b for b in fuse_boxes(list(dets.values()), [1.0] * len(dets)) if b["score"] >= min_score]
    if not boxes:
        return []
    keep = nms([b["box"] for b in boxes], [b["score"] for b in boxes], nms_iou)[:top_k]
    return [{"label": boxes[i]["label"], "box": boxes[i]["box"], "score": round(boxes[i]["score"], 4)} for i in keep]


def crop(img, box, pad: float = PAD, max_side: int = MAX_SIDE):
    """PIL crop around a box with `pad` context on each side, downscaled to at most max_side."""
    W, H = img.size
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    c = img.crop((max(0, x0 - pad * w), max(0, y0 - pad * h), min(W, x1 + pad * w), min(H, y1 + pad * h)))
    s = min(1.0, max_side / max(c.size))
    return c.resize((max(1, int(c.size[0] * s)), max(1, int(c.size[1] * s))))


def probs(top_logprobs, classes: list[str]) -> dict[str, float] | None:
    """p per option from the first answer token's top logprobs ([(token, logprob)] or objects with .token /
    .logprob), renormalised over the option letters; None when no letter is among them."""
    opts = options(classes)
    mass: dict[str, float] = defaultdict(float)
    for t in top_logprobs:
        tok, lp = (t.token, t.logprob) if hasattr(t, "token") else t
        tok = tok.strip().strip(")").upper()
        if tok in LETTERS[:len(opts)]:
            mass[tok] += math.exp(lp)
    tot = sum(mass.values())
    return {o: mass[LETTERS[i]] / tot for i, o in enumerate(opts)} if tot > 0 else None


def _ask(paths: list[str], text: str, parse, base_url: str, model: str, concurrency: int, done: dict | None, save,
         chunk: int, max_side: int | None = None) -> dict:
    """parse(first-token top logprobs) for every image file, from an OpenAI-API VLM; failed answers are left out (a
    rerun retries them). max_side: downscale before sending (whole frames; crops are already small)."""
    from openai import AsyncOpenAI
    out = dict(done or {})
    todo = [c for c in paths if c not in out]
    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=300)
    sem = asyncio.Semaphore(concurrency)

    def b64(path):
        if not max_side:
            return base64.b64encode(Path(path).read_bytes()).decode()
        import io
        from PIL import Image
        im = Image.open(path).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode()

    async def one(path):
        data = b64(path)
        async with sem:
            for attempt in range(3):
                try:
                    res = await client.chat.completions.create(
                        model=model, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20,
                        messages=[{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
                            {"type": "text", "text": text}]}])
                    return path, parse(res.choices[0].logprobs.content[0].top_logprobs)
                except Exception:
                    if attempt == 2:
                        return path, None
                    await asyncio.sleep(5)

    async def main():
        for a in range(0, len(todo), chunk):
            for k, v in await asyncio.gather(*[one(p) for p in todo[a:a + chunk]]):
                if v is not None:
                    out[k] = v
            if save:
                save(out)
    asyncio.run(main())
    return out


def check(crops: list[str], classes: list[str], base_url: str = "http://localhost:8021/v1", model: str = "qwen3vl",
          concurrency: int = 16, done: dict | None = None, save=None, chunk: int = 400) -> dict[str, dict]:
    """p(option) for every crop file, from the served checker (OpenAI API, logprobs). `done` holds earlier answers
    (skipped); `save(out)` is called after every chunk so a long run can resume."""
    return _ask(crops, prompt(classes), lambda lp: probs(lp, classes), base_url, model, concurrency, done, save, chunk)


def yes_prob(top_logprobs) -> float | None:
    """p(yes) renormalised over yes / no in the first answer token's top logprobs; None when neither is there."""
    mass = defaultdict(float)
    for t in top_logprobs:
        tok, lp = (t.token, t.logprob) if hasattr(t, "token") else t
        w = tok.strip().lower()
        if w in ("yes", "no"):
            mass[w] += math.exp(lp)
    tot = mass["yes"] + mass["no"]
    return mass["yes"] / tot if tot > 0 else None


def ask_yes(images: list[str], question: str, base_url: str = "http://localhost:8021/v1", model: str = "qwen3vl",
            concurrency: int = 8, done: dict | None = None, save=None, chunk: int = 200, max_side: int = 640) -> dict:
    """p(yes) to a yes / no question about each whole image (downscaled to max_side), e.g. a context condition
    such as "is a mop visible or is someone mopping?"."""
    return _ask(images, question, yes_prob, base_url, model, concurrency, done, save, chunk, max_side)


def image_threshold(scores: dict, positive: dict, target: float) -> tuple[float, float] | None:
    """Lowest image score whose image-level precision is >= target (images ranked by score), and its recall."""
    keys = sorted(scores, key=lambda k: -scores[k])
    n_pos, hits, best = sum(bool(positive[k]) for k in keys), 0, None
    for i, k in enumerate(keys, 1):
        hits += bool(positive[k])
        if scores[k] > 0 and hits / i >= target and n_pos:
            best = (float(scores[k]), hits / n_pos)
    return best


def scored(det_score: float, p: dict[str, float], classes: list[str]) -> dict[str, float]:
    """A candidate's score per class: det_score x p(class)."""
    return {c: det_score * p.get(c, 0.0) for c in classes}


def threshold_at_precision(scores: list[float], tp: list[bool], n_gt: int, target: float) -> tuple[float, float] | None:
    """The lowest score threshold whose precision is >= target (boxes ranked by score), and its recall; None if no
    threshold reaches it."""
    best, hits = None, 0
    for k, (s, t) in enumerate(sorted(zip(scores, tp), key=lambda x: -x[0]), 1):
        hits += bool(t)
        if hits / k >= target and n_gt:
            best = (float(s), hits / n_gt)
    return best


def keep_boxes(cands: list[dict], p: dict[str, dict], classes: list[str], thresholds: dict[str, float],
               band: float = 0.5) -> tuple[list[dict], bool, float]:
    """One image's auto-labels: (boxes kept, uncertain, top score). A box is kept per class when
    det_score x p(class) >= the class threshold; the image is uncertain when any score falls in
    [band x threshold, threshold) (drop it rather than train on a guess). `cands` rows: {crop, box, score}."""
    kept, uncertain, top = [], False, 0.0
    for r in cands:
        if r.get("crop") not in p:
            continue
        for c, s in scored(r["score"], p[r["crop"]], classes).items():
            top = max(top, s)
            if s >= thresholds[c]:
                kept.append({"label": c, "box": r["box"], "score": round(s, 4)})
            elif s >= band * thresholds[c]:
                uncertain = True
    return kept, uncertain, top


def lora_dataset(out_dir: str | Path, rows: list[dict], classes: list[str], base_model: str, neg_x: int = 3,
                 seed: int = 0, name: str = "crop_checker", epochs: float = 2.0) -> dict[str, int]:
    """A LLaMA-Factory sharegpt dataset from labelled crops (rows {crop, gt}: gt a class or "none"): every positive and
    neg_x x as many "none" crops (more negatives did not help: box F1 0.62 at 3x vs 0.61 at 10x). Writes train.jsonl,
    dataset_info.json, train.yaml (LoRA rank 32, vision tower trained, sdpa: fa2 NaNs on L40) and export.yaml (merge
    into <out_dir>/merged). Returns the counts per option."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    pos = [r for r in rows if r["gt"] != NONE]
    neg = [r for r in rows if r["gt"] == NONE]
    rng.shuffle(neg)
    data = pos + neg[:neg_x * len(pos)]
    rng.shuffle(data)
    opts, text = options(classes), prompt(classes)
    with open(out / "train.jsonl", "w") as f:
        for r in data:
            f.write(json.dumps({"conversations": [{"from": "human", "value": "<image>" + text},
                                                  {"from": "gpt", "value": LETTERS[opts.index(r["gt"])]}],
                                "images": [str(r["crop"])]}) + "\n")
    json.dump({name: {"file_name": "train.jsonl", "formatting": "sharegpt",
                      "columns": {"messages": "conversations", "images": "images"},
                      "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}},
              open(out / "dataset_info.json", "w"))
    (out / "train.yaml").write_text(f"""model_name_or_path: {base_model}
image_max_pixels: {MAX_SIDE * MAX_SIDE}
trust_remote_code: true
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 32
lora_target: all
freeze_vision_tower: false
freeze_multi_modal_projector: false
dataset_dir: {out}
dataset: {name}
template: qwen3_vl_nothink
cutoff_len: 2048
overwrite_cache: true
preprocessing_num_workers: 12
dataloader_num_workers: 8
dataloader_persistent_workers: true
output_dir: {out / 'lora'}
overwrite_output_dir: true
save_strategy: steps
save_steps: 200
save_total_limit: 3
logging_steps: 10
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
learning_rate: 2.0e-5
num_train_epochs: {epochs}
lr_scheduler_type: cosine
warmup_ratio: 0.05
flash_attn: sdpa
bf16: true
gradient_checkpointing: true
report_to: none
""")
    (out / "export.yaml").write_text(f"""model_name_or_path: {base_model}
adapter_name_or_path: {out / 'lora'}
template: qwen3_vl_nothink
finetuning_type: lora
trust_remote_code: true
export_dir: {out / 'merged'}
export_size: 5
export_device: cpu
export_legacy_format: false
""")
    return {o: sum(r["gt"] == o for r in data) for o in opts}
