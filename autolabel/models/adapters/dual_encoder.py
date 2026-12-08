"""Dual-encoder adapter (SigLIP / CLIP): frame embeddings, zero-shot window and image scores.

Per-frame embeddings are cached as float16 .npy under data/cache/emb/<model>/<family>-r<resolution>/<video>.npy,
a path that is identical inside and outside the container, so students and trainers reuse them without
re-running (they read the path from the `frame_emb` artifact). The input size and normalisation are part of the
path because embeddings computed at another resolution are different features of the same length. Files of the
older layout (data/cache/emb/<model>/<video>.npy) are still read, but only while the entry uses the shipped
registry's family and resolution for that id, which is what wrote them.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from autolabel.config import DEFAULT_REGISTRY
from autolabel.media.video import window_frames
from autolabel.models.adapters.base import Adapter
from autolabel.models.contract import WindowResult
from autolabel.models.features import frame_range

NORM = {"siglip": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))}


def geometry(params: dict) -> tuple[str, int]:
    """(family, resolution) of a dual-encoder entry, with the adapter's defaults."""
    return str(params.get("family", "siglip")), int(params.get("resolution", 384))


def emb_dir(emb_root: str | Path, entry) -> Path:
    family, res = geometry(entry.params)
    return Path(emb_root) / entry.id / f"{family}-r{res}"


def legacy_emb_dir(emb_root: str | Path, entry, base_registry: str | Path = DEFAULT_REGISTRY) -> Path | None:
    """The unversioned dir data/cache/emb/<model>/, valid only while the entry's family and resolution equal the
    shipped registry's for that id (its files carry no record of the geometry they were computed at)."""
    from autolabel.models.registry import Registry

    try:
        base = Registry.load(base_registry).entries.get(entry.id)
    except Exception:  # noqa: BLE001 - unreadable registry: recompute rather than trust unknown files
        base = None
    if base is None or base.adapter != entry.adapter or geometry(base.params) != geometry(entry.params):
        return None
    return Path(emb_root) / entry.id


class DualEncoderAdapter(Adapter):
    def __init__(self, entry, cfg, paths, registry=None):
        super().__init__(entry, cfg, paths, registry)
        import torch
        from transformers import AutoModel, AutoProcessor

        p = entry.params
        self.torch = torch
        self.family, self.res = geometry(p)
        self.batch = int(p.get("batch", 64))
        self.workers = int(cfg["resources"]["dataloader_workers"])
        torch.set_num_threads(int(cfg["resources"]["torch_threads"]))
        self.model = AutoModel.from_pretrained(p["hf_id"], dtype=torch.float16).cuda().eval()
        self.proc = AutoProcessor.from_pretrained(p["hf_id"])
        self.emb_dir = emb_dir(paths.emb, entry)
        self.emb_dir.mkdir(parents=True, exist_ok=True)
        self.legacy_dir = legacy_emb_dir(paths.emb, entry)
        self._text: dict[tuple, tuple] = {}

    # ---- image + text encoding -------------------------------------------------------------------------
    def _encode_files(self, files: list[str]) -> np.ndarray:
        torch = self.torch
        from PIL import Image

        mean, std = NORM[self.family]
        res = self.res

        class DS(torch.utils.data.Dataset):
            def __len__(self):
                return len(files)

            def __getitem__(self, i):
                im = Image.open(files[i]).convert("RGB").resize((res, res), Image.BICUBIC)
                x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
                return (x - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]

        if not files:
            return np.zeros((0, self.model.config.projection_dim if hasattr(self.model.config, "projection_dim") else 1),
                            dtype=np.float16)
        dl = torch.utils.data.DataLoader(DS(), batch_size=self.batch, num_workers=min(self.workers, max(1, len(files) // 64)))
        out = []
        with torch.no_grad():
            for x in dl:
                f = self.model.get_image_features(pixel_values=x.cuda().half())
                out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float16))
        return np.concatenate(out)

    def _text_emb(self, prompts: list[str]):
        key = tuple(prompts)
        if key not in self._text:
            torch = self.torch
            with torch.no_grad():
                pad = "max_length" if self.family == "siglip" else True
                t = self.proc(text=list(prompts), padding=pad, truncation=True, return_tensors="pt").to("cuda")
                e = torch.nn.functional.normalize(self.model.get_text_features(**t).float(), dim=-1).cpu().numpy()
                scale = float(self.model.logit_scale.exp().item())
                bias = float(self.model.logit_bias.item()) if hasattr(self.model, "logit_bias") else 0.0
            self._text[key] = (e, scale, bias)
        return self._text[key]

    def frame_embeddings(self, video_id: str, frames_dir: str) -> tuple[np.ndarray, Path]:
        files = sorted(str(p) for p in Path(frames_dir).glob("*.jpg"))
        path = self.emb_dir / f"{video_id}.npy"
        legacy = [self.legacy_dir / f"{video_id}.npy"] if self.legacy_dir else []
        for cached in [path, *legacy]:
            if cached.exists():
                E = np.load(cached)
                if len(E) == len(files):   # a length mismatch means the frames were re-extracted
                    return E, cached
        E = self._encode_files(files)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, E)
        os.replace(tmp, path)
        return E, path

    def _scores(self, E: np.ndarray, prompts: list[str]) -> np.ndarray:
        T, scale, bias = self._text_emb(prompts)
        return (E.astype(np.float32) @ T.T * scale + bias).max(1)   # best-matching positive prompt per frame

    # ---- tasks --------------------------------------------------------------------------------------------
    def embed_windows(self, req):
        E, path = self.frame_embeddings(req.video_id, req.frames_dir)
        res = [WindowResult(t0=t0, t1=t1) for t0, t1 in req.windows]
        return res, {"frame_emb": str(path), "fps": req.fps, "n_frames": int(len(E)), "dim": int(E.shape[1])}

    def zero_shot_windows(self, req):
        prompts = req.params.get("prompts") or req.texts
        if not prompts:
            raise ValueError("zero_shot_windows needs params.prompts")
        E, _ = self.frame_embeddings(req.video_id, req.frames_dir)
        s = self._scores(E, prompts)
        agg = req.params.get("agg", "mean")
        out = []
        for t0, t1 in req.windows:
            a, b = frame_range(t0, t1, req.fps, len(s))
            v = s[a:b]
            score = float(v.mean() if agg == "mean" else v.max()) if len(v) else None
            out.append(WindowResult(t0=t0, t1=t1, score=score))
        return out, {}

    def embed_images(self, req):
        """L2-normalised embedding per image of req.images (box crops for a box re-scorer); not cached here, the
        caller caches what it derives from them."""
        E = self._encode_files(list(req.images)) if req.images else np.zeros((0, 0), np.float32)
        return [WindowResult(attributes={"emb": [round(float(x), 6) for x in e]}) for e in E], {}

    def zero_shot_images(self, req):
        prompts = req.params.get("prompts") or req.texts
        E = self._encode_files(list(req.images))
        s = self._scores(E, prompts) if len(E) else np.zeros(0)
        return [WindowResult(score=float(x)) for x in s], {}


def frames_for(frames_dir: str, fps: int, t0: float, t1: float) -> list[str]:  # used by other adapters
    return window_frames(frames_dir, fps, t0, t1)
