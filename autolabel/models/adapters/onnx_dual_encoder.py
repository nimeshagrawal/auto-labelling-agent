"""ONNX Runtime dual encoder (opt-in prototype): SigLIP / CLIP towers exported to ONNX, same tasks and cache as
DualEncoderAdapter.

Why: the dual encoders are plain ViT / text transformers that export cleanly to ONNX, so they can run on ONNX
Runtime (CUDA EP, optionally TensorRT EP) inside the generic model server or a future shared inference server,
without torch or transformers in the serving image. Nothing changes for existing registry entries: an entry
opts in with `adapter: onnx_dual_encoder` and `params.onnx_dir` (see the commented example in
configs/registry.yaml).

Artifacts (git-ignored, under data/serving/<id>/onnx-<dtype>/), written by `export_dual_encoder` on a host with
torch + transformers (the TorchScript exporter, dynamo=False, needs no `onnx` package):
  vision.onnx     pixel_values [B, 3, R, R] float32 (cast inside the graph for fp16) -> image_embeds [B, D] (raw)
  text.onnx       input_ids [B, L] int64 -> text_embeds [B, D] (raw); optional
  tokenizer.json  copied from the HF snapshot (the `tokenizers` package reproduces SiglipTokenizer ids exactly,
                  checked on punctuation, capitals and >64-token prompts)
  meta.json       hf_id, family, resolution, dim, logit_scale, logit_bias, text_max_len, pad_id, dtype, sha256s

Preprocessing (PIL bicubic resize to R x R, /255, family mean/std) and float32 L2 normalisation are identical to
DualEncoderAdapter, so embeddings match the torch path to fp16 precision. The embedding cache lives under the
ENTRY's id (data/cache/emb/<id>/<family>-r<res>/), so an ONNX entry never reads or overwrites the torch entry's
cache unless it reuses the same id on purpose.

    /usr/bin/python3 -m autolabel.models.adapters.onnx_dual_encoder export \
        --hf-id google/siglip-so400m-patch14-384 --out data/serving/siglip-so400m/onnx-fp16 --dtype fp16
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from autolabel.config import resolve
from autolabel.models.adapters.base import Adapter
from autolabel.models.adapters.dual_encoder import NORM, DualEncoderAdapter, emb_dir, geometry, legacy_emb_dir

META = "meta.json"
DEFAULT_PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")


# ---- runtime hooks (tests replace these with fakes: no onnxruntime, GPU or tokenizer files needed) ----------
def make_session(path: str, providers: list, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = max(1, int(threads))
    # Spinning intra-op threads burn the container's CPU quota (--cpus 8) and starve the JPEG decode threads:
    # measured 18-26 frames/s with spinning vs 54-56 without on the CUDA EP.
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, sess_options=so, providers=providers)


def load_tokenizer(path: str, max_len: int, pad_id: int):
    """tokenizers.Tokenizer padded / truncated like the HF processor (padding='max_length', truncation=True)."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(path)
    tok.enable_truncation(max_len)
    tok.enable_padding(length=max_len, pad_id=pad_id)
    return tok


def provider_list(params: dict) -> list:
    """params.providers (names) -> ORT provider list; the CUDA EP gets device 0 (GPU1 after pinning / docker) and
    grows its arena only as requested, so the memory it holds follows the batch instead of doubling."""
    out = []
    for p in params.get("providers") or DEFAULT_PROVIDERS:
        if p == "CUDAExecutionProvider":
            opts = {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"}
            if params.get("gpu_mem_limit_gb"):
                opts["gpu_mem_limit"] = int(float(params["gpu_mem_limit_gb"]) * 1024 ** 3)
            out.append((p, opts))
        else:
            out.append(p)
    return out


def _name(p) -> str:
    return p[0] if isinstance(p, tuple) else p


class OnnxDualEncoderAdapter(DualEncoderAdapter):
    """DualEncoderAdapter with the two towers on ONNX Runtime; embed / zero-shot tasks and caching are inherited."""

    def __init__(self, entry, cfg, paths, registry=None):
        Adapter.__init__(self, entry, cfg, paths, registry)    # not DualEncoderAdapter's: no torch model to load
        p = entry.params
        if not p.get("onnx_dir"):
            raise ValueError(f"{entry.id}: adapter onnx_dual_encoder needs params.onnx_dir (see export_dual_encoder)")
        self.dir = resolve(p["onnx_dir"])
        meta_path = self.dir / META
        if not meta_path.exists():
            raise FileNotFoundError(f"{entry.id}: {meta_path} missing; export the model first (module docstring)")
        self.meta = json.loads(meta_path.read_text())
        self.family, self.res = geometry(p)
        if (self.meta.get("family"), int(self.meta.get("resolution", 0))) != (self.family, self.res):
            raise ValueError(f"{entry.id}: params say {self.family}-r{self.res} but {meta_path} was exported as "
                             f"{self.meta.get('family')}-r{self.meta.get('resolution')}")
        self.batch = int(p.get("batch", 32))
        res = cfg["resources"]
        self.workers = int(res["dataloader_workers"])
        threads = int(res["torch_threads"])
        providers = provider_list(p)
        self.vision = make_session(str(self.dir / "vision.onnx"), providers, threads)
        active = list(self.vision.get_providers())
        wanted = _name(providers[0])
        if wanted not in active and not p.get("allow_fallback", False):
            # ORT silently falls back to CPU when the CUDA EP cannot load (missing libs, no GPU): refuse instead
            raise RuntimeError(f"{entry.id}: ONNX Runtime could not use {wanted} (active: {active}); "
                               "set params.allow_fallback: true to accept it")
        self.providers = active
        self.text_sess = None
        if (self.dir / "text.onnx").exists():
            self.text_sess = make_session(str(self.dir / "text.onnx"), providers, threads)
            self.tok = load_tokenizer(str(self.dir / "tokenizer.json"), int(self.meta.get("text_max_len", 64)),
                                      int(self.meta.get("pad_id", 0)))
        self.dim = int(self.meta["dim"])
        # Every session.run goes through ONE thread: the CUDA EP keeps per-thread state (streams, handles, kernel
        # choices), and the server runs each request on whichever uvicorn pool thread is free, which made a
        # request on a new thread run at ~35 instead of ~55 frames/s.
        self._runner = ThreadPoolExecutor(1, thread_name_prefix=f"ort-{entry.id}")
        self.emb_dir = emb_dir(paths.emb, entry)
        self.emb_dir.mkdir(parents=True, exist_ok=True)
        self.legacy_dir = legacy_emb_dir(paths.emb, entry)
        self._text: dict[tuple, tuple] = {}

    # ---- image + text encoding (overrides) -------------------------------------------------------------
    def _run(self, sess, feeds: dict):
        return self._runner.submit(sess.run, None, feeds).result()

    def _load(self, f: str) -> np.ndarray:
        from PIL import Image

        mean, std = NORM[self.family]
        im = Image.open(f).convert("RGB").resize((self.res, self.res), Image.BICUBIC)
        x = np.asarray(im, dtype=np.float32) / 255.0
        x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
        return x.transpose(2, 0, 1)

    def _encode_files(self, files: list[str]) -> np.ndarray:
        if not files:
            return np.zeros((0, self.dim), dtype=np.float16)
        inp = self.vision.get_inputs()[0].name
        out = []
        with ThreadPoolExecutor(max(1, min(self.workers, len(files)))) as pool:
            for i in range(0, len(files), self.batch):
                x = np.stack(list(pool.map(self._load, files[i:i + self.batch])))
                f = np.asarray(self._run(self.vision, {inp: x})[0], dtype=np.float32)
                f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
                out.append(f.astype(np.float16))
        return np.concatenate(out)

    def _text_emb(self, prompts: list[str]):
        key = tuple(prompts)
        if key not in self._text:
            if self.text_sess is None:
                raise ValueError(f"{self.entry.id}: no text.onnx in {self.dir}; zero-shot tasks need the text tower")
            ids = np.asarray([e.ids for e in self.tok.encode_batch(list(prompts))], dtype=np.int64)
            e = np.asarray(self._run(self.text_sess, {self.text_sess.get_inputs()[0].name: ids})[0], dtype=np.float32)
            e /= np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12)
            self._text[key] = (e, float(self.meta["logit_scale"]), float(self.meta.get("logit_bias", 0.0)))
        return self._text[key]


# ---- export (host: torch + transformers; no onnx / onnxruntime needed) -------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_dual_encoder(hf_id: str, out_dir: str | Path, dtype: str = "fp16", device: str = "cuda",
                        towers: tuple[str, ...] = ("vision", "text"), family: str | None = None,
                        resolution: int | None = None, opset: int = 17, model=None, tokenizer_file: str | None = None
                        ) -> dict:
    """Export the towers of an HF dual encoder to ONNX (TorchScript exporter) and write meta.json.

    The graphs take float32 pixels and return float32 raw (un-normalised) embeddings; with dtype fp16 the weights
    and compute are fp16 inside (cast at the graph edges), which mirrors DualEncoderAdapter (fp16 model, float32
    normalisation). `model` / `tokenizer_file` let tests pass a tiny random model without the HF cache."""
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tdt = {"fp16": torch.float16, "fp32": torch.float32}[dtype]
    if model is None:
        from transformers import AutoModel

        model = AutoModel.from_pretrained(hf_id, dtype=tdt, attn_implementation="eager")  # plain ops trace robustly
    model = model.to(device=device, dtype=tdt).eval()
    cfg = model.config
    family = family or ("siglip" if "siglip" in cfg.model_type else "clip")
    res = int(resolution or cfg.vision_config.image_size)
    max_len = int(getattr(cfg.text_config, "max_position_embeddings", 64))

    class Vision(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m.get_image_features(pixel_values=pixel_values.to(tdt)).float()

    class Text(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids):
            return self.m.get_text_features(input_ids=input_ids).float()

    files = {}
    with torch.no_grad():
        if "vision" in towers:
            x = torch.zeros(2, 3, res, res, device=device)
            path = out / "vision.onnx"
            torch.onnx.export(Vision(model), (x,), str(path), input_names=["pixel_values"],
                              output_names=["image_embeds"], dynamic_axes={"pixel_values": {0: "batch"},
                                                                           "image_embeds": {0: "batch"}},
                              opset_version=opset, dynamo=False, do_constant_folding=True)
            files["vision.onnx"] = _sha256(path)
            dim = int(Vision(model)(x).shape[-1])
        if "text" in towers:
            ids = torch.ones(2, max_len, dtype=torch.long, device=device)
            path = out / "text.onnx"
            torch.onnx.export(Text(model), (ids,), str(path), input_names=["input_ids"],
                              output_names=["text_embeds"], dynamic_axes={"input_ids": {0: "batch"},
                                                                          "text_embeds": {0: "batch"}},
                              opset_version=opset, dynamo=False, do_constant_folding=True)
            files["text.onnx"] = _sha256(path)
            dim = int(Text(model)(ids).shape[-1])
            if tokenizer_file is None:
                from huggingface_hub import hf_hub_download

                tokenizer_file = hf_hub_download(hf_id, "tokenizer.json", local_files_only=True)
            shutil.copyfile(tokenizer_file, out / "tokenizer.json")
        scale = float(model.logit_scale.exp().item())
        bias = float(model.logit_bias.item()) if getattr(model, "logit_bias", None) is not None else 0.0
    import transformers

    meta = {"hf_id": hf_id, "family": family, "resolution": res, "dim": dim, "logit_scale": scale,
            "logit_bias": bias, "text_max_len": max_len, "pad_id": int(getattr(cfg.text_config, "pad_token_id", 0) or 0),
            "dtype": dtype, "opset": opset, "files": files, "torch": torch.__version__,
            "transformers": transformers.__version__}
    (out / META).write_text(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="export a dual encoder to ONNX for adapter onnx_dual_encoder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--hf-id", required=True)
    e.add_argument("--out", required=True, help="e.g. data/serving/siglip-so400m/onnx-fp16 (git-ignored)")
    e.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    e.add_argument("--device", default="cuda", help="cuda = GPU1 (pinned); fp32 also exports on cpu")
    e.add_argument("--towers", default="vision,text")
    a = ap.parse_args(argv)
    if a.device == "cuda":
        from autolabel.config import load_runtime
        from autolabel.resources import pin_process

        pin_process(load_runtime())   # GPU1 only, before torch is imported
    meta = export_dual_encoder(a.hf_id, resolve(a.out), a.dtype, a.device, tuple(a.towers.split(",")))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
