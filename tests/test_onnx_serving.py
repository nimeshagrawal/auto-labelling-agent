"""Opt-in ONNX Runtime dual encoder (adapter onnx_dual_encoder): fake sessions, no GPU, network or docker.

The last test exports a tiny random SigLIP and runs it on real ONNX Runtime (CPU); it is skipped where `onnx`
(needed by torch's exporter) or `onnxruntime` is not installed, e.g. the host interpreter.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from autolabel.models import server
from autolabel.models.adapters import onnx_dual_encoder as ode
from autolabel.models.adapters.base import load_adapter
from autolabel.models.contract import InferRequest
from autolabel.models.registry import ModelEntry, Registry

RES, DIM, SCALE, BIAS = 8, 4, 10.0, -1.0


class FakeSession:
    """Stands in for onnxruntime.InferenceSession: vision = per-channel means (+1), text = prompt length features."""

    def __init__(self, path, providers, active=None):
        self.path, self.kind, self.calls, self.threads = path, Path(path).stem, 0, set()
        names = [p[0] if isinstance(p, tuple) else p for p in providers]
        self.active = active if active is not None else names

    def get_providers(self):
        return self.active

    def get_inputs(self):
        return [type("I", (), {"name": "pixel_values" if self.kind == "vision" else "input_ids"})()]

    def run(self, outputs, feeds):
        self.calls += 1
        self.threads.add(threading.get_ident())
        x = next(iter(feeds.values()))
        if self.kind == "vision":
            assert x.dtype == np.float32 and x.shape[1:] == (3, RES, RES)
            m = x.mean(axis=(2, 3))
            return [np.concatenate([m, np.ones((len(x), 1), np.float32)], 1) * 3.0]   # raw, not normalised
        assert x.dtype == np.int64
        n = (x != 0).sum(1).astype(np.float32)
        return [np.stack([n, np.ones_like(n), -n, np.zeros_like(n)], 1)]


class FakeTok:
    def encode_batch(self, texts):
        ids = [[1 + (i % 7) for i in range(len(t.split()))][:8] for t in texts]
        return [type("E", (), {"ids": x + [0] * (8 - len(x))})() for x in ids]


def write_artifacts(d: Path, text: bool = True, **meta) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "vision.onnx").write_bytes(b"")
    if text:
        (d / "text.onnx").write_bytes(b"")
        (d / "tokenizer.json").write_text("{}")
    m = {"hf_id": "fake/siglip", "family": "siglip", "resolution": RES, "dim": DIM, "logit_scale": SCALE,
         "logit_bias": BIAS, "text_max_len": 6, "pad_id": 0, "dtype": "fp16", **meta}
    (d / "meta.json").write_text(json.dumps(m))
    return d


def onnx_entry(onnx_dir, **params) -> ModelEntry:
    p = {"onnx_dir": str(onnx_dir), "family": "siglip", "resolution": RES, "batch": 2, **params}
    return ModelEntry(id="siglip-onnx-test", kind="http", adapter="onnx_dual_encoder", version="fake+onnx",
                      tasks=["embed_windows", "zero_shot_windows", "zero_shot_images"], roles=["features"],
                      label_types=["temporal_segment"], gpu_mem_gb=3, params=p)


@pytest.fixture
def fake_rt(monkeypatch):
    sessions = []

    def make(path, providers, threads):
        s = FakeSession(path, providers)
        sessions.append(s)
        return s

    monkeypatch.setattr(ode, "make_session", make)
    monkeypatch.setattr(ode, "load_tokenizer", lambda path, max_len, pad_id: FakeTok())
    return sessions


def frames(d: Path, n: int) -> list[str]:
    d.mkdir(parents=True, exist_ok=True)
    for k in range(1, n + 1):
        Image.new("RGB", (16, 9), (20 * k % 255, 40, 200)).save(d / f"{k:06d}.jpg")
    return sorted(str(p) for p in d.glob("*.jpg"))


def test_registered_and_loaded_through_load_adapter(ctx, tmp_path, fake_rt):
    ad = load_adapter(onnx_entry(write_artifacts(tmp_path / "onnx")), ctx.cfg, ctx.paths, ctx.registry)
    assert type(ad).__name__ == "OnnxDualEncoderAdapter"
    assert [s.kind for s in fake_rt] == ["vision", "text"]
    assert ad.providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_shipped_registry_is_unchanged(ctx):
    """Opt-in only: no shipped entry is served by ONNX Runtime."""
    shipped = Registry.load()
    assert shipped["siglip-so400m"].adapter == "dual_encoder"
    assert not [e.id for e in shipped.entries.values() if e.adapter == "onnx_dual_encoder"]


def test_zero_shot_images_matches_manual_math(ctx, tmp_path, fake_rt):
    ad = load_adapter(onnx_entry(write_artifacts(tmp_path / "onnx")), ctx.cfg, ctx.paths)
    files = frames(tmp_path / "f", 5)
    prompts = ["a man shaving", "a man shaving his face with a razor"]
    resp = ad.infer(InferRequest(task="zero_shot_images", images=files, params={"prompts": prompts}))
    assert resp.model_id == "siglip-onnx-test" and resp.n_items == 5
    E = np.stack([ad._load(f) for f in files]).mean(axis=(2, 3))
    E = np.concatenate([E, np.ones((5, 1))], 1)
    E = (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float16).astype(np.float32)
    T = np.array([[3, 1, -3, 0], [8, 1, -8, 0]], np.float32)   # n words (8 > 7: not truncated)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    want = (E @ T.T * SCALE + BIAS).max(1)
    np.testing.assert_allclose([r.score for r in resp.results], want, rtol=1e-5)
    assert fake_rt[0].calls == 3                       # batch 2 -> 3 vision calls for 5 images


def test_preprocessing_matches_torch_adapter_formula(ctx, tmp_path, fake_rt):
    ad = load_adapter(onnx_entry(write_artifacts(tmp_path / "onnx")), ctx.cfg, ctx.paths)
    f = frames(tmp_path / "f", 1)[0]
    im = np.asarray(Image.open(f).convert("RGB").resize((RES, RES), Image.BICUBIC)).astype(np.float32) / 255.0
    np.testing.assert_allclose(ad._load(f), ((im - 0.5) / 0.5).transpose(2, 0, 1), atol=1e-6)


def test_embed_windows_caches_under_entry_id(ctx, tmp_path, fake_rt):
    ad = load_adapter(onnx_entry(write_artifacts(tmp_path / "onnx")), ctx.cfg, ctx.paths)
    fd = tmp_path / "frames" / "v1"
    frames(fd, 8)
    req = InferRequest(task="embed_windows", video_id="v1", frames_dir=str(fd), fps=4, windows=[(0.0, 2.0)])
    r = ad.infer(req)
    path = Path(r.artifacts["frame_emb"])
    assert path == ctx.paths.emb / "siglip-onnx-test" / f"siglip-r{RES}" / "v1.npy"
    E = np.load(path)
    assert E.shape == (8, DIM) and E.dtype == np.float16
    np.testing.assert_allclose(np.linalg.norm(E.astype(np.float32), axis=1), 1.0, atol=1e-3)
    calls = fake_rt[0].calls
    ad.infer(req)
    assert fake_rt[0].calls == calls                   # second request reads the cache
    zs = ad.infer(InferRequest(task="zero_shot_windows", video_id="v1", frames_dir=str(fd), fps=4,
                               windows=[(0.0, 1.0), (1.0, 2.0)], params={"prompts": ["a b"]}))
    assert len(zs.results) == 2 and all(x.score is not None for x in zs.results)


def test_all_session_runs_on_one_thread(ctx, tmp_path, fake_rt):
    """The CUDA EP keeps per-thread state; requests arrive on different uvicorn pool threads."""
    ad = load_adapter(onnx_entry(write_artifacts(tmp_path / "onnx")), ctx.cfg, ctx.paths)
    files = frames(tmp_path / "f", 3)
    req = InferRequest(task="zero_shot_images", images=files, params={"prompts": ["a man"]})
    ts = [threading.Thread(target=ad.infer, args=(req,)) for _ in range(3)]
    for t in ts:
        t.start()
        t.join()
    vision, text = fake_rt
    assert vision.calls >= 6 and len(vision.threads) == 1 and text.threads == vision.threads
    assert threading.get_ident() not in vision.threads


def test_refuses_silent_cpu_fallback(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(ode, "make_session", lambda path, providers, threads:
                        FakeSession(path, providers, active=["CPUExecutionProvider"]))
    monkeypatch.setattr(ode, "load_tokenizer", lambda *a: FakeTok())
    d = write_artifacts(tmp_path / "onnx")
    with pytest.raises(RuntimeError, match="could not use CUDAExecutionProvider"):
        load_adapter(onnx_entry(d), ctx.cfg, ctx.paths)
    ad = load_adapter(onnx_entry(d, allow_fallback=True), ctx.cfg, ctx.paths)
    assert ad.providers == ["CPUExecutionProvider"]


def test_bad_configuration_errors(ctx, tmp_path, fake_rt):
    with pytest.raises(ValueError, match="needs params.onnx_dir"):
        load_adapter(onnx_entry(""), ctx.cfg, ctx.paths)
    with pytest.raises(FileNotFoundError, match="export the model first"):
        load_adapter(onnx_entry(tmp_path / "missing"), ctx.cfg, ctx.paths)
    with pytest.raises(ValueError, match="exported as siglip-r384"):
        load_adapter(onnx_entry(write_artifacts(tmp_path / "o2", resolution=384)), ctx.cfg, ctx.paths)
    ad = load_adapter(onnx_entry(write_artifacts(tmp_path / "o3", text=False)), ctx.cfg, ctx.paths)
    with pytest.raises(ValueError, match="no text.onnx"):
        ad.infer(InferRequest(task="zero_shot_images", images=frames(tmp_path / "f", 1), params={"prompts": ["x"]}))


def test_provider_list():
    assert ode.provider_list({}) == [("CUDAExecutionProvider", {"device_id": 0,
                                                                "arena_extend_strategy": "kSameAsRequested"}),
                                     "CPUExecutionProvider"]
    p = ode.provider_list({"providers": ["CUDAExecutionProvider"], "gpu_mem_limit_gb": 2})
    assert p[0][1]["gpu_mem_limit"] == 2 * 1024 ** 3
    assert ode.provider_list({"providers": ["CPUExecutionProvider"]}) == ["CPUExecutionProvider"]


def test_generic_server_serves_the_onnx_entry(ctx, tmp_path, monkeypatch, fake_rt):
    """Same container scheme: the generic server loads the ONNX adapter by registry id, same /infer contract."""
    pytest.importorskip("httpx")                       # TestClient needs it (absent in the ONNX images)
    from fastapi.testclient import TestClient
    monkeypatch.setattr(server, "pin_process", lambda cfg: None)
    entry = onnx_entry(write_artifacts(tmp_path / "onnx"))
    reg = Registry({**ctx.registry.entries, entry.id: entry})
    c = TestClient(server.create_app(entry.id, cfg=ctx.cfg, paths=ctx.paths, registry=reg))
    assert c.get("/health").json()["model_id"] == entry.id
    assert c.get("/manifest").json()["adapter"] == "onnx_dual_encoder"
    req = InferRequest(task="zero_shot_images", images=frames(tmp_path / "f", 3), params={"prompts": ["a man"]})
    r = c.post("/infer", json=req.model_dump())
    assert r.status_code == 200 and len(r.json()["results"]) == 3
    r = c.post("/infer", json=InferRequest(task="detect_boxes", images=[]).model_dump())
    assert r.status_code == 400


def test_export_and_real_onnxruntime_parity(ctx, tmp_path):
    """Tiny random SigLIP -> ONNX -> ONNX Runtime CPU; embeddings match torch (where onnx + onnxruntime exist)."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    torch.manual_seed(0)
    cfg = tr.SiglipConfig(
        text_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
                     "vocab_size": 20, "max_position_embeddings": 6, "pad_token_id": 0},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                       "num_attention_heads": 2, "image_size": RES, "patch_size": 4})
    model = tr.SiglipModel(cfg).eval()
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[pad]": 0, "a": 1, "man": 2, "[unk]": 3},
                                                           unk_token="[unk]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok_file = tmp_path / "tok.json"
    tok.save(str(tok_file))
    out = tmp_path / "onnx"
    meta = ode.export_dual_encoder("tiny/siglip", out, dtype="fp32", device="cpu", model=model,
                                   tokenizer_file=str(tok_file))
    assert meta["dim"] == 16 and (out / "vision.onnx").exists() and (out / "text.onnx").exists()
    entry = onnx_entry(out, providers=["CPUExecutionProvider"])
    entry.params["resolution"] = RES
    ad = load_adapter(entry, ctx.cfg, ctx.paths)
    files = frames(tmp_path / "f", 3)
    E = ad._encode_files(files).astype(np.float32)
    with torch.no_grad():
        ref = model.get_image_features(pixel_values=torch.from_numpy(np.stack([ad._load(f) for f in files])))
    ref = torch.nn.functional.normalize(ref, dim=-1).numpy()
    assert ((E * ref).sum(1) > 0.999).all()
    T, scale, bias = ad._text_emb(["a man"])
    with torch.no_grad():
        ids = torch.tensor([[1, 2, 0, 0, 0, 0]])
        tref = torch.nn.functional.normalize(model.get_text_features(input_ids=ids), dim=-1).numpy()
    assert float((T * tref).sum()) > 0.999 and scale == pytest.approx(float(model.logit_scale.exp()))
