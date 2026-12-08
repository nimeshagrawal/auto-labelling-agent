"""Generic model server: routes, error mapping, request serialisation (fake adapter, FastAPI TestClient)."""
from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from autolabel.config import ROOT
from autolabel.models import server
from autolabel.models.adapters.base import Adapter
from autolabel.models.client import HttpClient
from autolabel.models.contract import InferRequest, Manifest, WindowResult


class FakeAdapter(Adapter):
    active = peak = 0

    def zero_shot_windows(self, req):
        FakeAdapter.active += 1
        FakeAdapter.peak = max(FakeAdapter.peak, FakeAdapter.active)
        time.sleep(req.params.get("sleep", 0))
        FakeAdapter.active -= 1
        if req.params.get("read_frames"):   # bytes of each window's frames, read from frames_dir by position
            from autolabel.media.video import window_frames

            return [WindowResult(t0=t0, t1=t1, score=float(sum(len(open(f, "rb").read()) for f in
                                                                window_frames(req.frames_dir, req.fps, t0, t1))))
                    for t0, t1 in req.windows], {"frames_dir": req.frames_dir}
        return [WindowResult(t0=t0, t1=t1, score=0.25 + i) for i, (t0, t1) in enumerate(req.windows)], \
            {"prompts": req.params.get("prompts")}

    def embed_windows(self, req):
        raise RuntimeError("CUDA out of memory")

    def zero_shot_images(self, req):   # reads the files the request names: they must exist where the server runs
        return [WindowResult(score=float(len(open(f, "rb").read()))) for f in req.images], {"seen": list(req.images)}


@pytest.fixture
def app(ctx, monkeypatch):
    monkeypatch.setattr(server, "pin_process", lambda cfg: None)       # keep the test process env untouched
    monkeypatch.setattr(server, "load_adapter", lambda entry, cfg, paths, registry=None:
                        FakeAdapter(entry, cfg, paths, registry))
    FakeAdapter.active = FakeAdapter.peak = 0
    return server.create_app("siglip-so400m")


def zs_request(**params) -> InferRequest:
    return InferRequest(task="zero_shot_windows", video_id="v1", frames_dir="/data/f/v1", fps=4,
                        windows=[(0.0, 4.0), (4.0, 8.0)], window_ids=[0, 1],
                        params={"prompts": ["a man shaving"], **params})


def test_health_and_manifest(ctx, app):
    c = TestClient(app)
    assert c.get("/health").json() == {"ok": True, "model_id": "siglip-so400m",
                                       "version": "google/siglip-so400m-patch14-384"}
    m = c.get("/manifest").json()
    assert m == ctx.registry["siglip-so400m"].manifest()
    Manifest.model_validate(m)


def test_infer_roundtrip(app):
    r = TestClient(app).post("/infer", json=zs_request().model_dump())
    assert r.status_code == 200
    body = r.json()
    assert body["model_id"] == "siglip-so400m" and body["task"] == "zero_shot_windows" and body["n_items"] == 2
    assert [x["score"] for x in body["results"]] == [0.25, 1.25]
    assert body["results"][1]["t0"] == 4.0 and body["artifacts"] == {"prompts": ["a man shaving"]}


@pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")
def test_http_client_speaks_to_server(ctx, app):
    hc = HttpClient(ctx.registry["siglip-so400m"])
    hc.session = TestClient(app)                                       # requests-compatible session
    resp = hc.infer(zs_request())
    assert [r.score for r in resp.results] == [0.25, 1.25] and resp.version == "google/siglip-so400m-patch14-384"


@pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")
def test_remote_model_gets_the_image_bytes(ctx, app, tmp_path):
    """send_files: the client attaches the images' bytes, the server writes them to a temp dir for the adapter
    (a model server on another machine cannot open this host's paths) and removes them afterwards."""
    imgs = []
    for i, n in enumerate((3, 7)):
        p = tmp_path / f"f{i}.jpg"
        p.write_bytes(b"x" * n)
        imgs.append(str(p))
    entry = ctx.registry["siglip-so400m"]
    entry.params = {**entry.params, "send_files": True}
    hc = HttpClient(entry)
    hc.session = TestClient(app)
    resp = hc.infer(InferRequest(task="zero_shot_images", video_id="v1", images=imgs))
    assert [r.score for r in resp.results] == [3.0, 7.0]
    seen = resp.artifacts["seen"]
    assert all(s not in imgs and not __import__("os").path.exists(s) for s in seen)   # temp copies, cleaned up
    fdir = tmp_path / "frames"
    fdir.mkdir()
    for i in range(12):   # 3 s at 4 fps; frame i has i + 1 bytes
        (fdir / f"{i + 1:06d}.jpg").write_bytes(b"x" * (i + 1))
    req = InferRequest(task="zero_shot_windows", video_id="v1", frames_dir=str(fdir), fps=4,
                       windows=[(0.0, 1.0), (2.0, 3.0)], params={"read_frames": True})
    from autolabel.models.client import with_files

    sent = with_files(req, "m").files
    assert len(sent) == 12 and sum(bool(v) for v in sent.values()) == 8   # only the windows' frames carry bytes
    resp = hc.infer(req)
    assert [r.score for r in resp.results] == [1 + 2 + 3 + 4, 9 + 10 + 11 + 12]
    assert resp.artifacts["frames_dir"] != str(fdir)   # a temp copy on the server side
    assert with_files(req.model_copy(update={"clips_dir": "/x"}), "m").clips_dir is None   # clips stay local


def test_errors_map_to_status_codes(app):
    c = TestClient(app, raise_server_exceptions=False)
    r = c.post("/infer", json=InferRequest(task="detect_boxes", windows=[(0, 4)]).model_dump())
    assert r.status_code == 400 and "does not support task" in r.json()["detail"]
    r = c.post("/infer", json=InferRequest(task="embed_windows", video_id="v1").model_dump())
    assert r.status_code == 500 and r.json()["detail"] == "RuntimeError: CUDA out of memory"
    assert c.post("/infer", json={"windows": "nope"}).status_code == 422
    assert c.get("/health").status_code == 200                       # still serving after a failure


def test_infer_is_serialised(app):
    infer = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/infer")
    threads = [threading.Thread(target=infer, args=(zs_request(sleep=0.05),)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert FakeAdapter.peak == 1


def test_main_parses_args(monkeypatch):
    seen = {}
    monkeypatch.setattr(server, "create_app", lambda model_id: seen.setdefault("model", model_id) and "APP")
    monkeypatch.setattr(server.uvicorn, "run", lambda app, host, port, log_level: seen.update(
        app=app, host=host, port=port))
    server.main(["--model", "gdino-base", "--port", "8123"])
    assert seen == {"model": "gdino-base", "app": "APP", "host": "0.0.0.0", "port": 8123}


def test_module_entry_point():
    p = subprocess.run([sys.executable, "-m", "autolabel.models.server", "--help"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "--model" in p.stdout and "--port" in p.stdout
