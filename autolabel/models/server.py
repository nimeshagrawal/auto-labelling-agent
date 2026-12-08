"""Generic model server: one registry model per process/container, behind the shared contract.

Why one generic server: every http model (SigLIP, CLIP, Grounding-DINO, future detectors) is an Adapter, so a
container only needs a registry id; adding a model never means writing another web app. The adapter is
loaded before uvicorn starts listening, so GET /health answers only once the model is on the GPU, which is
what ModelManager waits for. POST /infer is serialised by a lock: one GPU model per container, and adapters
are not written to be thread-safe (health and manifest stay responsive meanwhile).

    python -m autolabel.models.server --model siglip-so400m --port 8000

Inside containers AUTOLABEL_IN_CONTAINER=1 is set and docker maps GPU1 to cuda:0 (resources.pin_process).
"""
from __future__ import annotations

import argparse
import base64
import logging
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException

from autolabel.config import DEFAULT_REGISTRY, get_paths, load_runtime
from autolabel.models.adapters.base import load_adapter
from autolabel.models.contract import InferRequest, InferResponse
from autolabel.models.registry import Registry
from autolabel.resources import pin_process

log = logging.getLogger("autolabel.models.server")


def create_app(model_id: str, cfg: dict | None = None, paths=None, registry: Registry | None = None) -> FastAPI:
    """Load the model (blocking) and return the app. cfg/paths/registry default to the runtime config."""
    cfg = cfg or load_runtime()
    pin_process(cfg)                      # before any adapter imports torch
    paths = paths or get_paths(cfg)
    registry = registry or Registry.load(DEFAULT_REGISTRY, paths.registry_overlay)
    entry = registry[model_id]
    t = time.time()
    adapter = load_adapter(entry, cfg, paths, registry)
    log.info("%s (%s) loaded in %.1f s; data root %s", entry.id, entry.version, time.time() - t, paths.data)
    lock = threading.Lock()

    app = FastAPI(title=f"autolabel model server: {entry.id}", version=str(entry.version))
    app.state.entry, app.state.adapter = entry, adapter

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "model_id": entry.id, "version": entry.version}

    @app.get("/manifest")
    def manifest() -> dict:
        return entry.manifest()

    @app.post("/infer", response_model=InferResponse)
    def infer(req: InferRequest) -> InferResponse:   # sync route: runs in uvicorn's threadpool
        with lock, received_files(req) as req:
            try:
                resp = adapter.infer(req)
            except (ValueError, NotImplementedError) as e:   # bad request: unsupported task, missing params
                raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}") from e
            except Exception as e:
                log.exception("%s %s failed (video %s)", entry.id, req.task, req.video_id)
                raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}") from e
        log.info("%s %s video=%s items=%d %.2fs", entry.id, req.task, req.video_id, resp.n_items, resp.timing_s)
        return resp

    return app


@contextmanager
def received_files(req: InferRequest):
    """Files sent with the request (InferRequest.files, from a client on another machine): written to a temp dir
    for the adapter and removed afterwards; the request's images point at them, and its frames_dir at a copy of the
    folder (same file names; frames outside the windows arrive empty and are never read)."""
    if not req.files:
        yield req
        return
    with tempfile.TemporaryDirectory(prefix="autolabel-files-") as d:
        paths, frames = {}, Path(d) / "frames"
        frames.mkdir()
        fdir = str(Path(req.frames_dir)) if req.frames_dir else None
        for i, (orig, b64) in enumerate(req.files.items()):
            if fdir and str(Path(orig).parent) == fdir and orig not in req.images:
                (frames / Path(orig).name).write_bytes(base64.b64decode(b64))
                continue
            p = Path(d) / f"{i:05d}{Path(orig).suffix}"
            p.write_bytes(base64.b64decode(b64))
            paths[orig] = str(p)
        yield req.model_copy(update={"images": [paths.get(x, x) for x in req.images], "files": {},
                                     **({"frames_dir": str(frames)} if fdir else {})})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="autolabel model server (one registry model per process)")
    ap.add_argument("--model", required=True, help="registry id, e.g. siglip-so400m")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log-level", default="info")
    a = ap.parse_args(argv)
    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(a.model), host=a.host, port=a.port, log_level=a.log_level)


if __name__ == "__main__":
    main()
