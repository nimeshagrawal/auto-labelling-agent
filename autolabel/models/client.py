"""Clients: every model is called the same way, whether it lives in a container or in this process."""
from __future__ import annotations

import json
import os

import requests

from autolabel.models.contract import InferRequest, InferResponse


class ModelClient:
    def __init__(self, entry):
        self.entry = entry

    def infer(self, req: InferRequest) -> InferResponse:  # pragma: no cover - interface
        raise NotImplementedError

    def ready(self) -> bool:
        """The model answers its health check (always for in-process models)."""
        from autolabel.models.registry import health

        return health(self.entry)


class HttpClient(ModelClient):
    """autolabel model-server container (POST {endpoint}/infer)."""

    def __init__(self, entry, timeout: float = 7200):
        super().__init__(entry)
        self.timeout = timeout
        self.session = requests.Session()

    def infer(self, req: InferRequest) -> InferResponse:
        if (self.entry.params or {}).get("send_files"):
            req = with_files(req, self.entry.id)
        r = self.session.post(self.entry.endpoint.rstrip("/") + "/infer", json=req.model_dump(), timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"{self.entry.id} /infer failed ({r.status_code}): {r.text[:500]}")
        response = InferResponse.model_validate(r.json())
        expected = (self.entry.id, self.entry.version, req.task)
        actual = (response.model_id, response.version, response.task)
        if actual != expected:
            raise RuntimeError(f"{self.entry.id} /infer identity mismatch: expected {expected}, got {actual}")
        return response


def with_files(req: InferRequest, model_id: str) -> InferRequest:
    """The request with its images' bytes attached (registry params.send_files): a model server on another machine
    cannot open this host's files. A frames_dir request sends the folder's file list with the bytes of the frames
    inside its windows only (the other names empty: adapters index frames by position in the folder). clips_dir
    is dropped: the executor sets it on every window request, but only the VLM adapter (a local model) reads clips."""
    import base64
    import glob
    import os

    read = lambda path: base64.b64encode(open(path, "rb").read()).decode()
    files = {path: read(path) for path in req.images}
    if req.frames_dir:
        names = sorted(glob.glob(os.path.join(str(req.frames_dir), "*.jpg")))
        spans = [(int(round(t0 * req.fps)), int(round(t1 * req.fps))) for t0, t1 in req.windows] or [(0, len(names))]
        files.update({p: read(p) if any(a <= i < b for a, b in spans) else "" for i, p in enumerate(names)})
    return req.model_copy(update={"files": files, "clips_dir": None})


class LocalClient(ModelClient):
    """Adapter running in this process (VLM adapters talk to their vLLM container; students reuse features)."""

    def __init__(self, entry, adapter):
        super().__init__(entry)
        self.adapter = adapter

    def infer(self, req: InferRequest) -> InferResponse:
        return self.adapter.infer(req)


_CACHE: dict[tuple, tuple[str, ModelClient]] = {}


def client_for(entry, cfg: dict, paths, registry, inprocess: bool | None = None) -> ModelClient:
    """http models -> HTTP unless AUTOLABEL_INPROCESS=1 (tests/debug: load the adapter here, on GPU1)."""
    inprocess = os.environ.get("AUTOLABEL_INPROCESS") == "1" if inprocess is None else inprocess
    # Keyed by the registry's CONTENT, not the object: the service builds a fresh Ctx (and Registry) per request,
    # and an id(registry) key grew the cache by one client per job without ever closing the old ones.
    key = (entry.id, inprocess, str(paths.data.absolute()))
    library = sorted((k, e.fingerprint()) for k, e in getattr(registry, "entries", {}).items())
    signature = json.dumps({"model": entry.fingerprint(), "runtime": cfg, "library": library}, sort_keys=True,
                           default=str)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    from autolabel.models.adapters.base import load_adapter

    if entry.kind == "http" and not inprocess:
        c: ModelClient = HttpClient(entry)
    else:
        if entry.kind == "http":
            from autolabel.resources import pin_process

            pin_process(cfg)
        c = LocalClient(entry, load_adapter(entry, cfg, paths, registry))
    if cached is not None and isinstance(cached[1], HttpClient):
        cached[1].session.close()
    _CACHE[key] = (signature, c)
    return c


def reset_clients() -> None:
    for _, client in _CACHE.values():
        if isinstance(client, HttpClient):
            client.session.close()
    _CACHE.clear()
