"""Model registry: configs/registry.yaml plus data/registry.local.yaml (promoted students)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import requests
import yaml

from autolabel.config import DEFAULT_REGISTRY


def artifact_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ModelEntry:
    id: str
    kind: str                      # http | openai_vlm | inprocess | external (adapter here, someone else's server)
    adapter: str
    version: str
    tasks: list[str]
    roles: list[str]
    label_types: list[str]
    gpu_mem_gb: float = 0.0
    endpoint: str | None = None
    docker_service: str | None = None
    params: dict = field(default_factory=dict)
    concept: str | None = None     # set for concept-specific models (students)
    metrics: dict = field(default_factory=dict)

    def can(self, task: str) -> bool:
        return task in self.tasks

    def fingerprint(self) -> str:
        """Serving configuration identity; metric updates do not change the loaded model."""
        data = asdict(self)
        data.pop("metrics")
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def manifest(self) -> dict:
        return {"model_id": self.id, "version": self.version, "kind": self.kind, "adapter": self.adapter,
                "tasks": self.tasks, "roles": self.roles, "label_types": self.label_types,
                "gpu_mem_gb": self.gpu_mem_gb, "params": self.params}


class Registry:
    def __init__(self, entries: dict[str, ModelEntry], overlay_path: Path | None = None):
        self.entries = entries
        self.overlay_path = overlay_path

    @classmethod
    def load(cls, base: str | Path = DEFAULT_REGISTRY, overlay: str | Path | None = None) -> "Registry":
        entries: dict[str, ModelEntry] = {}
        for path in [base, overlay]:
            if not path or not Path(path).exists():
                continue
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            for mid, e in (data.get("models") or {}).items():
                entries[mid] = ModelEntry(id=mid, **e)
        return cls(entries, Path(overlay) if overlay else None)

    def __getitem__(self, mid: str) -> ModelEntry:
        if mid not in self.entries:
            raise KeyError(f"model {mid!r} is not in the registry (known: {', '.join(sorted(self.entries))})")
        return self.entries[mid]

    def __contains__(self, mid: str) -> bool:
        return mid in self.entries

    def find(self, task: str | None = None, role: str | None = None, label_type: str | None = None,
             concept: str | None = None) -> list[ModelEntry]:
        out = []
        for e in self.entries.values():
            if task and task not in e.tasks:
                continue
            if role and role not in e.roles:
                continue
            if label_type and label_type not in e.label_types:
                continue
            if e.concept and concept and e.concept != concept:
                continue
            if e.concept and not concept:
                continue
            out.append(e)
        return sorted(out, key=lambda e: e.id)

    def add_overlay(self, entry: ModelEntry) -> None:
        """Register a promoted model (written to data/registry.local.yaml, never to configs/)."""
        if not self.overlay_path:
            raise RuntimeError("registry has no overlay path")
        self.overlay_path.parent.mkdir(parents=True, exist_ok=True)
        # A lock on a separate inode survives os.replace and protects read/modify/write across concepts.
        lock = self.overlay_path.with_name(self.overlay_path.name + ".lock")
        with open(lock, "a") as locked:
            fcntl.flock(locked, fcntl.LOCK_EX)
            data = {"models": {}}
            if self.overlay_path.exists():
                with open(self.overlay_path) as f:
                    data = yaml.safe_load(f) or {"models": {}}
            if not isinstance(data, dict) or not isinstance(data.get("models", {}), dict):
                raise ValueError(f"{self.overlay_path}: expected a mapping of models")
            data.setdefault("models", {})[entry.id] = {k: v for k, v in asdict(entry).items() if k != "id"}
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=self.overlay_path.parent,
                                                 prefix=f".{self.overlay_path.name}.", delete=False) as f:
                    tmp = Path(f.name)
                    yaml.safe_dump(data, f, sort_keys=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.overlay_path)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
        self.entries[entry.id] = entry


def health(entry: ModelEntry, timeout: float = 3.0) -> bool:
    if entry.kind == "inprocess":
        return True
    if not entry.endpoint:
        return False
    if entry.kind == "external":   # a server speaking its own API (e.g. the production YOLOv9 image): any answer
        try:                          # below 500 on its health path means it is up
            r = requests.get(entry.endpoint.rstrip("/") + entry.params.get("health_path", "/"), timeout=timeout)
            return r.status_code < 500
        except requests.RequestException:
            return False
    url = entry.endpoint.rstrip("/") + ("/models" if entry.kind == "openai_vlm" else "/health")
    try:
        r = requests.get(url, timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False
