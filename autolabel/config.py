"""Runtime configuration and on-disk layout."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME = ROOT / "configs" / "runtime.yaml"
DEFAULT_REGISTRY = ROOT / "configs" / "registry.yaml"
CONCEPTS_DIR = ROOT / "configs" / "concepts"


def resolve(p: str | os.PathLike) -> Path:
    """Repo-relative paths become absolute (model containers mount /data, so absolute paths match inside)."""
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_runtime(path: str | os.PathLike | None = None) -> dict:
    """Read runtime.yaml. A relative path is relative to the CWD (as `open` reads it); `_path` keeps it absolute
    (not symlink-resolved) because ModelManager forwards it to containers, whose CWD is not ours."""
    path = Path(os.path.abspath(path or os.environ.get("AUTOLABEL_RUNTIME") or DEFAULT_RUNTIME))
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    gpu = os.environ.get("AUTOLABEL_GPU", "").strip()
    if gpu:   # one switch for the engine and the model containers (ModelManager passes resources.gpu to compose)
        cfg.setdefault("resources", {})["gpu"] = int(gpu)
    return cfg


@dataclass(frozen=True)
class Paths:
    data: Path

    @property
    def media(self) -> Path:  # downloaded/imported source videos, one dir per video
        return self.data / "media"

    @property
    def cache(self) -> Path:
        return self.data / "cache"

    @property
    def frames(self) -> Path:  # 4 fps JPEG frames per video
        return self.cache / "frames"

    @property
    def clips(self) -> Path:  # one window-sized clip per window per video
        return self.cache / "clips"

    @property
    def crops(self) -> Path:  # detector-driven tight crop clips
        return self.cache / "crops"

    @property
    def stages(self) -> Path:  # cached per-stage model outputs (keyed by model, version, task, params)
        return self.cache / "stages"

    @property
    def emb(self) -> Path:  # per-frame embeddings written by dual-encoder servers
        return self.cache / "emb"

    @property
    def tiles(self) -> Path:  # storyboard tiles
        return self.cache / "tiles"

    @property
    def gt(self) -> Path:
        return self.data / "gt"

    @property
    def datasets(self) -> Path:
        return self.data / "datasets"

    @property
    def models(self) -> Path:  # trained students
        return self.data / "models"

    @property
    def reports(self) -> Path:
        return self.data / "reports"

    @property
    def qc(self) -> Path:  # review exports/imports for the labelling team
        return self.data / "qc"

    @property
    def store_db(self) -> Path:
        return self.data / "store.sqlite"

    @property
    def stop_file(self) -> Path:
        return self.data / "STOP"

    @property
    def registry_overlay(self) -> Path:
        return self.data / "registry.local.yaml"

    def ensure(self) -> "Paths":
        for d in (self.media, self.frames, self.clips, self.crops, self.stages, self.emb, self.tiles, self.gt,
                  self.datasets, self.models, self.reports, self.qc):
            d.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(cfg: dict) -> Paths:
    data = os.environ.get("AUTOLABEL_DATA") or cfg["paths"]["data_root"]
    return Paths(resolve(data))


def tool(cfg: dict, name: str) -> str:
    """Resolve an external tool path (repo-relative venv paths allowed)."""
    t = cfg["tools"][name]
    if "/" in t:
        return str(resolve(t))
    return t
