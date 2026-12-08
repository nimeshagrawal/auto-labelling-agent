"""Ctx: everything a step needs (runtime config, paths, store, registry, concept spec) in one object."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from autolabel import resources
from autolabel.config import DEFAULT_REGISTRY, Paths, get_paths, load_runtime
from autolabel.media.video import n_frames
from autolabel.models.registry import Registry
from autolabel.schema import n_windows_from_frames, window_grid
from autolabel.spec import ConceptSpec, load_spec
from autolabel.store import Store


@dataclass
class Ctx:
    cfg: dict
    paths: Paths
    store: Store
    registry: Registry
    spec: ConceptSpec | None = None

    @classmethod
    def load(cls, concept: str | None = None, runtime: str | None = None) -> "Ctx":
        cfg = load_runtime(runtime)
        paths = get_paths(cfg).ensure()
        store = Store(paths.store_db)
        registry = Registry.load(DEFAULT_REGISTRY, paths.registry_overlay)
        spec = load_spec(concept) if concept else None
        return cls(cfg, paths, store, registry, spec)

    # ---- concept helpers ----------------------------------------------------------------------------
    @property
    def concept(self) -> str:
        if not self.spec:
            raise RuntimeError("this step needs a concept spec (--concept)")
        return self.spec.concept

    @property
    def fps(self) -> int:
        return self.spec.fps if self.spec else 4

    @property
    def window_s(self) -> float:
        return self.spec.window_s if self.spec else 4.0

    def prompt_notes(self) -> list[str]:
        return self.store.get_state(self.concept, "prompt_notes", []) if self.spec else []

    def vlm_prompt(self) -> str:
        return self.spec.vlm_prompt(self.prompt_notes())

    def vlm_vocab(self) -> dict:
        """Label vocabulary the VLM adapter needs to parse '<yes|no>; <activity>; <attr>' answers."""
        s = self.spec
        attr = next(iter(s.attributes.items())) if s.attributes else (None, [])
        return {"positive_label": s.positive_label, "hard_negatives": list(s.hard_negatives),
                "attribute": attr[0], "attribute_values": list(attr[1])}

    # ---- media layout (per fps / window size, shared by all concepts with the same settings) ----------
    def frames_dir(self, video_id: str) -> Path:
        return self.paths.frames / f"fps{self.fps}" / video_id

    def clips_dir(self, video_id: str) -> Path:
        return self.paths.clips / f"w{self.window_s:g}_fps{self.fps}" / video_id

    def crops_dir(self, model_id: str, video_id: str) -> Path:
        return self.paths.crops / model_id / f"w{self.window_s:g}_fps{self.fps}" / video_id

    def n_windows(self, video_id: str) -> int:
        return n_windows_from_frames(n_frames(self.frames_dir(video_id)), self.fps, self.window_s)

    def windows(self, video_id: str) -> list[tuple[float, float]]:
        return window_grid(self.n_windows(video_id), self.window_s)

    # ---- models -------------------------------------------------------------------------------------------
    def client(self, model_id: str):
        from autolabel.models.client import client_for

        return client_for(self.registry[model_id], self.cfg, self.paths, self.registry)

    @property
    def llm_model(self) -> str:
        return self.cfg["llm"]["model"]

    def check_stop(self) -> None:
        resources.check_stop(self.paths)
