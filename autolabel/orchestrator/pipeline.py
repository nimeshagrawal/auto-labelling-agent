"""Pipeline = an ordered list of stages over the model library (JSON-serialisable, stored with every run).

Roles
  prefilter   cheap scorer on every window; only windows with score >= params.thr reach the classifier
  crops       detector that yields a crop box per window; the classifier then sees crop clips
              (windows without a crop fall back to the whole-frame clip)
  classifier  produces the final per-window score (+ activity label, attributes)

Box / mask pipelines (label_type bbox_track / mask, autolabel.boxes) use the roles detector, segmenter and
verifier instead and have no classifier stage: code that needs "the model that decides" uses main_stage (the
classifier, else the detector, else the first stage); `classifier` stays strict for window pipelines.

calibration: Platt scaling {"a", "b", "x", "eps"} fitted on GT during the bake-off: p = sigmoid(a * z + b), where
z = logit(clip(score, eps, 1-eps)) for probability scores ("x": "logit") or the raw score ("x": "raw").
A dict without "x" is raw (pipelines stored before the logit fix).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass
class Stage:
    model: str
    task: str
    role: str
    params: dict = field(default_factory=dict)


@dataclass
class Pipeline:
    id: str
    label_type: str
    stages: list[Stage]
    calibration: dict | None = None
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Pipeline":
        return cls(id=d["id"], label_type=d["label_type"], stages=[Stage(**s) for s in d["stages"]],
                   calibration=d.get("calibration"), notes=d.get("notes", ""))

    def stage(self, role: str) -> Stage | None:
        return next((s for s in self.stages if s.role == role), None)

    @property
    def classifier(self) -> Stage:
        s = self.stage("classifier")
        if s is None:
            raise ValueError(f"pipeline {self.id} has no classifier stage")
        return s

    @property
    def main_stage(self) -> Stage:
        """The classifier of a window pipeline, the detector of a box pipeline, else the first stage."""
        s = self.stage("classifier") or self.stage("detector") or (self.stages[0] if self.stages else None)
        if s is None:
            raise ValueError(f"pipeline {self.id} has no stages")
        return s

    @property
    def is_box(self) -> bool:
        return self.label_type in ("bbox_track", "mask")

    @property
    def prefilter(self) -> Stage | None:
        return self.stage("prefilter")

    @property
    def crops(self) -> Stage | None:
        return self.stage("crops")

    def models(self) -> list[str]:
        return list(dict.fromkeys(s.model for s in self.stages))

    def fingerprint(self) -> str:
        return hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
