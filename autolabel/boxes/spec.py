"""Box labelling settings of a concept: the `boxes:` block of configs/concepts/<concept>.yaml.

ConceptSpec.boxes (autolabel.spec.Boxes) holds this block, validated with from_dict below; a spec object without
it (older callers) falls back to reading the concept YAML. Without a `boxes:` block the settings are derived from
the spec's `detect` prompt.

    boxes:
      classes:                    # box label -> text queries the detectors get (every query maps to its class)
        razor: [a razor, a safety razor, a straight razor, an electric shaver]
      det_fps: 1                  # keyframes per second taken from the 4 fps frames (>= 1)
      box_threshold: 0.1          # low on purpose: AP needs the score tail; the operating threshold is fitted
      max_dets: 10                # per frame, per detector
      iou: 0.5                    # match IoU for metrics and review
      merge_iou: 0.7              # boxes of one class from different queries overlapping more than this are merged
      verifiers: [qwen3vl-8b]     # VLMs that may verify detector crops (candidates only when listed / included)
      verify_prompt: null         # default: generated from the class name
      verify_min_score: 0.05      # boxes below this detector score are not sent to the verifier
      segment_min_score: null     # box:<det>+verify:<vlm>+seg:<sam> (mask): masks only for boxes whose verified
                                  # score is >= this (null = verify_min_score); higher = less segmenter time
      segmenters: []              # restrict segmenters (default: every registry model with segment_boxes)
      detectors: []               # restrict detectors (default: every detect_boxes model for the label type)
      fuse: [sam3, owlv2-base, mmgdino-large]   # zero-shot detectors fused into one candidate (box:fuse(...));
                                  # a trained detector of the concept is also fused with them ([] = no fusion);
                                  # "<model>@<n>" also runs that detector on n x n overlapping tiles (small objects)
      review_max_per_class: 2     # review files keep the top N boxes per class and keyframe (0 = every box)

Why review_max_per_class: a zero-shot run exported 1,040 boxes for 30 review windows (about 9 per keyframe,
mostly overlapping near-duplicates from several queries); a reviewer needs the best few per class, and the ranker
scores every candidate on whatever verdicts exist.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import yaml

from autolabel.config import CONCEPTS_DIR
from autolabel.models.adapters.detection import MIN_DET_FPS, split_prompt


FUSE_DEFAULT = ("sam3", "owlv2-base", "mmgdino-large")   # in-house test cameras: fused AP50 0.436 vs 0.371 best alone


@dataclass
class BoxSpec:
    classes: dict[str, list[str]]
    det_fps: float = 1.0
    box_threshold: float = 0.1
    max_dets: int = 10
    iou: float = 0.5
    merge_iou: float = 0.7
    verifiers: list[str] = field(default_factory=list)
    verify_prompt: str | None = None
    verify_min_score: float = 0.05
    segment_min_score: float | None = None
    segmenters: list[str] = field(default_factory=list)
    detectors: list[str] = field(default_factory=list)
    fuse: list[str] = field(default_factory=lambda: list(FUSE_DEFAULT))
    review_max_per_class: int = 2

    def __post_init__(self):
        if int(self.review_max_per_class) < 0 or int(self.review_max_per_class) != self.review_max_per_class:
            raise ValueError(f"boxes.review_max_per_class={self.review_max_per_class}: an integer >= 0 (0 = no cap)")
        if self.segment_min_score is not None and not 0 <= float(self.segment_min_score) <= 1:
            raise ValueError(f"boxes.segment_min_score={self.segment_min_score}: between 0 and 1 (or null)")
        if float(self.det_fps) < MIN_DET_FPS:
            raise ValueError(f"boxes.det_fps={self.det_fps} < {MIN_DET_FPS:g}: keyframes must be >= 1 fps")
        if not self.classes or not all(self.classes.values()):
            raise ValueError("boxes.classes needs at least one class with at least one query")
        seen: dict[str, str] = {}
        for c, qs in self.classes.items():
            for q in qs:
                if q.lower() in seen and seen[q.lower()] != c:
                    raise ValueError(f"query {q!r} is listed for classes {seen[q.lower()]!r} and {c!r}")
                seen[q.lower()] = c

    @property
    def seg_min_score(self) -> float:
        """Verified-score floor for masks after a verifier (segment_min_score, else verify_min_score)."""
        return float(self.verify_min_score if self.segment_min_score is None else self.segment_min_score)

    @property
    def queries(self) -> list[str]:
        return [q for qs in self.classes.values() for q in qs]

    def class_of(self, query: str | None) -> str | None:
        """The class of a detector label: an exact query or class name, else (a detector may return part of a
        phrase, e.g. Grounding DINO's "paper towel dispenser" or a bare "a") the class whose queries share the
        most content words with it; None when it shares none."""
        if query is None:
            return None
        ql = str(query).lower().strip()
        for c, qs in self.classes.items():
            if ql in (q.lower() for q in qs) or ql == c.lower():
                return c
        words = _content_words(ql)
        best, hits = None, 0
        for c, qs in self.classes.items():
            n = max(len(words & _content_words(q)) for q in [c.replace("_", " "), *qs])
            if n > hits:
                best, hits = c, n
        return best

    def verify_question(self, cls: str) -> str:
        if self.verify_prompt:
            return self.verify_prompt.replace("{label}", cls.replace("_", " "))
        return (f"This image is a crop around one detected object. First answer yes or no: is the object in the "
                f"middle of the crop a {cls.replace('_', ' ')}?\nThen give the object. Format exactly: "
                f"<yes|no>; <object>\nobject one of: {cls}, other")


STOPWORDS = frozenset("a an the of on in at with and or to for by from its this that".split())


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOPWORDS}


def from_dict(d: dict, fallback_label: str = "object", fallback_prompt: str = "") -> BoxSpec:
    d = dict(d or {})
    classes = d.pop("classes", None)
    if not classes:
        qs = d.pop("queries", None) or split_prompt(fallback_prompt)
        classes = {d.pop("label", fallback_label): list(qs)}
    else:
        d.pop("queries", None)
        d.pop("label", None)
    classes = {str(k): [str(q) for q in (v if isinstance(v, list) else [v])] for k, v in classes.items()}
    known = set(BoxSpec.__dataclass_fields__) - {"classes"}
    bad = set(d) - known
    if bad:
        raise ValueError(f"unknown boxes settings: {sorted(bad)} (known: {sorted(known)})")
    return BoxSpec(classes=classes, **d)


def box_spec(ctx) -> BoxSpec:
    """The concept's BoxSpec (from its YAML `boxes:` block, else from `detect.prompt` + positive_label)."""
    spec = ctx.spec
    raw = getattr(spec, "boxes", None)
    if raw is None:
        path = CONCEPTS_DIR / f"{spec.concept}.yaml"
        raw = (yaml.safe_load(open(path)) or {}).get("boxes") if path.exists() else None
    if hasattr(raw, "settings"):
        raw = raw.settings()
    elif hasattr(raw, "model_dump"):
        raw = {k: v for k, v in raw.model_dump().items() if v is not None}
    prompt = spec.detect.prompt if spec.detect else ""
    return from_dict(raw or {}, fallback_label=spec.positive_label, fallback_prompt=prompt)
