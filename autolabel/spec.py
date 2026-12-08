"""Concept spec: one YAML per concept, validated, and the generator of every concept-specific prompt."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from autolabel.config import CONCEPTS_DIR
from autolabel.schema import BACKGROUND, UNSURE

LabelType = Literal["temporal_segment", "bbox_track", "mask", "caption"]
SNAKE = re.compile(r"[a-z][a-z0-9_]*")
VALUE = re.compile(r"[a-z0-9][a-z0-9_]*")   # attribute values may start with a digit ("3_blade")
OTHER = "other"   # the parser's fallback activity: never a label of its own


class Prompts(BaseModel):
    positive: list[str] = Field(min_length=1)
    negative: list[str] = []


class Detect(BaseModel):
    prompt: str
    focus: str = "face"
    context: list[str] = []


class Boxes(BaseModel):
    """Box / mask labelling settings (label_type bbox_track / mask); autolabel.boxes.spec.BoxSpec is built from it.
    classes: box label -> text queries; without classes, `queries` (+ optional `label`) or detect.prompt is used."""
    classes: dict[str, list[str]] | None = None
    queries: list[str] | None = None
    label: str | None = None
    det_fps: float = 1.0
    box_threshold: float = 0.1
    max_dets: int = 10
    iou: float = 0.5
    merge_iou: float = 0.7
    verifiers: list[str] = []
    verify_prompt: str | None = None
    verify_min_score: float = 0.05
    segment_min_score: float | None = None
    segmenters: list[str] = []
    detectors: list[str] = []
    fuse: list[str] | None = None   # None = boxes.spec.FUSE_DEFAULT
    review_max_per_class: int = 2

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _valid(self):
        from autolabel.boxes.spec import from_dict   # one set of rules (det_fps >= 1, unique queries per class)

        from_dict(self.settings(), fallback_prompt="object")
        return self

    def settings(self) -> dict:
        """The block as boxes.spec.from_dict takes it (unset optional keys left out)."""
        return {k: v for k, v in self.model_dump().items() if v is not None}


class YouTubeSource(BaseModel):
    queries: list[str] = []
    max_results_per_query: int = 12
    min_duration_s: int = 30
    max_duration_s: int = 1300


class Sources(BaseModel):
    youtube: YouTubeSource | None = None
    local_dirs: list[str] = []


class GTConfig(BaseModel):
    split_by: Literal["channel", "video"] = "channel"
    seed_videos: int = 20
    pool_videos: int = 15
    random_seed: int = 0


class Selection(BaseModel):
    """How the first pipeline is chosen (autolabel.orchestrator.selection).

    few_shot: the seed-GT bake-off measures the candidates and fits calibration. zero_shot: pretrained priors pick
    an uncalibrated pipeline without reading any GT. auto: few_shot once the seed split has min_gt_videos GT videos
    with min_gt_pos_windows positive and min_gt_neg_windows negative windows (box / mask: GT frames with boxes, no
    negatives needed), else zero_shot. The first zero-shot round reviews budgets x zero_shot_review_factor
    (at least initial_review_pct / initial_audit_pct when set)."""
    mode: Literal["auto", "zero_shot", "few_shot"] = "auto"   # video_level: `autolabel bakeoff --mode video_level` only
    min_gt_videos: int = Field(default=3, ge=1)
    min_gt_pos_windows: int = Field(default=30, ge=1)
    min_gt_neg_windows: int = Field(default=30, ge=1)
    zero_shot_pipeline: str | None = None   # candidate id (e.g. "vlm:qwen3vl-8b"); default: chosen from priors
    zero_shot_review_factor: float = Field(default=2.0, ge=1, le=10, allow_inf_nan=False)
    initial_review_pct: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    initial_audit_pct: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    # also offer two-VLM pipelines (fuse:<v1>+<v2>): on the floor-cleaning test (2026-11-02) different VLMs won different classes
    # and their mix beat both; off by default because each candidate runs two VLMs
    vlm_pairs: bool = False
    # also offer touch:<detector> (a detector alone: the focus box touching a context object) for "interacting with an
    # object" concepts; OWLv2's hand-on-mop was the best mopping-interaction method on the floor-cleaning test
    touch_candidates: bool = False

    model_config = {"extra": "forbid"}


class Budgets(BaseModel):
    download_gb: float = 2.0
    human_review_pct: float = 12.0
    audit_pct: float = 5.0


class QC(BaseModel):
    initial_band: tuple[float, float] = (0.1, 0.9)
    target_silver_precision: float = 0.95
    review_on_activity_conflict: bool = True

    @field_validator("initial_band")
    @classmethod
    def _band(cls, v):
        lo, hi = v
        if not (0.0 <= lo < 0.5 < hi <= 1.0):
            raise ValueError("initial_band must satisfy 0 <= low < 0.5 < high <= 1")
        return v


class Target(BaseModel):
    metric: Literal["ap", "auc", "f1"] = "ap"
    floor: float = Field(default=0.85, ge=0, le=1, allow_inf_nan=False)
    promote_margin: float = Field(default=0.005, ge=0, le=1, allow_inf_nan=False)
    # readiness on held-out GT (autolabel.eval.thresholds): recall >= ready_recall at precision >= ready_precision,
    # and the floor in every data source with at least min_group_pos positive windows
    ready_precision: float = Field(default=0.95, gt=0, le=1, allow_inf_nan=False)
    ready_recall: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    min_group_pos: int = Field(default=30, ge=1)


class Exclude(BaseModel):
    """`X but not Y` (autolabel.orchestrator.exclude): concepts whose positive windows this concept must not be."""
    concepts: list[str] = []
    neighbours_s: float = 0.0


class ConceptSpec(BaseModel):
    concept: str
    version: int = 1
    description: str
    question: str
    label_type: LabelType = "temporal_segment"
    window_s: float = 4.0
    fps: int = 4
    positive_label: str
    hard_negatives: dict[str, str] = {}
    attributes: dict[str, list[str]] = {}
    prompts: Prompts
    detect: Detect | None = None
    boxes: Boxes | None = None   # bbox_track / mask concepts (autolabel.boxes.spec)
    exclude: Exclude | None = None   # "X but not Y" (autolabel.orchestrator.exclude)
    keywords: list[str] = []
    sources: Sources = Sources()
    gt: GTConfig = GTConfig()
    selection: Selection = Selection()
    budgets: Budgets = Budgets()
    qc: QC = QC()
    target: Target = Target()

    @field_validator("concept", "positive_label")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not SNAKE.fullmatch(v):
            raise ValueError(f"{v!r} must be snake_case")
        return v

    # the VLM answer is lower-cased with spaces -> "_" before matching, so a name that is not already in that
    # form ("beard trimmer", "Cartridge_Razor") would never match and every answer would fall back to "other"
    @field_validator("hard_negatives")
    @classmethod
    def _negative_names(cls, v: dict[str, str]) -> dict[str, str]:
        bad = [k for k in v if not SNAKE.fullmatch(k)]
        if bad:
            raise ValueError(f"hard_negatives names {bad} must be snake_case")
        return v

    @field_validator("attributes")
    @classmethod
    def _attribute_names(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        bad = [k for k in v if not SNAKE.fullmatch(k)]
        bad += [f"{k}: {x!r}" for k, vals in v.items() for x in vals if not VALUE.fullmatch(str(x))]
        if bad:
            raise ValueError(f"attribute names and values must be snake_case: {', '.join(map(str, bad))}")
        return v

    @field_validator("fps")
    @classmethod
    def _fps(cls, v: int) -> int:
        if v < 4:
            raise ValueError("fps must be >= 4: below 4 fps inference gives unreliable, sparse results")
        return v

    @model_validator(mode="after")
    def _window(self):
        """Short events may use window_s 2 (and fps 8); every window must hold a whole number of frames, since
        window i is frames [i * window_s * fps, (i + 1) * window_s * fps) of the frames dir."""
        n = self.window_s * self.fps
        if not self.window_s > 0 or abs(n - round(n)) > 1e-6:
            raise ValueError(f"window_s={self.window_s} at fps={self.fps} is {n:g} frames: window_s must be > 0 and "
                             "window_s x fps a whole number of frames")
        return self

    @model_validator(mode="after")
    def _labels_distinct(self):
        names = [self.positive_label, *self.hard_negatives]
        if len(set(names)) != len(names) or {BACKGROUND, UNSURE, OTHER} & set(names):
            raise ValueError("positive_label and hard_negative names must be distinct and not "
                             f"{BACKGROUND}/{UNSURE}/{OTHER} ({OTHER!r} is the VLM answer's fallback activity)")
        return self

    # ---- label vocabulary -------------------------------------------------------------------------
    @property
    def labels(self) -> list[str]:
        return [self.positive_label, *self.hard_negatives, BACKGROUND, UNSURE]

    def is_positive(self, label: str | None) -> bool:
        return label == self.positive_label

    # ---- VLM window prompt (generated, never hand-written per model) --------------------------------
    def vlm_prompt(self, notes: list[str] | None = None) -> str:
        neg = "; ".join(self.hard_negatives.values())
        attr_name, attr_vals = (next(iter(self.attributes.items())) if self.attributes else (None, None))
        lines = [f"Look at this {self.window_s:g}-second clip. First answer yes or no: {self.question.strip()}"]
        if neg:
            lines[0] += f" These do NOT count: {neg}."
        for n in notes or []:
            lines.append(n)
        fmt = "<yes|no>; <activity>" + (f"; <{attr_name}>" if attr_name else "")
        lines.append(f"Then give the activity{' and the ' + attr_name if attr_name else ''}. Format exactly: {fmt}")
        lines.append("activity one of: " + ", ".join([self.positive_label, *self.hard_negatives, OTHER]))
        if attr_name:
            lines.append(f"{attr_name} one of: " + ", ".join(attr_vals))
        return "\n".join(lines)

    # ---- few-shot helpers (reviewed windows retrieved from the feedback memory, autolabel.memory) ----------
    def describe_label(self, label: str | None) -> str:
        """One-line meaning of a GT / verdict label, for prompt examples."""
        if label == self.positive_label:
            return self.description
        if label in self.hard_negatives:
            return self.hard_negatives[label]
        if label == BACKGROUND:
            return "none of the listed activities"
        if label == UNSURE:
            return "could not be decided"
        return "something else"

    def answer_for_label(self, label: str | None) -> str:
        """The '<yes|no>; <activity>' answer that a window with this GT label should get."""
        if label == self.positive_label:
            return f"yes; {label}"
        if label in self.hard_negatives:
            return f"no; {label}"
        return f"no; {OTHER}"

    def example_line(self, verdict: str, model_yes: bool | None, model_label: str | None) -> str:
        """'A similar clip was reviewed: model answered yes/shaving_face, reviewer said beard_trimmer (...).'"""
        said = ("gave no answer" if model_yes is None
                else f"answered {'yes' if model_yes else 'no'}/{model_label or OTHER}")
        return (f"A similar clip was reviewed: model {said}, reviewer said {verdict} "
                f"({self.describe_label(verdict)}); correct answer: {self.answer_for_label(verdict)}.")

    def examples_header(self) -> str:
        return ("Reviewed examples of similar clips from other videos (human verdicts; use them to avoid past "
                "mistakes, then judge only the clip to label):")

    def parse_vlm_answer(self, text: str) -> tuple[bool | None, str, dict]:
        parts = [p.strip().strip(".").lower() for p in text.replace("\n", ";").split(";") if p.strip()]
        yes = None
        if parts:  # whole word only: "not sure" is undecided, not a "no"
            m = re.match(r"(yes|no)\b", parts[0])
            yes = None if not m else m.group(1) == "yes"
        activity = OTHER
        if len(parts) > 1:
            act = parts[1].replace(" ", "_")
            known = [self.positive_label, *self.hard_negatives]
            activity = act if act in known else next((k for k in known if k in act), OTHER)
        attrs = {}
        if self.attributes and len(parts) > 2:
            name, vals = next(iter(self.attributes.items()))
            v = parts[2].replace(" ", "_")
            attrs[name] = v if v in vals else next((x for x in vals if x in v), None)
        return yes, activity, attrs

    # ---- text screen prompt ---------------------------------------------------------------------------
    def text_screen_prompt(self, meta: dict) -> str:
        return (
            "YouTube video metadata:\n"
            f"Title: {meta.get('title', '')}\nChannel: {meta.get('channel', '')}\nDuration: {meta.get('duration')}s\n"
            f"Tags: {meta.get('tags', '')}\nDescription: {meta.get('description', '')}\n"
            f"Transcript excerpt: {meta.get('transcript') or '(none)'}\n\n"
            f"Question: does this video contain on-camera footage of {self.description}? "
            f"Videos that only talk about it, or only show look-alikes ({', '.join(self.hard_negatives.values())}), "
            "do not count. Answer only yes or no.")


def spec_path(concept_or_path: str) -> Path:
    """A YAML path (or any existing file) as given, else configs/concepts/<name>.yaml. A directory in the CWD that
    happens to share the concept's name is not a spec."""
    p = Path(concept_or_path)
    if p.suffix in (".yaml", ".yml") or p.is_file():
        return p
    return CONCEPTS_DIR / f"{concept_or_path}.yaml"


def load_spec(concept_or_path: str) -> ConceptSpec:
    with open(spec_path(concept_or_path)) as f:
        return ConceptSpec.model_validate(yaml.safe_load(f))


def dump_spec(spec: ConceptSpec, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = spec.model_dump(mode="json", exclude_defaults=False)
    if spec.boxes is None:
        data.pop("boxes", None)
    else:
        data["boxes"] = spec.boxes.settings()
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True, width=110)
    return path


DRAFT_PROMPT = """You design labelling specs for a video auto-labelling engine.
Request: "{request}"
Return ONLY one JSON object with these keys:
  concept: snake_case name of the concept
  description: lowercase phrase completing "a video where ..." e.g. "a person actively shaving their face"
  question: a yes/no question a vision model answers about a short clip, precise about what counts
  positive_label: snake_case label for the concept (usually the same as concept)
  hard_negatives: object mapping 3-6 snake_case look-alike actions to one-line descriptions; visually similar, NOT the concept
  attributes: object mapping one attribute name to 3-8 snake_case values (e.g. the tool used), or {{}}
  prompts: object with "positive": 5 short photo captions showing the concept, "negative": 5 captions of look-alikes
  detect: object with "prompt" (open-vocabulary detector prompt like "a human face. a hand. a knife."), "focus" (main object), "context" (list of objects)
  keywords: 5-8 lowercase words likely in titles of videos showing it
  youtube_queries: 6-8 YouTube search queries likely to return on-camera footage of it
"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("LLM did not return JSON")
    return json.loads(m.group(0))


def draft_spec(request: str, chat_json) -> ConceptSpec:
    """Draft a spec from a one-line request with the local LLM. A human reviews it before saving."""
    raw = chat_json(DRAFT_PROMPT.format(request=request))
    d = raw if isinstance(raw, dict) else _extract_json(raw)
    queries = d.pop("youtube_queries", [])
    d.setdefault("label_type", "temporal_segment")
    d["sources"] = {"youtube": {"queries": queries}}
    return ConceptSpec.model_validate(d)
