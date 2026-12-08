"""Concept spec: validation rules and the prompts generated from it (no model is called)."""
from __future__ import annotations

import json

import pytest
import yaml
from pydantic import ValidationError

from autolabel.config import CONCEPTS_DIR
from autolabel.schema import BACKGROUND, UNSURE
from autolabel.spec import ConceptSpec, draft_spec, dump_spec, load_spec


def base() -> dict:
    with open(CONCEPTS_DIR / "shaving_face.yaml") as f:
        return yaml.safe_load(f)


def make(**over) -> ConceptSpec:
    return ConceptSpec.model_validate({**base(), **over})


def test_shipped_spec_is_valid():
    s = load_spec("shaving_face")
    assert (s.concept, s.window_s, s.fps) == ("shaving_face", 4, 4)
    assert s.labels == [s.positive_label, *s.hard_negatives, BACKGROUND, UNSURE]
    assert s.is_positive("shaving_face") and not s.is_positive("applying_lather") and not s.is_positive(None)


@pytest.mark.parametrize("fps", [1, 2, 3])
def test_fps_below_4_rejected(fps):
    with pytest.raises(ValidationError, match="fps must be >= 4"):
        make(fps=fps)


def test_fps_4_or_more_accepted():
    assert make(fps=4).fps == 4 and make(fps=8).fps == 8


@pytest.mark.parametrize("negs", [{"shaving_face": "same as the positive"}, {BACKGROUND: "reserved"},
                                  {UNSURE: "reserved"}])
def test_hard_negatives_must_be_distinct_and_not_reserved(negs):
    with pytest.raises(ValidationError, match="distinct"):
        make(hard_negatives=negs)


def test_positive_label_cannot_be_reserved():
    with pytest.raises(ValidationError, match="distinct"):
        make(positive_label=BACKGROUND)


@pytest.mark.parametrize("name", ["Shaving", "shaving-face", "1shave", "shaving face"])
def test_concept_must_be_snake_case(name):
    with pytest.raises(ValidationError, match="snake_case"):
        make(concept=name)


@pytest.mark.parametrize("band", [(0.6, 0.9), (0.1, 0.4), (-0.1, 0.9), (0.2, 1.2)])
def test_qc_band_must_straddle_one_half(band):
    with pytest.raises(ValidationError, match="initial_band"):
        make(qc={"initial_band": list(band)})


def test_vlm_prompt_has_question_hard_negatives_vocab_and_notes():
    s = load_spec("shaving_face")
    notes = ["A razor only held near the face does not count.", "Ignore text overlays."]
    p = s.vlm_prompt(notes)
    assert p.startswith("Look at this 4-second clip.") and s.question.strip() in p
    assert "These do NOT count:" in p
    for desc in s.hard_negatives.values():
        assert desc in p
    for n in notes:   # feedback notes sit between the question and the answer format
        assert p.index(s.question.strip()) < p.index(n) < p.index("Format exactly")
    assert "Format exactly: <yes|no>; <activity>; <tool>" in p
    assert "activity one of: " + ", ".join([s.positive_label, *s.hard_negatives, "other"]) in p
    assert "tool one of: " + ", ".join(s.attributes["tool"]) in p
    assert s.vlm_prompt() == s.vlm_prompt([]) and notes[0] not in s.vlm_prompt()


def test_vlm_prompt_without_negatives_or_attributes():
    p = make(hard_negatives={}, attributes={}).vlm_prompt()
    assert "do NOT count" not in p and "tool" not in p
    assert "Format exactly: <yes|no>; <activity>" in p and p.endswith("activity one of: shaving_face, other")


@pytest.mark.parametrize("text, want", [
    ("yes; shaving_face; safety_razor", (True, "shaving_face", {"tool": "safety_razor"})),
    ("Yes; Shaving face.; Safety razor.", (True, "shaving_face", {"tool": "safety_razor"})),
    ("no; applying lather; none", (False, "applying_lather", {"tool": "none"})),
    ("No.\nbeard trimmer\ntrimmer", (False, "beard_trimmer", {"tool": "trimmer"})),
    ("yes; the man is shaving_face now; an electric shaver", (True, "shaving_face", {"tool": "electric_shaver"})),
    ("no; shaving other body parts; none", (False, "shaving_other_body", {"tool": "none"})),
    ("no; dancing; none", (False, "other", {"tool": "none"})),
    ("yes; shaving_face; laser", (True, "shaving_face", {"tool": None})),
    ("no; holding_razor", (False, "holding_razor", {})),
    ("yes", (True, "other", {})),
    ("maybe; manikin; none", (None, "manikin", {"tool": "none"})),
    ("", (None, "other", {})),
])
def test_parse_vlm_answer_variants(text, want):
    assert load_spec("shaving_face").parse_vlm_answer(text) == want


@pytest.mark.parametrize("text, want", [("Not sure; other", None), ("none; other", None),
                                        ("No, he is talking; holding razor", False), ("yes.", True)])
def test_parse_vlm_answer_needs_a_whole_yes_or_no_word(text, want):
    assert load_spec("shaving_face").parse_vlm_answer(text)[0] is want


def test_text_screen_prompt():
    s = load_spec("shaving_face")
    meta = {"title": "Straight razor shave", "channel": "Barber Bob", "duration": 300, "tags": "shave, barber",
            "description": "hot towel"}
    p = s.text_screen_prompt(meta)
    for want in ("Title: Straight razor shave", "Channel: Barber Bob", "Duration: 300s", "Tags: shave, barber",
                 "Description: hot towel", "Transcript excerpt: (none)", s.description, "Answer only yes or no."):
        assert want in p
    for desc in s.hard_negatives.values():
        assert desc in p
    assert "Transcript excerpt: so today we shave" in s.text_screen_prompt({**meta, "transcript": "so today we shave"})


def test_dump_and_load_round_trip(tmp_path):
    s = load_spec("shaving_face")
    path = dump_spec(s, tmp_path / "specs" / "shaving_face.yaml")
    assert load_spec(str(path)) == s


def test_draft_spec_from_llm_answer():
    answer = {"concept": "slicing_onion", "description": "a person slicing an onion with a knife",
              "question": "is a person slicing an onion?", "positive_label": "slicing_onion",
              "hard_negatives": {"peeling_onion": "peeling an onion"}, "attributes": {"tool": ["knife", "mandoline"]},
              "prompts": {"positive": ["a person slicing an onion"], "negative": ["a person peeling an onion"]},
              "detect": {"prompt": "an onion. a knife. a hand.", "focus": "onion", "context": ["knife", "hand"]},
              "keywords": ["onion"], "youtube_queries": ["how to slice an onion"]}
    seen = []
    s = draft_spec("slicing onions", lambda prompt: seen.append(prompt) or dict(answer))
    assert '"slicing onions"' in seen[0]
    assert s.concept == "slicing_onion" and s.sources.youtube.queries == ["how to slice an onion"]
    assert s.fps == 4 and s.label_type == "temporal_segment"
    # a text answer wrapped in prose parses the same way
    assert draft_spec("slicing onions", lambda prompt: f"Sure:\n{json.dumps(answer)}\nDone.") == s
