"""Short actions: a concept with window_s 2 at fps 8 runs end to end on fakes (frames / clips dirs, window grid,
GT rasterisation, executor, QC, review CSV, feedback, labels endpoint, VLM sampling rate). No GPU, network or
docker: frames and clips are placeholder files, models are fakes."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from autolabel.spec import ConceptSpec
from conftest import make_media

SCORES = [0.02, 0.97, 0.95, 0.5, 0.45, 0.03]   # 6 windows of 2 s: auto_neg, auto_pos x2, uncertain x2, auto_neg


@pytest.fixture
def short(ctx, monkeypatch, fake_client):
    ctx.spec = ConceptSpec(**{**ctx.spec.model_dump(), "window_s": 2, "fps": 8})
    ctx.spec.budgets.human_review_pct = 100
    ctx.spec.budgets.audit_pct = 0
    ctx.cfg["memory"]["enabled"] = False
    q = fake_client("qwen3vl-8b", lambda v, i: SCORES[i], label_fn=lambda v, i: "shaving_face")
    q.requests = []
    inner = q.infer

    def infer(req):
        q.requests.append(req)
        return inner(req)

    q.infer = infer
    monkeypatch.setattr(ctx, "client", lambda mid: q)
    ctx.q = q
    return ctx


def test_spec_window_must_hold_whole_frames(ctx):
    base = ctx.spec.model_dump()
    assert ConceptSpec(**{**base, "window_s": 2, "fps": 8}).window_s == 2
    assert ConceptSpec(**{**base, "window_s": 1.5, "fps": 4}).window_s == 1.5      # 6 frames
    for bad in ({"window_s": 0}, {"window_s": 1.3, "fps": 4}, {"window_s": -2}):
        with pytest.raises(ValidationError, match="window_s"):
            ConceptSpec(**{**base, **bad})


def test_two_second_windows_end_to_end(short, tmp_path):
    from autolabel import bridge
    from autolabel.feedback.loop import apply_feedback
    from autolabel.gt import gt_stats, import_gt_jsonl
    from autolabel.orchestrator.executor import Executor
    from autolabel.orchestrator.pipeline import Pipeline, Stage
    from autolabel.qc.reviewfile import export_csv, import_csv
    from autolabel.qc.router import route

    ctx = short
    # media layout and the window grid
    make_media(ctx, "vS", 6)
    assert ctx.frames_dir("vS").parent.name == "fps8" and ctx.clips_dir("vS").parent.name == "w2_fps8"
    assert len(list(ctx.frames_dir("vS").glob("*.jpg"))) == 96
    assert ctx.n_windows("vS") == 6 and ctx.windows("vS")[:2] == [(0.0, 2.0), (2.0, 4.0)]

    # GT rasterised on the 2 s grid: a 1.5 s towel tear at 2.5-4.0 covers window 1 (>= half), not window 2
    make_media(ctx, "vG", 3)
    gt = tmp_path / "gt.jsonl"
    gt.write_text("\n".join(json.dumps(x) for x in [
        {"kind": "video", "video_id": "vG", "duration": 6.0, "annotator": "a"},
        {"kind": "segment", "video_id": "vG", "t0": 2.5, "t1": 4.0, "label": "shaving_face"}]) + "\n")
    import_gt_jsonl(ctx, gt)
    assert ctx.store.gt_window_labels(ctx.concept, "vG", 3, ctx.window_s) == ["background", "shaving_face",
                                                                               "background"]
    st = gt_stats(ctx)
    assert st["windows"] == 3 and st["positive_windows"] == 1 and st["windows_from_frames"] == 1

    # executor: one 2 s window per clip, the concept's fps on every request
    pipe = Pipeline("vlm:qwen3vl-8b", "temporal_segment", [Stage("qwen3vl-8b", "classify_windows", "classifier")])
    out = Executor(ctx, manage_models=False).run(pipe, ["vS"])
    req = ctx.q.requests[-1]
    assert req.windows == [(2.0 * i, 2.0 * i + 2.0) for i in range(6)] and req.window_ids == list(range(6))
    assert req.fps == 8 and Path(req.clips_dir) == ctx.clips_dir("vS")
    assert [(r["t0"], r["t1"], r["window_id"]) for r in out["rows"]][-1] == (10.0, 12.0, 5)
    run_id = out["run_id"]

    # QC and the review CSV point at the right 2 s clips
    route(ctx, run_id)
    path = tmp_path / "review.csv"
    n = export_csv(ctx, run_id, path)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert n == len(rows) > 0
    for r in rows:
        i = int(float(r["t0"]) / 2)
        assert float(r["t1"]) - float(r["t0"]) == 2.0 and Path(r["clip"]) == ctx.clips_dir("vS") / f"{i:05d}.mp4"
    verdict = {3.0 * 2: "yes", 4.0 * 2: "other:towel_hanging"}   # t0 6: tear seen; t0 8: a look-alike
    for r in rows:
        r["verdict"] = verdict.get(float(r["t0"]), "no" if float(r["t0"]) in (0.0, 10.0) else "yes")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert import_csv(ctx, run_id, path, reviewer="ann") == len(rows)

    # feedback writes review GT on the 2 s grid
    apply_feedback(ctx, run_id)
    rev = ctx.store.gt_window_labels(ctx.concept, "vS", 6, ctx.window_s, sources=("review",))
    reviewed = {int(float(r["t0"]) / 2) for r in rows}
    assert rev[3] == "shaving_face" and rev[4] == "background"
    assert all(rev[i] is None for i in range(6) if i not in reviewed)

    # the labels endpoint merges 2 s windows into segments
    ctx.store.set_state(ctx.concept, "current_pipeline", pipe.to_dict())
    lab = bridge.run_labels(ctx, run_id)
    assert lab["window_s"] == 2.0
    (v,) = lab["videos"]
    segs = [(s["t0"], s["t1"], s["label"]) for s in v["segments"]]
    assert segs == [(0.0, 2.0, "background"), (2.0, 8.0, "shaving_face"), (8.0, 12.0, "background")]
    assert v["positive_seconds"] == 6.0 and v["pending_review"] == 0


def test_vlm_samples_short_windows_at_the_concept_fps(short, tmp_path, monkeypatch):
    """The registry's fps 4 is a floor, not a cap: a concept at fps 8 gets 8 fps from vLLM."""
    from autolabel.models.adapters import vlm
    from autolabel.models.contract import InferRequest
    from test_models_vlm import FakeOpenAI, adapter, make_clips, yes_no

    f = FakeOpenAI(lambda kw: yes_no(0.9, "yes; shaving_face; none"))
    monkeypatch.setattr(vlm, "AsyncOpenAI", f)
    cd = make_clips(short.clips_dir("v1"), [0, 1])
    req = InferRequest(task="classify_windows", video_id="v1", clips_dir=str(cd), fps=8,
                       windows=[(0.0, 2.0), (2.0, 4.0)], window_ids=[0, 1],
                       params={"prompt": short.vlm_prompt(), "vocab": short.vlm_vocab()})
    resp = adapter(short, tmp_path).infer(req)
    assert [r.score for r in resp.results] == pytest.approx([0.9, 0.9])
    assert f.calls[-1]["extra_body"] == {"mm_processor_kwargs": {"fps": 8}}


def test_prompt_budget_scales_with_frames_per_window(short):
    from autolabel.memory.prompt import budget_for

    e = short.registry["qwen3vl-8b"]
    clip = int(((e.params or {}).get("context") or {}).get("clip_tokens", 2000))
    assert budget_for(e, None, 4.0, 4).media_tokens == clip         # 16 frames: as measured
    assert budget_for(e, None, 2.0, 8).media_tokens == clip         # 16 frames
    assert budget_for(e, None, 2.0, 4).media_tokens == clip         # fewer frames: never below the measurement
    assert budget_for(e, None, 4.0, 8).media_tokens == 2 * clip     # 32 frames
