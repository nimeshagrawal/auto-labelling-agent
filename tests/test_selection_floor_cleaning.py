"""Floor-cleaning lessons (2026-11-02..06) built into the engine: a down VLM fails fast, a run whose model calls
mostly failed is a failed run, "X but not Y" exclusions, per-video (reviewer sheet) labels for model selection, and
opt-in two-VLM candidates."""
from __future__ import annotations

import csv

import httpx
import pytest
from openai import APIConnectionError

from autolabel.eval import video_level as vl
from autolabel.eval.metrics import apply_fusion
from autolabel.orchestrator import planner
from autolabel.orchestrator.exclude import apply_exclusions
from autolabel.orchestrator.executor import Executor, StageError
from autolabel.orchestrator.pipeline import Pipeline, Stage
from autolabel.spec import Exclude

VLM = Pipeline("vlm:qwen3vl-8b", "temporal_segment", [Stage("qwen3vl-8b", "classify_windows", "classifier")])


# ---- a down VLM ---------------------------------------------------------------------------------------------------
def test_vlm_stops_calling_a_server_that_does_not_answer(ctx):
    from autolabel.models.adapters.vlm import VLMAdapter

    ad = VLMAdapter(ctx.registry["qwen3vl-8b"], ctx.cfg, ctx.paths)
    ad.concurrency, ad.unreachable_after = 1, 3
    calls = []

    async def down(*a, **k):
        calls.append(1)
        raise APIConnectionError(request=httpx.Request("POST", "http://localhost:8021/v1"))

    ad._complete = down
    out = ad._run_all([{"messages": [], "max_tokens": 1}] * 20)
    assert len(calls) == 3                                   # then every other job fails without a request
    assert all("error" in o for o in out) and "unreachable" in out[-1]["error"]


def test_a_run_whose_windows_mostly_failed_is_a_failed_run(ctx, media, fake_client, monkeypatch):
    from autolabel.models.contract import InferResponse, WindowResult

    media("v1", 4)
    ctx.store.set_splits(ctx.concept, {"v1": "pool"})

    class Down(fake_client):
        def infer(self, req):
            return InferResponse(model_id="qwen3vl-8b", version="t", task=req.task, n_items=len(req.windows),
                                 results=[WindowResult(t0=a, t1=b, score=None, text="ERR connection") for a, b in req.windows])

    monkeypatch.setattr(ctx, "client", lambda mid: Down(mid, lambda v, w: None))
    with pytest.raises(StageError, match="4 of 4 windows failed"):
        Executor(ctx, manage_models=False).run(VLM, ["v1"])
    assert ctx.store.latest_run(ctx.concept, "label", status="failed") is not None   # not recorded as done


# ---- "X but not Y" -------------------------------------------------------------------------------------------------
class _Store:
    def __init__(self, preds):
        self.preds = preds

    def runs(self, concept, kind=None):
        return [{"run_id": "r1", "status": "done"}] if concept == "floor_mopping" else []

    def predictions(self, run_id):
        return self.preds


class _Ctx:
    def __init__(self, exclude, preds):
        self.spec = type("S", (), {"exclude": exclude})()
        self.store = _Store(preds)


def test_exclusion_lowers_windows_where_the_excluded_concept_fires():
    preds = [{"video_id": "v", "t0": 0.0, "t1": 4.0, "score": 0.9},    # mopping here
             {"video_id": "v", "t0": 4.0, "t1": 8.0, "score": 0.0},
             {"video_id": "v", "t0": 8.0, "t1": 12.0, "score": 0.0}]
    rows = [{"video_id": "v", "t0": t, "t1": t + 4, "score": 0.8} for t in (0.0, 4.0, 8.0)]
    rows, st = apply_exclusions(_Ctx(Exclude(concepts=["floor_mopping"]), preds), rows)
    assert [round(r["score"], 3) for r in rows] == [0.08, 0.8, 0.8]
    assert rows[0]["stage_scores"]["before_exclude"] == 0.8 and st["exclude_lowered"] == 1


def test_exclusion_neighbours_lower_the_windows_next_to_the_excluded_action():
    preds = [{"video_id": "v", "t0": 0.0, "t1": 4.0, "score": 0.9},
             {"video_id": "v", "t0": 4.0, "t1": 8.0, "score": 0.0},
             {"video_id": "v", "t0": 8.0, "t1": 12.0, "score": 0.0},
             {"video_id": "v", "t0": 12.0, "t1": 16.0, "score": 0.0}]
    rows = [{"video_id": "v", "t0": t, "t1": t + 4, "score": 0.8} for t in (4.0, 12.0)]
    rows, _ = apply_exclusions(_Ctx(Exclude(concepts=["floor_mopping"], neighbours_s=4), preds), rows)
    assert rows[0]["score"] == pytest.approx(min(0.8, 1 - 0.9 / 3))    # next to the mopping window
    assert rows[1]["score"] == pytest.approx(0.8)                       # far from it


def test_exclusion_leaves_videos_without_excluded_scores_unchanged():
    rows = [{"video_id": "w", "t0": 0.0, "t1": 4.0, "score": 0.7}]
    rows, st = apply_exclusions(_Ctx(Exclude(concepts=["floor_mopping"]), []), rows)
    assert rows[0]["score"] == 0.7 and st["exclude_n_missing"] == 1


# ---- video-level labels ------------------------------------------------------------------------------------------
def _sheet(tmp_path, rows):
    p = tmp_path / "sheet.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "Mopping Interaction"])
        w.writerows(rows)
    return p


def test_import_video_labels_reads_a_reviewer_sheet(ctx, media, tmp_path):
    media("a", 2)
    res = vl.import_video_labels(ctx, _sheet(tmp_path, [["a", "yes"], ["b", ""], ["c", "No"]]), "Mopping Interaction")
    assert vl.video_labels(ctx) == {"a": 1, "b": 0, "c": 0}
    assert res == {"videos": 3, "positive": 1, "registered": 1, "not_registered": 2, "skipped_blank": 0}
    vl.import_video_labels(ctx, _sheet(tmp_path, [["a", "yes"], ["b", ""]]), "Mopping Interaction", blank_negative=False)
    assert vl.video_labels(ctx) == {"a": 1}                  # an empty cell = not reviewed yet


def test_video_metrics_and_top_k_score():
    assert vl.video_score([0.1, 0.9, 0.2, 0.8, 0.7]) == pytest.approx(0.8)
    m = vl.metrics([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0])
    assert m["ap"] == pytest.approx(1.0) and m["f1"] == pytest.approx(1.0) and m["n_pos"] == 2


def test_video_bakeoff_picks_the_pipeline_that_ranks_the_labelled_videos(ctx, media, fake_client, monkeypatch, tmp_path):
    for v in ("p1", "p2", "n1", "n2"):
        media(v, 4)
    ctx.store.set_state(ctx.concept, vl.STATE_KEY, {"p1": 1, "p2": 1, "n1": 0, "n2": 0})
    good = lambda v, w: 0.9 if v.startswith("p") and w == 1 else 0.1     # one strong window in positive videos
    bad = lambda v, w: 0.9 if v.startswith("n") else 0.1
    clients = {"qwen3vl-8b": fake_client("qwen3vl-8b", good), "siglip-so400m": fake_client("siglip-so400m", bad)}
    monkeypatch.setattr(ctx, "client", lambda mid: clients[mid])
    zs = Pipeline("zs:siglip-so400m", "temporal_segment", [Stage("siglip-so400m", "zero_shot_windows", "classifier")])
    rep = vl.video_bakeoff(ctx, [zs, VLM], Executor(ctx, manage_models=False), k=1)
    assert rep["chosen"] == "vlm:qwen3vl-8b" and rep["chosen_metrics"]["ap"] == pytest.approx(1.0)
    assert ctx.store.get_state(ctx.concept, "current_pipeline")["id"] == "vlm:qwen3vl-8b"
    assert ctx.store.get_state(ctx.concept, "selection_mode") == "video_level"
    assert any(r["kind"] == "vote" for r in rep["rows"])      # pair mixes are reported
    assert not ctx.store.runs(ctx.concept, kind="label")      # nothing written onto the videos


def test_rank_label_runs_scores_stored_runs_without_a_gpu(ctx, media):
    for v in ("p1", "n1"):
        media(v, 2)
    ctx.store.set_state(ctx.concept, vl.STATE_KEY, {"p1": 1, "n1": 0})
    for pid, sp, sn in (("vlm:a", 0.9, 0.1), ("vlm:b", 0.2, 0.8)):
        rid = ctx.store.new_run(ctx.concept, "label", {"id": pid})
        ctx.store.add_predictions(rid, ctx.concept, [{"video_id": "p1", "t0": 0, "t1": 4, "score": sp},
                                                     {"video_id": "n1", "t0": 0, "t1": 4, "score": sn}])
        ctx.store.finish_run(rid, "done")
    rep = vl.rank_label_runs(ctx)
    assert rep["rows"][0]["id"] == "vlm:a" and rep["n_videos"] == 2


# ---- two-VLM candidates ---------------------------------------------------------------------------------------------
def test_vlm_pairs_are_opt_in_and_average_until_fitted(ctx):
    ids = [c.id for c in planner.enumerate_candidates(ctx)]
    assert not any(i.startswith("fuse:") and i.count("vl") >= 2 and "student" not in i for i in ids)
    ctx.spec.selection.vlm_pairs = True
    pairs = [c for c in planner.enumerate_candidates(ctx) if c.id.startswith("fuse:") and "student" not in c.id]
    assert pairs and all(len(c.stages) == 2 for c in pairs)
    assert apply_fusion(0.8, 0.4, pairs[0].calibration) == pytest.approx(0.6)
    assert apply_fusion(0.8, 0.4, {"x": "fuse"}) is None      # a student fusion still needs its fitted weights


# ---- reviewer sheet labels feed training ------------------------------------------------------------------------------
def test_dataset_uses_per_video_labels_with_the_label_runs_strongest_windows(ctx, media):
    from autolabel.datasets.build import build_dataset

    media("yes1", 5)
    media("no1", 3)
    ctx.store.set_splits(ctx.concept, {"yes1": "pool", "no1": "pool"})
    ctx.store.set_state(ctx.concept, vl.STATE_KEY, {"yes1": 1, "no1": 0})
    rid = ctx.store.new_run(ctx.concept, "label", {"id": "vlm:qwen3vl-8b"})
    w = ctx.window_s
    rows = [{"video_id": "yes1", "t0": i * w, "t1": (i + 1) * w, "window_id": i, "score": s}
            for i, s in enumerate([0.1, 0.9, 0.6, 0.2, 0.25])]
    rows += [{"video_id": "no1", "t0": i * w, "t1": (i + 1) * w, "window_id": i, "score": 0.95} for i in range(3)]
    ctx.store.add_predictions(rid, ctx.concept, rows)
    ctx.store.finish_run(rid, "done")
    info = build_dataset(ctx, include_silver=False)
    items = __import__("json").load(open(info["manifest"]))["items"]["train"]
    got = {(it["video_id"], it["window_id"]): (it["target"], it["source"], it["weight"]) for it in items}
    assert got[("yes1", 1)] == (1, "video", 0.5) and got[("yes1", 2)] == (1, "video", 0.5)
    assert ("yes1", 0) not in got and ("yes1", 3) not in got        # top-3 also needs score >= 0.3
    assert all(got[("no1", i)] == (0, "video", 0.5) for i in range(3))   # a "no" video overrides high scores


def test_video_promote_registers_a_student_that_holds_up_on_heldout_videos(ctx, media, fake_client, monkeypatch):
    from autolabel.models.registry import ModelEntry

    vids = [f"p{i}" for i in range(6)] + [f"n{i}" for i in range(6)]
    for v in vids:
        media(v, 3)
    ctx.store.set_state(ctx.concept, vl.STATE_KEY, {v: int(v.startswith("p")) for v in vids})
    ctx.store.set_state(ctx.concept, "current_pipeline", VLM.to_dict())
    sid = "student-shaving_face-v9"
    entry = ModelEntry(id=sid, kind="inprocess", adapter="student", version="shaving_face-v1", tasks=["classify_windows"],
                       roles=["classifier", "prefilter"], label_types=["temporal_segment"], concept=ctx.concept)
    monkeypatch.setattr("autolabel.eval.benchmark.find_student_yaml", lambda c, m, r=None: ({}, ctx.paths.models / "m.yaml"))
    entries = {sid: entry}
    monkeypatch.setattr("autolabel.eval.benchmark.entry_from_yaml", lambda d, m, e=None: entries[m])
    monkeypatch.setattr(vl, "_training_videos", lambda c, e: {"p0", "n0"})
    added = []
    monkeypatch.setattr(ctx.registry, "add_overlay", lambda e: added.append(e.id))
    good = lambda v, w: 0.9 if v.startswith("p") else 0.1
    clients = {"qwen3vl-8b": fake_client("qwen3vl-8b", lambda v, w: 0.5), sid: fake_client(sid, good)}
    monkeypatch.setattr(ctx, "client", lambda mid: clients[mid])
    dec = vl.video_promote(ctx, sid, Executor(ctx, manage_models=False), min_videos=5)
    assert dec["promoted"] and dec["n_heldout"] == 10 and added == [sid]
    assert dec["new_champion"] == f"student:{sid}"

    bad = "student-shaving_face-v10"   # a new model id: the stage cache keeps v9's scores
    good_pipe = Pipeline(f"student:{sid}", "temporal_segment", [Stage(sid, "classify_windows", "classifier")])
    ctx.store.set_state(ctx.concept, "current_pipeline", good_pipe.to_dict())   # now the bar is the good student
    entries[bad] = ModelEntry(**{**entry.__dict__, "id": bad}) if not hasattr(entry, "model_copy") else entry.model_copy(update={"id": bad})
    clients[bad] = fake_client(bad, lambda v, w: 0.9 if v.startswith("n") else 0.1)   # ranks backwards
    dec = vl.video_promote(ctx, bad, Executor(ctx, manage_models=False), min_videos=5)
    assert not dec["promoted"], dec.get("reason")
    assert bad not in ctx.registry and added == [sid]


def test_local_import_keeps_youtube_ids_that_start_with_an_underscore():
    from autolabel.sourcing.local import safe_id

    assert safe_id("_G7NTJBYqAk") == "_G7NTJBYqAk" and safe_id("-u7fNPWaAlM") == "-u7fNPWaAlM"
    assert safe_id("..x y") == "x_y" and safe_id("...") == "video"


def test_touch_candidates_are_opt_in_and_any_detector_scores_touching(ctx, tmp_path):
    from autolabel.models.adapters.detection import DetectorAdapter
    from autolabel.models.contract import InferRequest

    ctx.spec.detect = type(ctx.spec).model_fields["detect"].annotation.__args__[0](prompt="a person. a mop.", focus="person",
                                                                                     context=["mop"])
    assert not any(c.id.startswith("touch:") for c in planner.enumerate_candidates(ctx))
    ctx.spec.selection.touch_candidates = True
    cands = {c.id: c for c in planner.enumerate_candidates(ctx)}
    ids = list(cands)
    assert "touch:owlv2-large" in ids and "touch:mmgdino-large" in ids
    gate = cands["gate:owlv2-large>qwen3vl-8b@r0.95"]   # the detector as a calibrated prefilter in front of the VLM
    assert [(s.model, s.role, s.params) for s in gate.stages] == [("owlv2-large", "prefilter", {"recall": 0.95}),
                                                                  ("qwen3vl-8b", "classifier", {})]

    class Fake(DetectorAdapter):   # a detector without its own crop mode (like OWLv2)
        def __init__(self):
            self.entry = ctx.registry["owlv2-large"]

        def _detect(self, files, queries, p):
            return [{"boxes": [[10, 10, 50, 90], [40, 60, 70, 95]], "scores": [0.8, 0.6], "labels": ["a person", "a mop"],
                     "W": 200, "H": 100} for _ in files]

    fd = tmp_path / "frames"
    fd.mkdir()
    from PIL import Image
    for k in range(1, 9):
        Image.new("RGB", (8, 8)).save(fd / f"{k:06d}.jpg")
    req = InferRequest(task="detect_boxes", video_id="v", frames_dir=str(fd), fps=4, windows=[(0.0, 2.0)],
                       params={"prompt": "a person. a mop.", "focus": "person", "context": ["mop"]})
    res, _ = Fake().detect_boxes(req)
    assert res[0].score == pytest.approx(0.6) and res[0].attributes["crop"] is not None


def test_video_level_mix_weight_is_fitted_on_the_labels():
    rows = [{"video_id": v, "stage_scores": {"classifier": c, "prefilter": p}}
            for v, c, p in (("a", 0.9, 0.1), ("b", 0.2, 0.3), ("c", 0.8, 0.9), ("d", 0.1, 0.95))]
    cal, by_vid = vl._fit_mix_weight(rows, {"a": 1, "b": 0, "c": 1, "d": 0}, 1, {"x": "fuse", "default": "mean"})
    assert cal["w"] == 0.75                                   # the classifier is the better ranker here
    assert apply_fusion(1.0, 0.0, cal) == pytest.approx(0.75)
