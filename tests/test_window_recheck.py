"""Second VLM pass (scripts/window_recheck.py): only pass-1 positives are re-asked, per 4 s half, with an ACTION and a
REAL question; a window stays when one half has both >= the keep threshold; reruns reuse stored answers."""
from __future__ import annotations

import json
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import window_recheck as wr  # noqa: E402


class QuestionClient:
    """p(yes) by question and half start: action high only from t=8, real low for video 'anim'."""

    def __init__(self):
        self.asked = []

    def infer(self, req):
        from autolabel.models.contract import InferResponse, WindowResult

        real = req.params["prompt"] == wr.REAL_Q
        out = []
        for t0, t1 in req.windows:
            self.asked.append((req.video_id, t0, "real" if real else "action"))
            p = (0.1 if req.video_id == "anim" else 0.95) if real else (0.9 if t0 >= 8 else 0.2)
            out.append(WindowResult(t0=t0, t1=t1, score=p))
        assert req.params["mode"] == "images" and req.params["n_frames"] == 16
        return InferResponse(model_id="fake", version="test", task=req.task, results=out, timing_s=0.0,
                             n_items=len(out))


def test_recheck_keeps_only_windows_with_a_real_clear_half(ctx, media, monkeypatch, tmp_path):
    for v in ("real", "anim"):
        media(v, 3)
    run = ctx.store.new_run(ctx.concept, "label")
    ctx.store.add_predictions(run, ctx.concept, [
        {"video_id": v, "t0": 8.0 * i, "t1": 8.0 * i + 8.0, "score": s, "window_id": i}
        for v in ("real", "anim") for i, s in enumerate((0.9, 0.95, 0.3))])
    cl = QuestionClient()
    monkeypatch.setattr(ctx, "client", lambda mid: cl)
    out = tmp_path / "recheck.json"
    res = wr.recheck(ctx, run, out=out)

    asked = {(v, t) for v, t, _ in cl.asked}
    assert asked == {(v, t) for v in ("real", "anim") for t in (0.0, 4.0, 8.0, 12.0)}   # window 2 (0.3) not re-asked
    keep = {(w["video_id"], w["t0"]): w["keep"] for w in res["windows"]}
    assert keep == {("real", 0.0): False, ("real", 8.0): True, ("anim", 0.0): False, ("anim", 8.0): False}
    assert res["kept"] == 1 and json.loads(out.read_text())["kept"] == 1
    assert out.with_suffix(".csv").read_text().splitlines()[1].startswith("real,8.0,16.0,")

    n = len(cl.asked)
    wr.recheck(ctx, run, out=out)                    # resumable: nothing is asked twice
    assert len(cl.asked) == n


def test_action_question_names_the_concept(ctx):
    q = wr.action_question(ctx.spec)
    assert ctx.spec.description in q and q.endswith("Answer yes or no.")


def test_real_threshold_is_per_model(ctx, media, monkeypatch, tmp_path):
    """reviso-9b (the default) keeps a half at p(real) 0.5 (registry real_keep 0.2); qwen3vl-8b needs --keep (0.8)."""
    media("dim", 2)
    run = ctx.store.new_run(ctx.concept, "label")
    ctx.store.add_predictions(run, ctx.concept, [{"video_id": "dim", "t0": 8.0, "t1": 16.0, "score": 0.9, "window_id": 1}])

    class Dim(QuestionClient):
        def infer(self, req):
            res = super().infer(req)
            if req.params["prompt"] == wr.REAL_Q:
                for x in res.results:
                    x.score = 0.5
            return res

    monkeypatch.setattr(ctx, "client", lambda mid: Dim())
    assert wr.DEFAULT_MODEL == "reviso-9b" and ctx.registry["reviso-9b"].params["real_keep"] == 0.2
    res = wr.recheck(ctx, run, out=tmp_path / "a.json")
    assert res["real_thr"] == 0.2 and res["kept"] == 1
    assert wr.recheck(ctx, run, model="qwen3vl-8b", out=tmp_path / "b.json")["kept"] == 0
    assert wr.recheck(ctx, run, real_keep=0.6, out=tmp_path / "c.json")["kept"] == 0
