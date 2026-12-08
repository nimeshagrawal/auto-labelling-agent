"""Fix 11: the student's feature means and logistic fit run with BLAS / OpenMP capped at resources.torch_threads
(the box is shared; uncapped they took 64 OpenBLAS / 96 OpenMP threads)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_info

from autolabel.datasets.build import build_dataset
from autolabel.media.video import n_frames
from autolabel.models.contract import InferResponse, WindowResult
from autolabel.training import StudentTrainer, student_trainer

C = "shaving_face"
N_WIN = 6
CAP = 2


def _max_threads() -> int:
    return max((i["num_threads"] for i in threadpool_info()), default=0)


class _Embed:
    """embed_windows stand-in: per-frame features separable along dim 0 (even windows positive)."""

    def __init__(self, out_dir: Path):
        self.dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

    def infer(self, req):
        n = n_frames(req.frames_dir)
        rng = np.random.default_rng(len(req.video_id))
        E = rng.normal(0.0, 0.2, (n, 4))
        E[:, 0] += [1.0 if (f // 16) % 2 == 0 else -1.0 for f in range(n)]
        path = self.dir / f"{req.video_id}.npy"
        np.save(path, E.astype(np.float16))
        return InferResponse(model_id="siglip-so400m", version="test", task=req.task,
                             results=[WindowResult(t0=a, t1=b) for a, b in req.windows], n_items=len(req.windows),
                             artifacts={"frame_emb": str(path)})


def test_fix_qc_student_fit_and_feature_means_run_under_the_thread_cap(ctx, media, tmp_path, monkeypatch):
    if _max_threads() <= CAP:
        pytest.skip(f"BLAS/OpenMP already use <= {CAP} threads here: a cap would not be observable")
    for vid, sp in (("s0", "seed"), ("s1", "seed"), ("t0", "test")):
        media(vid, N_WIN, f"ch_{vid}")
        ctx.store.add_gt(C, vid, [{"t0": i * 4.0, "t1": (i + 1) * 4.0, "label": C} for i in range(0, N_WIN, 2)],
                         "ann", "gt", [(0.0, N_WIN * 4.0)])
    ctx.store.set_splits(C, {"s0": "seed", "s1": "seed", "t0": "test"})
    ctx.cfg["resources"]["ram_min_free_gb"] = 0
    ctx.cfg["resources"]["torch_threads"] = CAP
    fake = _Embed(tmp_path / "emb")
    monkeypatch.setattr(ctx, "client", lambda mid: fake)
    info = build_dataset(ctx)

    seen: dict[str, list[int]] = {"fit": [], "means": []}
    real_means = student_trainer.window_means

    def means(*a, **k):
        seen["means"].append(_max_threads())
        return real_means(*a, **k)

    class LR(student_trainer.LogisticRegression):
        def fit(self, *a, **k):
            seen["fit"].append(_max_threads())
            return super().fit(*a, **k)

    monkeypatch.setattr(student_trainer, "window_means", means)
    monkeypatch.setattr(student_trainer, "LogisticRegression", LR)
    res = StudentTrainer().train(ctx, info["manifest"], None)

    assert res["n_train"] == 2 * N_WIN and res["metrics"]["test"]["ap"] == pytest.approx(1.0)
    assert seen["fit"] == [CAP] and seen["means"] == [CAP] * 3            # one feature pass per video
    assert _max_threads() > CAP                                           # scoped: the caps are lifted afterwards
