"""Second VLM pass over a label run: re-check every window the first pass called positive with two stricter
questions, and keep it only when both say yes.

Pass 1 (`autolabel label`) scores every window with the concept's question. Pass 2 splits each positive window into
halves (default 4 s, 16 frames each at 4 fps) and asks:
  ACTION  is the concept clearly happening, with the tool visible and in use? (not only held, shown or advertised)
  REAL    is this real camera footage? (not animation, cartoon, AI-generated stills, slideshow, text screen, render)
A window is kept when either half has p_action >= --keep (0.8) and p_real >= the model's REAL threshold: registry
params.real_keep if set (reviso-9b: 0.2, its REAL answers run low on real footage), else --keep; --real-keep overrides.

Re-test (our benchmark log s18; mopping / sweeping / vacuuming, 2 independent samples, 584 windows checked by eye),
pass-2 precision of correct windows (counting partial) / recall of correct windows:
  reviso-9b    87% (98%) / 89%   (REAL >= 0.2; the default model)
  qwen3vl-8b   84% (98%) / 86%
  tarsier2-7b  75% (96%) / 91%
The REAL question is also the filter for animated / AI / slideshow footage the team flagged in the box datasets.

    PYTHONPATH=. python3 scripts/window_recheck.py --concept floor_mopping --run <label run id> [--model qwen3vl-8b]
        [--action-question "..."] [--out data/reports/recheck_<run>.json]

Writes {run_id, model, questions, windows: [{video_id, t0, t1, pass1, halves: [{t0, action, real}], keep}], kept}
and a CSV of the kept windows next to it. Uses the model's container (it must be up: `autolabel models up <id>`).
"""
import argparse
import csv
import json
from pathlib import Path

from autolabel.context import Ctx
from autolabel.models.contract import InferRequest

REAL_Q = ("Is this clip real camera footage of a real place? Answer no if it is an animation, cartoon, AI-generated "
          "image, slideshow of still pictures, a screen with mostly text or graphics, or an advert with product renders. "
          "Answer yes or no.")


def action_question(spec) -> str:
    return (f"Is this clearly happening in the clip: {spec.description}? The person and the tool must be visible and "
            "the tool in use. Answer no if the tool is only held, carried or shown, if it is a product close-up or "
            "advert, or if nothing of this happens. Answer yes or no.")


DEFAULT_MODEL = "reviso-9b"


def real_threshold(ctx, model: str, keep: float, real_keep: float | None = None) -> float:
    """REAL threshold: the explicit value, else the model's registry params.real_keep, else the ACTION threshold."""
    if real_keep is not None:
        return real_keep
    return float(ctx.registry[model].params.get("real_keep", keep))


def recheck(ctx, run_id: str, model: str = DEFAULT_MODEL, pass1_thr: float = 0.5, keep: float = 0.8,
            half_s: float = 4.0, n_frames: int = 16, action_q: str | None = None, out: Path | None = None,
            real_keep: float | None = None) -> dict:
    """Re-check the pass-1 positive windows of `run_id`; writes `out` (JSON, resumable) and a CSV of kept windows."""
    real_thr = real_threshold(ctx, model, keep, real_keep)
    rows = [r for r in ctx.store.predictions(run_id) if (r["score"] or 0) >= pass1_thr]
    if not rows:
        raise SystemExit(f"run {run_id}: no window scored >= {pass1_thr}")
    questions = {"action": action_q or action_question(ctx.spec), "real": REAL_Q}
    out = Path(out or ctx.paths.reports / f"recheck_{run_id}_{model}.json")
    scores = json.loads(out.read_text()).get("scores", {}) if out.exists() else {}   # "<video>|<half t0>|<q>" -> p
    vlm = ctx.client(model)
    halves_of = lambda r: [round(r["t0"] + k * half_s, 3) for k in range(max(1, round((r["t1"] - r["t0"]) / half_s)))]
    by_video: dict[str, list[dict]] = {}
    for r in rows:
        by_video.setdefault(r["video_id"], []).append(r)
    for vid, rs in by_video.items():
        halves = sorted({t for r in rs for t in halves_of(r)})
        for q, text in questions.items():
            todo = [t for t in halves if f"{vid}|{t}|{q}" not in scores]
            if not todo:
                continue
            res = vlm.infer(InferRequest(task="classify_windows", video_id=vid, frames_dir=str(ctx.frames_dir(vid)),
                                         fps=ctx.fps, windows=[(t, t + half_s) for t in todo],
                                         params={"prompt": text, "mode": "images", "n_frames": n_frames}))
            for t, x in zip(todo, res.results):
                if x.score is not None:                 # a failed answer is retried by the next run
                    scores[f"{vid}|{t}|{q}"] = x.score
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"scores": scores}))
        print("recheck", vid, len(rs), "windows", flush=True)

    windows = []
    for r in rows:
        hs = [{"t0": t, "action": scores.get(f"{r['video_id']}|{t}|action"), "real": scores.get(f"{r['video_id']}|{t}|real")}
              for t in halves_of(r)]
        ok = any((h["action"] or 0.0) >= keep and (h["real"] or 0.0) >= real_thr for h in hs)
        windows.append({"video_id": r["video_id"], "t0": r["t0"], "t1": r["t1"], "pass1": r["score"],
                        "halves": hs, "keep": ok})
    kept = [w for w in windows if w["keep"]]
    result = {"run_id": run_id, "model": model, "questions": questions, "keep_thr": keep, "real_thr": real_thr, "windows": windows,
              "kept": len(kept), "scores": scores}
    out.write_text(json.dumps(result, indent=1))
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "t0", "t1", "label", "pass1_score"])
        for k in kept:
            w.writerow([k["video_id"], k["t0"], k["t1"], ctx.spec.positive_label, k["pass1"]])
    print(f"RECHECK {len(rows)} pass-1 windows -> {len(kept)} kept -> {out}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--concept", required=True)
    ap.add_argument("--run", required=True, help="label run id (pass 1)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="registry id of the VLM for pass 2")
    ap.add_argument("--pass1-thr", type=float, default=0.5, help="pass-1 score that counts as positive")
    ap.add_argument("--keep", type=float, default=0.8, help="p(action) a half needs to keep its window")
    ap.add_argument("--real-keep", type=float, help="p(real) a half needs (default: the model's registry "
                    "params.real_keep, else --keep)")
    ap.add_argument("--half-s", type=float, default=4.0)
    ap.add_argument("--n-frames", type=int, default=16)
    ap.add_argument("--action-question", help="override the ACTION question (default: built from the concept)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    recheck(Ctx.load(a.concept), a.run, a.model, a.pass1_thr, a.keep, a.half_s, a.n_frames, a.action_question, a.out,
            a.real_keep)


if __name__ == "__main__":
    main()
