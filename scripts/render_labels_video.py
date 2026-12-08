"""Before / model / after-review video for a label run: one 1920 x 1080 video per labelled video, four panels:

  top left      the raw video
  top right     the model's first labels (each 4 s window: label + score, green = positive) and its boxes
  bottom left   the labels after review (human verdicts where answered, else the QC decision) and the boxes
  bottom right  timeline: model vs after review, reviewed windows marked, changed ones highlighted; playhead
Box / mask concepts: panel 2 shows the model's boxes, panel 3 the boxes after the box review; a window counts as
positive when it has a box, and as reviewed when one of its boxes has a verdict.

    AUTOLABEL_DATA=<data dir> PYTHONPATH=. python3 scripts/render_labels_video.py --concept shaving_face \\
        --run label-20261026-192751-d1f8 [--video G5BnG8NvKyQ] [--out data/<...>/renders]
"""
import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from autolabel.bridge import run_labels
from autolabel.context import Ctx

W, H = 1920, 1080
PW, PH = 960, 540
GREEN, GREY, RED, YELLOW, ORANGE, WHITE, BLACK = ((60, 180, 75), (110, 110, 110), (60, 60, 200), (0, 215, 255),
                                                  (0, 140, 255), (255, 255, 255), (0, 0, 0))


def windows(ctx, run_id: str, video_id: str, positive: str) -> list[dict]:
    """The run's windows of one video: the model's call (QC decision, else score >= 0.5) and the review verdict."""
    db = ctx.store.db if hasattr(ctx.store, "db") else ctx.store.conn
    rows = db.execute("SELECT p.id, p.t0, p.t1, p.score, p.label, p.qc_status, p.qc_reason, r.verdict FROM predictions p "
                      "LEFT JOIN reviews r ON r.prediction_id = p.id AND r.run_id = p.run_id "
                      "WHERE p.run_id = ? AND p.video_id = ? ORDER BY p.t0", (run_id, video_id)).fetchall()
    out = []
    for pid, t0, t1, score, label, qc, reason, verdict in rows:
        model_pos = qc == "auto_pos" or (qc != "auto_neg" and (score or 0) >= 0.5)
        rev_pos = None if verdict is None else verdict in ("yes", positive)
        out.append({"id": pid, "t0": t0, "t1": t1, "score": score or 0.0, "label": label or "", "qc": qc,
                    "reason": reason, "model_pos": model_pos, "verdict": verdict, "review_pos": rev_pos})
    return out


def box_windows(ctx, run_id: str, video_id: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Box / mask run: (windows as in windows(), model keyframes, keyframes after review) of one video."""
    from autolabel.boxes.gt import box_reviews
    from autolabel.boxes.labels import _thr, box_run_labels

    rows = [r for r in ctx.store.predictions(run_id) if r["video_id"] == video_id]
    thr = _thr(rows)
    model = [{"t": f.get("t"), "W": f.get("W"), "H": f.get("H"),
              "boxes": [b for b in f.get("boxes") or [] if float(b.get("score") or 0) >= thr]}
             for r in rows for f in (r.get("attributes") or {}).get("frames") or []]
    after = next((v["frames"] for v in box_run_labels(ctx, run_id)["videos"] if v["video_id"] == video_id), [])
    revs = [r for r in box_reviews(ctx, run_id=run_id) if r["video_id"] == video_id]
    out = []
    for r in sorted(rows, key=lambda r: r["t0"]):
        inside = lambda t: r["t0"] <= float(t or 0) < r["t1"]
        n_model = sum(len(k["boxes"]) for k in model if inside(k["t"]))
        n_after = sum(len(k["boxes"]) for k in after if inside(k["t"]))
        mine = [v for v in revs if inside(v["t"])]
        verdicts = Counter(v["verdict"] for v in mine)
        out.append({"id": r["id"], "t0": r["t0"], "t1": r["t1"], "score": r["score"] or 0.0,
                    "label": f"{n_model} boxes", "qc": r["qc_status"], "reason": r["qc_reason"],
                    "model_pos": n_model > 0, "review_pos": (n_after > 0) if mine else None,
                    "verdict": ", ".join(f"{k} {n}" for k, n in verdicts.items()) if mine else None})
    return out, model, after


def at(items: list[dict], t: float) -> dict | None:
    return next((w for w in items if w["t0"] <= t < w["t1"]), None)


def text(img, s: str, xy, scale=0.9, color=WHITE, thick=2):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def panel(frame, title: str, banner: str | None = None, positive: bool | None = None, boxes=(), src_wh=None):
    img = cv2.resize(frame, (PW, PH), interpolation=cv2.INTER_CUBIC)
    if boxes and src_wh:
        sx, sy = PW / src_wh[0], PH / src_wh[1]
        for b in boxes:
            x0, y0, x1, y1 = b["box"]
            col = ORANGE if b.get("source") == "review" else YELLOW
            cv2.rectangle(img, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), col, 3)
            text(img, f"{b['label']} {b.get('score', 0):.2f}", (int(x0 * sx) + 4, max(24, int(y0 * sy) - 8)), 0.6, col)
    cv2.rectangle(img, (0, 0), (PW, 44), BLACK, -1)
    text(img, title, (12, 31), 0.9)
    if banner is not None:
        col = GREEN if positive else (GREY if positive is False else ORANGE)
        cv2.rectangle(img, (0, PH - 52), (PW, PH), col, -1)
        text(img, banner, (12, PH - 16), 0.9)
    return img


def timeline(wins: list[dict], segs: list[dict], positive: str, dur: float, t: float) -> np.ndarray:
    img = np.full((PH, PW, 3), 30, np.uint8)
    x = lambda s: int(40 + (PW - 80) * min(max(s / max(dur, 1e-6), 0), 1))
    text(img, "Timeline", (40, 50), 1.0)
    rows = [("model (first labels)", 120), ("after review", 240)]
    for name, y in rows:
        text(img, name, (40, y - 14), 0.7)
        cv2.rectangle(img, (x(0), y), (x(dur), y + 60), (60, 60, 60), -1)
    for w in wins:
        cv2.rectangle(img, (x(w["t0"]), 120), (x(w["t1"]) - 1, 180), GREEN if w["model_pos"] else GREY, -1)
        if w["qc"] not in ("auto_pos", "auto_neg"):   # sent to a reviewer
            cv2.rectangle(img, (x(w["t0"]), 118), (x(w["t1"]) - 1, 182), YELLOW, 3)
    for s in segs:
        cv2.rectangle(img, (x(s["t0"]), 240), (x(s["t1"]) - 1, 300), GREEN if s["label"] == positive else GREY, -1)
    for w in wins:
        if w["review_pos"] is not None:
            changed = w["review_pos"] != w["model_pos"]
            cv2.rectangle(img, (x(w["t0"]), 238), (x(w["t1"]) - 1, 302), ORANGE if changed else YELLOW, 3)
    cv2.line(img, (x(t), 100), (x(t), 320), WHITE, 2)
    reviewed = [w for w in wins if w["review_pos"] is not None]
    changed = [w for w in reviewed if w["review_pos"] != w["model_pos"]]
    text(img, f"{len(wins)} windows of 4 s | auto-decided {sum(w['qc'] in ('auto_pos', 'auto_neg') for w in wins)} | "
              f"reviewed {len(reviewed)} | changed by reviewer {len(changed)}", (40, 370), 0.65)
    for i, (col, s) in enumerate([(GREEN, positive), (GREY, "background"), (YELLOW, "sent to / answered by reviewer"),
                                  (ORANGE, "reviewer changed the model's call")]):
        cv2.rectangle(img, (40, 400 + i * 32), (64, 420 + i * 32), col, -1)
        text(img, s, (76, 418 + i * 32), 0.6)
    text(img, f"t = {t:5.1f} s / {dur:.1f} s", (PW - 300, 50), 0.8)
    return img


def render(ctx, run_id: str, video: dict, path: str, out: Path) -> Path:
    positive = ctx.spec.positive_label
    box = ctx.spec.label_type in ("bbox_track", "mask")
    if box:
        wins, model_kf, after_kf = box_windows(ctx, run_id, video["video_id"])
        segs = [{"t0": w["t0"], "t1": w["t1"], "label": positive if (w["review_pos"] if w["review_pos"] is not None
                                                                      else w["model_pos"]) else "background",
                 "source": "review" if w["verdict"] else "auto"} for w in wins]
    else:
        wins = windows(ctx, run_id, video["video_id"], positive)
        segs = video.get("segments") or []
        model_kf = after_kf = video.get("frames") or []
    model_frames = {round(k["t"], 2): k for k in model_kf}   # keyframes with boxes
    keyframes = {round(k["t"], 2): k for k in after_kf}
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                            "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    last_boxes: list = []
    last_model: list = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        kf = min(keyframes.items(), key=lambda kv: abs(kv[0] - t), default=None)
        if kf and abs(kf[0] - t) <= 0.5:
            last_boxes = kf[1]["boxes"]
        elif kf and abs(kf[0] - t) > 2.0:
            last_boxes = []
        mk = min(model_frames.items(), key=lambda kv: abs(kv[0] - t), default=None)
        if mk and abs(mk[0] - t) <= 0.5:
            last_model = mk[1]["boxes"]
        elif mk and abs(mk[0] - t) > 2.0:
            last_model = []
        ref = kf or mk
        src_wh = (ref[1]["W"], ref[1]["H"]) if ref else (frame.shape[1], frame.shape[0])
        w, s = at(wins, t), at(segs, t)
        m_txt = (f"model: {w['label']} {w['score']:.2f}" + ("  -> sent to review" if w["qc"] not in ("auto_pos", "auto_neg")
                                                            else "")) if w else "model: -"
        if s:
            r_txt = f"final: {s['label']} ({s.get('source', 'auto')})"
            if w and w["review_pos"] is not None:
                r_txt += f"  reviewer: {w['verdict']}" + ("  CHANGED" if w["review_pos"] != w["model_pos"] else "")
        else:
            r_txt = "final: (waiting for review)"
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:PH, :PW] = panel(frame, "1. Raw video")
        canvas[:PH, PW:] = panel(frame, "2. Model's first labels", m_txt, w["model_pos"] if w else None,
                                 last_model if box else [b for b in last_boxes if b.get("source") != "review"], src_wh)
        canvas[PH:, :PW] = panel(frame, "3. After review", r_txt, (s["label"] == positive) if s else None,
                                 last_boxes if (s and s["label"] == positive) else [], src_wh)
        canvas[PH:, PW:] = timeline(wins, segs, positive, dur, t)
        enc.stdin.write(canvas.tobytes())
        i += 1
    enc.stdin.close()
    enc.wait()
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concept", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--video", default=None, help="one video id (default: every video of the run)")
    ap.add_argument("--out", default=None, help="output folder (default: <data>/renders/<run>)")
    a = ap.parse_args()
    ctx = Ctx.load(f"configs/concepts/{a.concept}.yaml")
    labels = run_labels(ctx, a.run)
    out_dir = Path(a.out) if a.out else ctx.paths.data / "renders" / a.run
    for v in labels["videos"]:
        if a.video and v["video_id"] != a.video:
            continue
        row = ctx.store.get_video(v["video_id"]) or {}
        if not row.get("path") or not Path(row["path"]).exists():
            print("no local media for", v["video_id"])
            continue
        print("rendered", render(ctx, a.run, v, row["path"], out_dir / f"{v['video_id']}.mp4"), flush=True)


if __name__ == "__main__":
    main()
