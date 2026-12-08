"""python -m pipeline --run-dir <dir> [--prompt "..."] [--yes]   (started by run_pipeline.py inside the pipeline image)

Steps, each skipped when a resumed run already has its output:
  1. search    prompt -> videos.csv + plan.json (agents/yt_scraper: queries, text screen, thumbnail check, review)
  2. download  approved videos -> videos/<id>.mp4
  3. label     windows of each video -> labels.csv, windows.csv, segments/<id>_<start>-<end>.mp4
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

from pipeline import download, label, search


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(os.environ["PIPELINE_CONFIG"])
    run_dir = Path(a.run_dir)
    resume = f"python3 run_pipeline.py --resume {run_dir}"

    print("\n== 1/3 search", flush=True)
    if (run_dir / "plan.json").is_file():
        info = json.loads((run_dir / "plan.json").read_text())
        print(f"already done: {info['csv']}")
    else:
        info = search.run(a.prompt, run_dir, cfg, a.yes)
        if info is None:
            print("Stopped at the review: nothing downloaded. Start again with the prompt when ready.")
            return 0
    plan = info["plan"]
    rows = [r for r in csv.DictReader(open(info["csv"])) if r["review_status"] == "approved"]
    print(f"concept {plan['concept']}: {plan['definition']}\n{len(rows)} approved videos")
    if not rows:
        return 0

    print(f"\n== 2/3 download ({len(rows)} videos)", flush=True)
    videos, blocked = download.run([r["video_id"] for r in rows], run_dir / "videos", cfg["download"])
    ok = [v for v, p in videos.items() if isinstance(p, Path)]
    print(f"{len(ok)} of {len(rows)} videos downloaded")
    if blocked:
        print(f"\nYouTube blocked the downloads: {blocked}\n"
              "Fix: put a cookies.txt path (Netscape format, from a logged-in browser) in pipeline.yaml download.cookies, "
              f"or a proxy in download.proxy, then: {resume}")

    print(f"\n== 3/3 label ({len(ok)} videos, labeller {cfg['endpoints']['labeller']['model']})", flush=True)
    if not ok:
        print(f"nothing downloaded, nothing to label.\n\n== stopped: {run_dir}\n"
              f"  videos.csv     {len(rows)} approved videos (search + review)")
        if blocked:
            print(f"  next: fix the YouTube block (above), then {resume}")
        return 2 if blocked else 1
    out = label.run(rows, videos, run_dir, plan, cfg)
    pos = [o for o in out if o["positive"] is True]
    n_seg = sum(len(json.loads(o["segments"])) for o in pos)
    summary = {"run_dir": str(run_dir), "concept": plan["concept"], "definition": plan["definition"],
               "approved": len(rows), "downloaded": len(ok), "youtube_blocked": blocked,
               "videos_with_action": len(pos), "segments": n_seg,
               "seconds_with_action": round(sum(o["positive_seconds"] for o in pos), 1)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n== done: {run_dir}\n"
          f"  videos.csv     {len(rows)} approved videos (search + review)\n"
          f"  videos/        {len(ok)} downloaded\n"
          f"  labels.csv     {len(pos)} of {len(out)} labelled videos show the action "
          f"({summary['seconds_with_action']} s in {n_seg} segments)\n"
          f"  windows.csv    p(yes) of every {cfg['label'].get('window_s', 8)} s window (pick another threshold here)\n"
          f"  segments/      {n_seg} clips of the action" + ("" if cfg["label"].get("save_clips", True) else " (off)"))
    if blocked:
        print(f"  not finished: YouTube blocked downloads; after fixing it: {resume}")
    return 2 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
