"""YouTube sourcing through yt-dlp, throttled for the shared 100 Mbps uplink.

Why it is built this way (numbers from the shaving trials):
* The system yt-dlp (2025.10) fails on YouTube (SABR / "page needs to be reloaded"). The project runs its own
  latest yt-dlp + deno (the JS runtime for YouTube's player challenges) from scripts/setup_ytdlp.sh
  (config tools.yt_dlp); that venv's bin dir goes first on PATH so yt-dlp finds deno next to it.
* Discovery is search only: 59% of search hits looked relevant vs 10% of a channel crawl.
* Screening needs only metadata and storyboards (median 0.3 MB, ~49x smaller than the 360p video), so only
  accepted videos are downloaded, and always whole: section downloads cost more per minute (3.1 vs 1.8 MB).
* info.json is written by a call WITHOUT subtitles (subtitle HTTP 429s abort the info write). Subtitles and the
  storyboard are then fetched from that info.json (--load-info-json), which skips a second page extraction.
* Every call carries --limit-rate / --sleep-requests (cfg network), at most network.max_workers calls run at once,
  every byte is reserved before and recorded after in NetBudget (the store ledger), and the STOP file kills a
  running call within a second.

Bytes recorded = bytes that landed in data/media/<id>/ (files new or changed by the call), never less than the
measured wire cost of a search/metadata call (WIRE_*: search results are not saved). A live smoke test measured
search 149 KB + info.json 180 KB + storyboard 85 KB of wire for one 3-minute video; info.json files (0.35-0.65 MB)
are larger than their compressed wire cost, so the ledger errs on the high side.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
from collections import Counter
from contextlib import ExitStack
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from autolabel.config import tool
from autolabel.media.video import probe_duration
from autolabel.netbudget import BudgetExceeded, NetBudget, known_duration, net_lock
from autolabel.resources import Stopped, stop_requested

log = logging.getLogger(__name__)

FORMAT_360P = "bv[height<=360][vcodec^=avc1]/bv[height<=360]/b[height<=360]"   # video only, whole file
STORYBOARD_FORMAT = "sb0/sb1"     # sb0 = 320x180 tiles in 3x3 sheets, sb1 = 160x90 in 5x5 (what the trials used)
SUB_LANGS = "en,en-orig"
EST_SEARCH_BYTES = 1 << 20        # reservations (upper bounds) per call
EST_META_BYTES = 3 << 20
EST_SUBS_BYTES = 1 << 20
WIRE_SEARCH_BYTES = 160 << 10     # wire bytes measured per call (smoke test 2026-10-02: search 149 KB, info page
WIRE_META_BYTES = 192 << 10       # 180 KB for a 555 KB info.json), recorded when the saved files are smaller
SB_BYTES_PER_PX = 0.16            # storyboard sheets: p99 over 165 trial storyboards was 0.154 bytes per pixel
NET_LOCK = threading.Lock()       # NetBudget is not thread-safe: every reserve/record in sourcing goes through this


class YouTubeError(RuntimeError):
    pass


# ---- paths shared with screening --------------------------------------------------------------------------
def media_dir(ctx, video_id: str) -> Path:
    return ctx.paths.media / video_id


def info_json(ctx, video_id: str) -> Path:
    return media_dir(ctx, video_id) / f"{video_id}.info.json"


def video_file(ctx, video_id: str) -> Path:
    return media_dir(ctx, video_id) / f"{video_id}.mp4"


def find_mhtml(ctx, video_id: str) -> Path | None:
    """The storyboard of a video (sb0 sorts before sb1); None when there is none yet."""
    d = media_dir(ctx, video_id)
    if not d.is_dir():
        return None
    files = sorted(p for p in d.iterdir() if p.suffix == ".mhtml" and p.is_file() and p.stat().st_size > 0)
    return files[0] if files else None


def watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


# ---- subprocess -----------------------------------------------------------------------------------------------
def run_cmd(cmd: list[str], *, env: dict | None = None, timeout: float | None = None, stop_paths=None,
            poll_s: float = 1.0) -> subprocess.CompletedProcess:
    """Run a network tool; kill it when the STOP file appears (stop_paths) or `timeout` seconds pass."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                         errors="replace", env=env)
    t0 = time.monotonic()
    while True:
        try:
            out, err = p.communicate(timeout=poll_s)
            return subprocess.CompletedProcess(cmd, p.returncode, out, err)
        except subprocess.TimeoutExpired:
            if stop_paths is not None and stop_requested(stop_paths):
                _kill(p)
                raise Stopped(f"STOP file present ({stop_paths.stop_file}); killed {Path(cmd[0]).name}") from None
            if timeout is not None and time.monotonic() - t0 > timeout:
                _kill(p)
                raise TimeoutError(f"{Path(cmd[0]).name} gave no result within {timeout:.0f} s") from None


def _kill(p) -> None:
    p.terminate()
    try:
        p.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()


def parse_json_output(text: str) -> dict:
    """yt-dlp -J output; tolerates warnings printed before (or after) the JSON object."""
    dec = json.JSONDecoder()
    starts = [m.start() for m in re.finditer(r"(?m)^\{", text)] + [text.find("{")]
    for i in dict.fromkeys(starts):   # a JSON line first, then the first "{" anywhere
        if i < 0:
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"no JSON object in yt-dlp output: {text[:200]!r}")


def _last_error(r: subprocess.CompletedProcess | None) -> str:
    if r is None:
        return "no result"
    lines = [ln for ln in (r.stderr or "").splitlines() if ln.strip()]
    err = [ln for ln in lines if "ERROR" in ln] or lines or [f"exit {r.returncode}"]
    return err[-1][:300]


def rate_bps(rate: str | float) -> float:
    """yt-dlp rate syntax ("500K", "4.2M", bytes) -> bytes/s (K = 1024, as yt-dlp)."""
    s = str(rate).strip().upper().removesuffix("B")
    mult = {"K": 2**10, "M": 2**20, "G": 2**30}.get(s[-1:], 1)
    return float(s[:-1] if mult > 1 else s) * mult


def _dir_state(d: Path) -> dict[str, tuple[int, int]]:
    out = {}
    for p in d.iterdir() if d.is_dir() else []:
        try:
            st = p.stat()
        except FileNotFoundError:   # a temp file yt-dlp removed meanwhile
            continue
        if p.is_file():
            out[p.name] = (st.st_size, st.st_mtime_ns)
    return out


def _new_bytes(before: dict, after: dict) -> int:
    """Bytes in files that are new or changed (temp files yt-dlp deleted do not count; the final file does)."""
    return sum(size for name, (size, mt) in after.items() if before.get(name) != (size, mt))


# ---- the wrapper ------------------------------------------------------------------------------------------------
class YouTube:
    """yt-dlp bound to one run: NetBudget reservations and ledger rows carry `run_id`."""

    def __init__(self, ctx, run_id: str):
        self.ctx, self.run_id = ctx, run_id
        self.exe = tool(ctx.cfg, "yt_dlp")
        net = ctx.cfg["network"]
        self.workers = max(1, int(net.get("max_workers", 2)))
        self.rate = str(net.get("rate_limit", "500K"))
        self.throttle = ["--limit-rate", self.rate, "--sleep-requests", str(net.get("sleep_requests", 2))]
        self.budget = NetBudget(ctx.store, run_id, ctx.cfg)

    def _env(self) -> dict:
        env = {**os.environ, "DENO_NO_UPDATE_CHECK": "1"}   # no stray deno update request per call
        if os.sep in self.exe:   # the venv bin dir also holds deno
            env["PATH"] = os.pathsep.join([str(Path(self.exe).parent), env.get("PATH", "")])
        return env

    def _run(self, args: list[str], timeout: float = 900.0) -> subprocess.CompletedProcess:
        cmd = [self.exe, "--ignore-config", "--no-progress", *self.throttle, *args]
        try:
            return run_cmd(cmd, env=self._env(), timeout=timeout, stop_paths=self.ctx.paths)
        except FileNotFoundError as e:
            raise YouTubeError(f"yt-dlp not found at {self.exe}: run scripts/setup_ytdlp.sh") from e

    def _call(self, video_id: str, kind: str, est: int, args: list[str], *, budget: NetBudget | None = None,
              reserve: bool = True, floor: int = 0, timeout: float = 900.0) -> subprocess.CompletedProcess:
        """reserve -> yt-dlp -> record what landed in the video dir (also when the call fails or is stopped)."""
        budget = budget or self.budget
        d = media_dir(self.ctx, video_id)
        d.mkdir(parents=True, exist_ok=True)
        if reserve:
            with NET_LOCK:
                budget.reserve(est, f"{kind} {video_id}")
        before, r = _dir_state(d), None
        try:
            r = self._run(args, timeout=timeout)
            return r
        finally:
            got = _new_bytes(before, _dir_state(d))
            with NET_LOCK:   # the floor only applies when the call completed (pages are not saved to disk)
                budget.record(video_id, kind, max(got, floor) if r is not None else got, reserved=est)

    def _out(self, video_id: str, tmpl: str = "%(id)s.%(ext)s") -> str:
        return str(media_dir(self.ctx, video_id) / tmpl)

    # ---- search ------------------------------------------------------------------------------------------
    def search(self, queries: list[str], n: int) -> list[dict]:
        """Flat search (one request per query, no per-video page). Entries are deduplicated by id, keep every
        query that found them ("queries") and are NOT filtered (see `discover`)."""
        found: dict[str, dict] = {}
        failed = []
        for q in queries:
            self.ctx.check_stop()
            with NET_LOCK:
                self.budget.reserve(EST_SEARCH_BYTES, f"search {q!r}")
            r = None
            try:
                r = self._run(["--flat-playlist", "-J", "--", f"ytsearch{int(n)}:{q}"], timeout=300)
            except TimeoutError as e:
                log.warning("search %r: %s", q, e)
            finally:
                got = max(len((r.stdout or "").encode()), WIRE_SEARCH_BYTES) if r is not None else 0
                with NET_LOCK:
                    self.budget.record(None, "search", got, reserved=EST_SEARCH_BYTES)
            try:
                if r is None or r.returncode != 0:
                    raise ValueError(_last_error(r))
                entries = parse_json_output(r.stdout).get("entries") or []
            except ValueError as e:
                failed.append(q)
                log.warning("search %r failed: %s", q, e)
                continue
            for e in entries:
                ent = _entry(e, q)
                if ent is None:
                    continue
                if ent["id"] in found:
                    if q not in found[ent["id"]]["queries"]:
                        found[ent["id"]]["queries"].append(q)
                else:
                    found[ent["id"]] = ent
        if queries and len(failed) == len(queries):
            raise YouTubeError(f"every search failed ({len(failed)} queries); see the log")
        return list(found.values())

    # ---- metadata + subtitles --------------------------------------------------------------------------------
    def fetch_metadata(self, video_id: str, subs: bool = True) -> Path:
        """info.json in data/media/<id>/ (cached); subtitles best effort right after a fresh info.json."""
        info = info_json(self.ctx, video_id)
        if info.exists():
            return info
        self.ctx.check_stop()
        r = self._call(video_id, "meta", EST_META_BYTES, floor=WIRE_META_BYTES, timeout=600, args=[
            "--skip-download", "--write-info-json", "--no-write-playlist-metafiles", "--no-playlist",
            "--ignore-no-formats-error", "-o", self._out(video_id), "--", watch_url(video_id)])
        if not info.exists():
            raise YouTubeError(f"{video_id}: no info.json ({_last_error(r)})")
        if subs:
            self.fetch_subtitles(video_id)
        return info

    def fetch_subtitles(self, video_id: str) -> list[Path]:
        """English manual/auto subtitles as .vtt, from the info.json (no page re-extraction). Best effort: HTTP 429
        or missing captions only log a warning; budget and STOP errors still propagate."""
        info = info_json(self.ctx, video_id)
        if info.exists():
            try:
                r = self._call(video_id, "subs", EST_SUBS_BYTES, timeout=300, args=[
                    "--load-info-json", str(info), "--skip-download", "--ignore-no-formats-error", "--write-subs",
                    "--write-auto-subs", "--sub-langs", SUB_LANGS, "--sub-format", "vtt", "-i", "-o", self._out(video_id)])
                if r.returncode != 0:
                    log.warning("%s: subtitles: %s", video_id, _last_error(r))
            except (YouTubeError, TimeoutError) as e:
                log.warning("%s: subtitles: %s", video_id, e)
        d = media_dir(self.ctx, video_id)
        return sorted(p for p in d.iterdir() if p.suffix == ".vtt") if d.is_dir() else []

    # ---- storyboard ---------------------------------------------------------------------------------------------
    def fetch_storyboard(self, video_id: str, fmt: str = STORYBOARD_FORMAT) -> Path | None:
        """Storyboard mhtml (<id>.<format_id>.mhtml) from the info.json (fetched first if missing; its errors
        propagate). None when the video has no storyboard or its download failed. yt-dlp itself re-extracts
        from the page when the info.json's signed URLs have expired."""
        have = find_mhtml(self.ctx, video_id)
        if have:
            return have
        info = self.fetch_metadata(video_id)
        est = storyboard_estimate(json.loads(info.read_text()), fmt)
        if not est:
            return None
        self.ctx.check_stop()
        r = self._call(video_id, "storyboard", est, timeout=600, args=[
            "--load-info-json", str(info), "-f", fmt, "-o", self._out(video_id, "%(id)s.%(format_id)s.%(ext)s")])
        path = find_mhtml(self.ctx, video_id)
        if path is None:
            log.warning("%s: storyboard: %s", video_id, _last_error(r))
        return path

    # ---- video -------------------------------------------------------------------------------------------------------
    def download_360p(self, video_id: str, duration_s: float, budget: NetBudget, reserved: int | None = None) -> Path:
        """Whole 360p video-only mp4. The size estimate is reserved first (BudgetExceeded before any byte moves),
        unless the caller already reserved `reserved` bytes; the actual bytes are recorded even on failure/STOP."""
        out = video_file(self.ctx, video_id)
        if out.exists() and out.stat().st_size > 0:
            if reserved:
                with NET_LOCK:
                    budget.record(video_id, "video", 0, reserved=reserved)
            return out
        est = reserved if reserved is not None else budget.estimate_video(duration_s)
        if reserved is None:
            self.ctx.check_stop()
            with NET_LOCK:
                budget.reserve(est, f"video {video_id}")
        r = self._call(video_id, "video", est, budget=budget, reserve=False,
                       timeout=600 + 4 * est / rate_bps(self.rate), args=[
                           "-f", FORMAT_360P, "--remux-video", "mp4", "--no-playlist", "-o", self._out(video_id),
                           "--", watch_url(video_id)])
        if r.returncode != 0 or not out.exists():
            raise YouTubeError(f"{video_id}: download failed ({_last_error(r)})")
        return out


def _entry(e: dict, query: str) -> dict | None:
    vid = e.get("id")
    if not vid or e.get("ie_key") not in (None, "Youtube"):   # channels/playlists in results
        return None
    url = e.get("url") or e.get("webpage_url") or watch_url(vid)
    dur = e.get("duration")
    return {"id": vid, "title": e.get("title") or "", "duration": float(dur) if dur is not None else None,
            "channel_id": e.get("channel_id"), "channel": e.get("channel") or e.get("uploader"), "url": url,
            "view_count": e.get("view_count"), "is_short": "/shorts/" in url,
            "live": e.get("live_status") in ("is_live", "is_upcoming"), "queries": [query]}


def storyboard_estimate(info: dict, fmt: str = STORYBOARD_FORMAT) -> int:
    """Upper-bound bytes of the first available storyboard format in `fmt` (0 = the video has none)."""
    by_id = {f.get("format_id"): f for f in info.get("formats") or []}
    for fid in fmt.split("/"):
        f = by_id.get(fid)
        if f and f.get("columns") and f.get("rows"):
            px = f["columns"] * (f.get("width") or 320) * f["rows"] * (f.get("height") or 180)
            return max(64 << 10, int(len(f.get("fragments") or [1]) * px * SB_BYTES_PER_PX))
    return 0


def _reject_reason(e: dict, src) -> str | None:
    if e["is_short"]:
        return "short"
    if e["live"]:
        return "live"
    if e["duration"] is None:
        return "no_duration"
    if e["duration"] < src.min_duration_s:
        return "too_short"
    if e["duration"] > src.max_duration_s:
        return "too_long"
    return None


# ---- steps ------------------------------------------------------------------------------------------------------
def discover(ctx, run_id: str | None = None) -> int:
    """Search the spec's queries; register new long-form videos as concept videos with status 'discovered'.
    Shorts, live streams, videos outside [min, max]_duration_s and this concept's GT videos are skipped."""
    src = ctx.spec.sources.youtube
    if not src or not src.queries:
        return 0
    store, concept = ctx.store, ctx.concept
    own = run_id is None
    run_id = run_id or store.new_run(concept, "discover", params=src.model_dump())
    stats: Counter = Counter()
    try:
        entries = YouTube(ctx, run_id).search(src.queries, src.max_results_per_query)
        gt = set(store.gt_videos(concept))
        known = {r["video_id"] for r in store.concept_videos(concept)}
        stats["found"] = len(entries)
        for e in entries:
            reason = _reject_reason(e, src) or ("gt" if e["id"] in gt else None) or ("known" if e["id"] in known else None)
            if reason:
                stats[reason] += 1
                continue
            if store.get_video(e["id"]) is None:
                store.upsert_video(e["id"], source="youtube", uri=e["url"], title=e["title"], channel_id=e["channel_id"],
                                   duration=e["duration"],
                                   meta={"query": e["queries"][0], "channel": e["channel"], "views": e["view_count"]})
            store.add_concept_video(concept, e["id"], origin="sourced", status="discovered", info={"queries": e["queries"]})
            stats["new"] += 1
    except BaseException as ex:
        if own:
            store.finish_run(run_id, "stopped" if isinstance(ex, Stopped) else "failed",
                             {**stats, "error": str(ex)[:500]})
        raise
    stats["bytes"] = store.net_bytes(run_id=run_id)
    store.log(concept, "discover", {"run_id": run_id, **stats})
    if own:
        store.finish_run(run_id, "done", dict(stats))
    return stats["new"]


def fetch_accepted(ctx, approve_gb: float | None = None, run_id: str | None = None,
                   video_ids: list[str] | None = None, lift_day_cap: bool = True, lock_wait_s: float = 0.0) -> dict:
    """Download 'screened_in' videos whole at 360p, best screen_score first, on <= network.max_workers threads.

    Admission is decided in rank order on this thread: each video's estimate is reserved before its download
    starts; the first video that would exceed the run/day cap stops admission cleanly (it and the rest are
    reported as skipped). A STOP file kills running downloads, finishes the run as 'stopped' and re-raises.
    `video_ids` limits the run to those videos (an ingest batch downloads only its own; None = every
    'screened_in' video). `lift_day_cap` (NetBudget): whether `approve_gb` may also lift the daily cap (the CLI's
    --approve-gb does; the engine service never does). Downloads hold <data>/.net.lock (netbudget.net_lock), so
    a CLI fetch, a service ingest and /infer never download at once: NetBusy when another holds it after
    `lock_wait_s` seconds (nothing is downloaded, no run is created)."""
    store, concept, cfg = ctx.store, ctx.concept, ctx.cfg
    only = None if video_ids is None else set(video_ids)
    rows = sorted((r for r in store.concept_videos(concept, status="screened_in")
                   if only is None or r["video_id"] in only),
                  key=lambda r: -float(r["info"].get("screen_score") or 0.0))

    def scan():
        todo, already, no_dur = [], {}, []
        for r in rows:
            vid = r["video_id"]
            v = store.get_video(vid) or {}
            have = next((p for p in (v.get("path"), str(video_file(ctx, vid)))
                         if p and p.endswith(".mp4") and Path(p).exists()), None)
            if have:
                already[vid] = have
                continue
            dur = known_duration(ctx, vid)
            if dur:
                todo.append((vid, dur))
            else:   # cannot be budgeted
                no_dur.append(vid)
        return todo, already, no_dur

    todo, already, no_dur = scan()
    with ExitStack() as stack:
        if todo:   # NetBusy here: before any run or ledger row. Rescan under the lock: another run may have fetched
            stack.enter_context(net_lock(ctx.paths.data, lock_wait_s))
            todo, already, no_dur = scan()
        return _fetch_locked(ctx, rows, todo, already, no_dur, approve_gb, run_id, only, lift_day_cap)


def _fetch_locked(ctx, rows, todo, have: dict, no_dur, approve_gb, run_id, only, lift_day_cap) -> dict:
    """fetch_accepted after the scan (and under the network lock when anything is to be downloaded)."""
    store, concept, cfg = ctx.store, ctx.concept, ctx.cfg
    already = list(have)
    for vid, path in have.items():
        store.upsert_video(vid, path=path)
        store.set_concept_video(concept, vid, "downloaded")
    own = run_id is None
    run_id = run_id or store.new_run(concept, "fetch", params={"approve_gb": approve_gb, **(
        {} if only is None else {"video_ids": sorted(only)})})
    budget = NetBudget(store, run_id, cfg, approve_gb, lift_day_cap=lift_day_cap)
    yt = YouTube(ctx, run_id)
    plan = budget.plan([d for _, d in todo])
    store.log(concept, "fetch_plan", {"run_id": run_id, **plan})

    done, failed, pending = [], [], list(todo)
    halt, reason = None, ""
    with ThreadPoolExecutor(max_workers=yt.workers) as pool:
        running: dict = {}
        while pending or running:
            while pending and not halt and len(running) < yt.workers:
                vid, dur = pending[0]
                try:
                    ctx.check_stop()
                    est = budget.estimate_video(dur)
                    with NET_LOCK:
                        budget.reserve(est, f"video {vid}")
                except BudgetExceeded as e:
                    halt, reason = "budget", str(e)
                    break
                except Stopped as e:
                    halt, reason = "stopped", str(e)
                    break
                pending.pop(0)
                running[pool.submit(yt.download_360p, vid, dur, budget, est)] = vid
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                vid = running.pop(f)
                try:
                    path = f.result()
                except Stopped as e:
                    halt, reason = "stopped", str(e)
                    pending.insert(0, (vid, 0.0))
                except Exception as e:   # one bad video never stops the batch
                    failed.append({"video_id": vid, "error": str(e)[:300]})
                    store.set_concept_video(concept, vid, "screened_in", info={"fetch_error": str(e)[:300]})
                else:
                    fields = {"path": str(path)}
                    d = probe_duration(cfg, path)
                    if d > 0:
                        fields["duration"] = d
                    store.upsert_video(vid, **fields)
                    store.set_concept_video(concept, vid, "downloaded",
                                            info={"fetch_run": run_id, "bytes": path.stat().st_size})
                    done.append(vid)
    used = budget.used
    summary = {"run_id": run_id, "plan": plan, "candidates": len(rows), "downloaded": len(done),
               "already_local": len(already), "failed": failed, "skipped": [v for v, _ in pending],
               "no_duration": no_dur, "halt": halt, "reason": reason, "bytes": used, "gb": round(used / 2**30, 4)}
    store.log(concept, "fetch", {k: v for k, v in summary.items() if k != "plan"})
    if own:
        store.finish_run(run_id, "stopped" if halt == "stopped" else "done",
                         {k: (len(v) if isinstance(v, list) else v) for k, v in summary.items() if k != "plan"})
    if halt == "stopped":
        raise Stopped(f"fetch stopped after {len(done)} downloads ({used / 2**20:.0f} MB): {reason}")
    return summary
