"""Executor: run a Pipeline over videos, one stage at a time, with a cache of every model output.

Why stage-major (all videos through the prefilter, then all reached windows through the classifier): GPU1
cannot hold every library model at once, so a cascade brings each container up once per run instead of
swapping containers per video.

Why a per-stage cache keyed by (model, version, registry params, task, params, fps, window, clips variant):
bake-off candidates share stages (every cascade re-reads the VLM's outputs on all windows, the zero-shot
candidate and the cascade prefilter are the same pass), so each model scores each window once. The generated
prompt, including the review notes the feedback loop adds, is part of the params, so a prompt change invalidates
exactly the outputs it affects. So are the registry entry's model-affecting params (a detector's det_fps or
box_threshold, an encoder's resolution, a VLM's mode/fps; a student adds its feature model's), so editing
registry.yaml never reuses outputs of the old config; throughput-only params (NON_MODEL_PARAMS: concurrency,
timeouts, retries, batch size) are left out. Orchestration-only params ("thr", "recall") are never sent to
models and are not in the key: re-tuning a threshold must not recompute anything.

Feedback memory (autolabel.memory): a VLM classifier's window may get a per-window prompt (the base prompt plus
reviewed windows retrieved as few-shot examples, within the model's context length). The examples are not in the
stage key; each cached window instead records the hash of the per-window prompt it was answered with
("prompt_hash", absent = the base prompt) and is re-asked when the current hash differs. So a memory change
invalidates only the windows whose examples changed, and an empty memory reuses every existing cache entry.

Cache file: data/cache/stages/<key>/<video>.json = {"windows": {"<id>": WindowResult}, "timing_s", "n"}.
Windows a model reported as failed (VLM "ERR ..." results) are returned but never cached, so they are retried.
A crops-variant window answered on its whole-frame fallback clip is re-asked once its crop clip exists.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import Counter
from pathlib import Path

from autolabel import resources
from autolabel.eval.metrics import apply_fusion, apply_platt, is_fused
from autolabel.media import video as mv
from autolabel.models.contract import InferRequest
from autolabel.models.registry import health
from autolabel.orchestrator.pipeline import Pipeline, Stage

log = logging.getLogger(__name__)

ORCH_KEYS = ("thr", "recall", "memory")   # consumed by the orchestrator: never sent to models, never in the key
# registry params that change throughput or plumbing, never a model's outputs: not in the cache key
NON_MODEL_PARAMS = frozenset({"concurrency", "timeout", "timeout_s", "retries", "retry_wait_s", "batch",
                              "batch_size", "api_key", "media_root", "send_files",
                              "context", "memory", "unreachable_after"})   # prompt budget + memory: per-window prompt hashes cover them
LABEL_FORBIDDEN_SPLITS = ("seed", "test")   # GT splits: a label run never writes predictions onto them
ROLES = ("prefilter", "crops", "classifier")
FILTERED_SCORE = 0.0             # stopped by the prefilter: confidently negative
UNSCORED_EVAL = 0.5              # evaluation value of a window the classifier failed on (maximally uncertain)
MAX_FAILED_FRAC = 0.5            # a run whose model calls failed on more than this share of windows is a failed run
KEY_META = "_key.json"           # human-readable description of a cache key dir (skipped when reading costs)
FETCH_HINT = ("Fetch or import the media first (sourcing.youtube.fetch_accepted, sourcing.local.import_local_dir "
              "or sourcing.gcs.import_gcs).")


class StageError(RuntimeError):
    """A model call failed; names the model, task and video so a bake-off log says which library model broke."""

    def __init__(self, model: str, task: str, video_id: str, msg: str):
        super().__init__(f"{model} {task} on {video_id}: {msg}")
        self.model, self.task, self.video_id = model, task, video_id


def final_score(raw: float | None, reached: bool, calibration: dict | None,
                unscored: float | None = None, pre: float | None = None) -> float | None:
    """Row score: calibrated classifier score (metrics.apply_platt, so "logit" and "raw" calibrations and old
    {"a", "b"} dicts all apply); prefilter-stopped windows 0.0, below any calibrated score (a sigmoid is > 0),
    matching the bake-off fit where they sit below every classified window. A window that reached the classifier
    but got no score (model failure) stays None in label rows, which QC routes to a human first ("error");
    evaluation passes unscored=UNSCORED_EVAL so failures count as uncertain instead of being dropped.
    A fused calibration (metrics.FUSE) combines the classifier score with the prefilter score `pre`; without one
    (or before the fit) the window counts as unscored."""
    if not reached:
        return FILTERED_SCORE
    if raw is None:
        return unscored
    if is_fused(calibration):
        f = apply_fusion(raw, pre, calibration)
        return unscored if f is None else f
    return apply_platt(raw, calibration)


def is_vlm(ctx, model_id: str) -> bool:
    return model_id in ctx.registry and ctx.registry[model_id].kind == "openai_vlm"


def ensure_model(ctx, model_id: str, manage: bool = True) -> None:
    """Start a container model (and a student's feature model) when its health check fails.

    The ModelManager owns docker compose and the GPU1 memory plan; it is imported lazily so the executor
    works without docker (tests, in-process models).
    """
    if not manage:
        return
    entry = ctx.registry[model_id]
    deps = [model_id] + [m for m in [entry.params.get("feature_model")] if m and m in ctx.registry]
    down = [m for m in deps if ctx.registry[m].docker_service and not health(ctx.registry[m])]
    if down:
        from autolabel.models.manager import ModelManager

        log.info("starting %s", ", ".join(down))
        ModelManager(ctx).ensure(down)


def _is_error(result: dict) -> bool:
    return result.get("score") is None and str(result.get("text") or "").startswith("ERR")


def _empty_cache() -> dict:
    return {"windows": {}, "timing_s": 0.0, "n": 0}


def _has_clip(clips_dir, i: int) -> bool:
    c = mv.clip_path(clips_dir, i)
    return c.is_file() and c.stat().st_size > 0   # 0 bytes = a failed crop


class Executor:
    def __init__(self, ctx, manage_models: bool = True):
        self.ctx = ctx
        self.manage_models = manage_models
        self._cost: dict[str, float] = {}   # cache key -> measured s/window (dropped when the key gets new results)
        self._overrides: dict[str, dict[str, dict[int, float | None]]] = {}   # model -> video -> window -> score
        self._fewshot = None   # autolabel.memory.FewShot, created on first VLM classifier stage

    # ---- score overrides ----------------------------------------------------------------------------------
    def override_scores(self, model_id: str, scores: dict | None) -> None:
        """Serve `scores` ({video: {window: score}}) for model_id on those videos instead of calling the model;
        None removes the override. Used for out-of-fold student scores on the seed GT a student was trained on
        (orchestrator.crossfit). Never cached, so the model's own cache stays its real outputs."""
        if scores is None:
            self._overrides.pop(model_id, None)
        else:
            self._overrides[model_id] = {v: {int(i): s for i, s in d.items()} for v, d in scores.items()}

    def clear_overrides(self) -> None:
        self._overrides.clear()

    # ---- media ------------------------------------------------------------------------------------------
    def _prepared(self, vid: str) -> bool:
        return (self.ctx.frames_dir(vid) / mv.DONE).exists() and (self.ctx.clips_dir(vid) / mv.DONE).exists()

    def _source_problem(self, vid: str) -> tuple[str | None, str | None]:
        """(local source path, None) or (None, why it is unusable)."""
        rec = self.ctx.store.get_video(vid)
        path = (rec or {}).get("path")
        if path and Path(path).exists():
            return path, None
        return None, "not in the store" if rec is None else (f"missing file {path}" if path else "no local path")

    def source(self, vid: str) -> str:
        """Local source video path (needed for frames, clips and crops)."""
        path, why = self._source_problem(vid)
        if why:
            raise FileNotFoundError(f"video {vid}: {why}. {FETCH_HINT}")
        return path

    def prepare(self, video_ids) -> dict[str, dict]:
        """4 fps frames + one clip per window for every video that lacks them; returns {vid: {frames, clips}}."""
        ctx = self.ctx
        todo = [v for v in dict.fromkeys(video_ids) if not self._prepared(v)]
        if not todo:
            return {}
        missing, srcs = [], {}
        for v in todo:
            path, why = self._source_problem(v)
            if why:
                missing.append(f"{v} ({why})")
            else:
                srcs[v] = path
        if missing:
            raise FileNotFoundError(f"{len(missing)} video(s) have no local media, so frames/clips cannot be made: "
                                    f"{'; '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}. {FETCH_HINT}")

        def one(v: str) -> tuple[str, dict]:
            ctx.check_stop()
            fd, cd = ctx.frames_dir(v), ctx.clips_dir(v)
            done_f, done_c = (fd / mv.DONE).exists(), (cd / mv.DONE).exists()
            n_f = mv.n_frames(fd) if done_f else mv.extract_frames(ctx.cfg, srcs[v], fd, fps=ctx.fps)
            n_c = None if done_c else mv.cut_clips(ctx.cfg, srcs[v], cd, ctx.window_s, ctx.fps)
            return v, {"frames": n_f, "clips": n_c}

        out, errors = {}, {}
        with resources.cpu_pool(ctx.cfg) as pool:
            futs = {pool.submit(one, v): v for v in todo}
            for f, v in futs.items():
                try:
                    out[v] = f.result()[1]
                except resources.Stopped:
                    raise
                except Exception as e:   # one bad file must not waste the others' work
                    errors[v] = f"{type(e).__name__}: {e}"
        if errors:
            raise RuntimeError(f"media preparation failed for {len(errors)} video(s): "
                               + "; ".join(f"{v}: {m}" for v, m in list(errors.items())[:5]))
        log.info("prepared frames/clips for %d video(s)", len(out))
        return out

    # ---- stage params + cache keys ----------------------------------------------------------------------
    def model_params(self, stage: Stage) -> dict:
        """Params sent to the model: generated from the spec, overridden by stage.params (minus ORCH_KEYS)."""
        ctx, spec = self.ctx, self.ctx.spec
        entry = ctx.registry[stage.model]
        if stage.task == "zero_shot_windows":
            base = {"prompts": list(spec.prompts.positive), "agg": "mean"}
        elif stage.task == "classify_windows" and entry.kind == "openai_vlm":
            base = {"prompt": ctx.vlm_prompt(), "vocab": ctx.vlm_vocab()}
        elif stage.task == "detect_boxes":
            d = spec.detect
            base = {"prompt": d.prompt, "focus": d.focus, "context": list(d.context)} if d else {}
        else:   # students and other classifiers carry their config in the registry entry
            base = {}
        params = {**base, **{k: v for k, v in stage.params.items() if k not in ORCH_KEYS}}
        if stage.task == "detect_boxes" and not params.get("prompt"):
            raise ValueError(f"{stage.model} detect_boxes needs a detector prompt: set `detect` in the concept spec")
        return params

    def stage_key(self, stage: Stage, variant: str = "clips", params: dict | None = None) -> str:
        """sha1 of {model, version, registry params, task, params (minus thr/recall), fps, window_s, clips
        variant}[:16]."""
        blob = self._key_blob(stage, variant, self.model_params(stage) if params is None else params)
        return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:16]

    @staticmethod
    def _entry_params(entry) -> dict:
        return {k: v for k, v in sorted((entry.params or {}).items()) if k not in NON_MODEL_PARAMS}

    def _key_blob(self, stage: Stage, variant: str, params: dict) -> dict:
        reg = self.ctx.registry
        entry = reg[stage.model]
        blob = {"model": entry.id, "version": entry.version, "entry_params": self._entry_params(entry),
                "task": stage.task, "params": params, "fps": self.ctx.fps, "window_s": self.ctx.window_s,
                "clips": variant}
        fm = (entry.params or {}).get("feature_model")
        if fm and fm != entry.id and fm in reg:   # a student scores its feature model's embeddings
            blob["features"] = {"model": fm, "version": reg[fm].version, "entry_params": self._entry_params(reg[fm])}
        return blob

    def _variant(self, vid: str, clips_dir) -> str:
        """Which clips a stage saw: "clips" (whole frame) or the clips dir relative to the cache (minus the video)."""
        if clips_dir is None or Path(clips_dir) == self.ctx.clips_dir(vid):
            return "clips"
        p = Path(clips_dir)
        try:
            return "/".join(p.resolve().relative_to(self.ctx.paths.cache.resolve()).parts[:-1])
        except ValueError:
            return str(p.parent)

    def _cache_path(self, key: str, vid: str) -> Path:
        return self.ctx.paths.stages / key / f"{vid}.json"

    @staticmethod
    def _load(path: Path) -> dict:
        try:
            with open(path) as f:
                d = json.load(f)
            return {"windows": dict(d.get("windows") or {}), "timing_s": float(d.get("timing_s") or 0.0),
                    "n": int(d.get("n") or 0)}
        except FileNotFoundError:
            return _empty_cache()
        except (OSError, ValueError, TypeError, AttributeError) as e:
            log.warning("ignoring unreadable stage cache %s (%s)", path, e)
            return _empty_cache()

    @staticmethod
    def _save(path: Path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)

    # ---- stage outputs ----------------------------------------------------------------------------------
    def stage_outputs(self, stage: Stage, video_id: str, window_ids=None, clips_dir=None, fallback_clips_dir=None,
                      variant: str | None = None) -> dict[int, dict]:
        """window_id -> WindowResult dict for one stage on one video; only uncached windows reach the model.

        variant names the clips the stage sees (default: derived from clips_dir; "clips" = whole-frame clips).
        """
        params = self.model_params(stage)
        variant = self._variant(video_id, clips_dir) if variant is None else variant
        key = self.stage_key(stage, variant, params)
        return self._outputs(stage, video_id, key, params, variant, window_ids, clips_dir, fallback_clips_dir)[0]

    def _outputs(self, stage: Stage, vid: str, key: str, params: dict, variant: str, window_ids, clips_dir,
                 fallback, grid: list | None = None) -> tuple[dict[int, dict], Counter]:
        ctx = self.ctx
        grid = ctx.windows(vid) if grid is None else grid
        ids = list(range(len(grid))) if window_ids is None else list(dict.fromkeys(int(i) for i in window_ids))
        bad = [i for i in ids if not 0 <= i < len(grid)]
        if bad:
            raise ValueError(f"{vid}: window ids {bad[:5]} are outside its {len(grid)} windows")
        info: Counter = Counter()
        ov = self._overrides.get(stage.model, {}).get(vid)
        if ov is not None:   # out-of-fold scores stand in for the model on this video
            return {i: {"t0": grid[i][0], "t1": grid[i][1], "score": ov.get(i), "label": None,
                        "attributes": {"oof": True}, "text": None} for i in ids}, info
        path = self._cache_path(key, vid)
        have = self._load(path)["windows"]
        wps = self.window_prompts(stage, vid, ids, params, grid)
        want = {i: wps[i].hash if i in wps else None for i in ids}
        missing = [i for i in ids if str(i) not in have or self._stale_fallback(have[str(i)], i, clips_dir, fallback)
                   or have[str(i)].get("prompt_hash") != want[i]]
        fresh: dict[int, dict] = {}
        if missing:
            self._ensure_model(stage.model)
            req_params = dict(params)
            if fallback is not None:
                req_params["fallback_clips_dir"] = str(fallback)
            if any(i in wps for i in missing):   # None = the base prompt for that window
                req_params["window_prompts"] = [wps[i].request() if i in wps else None for i in missing]
                info["memory_windows"] += sum(i in wps for i in missing)
            req = InferRequest(task=stage.task, video_id=vid, frames_dir=str(ctx.frames_dir(vid)),
                               clips_dir=str(clips_dir if clips_dir is not None else ctx.clips_dir(vid)), fps=ctx.fps,
                               windows=[grid[i] for i in missing], window_ids=missing, params=req_params)
            try:
                resp = ctx.client(stage.model).infer(req)
            except resources.Stopped:
                raise
            except Exception as e:
                raise StageError(stage.model, stage.task, vid, f"{type(e).__name__}: {e}") from e
            if len(resp.results) != len(missing):
                raise StageError(stage.model, stage.task, vid,
                                 f"returned {len(resp.results)} results for {len(missing)} windows")
            fresh = {i: r.model_dump() for i, r in zip(missing, resp.results)}
            for i, d in fresh.items():
                if want[i] is not None:
                    d["prompt_hash"] = want[i]
                    d["memory_examples"] = list(wps[i].example_ids)
            keep = {str(i): d for i, d in fresh.items() if not _is_error(d)}
            timing = float(resp.timing_s or 0.0)
            info.update(requests=1, windows=len(fresh), errors=len(fresh) - len(keep))
            info["timing_s"] += timing
            if keep:
                cache = self._load(path)   # re-read: merge with anything another process wrote meanwhile
                cache["windows"].update(keep)
                cache["timing_s"] += timing * len(keep) / len(fresh)
                cache["n"] = len(cache["windows"])
                self._save(path, cache)
                self._cost.pop(key, None)
                meta = path.parent / KEY_META
                if not meta.exists():
                    self._save(meta, self._key_blob(stage, variant, params))
            if info["errors"]:
                log.warning("%s %s on %s: %d window(s) failed (not cached, retried next run)", stage.model,
                            stage.task, vid, info["errors"])
        return {i: fresh[i] if i in fresh else have[str(i)] for i in ids}, info

    # ---- feedback memory ------------------------------------------------------------------------------------
    def window_prompts(self, stage: Stage, vid: str, ids: list[int], params: dict, grid: list) -> dict:
        """{window_id: memory.WindowPrompt} for a VLM classifier stage with memory enabled; {} otherwise or when the
        memory cannot be used now (logged; those windows keep the base prompt and are re-asked once it works)."""
        if stage.task != "classify_windows" or not is_vlm(self.ctx, stage.model) or not ids:
            return {}
        from autolabel.memory.fewshot import FewShot, memory_config

        cfg = memory_config(self.ctx, stage.params)
        if not cfg.enabled:
            return {}
        try:
            if self._fewshot is None:
                self._fewshot = FewShot(self.ctx, ensure=self._ensure_model)
            return self._fewshot.window_prompts(stage.model, vid, ids, grid, params, cfg)
        except resources.Stopped:
            raise
        except Exception as e:  # noqa: BLE001 - memory is an improvement, never a reason to fail a run
            log.warning("feedback memory unavailable for %s on %s (%s: %s); using the base prompt", stage.model, vid,
                        type(e).__name__, e)
            return {}

    @staticmethod
    def _stale_fallback(result: dict, i: int, clips_dir, fallback) -> bool:
        """A crops-variant answer given on the whole-frame fallback clip while the crop clip now exists (it was
        missing or failed then, rebuilt since): re-ask the model on the crop."""
        if clips_dir is None or fallback is None:
            return False
        return (result.get("attributes") or {}).get("clip_source") == "fallback" and _has_clip(clips_dir, i)

    def _ensure_model(self, model_id: str) -> None:
        """The one place the executor may start containers (tests: Executor(ctx, manage_models=False))."""
        ensure_model(self.ctx, model_id, self.manage_models)

    # ---- cost ---------------------------------------------------------------------------------------------
    def stage_cost(self, stage: Stage, variant: str = "clips") -> float:
        """Measured model seconds per window for this stage (cache timing_s / n over all videos; 0 if unknown)."""
        return self._key_cost(self.stage_key(stage, variant))

    def _key_cost(self, key: str) -> float:
        if key not in self._cost:
            t = n = 0.0
            for f in (self.ctx.paths.stages / key).glob("*.json"):
                if f.name != KEY_META:
                    c = self._load(f)
                    t, n = t + c["timing_s"], n + c["n"]
            self._cost[key] = t / n if n else 0.0
        return self._cost[key]

    # ---- crops ----------------------------------------------------------------------------------------------
    @staticmethod
    def _sync_crops_dir(d: Path, det_key: str) -> None:
        """crops_dir(model, vid) does not encode detector params: drop crops cut from another detector config."""
        marker = d / ".detkey"
        if marker.exists() and marker.read_text().strip() == det_key:
            return
        for f in d.glob("*.mp4"):
            f.unlink()
        d.mkdir(parents=True, exist_ok=True)
        marker.write_text(det_key)

    def build_crops(self, stage: Stage, video_ids, det_out: dict | None = None) -> dict:
        """Square crop clips (detector box per window) in a CPU pool; windows without a box get none, and the
        VLM falls back to the whole-frame clip there. Returns {"built", "failed", "windows"}."""
        ctx = self.ctx
        det_key = self.stage_key(stage)
        stats = Counter(built=0, failed=0, windows=0)
        with resources.cpu_pool(ctx.cfg) as pool:
            for vid in video_ids:
                ctx.check_stop()
                outs = (det_out.get(vid) or {}) if det_out is not None else self.stage_outputs(stage, vid)
                boxed = [(i, r["attributes"]["crop"], (r["attributes"].get("W"), r["attributes"].get("H")))
                         for i, r in sorted(outs.items()) if (r.get("attributes") or {}).get("crop") is not None]
                stats["windows"] += len(boxed)
                d = ctx.crops_dir(stage.model, vid)
                if boxed or d.exists():   # also clears stale crops of a video that now has no box at all
                    self._sync_crops_dir(d, det_key)
                if not boxed:
                    continue
                jobs = [(d / f"{i:05d}.mp4", i, tuple(int(round(v)) for v in box), wh if all(wh) else None)
                        for i, box, wh in boxed]
                jobs = [j for j in jobs if not _has_clip(d, j[1])]   # 0 bytes = failed: cut again
                if not jobs:
                    continue
                src, grid = self.source(vid), ctx.windows(vid)
                ok = list(pool.map(lambda j: mv.crop_clip(ctx.cfg, src, j[0], grid[j[1]][0], ctx.window_s, j[2],
                                                          ctx.fps, frame_size=j[3]), jobs))
                stats["built"] += sum(bool(x) for x in ok)
                stats["failed"] += sum(not x for x in ok)
        if stats["failed"]:
            log.warning("%s: %d crop clip(s) failed; the VLM uses the whole-frame clip there", stage.model,
                        stats["failed"])
        return dict(stats)

    # ---- pipeline run -----------------------------------------------------------------------------------------
    def run(self, pipeline: Pipeline, video_ids, kind: str = "label", write: bool = True,
            params: dict | None = None) -> dict:
        """Label every window of `video_ids`; returns {"run_id", "rows", "cost", "stats"} (run_id None if not write).

        A written label run refuses seed and test videos: their windows are GT (test is frozen and must never
        receive auto-labels); evaluate them with write=False."""
        ctx = self.ctx
        vids = list(dict.fromkeys(video_ids))
        if kind == "label" and write:
            splits = ctx.store.splits(ctx.concept)
            gt_vids = [v for v in vids if splits.get(v) in LABEL_FORBIDDEN_SPLITS]
            if gt_vids:
                raise ValueError(
                    f"refusing to write auto-labels onto {len(gt_vids)} GT video(s) of the seed/test splits: "
                    + ", ".join(f"{v} ({splits[v]})" for v in gt_vids[:10]) + (" ..." if len(gt_vids) > 10 else "")
                    + ". Label pool videos; evaluate GT videos with write=False (bake-off / benchmark).")
        run_id = ctx.store.new_run(ctx.concept, kind, pipeline.to_dict(), {"videos": vids, **(params or {})}) \
            if write else None
        try:
            rows, cost, stats = self._execute(pipeline, vids)
            if getattr(ctx.spec, "exclude", None):
                from autolabel.orchestrator.exclude import apply_exclusions

                rows, ex_stats = apply_exclusions(ctx, rows)
                stats.update(ex_stats)
            if write:
                ctx.store.add_predictions(run_id, ctx.concept, rows)
                ctx.store.finish_run(run_id, "done", stats)
        except BaseException as e:   # also Ctrl-C / STOP: never leave a run "running"
            if write:
                ctx.store.finish_run(run_id, "failed", {"error": f"{type(e).__name__}: {e}"})
            raise
        return {"run_id": run_id, "rows": rows, "cost": cost, "stats": stats}

    def _execute(self, p: Pipeline, vids: list[str]) -> tuple[list[dict], dict, dict]:
        ctx = self.ctx
        for s in p.stages:
            if s.role not in ROLES:
                raise ValueError(f"pipeline {p.id}: unsupported stage role {s.role!r} (supported: {', '.join(ROLES)})")
        pre, crops, clf = p.prefilter, p.crops, p.classifier
        self.prepare(vids)
        grids = {v: ctx.windows(v) for v in vids}
        info: Counter = Counter()

        # 1. prefilter scores every window; below thr a window stops here
        pre_out: dict[str, dict[int, dict]] = {}
        thr = pre.params.get("thr") if pre else None
        if pre:
            pp = self.model_params(pre)
            pkey = self.stage_key(pre, "clips", pp)
            for v in vids:
                ctx.check_stop()
                pre_out[v], inf = self._outputs(pre, v, pkey, pp, "clips", None, None, None, grids[v])
                info.update(inf)

        def passes(i: int, v: str) -> bool:
            if thr is None:
                return True
            s = pre_out[v][i].get("score")
            return s is not None and s >= float(thr)

        reached = {v: [i for i in range(len(grids[v])) if passes(i, v)] for v in vids}

        # 2. crops: detector on the reached windows, then crop clips (CPU) the classifier sees instead
        det_out: dict[str, dict[int, dict]] = {}
        crop_stats = None
        variant = "clips"
        if crops:
            cp = self.model_params(crops)
            ckey = self.stage_key(crops, "clips", cp)
            for v in vids:
                ctx.check_stop()
                det_out[v], inf = self._outputs(crops, v, ckey, cp, "clips", reached[v], None, None, grids[v]) \
                    if reached[v] else ({}, Counter())
                info.update(inf)
            crop_stats = self.build_crops(crops, vids, det_out)
            variant = f"crops:{crops.model}:{ckey}"

        # 3. classifier on the reached windows
        kp = self.model_params(clf)
        kkey = self.stage_key(clf, variant, kp)
        clf_out: dict[str, dict[int, dict]] = {}
        for v in vids:
            ctx.check_stop()
            if not reached[v]:
                clf_out[v] = {}
                continue
            cd, fb = (ctx.crops_dir(crops.model, v), ctx.clips_dir(v)) if crops else (None, None)
            clf_out[v], inf = self._outputs(clf, v, kkey, kp, variant, reached[v], cd, fb, grids[v])
            info.update(inf)

        rows = []
        for v in vids:
            ok_ids = set(reached[v])
            for i, (t0, t1) in enumerate(grids[v]):
                ok = i in ok_ids
                pr = pre_out[v][i] if pre else None
                dr = det_out[v].get(i) if crops and ok else None
                cr = clf_out[v].get(i) if ok else None
                raw = cr.get("score") if cr else None
                rows.append({
                    "video_id": v, "t0": t0, "t1": t1, "window_id": i, "raw_score": raw,
                    "score": final_score(raw, ok, p.calibration, pre=pr.get("score") if pr else None),
                    "label": cr.get("label") if cr else None,
                    "attributes": {**(cr.get("attributes") or {}),
                                   **({"memory_examples": cr["memory_examples"]} if cr.get("memory_examples") else {})}
                                  if cr else {},
                    "stage_scores": {"prefilter": pr.get("score") if pr else None,
                                     "crops": dr.get("score") if dr else None, "classifier": raw},
                    "reached": (["prefilter"] if pre else []) + (["crops"] if crops and ok else [])
                               + (["classifier"] if ok else [])})

        n_win = sum(len(g) for g in grids.values())
        n_cls = sum(len(r) for r in reached.values())
        frac = n_cls / n_win if n_win else 0.0
        stages = {}
        if pre:
            stages["prefilter"] = {"model": pre.model, "task": pre.task, "sec_per_window": self._key_cost(pkey),
                                   "frac": 1.0}
        if crops:
            stages["crops"] = {"model": crops.model, "task": crops.task, "sec_per_window": self._key_cost(ckey),
                               "frac": frac}
        stages["classifier"] = {"model": clf.model, "task": clf.task, "sec_per_window": self._key_cost(kkey),
                                "frac": frac}
        spw = sum(s["sec_per_window"] * s["frac"] for s in stages.values())
        cost = {"stages": stages, "sec_per_window": spw, "gpu_sec_per_video_min": spw * 60.0 / ctx.window_s}
        stats = {"pipeline": p.id, "n_videos": len(vids), "n_windows": n_win, "n_classified": n_cls,
                 "n_filtered": n_win - n_cls, "classified_frac": frac, "thr": thr,
                 "gpu_sec_total": spw * n_win, "gpu_sec_new": float(info["timing_s"]),
                 "gpu_sec_per_video_min": cost["gpu_sec_per_video_min"], "requests": int(info["requests"]),
                 "windows_inferred": int(info["windows"]), "errors": int(info["errors"]), "crops": crop_stats,
                 "memory_windows": int(info["memory_windows"])}
        if info["windows"] and info["errors"] > MAX_FAILED_FRAC * info["windows"]:
            # a down model returns an error per window; finishing the run as "done" hid that (a crop run "succeeded"
            # with every window failed, 2026-11-03): fail it, the model is named in the cached errors' log lines
            raise StageError(clf.model, clf.task, f"{len(vids)} video(s)",
                             f"{int(info['errors'])} of {int(info['windows'])} windows failed (is the model up? "
                             "`autolabel models status`); nothing failed was cached, a re-run retries them")
        return rows, cost, stats
