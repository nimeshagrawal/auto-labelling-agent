"""Command-line interface (`python -m autolabel ...`): thin wrappers over the engine's steps.

Step modules are imported lazily inside each command, so `--help` and every command whose module exists keep
working while another package is unfinished. Commands print a short human-readable result plus JSON.
Global options (--concept, --runtime, --debug) may come before or after the command.

Exit codes: 0 ok, 1 expected failure (one-line error), 2 usage error, 3 stopped by the STOP file, 130 interrupted.
`--debug` also prints the traceback.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import json
import logging
import math
import os
import re
import sys
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from autolabel.netbudget import BudgetExceeded
from autolabel.resources import ResourceError, Stopped

DEFAULT_CONCEPT = "shaving_face"

EPILOG = """typical loop (label-only by default; the engine never trains unless asked):
  spec validate -> gt import GT.jsonl (boxes: boxes gt-import) -> splits -> prepare -> bakeoff -> label
  -> qc route -> qc export -> (labelling team) -> qc import FILE -> feedback -> rerank -> report
optional training: dataset build -> train -> benchmark --promote   (run --training adds them to the loop)
feedback memory: memory sync | stats | show VIDEO WINDOW;  model ranking: rerank, ranking
sourcing: discover -> screen (then fetches accepted videos within the network budget) | import-local | import-gcs
whole loop: run [--simulate-review] [--training] [--force-bakeoff], progress: status;  brake: stop / resume"""


class ModuleUnavailable(RuntimeError):
    """A step module that its package has not shipped yet."""


def _expected() -> tuple:
    """Errors that get a one-line message instead of a traceback (sourcing errors only if that package loads)."""
    extra: tuple = ()
    try:
        from autolabel.sourcing.youtube import YouTubeError
        extra = (YouTubeError,)
    except Exception:  # pragma: no cover - sourcing not importable
        pass
    return (ResourceError, BudgetExceeded, ModuleUnavailable, ValueError, FileNotFoundError, KeyError, *extra)


EXPECTED = _expected()


# ---- helpers ----------------------------------------------------------------------------------------------
def _mod(name: str):
    """Import a step module lazily; a missing autolabel module is a one-line error, not a traceback."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] == "autolabel":
            raise ModuleUnavailable(f"{name} is not available yet ({e})") from e
        raise


def _ctx(args, spec: bool = True, concept: str | None = None):
    from autolabel.context import Ctx

    return Ctx.load((concept or args.concept) if spec else None, args.runtime)


def _paths(args):
    """Data layout without opening the store or the spec (stop/resume must work whatever state things are in)."""
    from autolabel.config import get_paths, load_runtime

    return get_paths(load_runtime(args.runtime))


def _csv(s: str | None) -> list[str] | None:
    items = [x.strip() for x in (s or "").split(",") if x.strip()]
    return items or None


def _existing(p: str | Path) -> Path:
    p = Path(p)
    if not p.exists():
        raise FileNotFoundError(f"no such file or directory: {p}")
    return p


def _say(*parts) -> None:
    print(*parts, flush=True)


def _brief(x, n: int = 12, depth: int = 0):
    """JSON-friendly preview: long lists/dicts abbreviated; dataclasses, pydantic models and numpy converted."""
    if depth > 5:
        return "..."
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        x = dataclasses.asdict(x)
    elif hasattr(x, "model_dump"):
        x = x.model_dump(mode="json")
    elif hasattr(x, "tolist") and not isinstance(x, (str, bytes)):
        x = x.tolist()
    if isinstance(x, dict):
        items = list(x.items())
        out = {str(k): _brief(v, n, depth + 1) for k, v in items[:3 * n]}
        if len(items) > 3 * n:
            out["..."] = f"{len(items) - 3 * n} more keys"
        return out
    if isinstance(x, (list, tuple, set)):
        x = list(x)
        out = [_brief(v, n, depth + 1) for v in x[:n]]
        if len(x) > n:
            out.append(f"... {len(x) - n} more")
        return out
    if isinstance(x, float):
        return round(x, 4) if math.isfinite(x) else str(x)
    if x is None or isinstance(x, (str, int, bool)):
        return x
    return str(x)


def _cut(s: str, n: int = 200) -> str:
    return s if len(s) <= n else s[:n - 3] + "..."


def _dump(x, indent: int = 2, depth: int = 0) -> None:
    """Compact view of a structured result: `key: <one-line JSON>` per key; long dicts open one level deeper."""
    if x is None:
        return
    x = _brief(x) if depth == 0 else x
    pad = " " * indent
    if not isinstance(x, dict):
        _say(pad + _cut(x if isinstance(x, str) else json.dumps(x), 400))
        return
    for k, v in x.items():
        s = v if isinstance(v, str) else json.dumps(v)
        if isinstance(v, dict) and v and len(s) > 150 and depth < 1:
            _say(f"{pad}{k}:")
            _dump(v, indent + 2, depth + 1)
        else:
            _say(f"{pad}{k}: {_cut(s)}")


def _result(msg: str, res=None) -> None:
    """One human-readable line, plus JSON for structured results."""
    if res is None or (isinstance(res, (dict, list, tuple)) and not res):
        _say(msg)
    elif isinstance(res, (str, int, float, bool, Path)):
        _say(f"{msg}: {res}")
    else:
        _say(f"{msg}:")
        _dump(res)


def _cell(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, (dict, list)):
        s = json.dumps(_brief(v, 4))
        return s if len(s) <= 60 else s[:57] + "..."
    return str(v)


def _table(rows: list[dict], cols: list[str] | None = None) -> None:
    if not rows:
        return
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    cells = [[_cell(r.get(c)) for c in cols] for r in rows]
    w = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    _say("  ".join(c.ljust(w[i]) for i, c in enumerate(cols)).rstrip())
    for row in cells:
        _say("  ".join(v.ljust(w[i]) for i, v in enumerate(row)).rstrip())


def _rows(x, key: str = "id") -> None:
    """Print a status-like result: a table for {id: {...}} or [{...}], JSON otherwise."""
    if isinstance(x, dict) and x and all(isinstance(v, dict) for v in x.values()):
        _table([{key: k, **v} for k, v in x.items()])
    elif isinstance(x, list) and x and all(isinstance(v, dict) for v in x):
        _table(x)
    else:
        _dump(x)


def _print_models(st, gpu: bool = True) -> None:
    """ModelManager.status(): {"gpu": {...}, "models": [{id, running, healthy, ...}]}; other shapes as JSON."""
    if not (isinstance(st, dict) and isinstance(st.get("models"), list)):
        _rows(st)
        return
    g = st.get("gpu") or {}
    if gpu and "used_mb" in g:
        _say(f"GPU{g.get('index')}: {g['used_mb']}/{g.get('total_mb')} MB used, {g.get('free_mb')} MB free")
    elif gpu and g.get("error"):
        _say(f"GPU{g.get('index')}: status unavailable ({_one_line(RuntimeError(g['error']))})")
    if st["models"]:
        _table(st["models"])
    else:
        _say("no container models in the registry")
    rest = {k: v for k, v in st.items() if k not in ("gpu", "models")}
    if rest:
        _dump(rest)


def _tally(decisions) -> str:
    """'accepted 12, rejected 30' from {vid: decision}, [{"decision": ...}] or an already-counted dict."""
    if isinstance(decisions, dict) and decisions and all(
            isinstance(v, int) and not isinstance(v, bool) for v in decisions.values()):
        return ", ".join(f"{k} {v}" for k, v in decisions.items())
    vals = list(decisions.values()) if isinstance(decisions, dict) else decisions
    if not isinstance(vals, (list, tuple)):
        return str(decisions)
    c: Counter = Counter()
    for d in vals:
        if isinstance(d, dict):
            d = d.get("decision", d.get("status", d.get("accept")))
        c[str(d)] += 1
    return ", ".join(f"{k} {v}" for k, v in c.most_common()) or "nothing to screen"


def _call(fn, *args, optional: dict | None = None, **kwargs):
    """Call fn, passing `optional` kwargs only if its signature takes them (the step modules are still evolving)."""
    opt = optional or {}
    try:
        params = inspect.signature(fn).parameters
        any_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        keep = {k: v for k, v in opt.items() if any_kw or k in params}
    except (TypeError, ValueError):
        keep = {}
    for k in sorted(set(opt) - set(keep)):
        _say(f"note: {getattr(fn, '__qualname__', fn)}() has no {k!r} option; ignoring {k}={opt[k]!r}")
    return fn(*args, **kwargs, **keep)


def _check_models(ctx, ids) -> None:
    for m in ids or []:
        ctx.registry[m]  # KeyError lists the known ids


def _preflight_models(ctx, ids) -> None:
    """Every model of a run must answer before it starts (its client's ready(); clients without one are trusted)."""
    down = []
    for m in ids or []:
        ready = getattr(ctx.client(m), "ready", None)
        if callable(ready) and not ready():
            down.append(m)
    if down:
        raise ResourceError(f"not answering: {', '.join(down)}; start them (`autolabel models up {' '.join(down)}`) "
                            "or drop --no-manage-models")


def _require_up(ctx, model_id: str, start: bool = False) -> None:
    """Fail fast (or start it, with --up) when a container model is not answering."""
    from autolabel.models.registry import health

    entry = ctx.registry[model_id]
    if entry.kind == "inprocess" or (entry.kind == "http" and os.environ.get("AUTOLABEL_INPROCESS") == "1"):
        return
    if health(entry):
        return
    if not start:
        raise ResourceError(f"{model_id} is not running; start it with `autolabel models up {model_id}` (or pass --up)")
    _say(f"starting {model_id} on GPU{ctx.cfg['resources']['gpu']} ...")
    _manager(ctx).ensure([model_id])


def _manager(ctx):
    return _mod("autolabel.models.manager").ModelManager(ctx)


def _run_id(ctx, run: str | None, kind: str = "label") -> str:
    """--run RUN (checked against the store), else the latest finished run of `kind` for the concept."""
    if run:
        r = ctx.store.run(run)
        if not r:
            raise ValueError(f"unknown run {run!r}")
        if r["concept"] != ctx.concept:
            raise ValueError(f"run {run} belongs to concept {r['concept']!r}, not {ctx.concept!r} (use --concept)")
        return run
    r = ctx.store.latest_run(ctx.concept, kind)
    if not r:
        raise ValueError(f"no finished {kind} run for {ctx.concept}; run `autolabel {kind}` first (or pass --run)")
    return r["run_id"]


def _videos(ctx, args) -> list[str]:
    """--videos a,b, else the videos of --split, else every video with a split."""
    if getattr(args, "videos", None):
        return _csv(args.videos)
    split = getattr(args, "split", None)
    vids = ctx.store.split_videos(ctx.concept, split) if split else sorted(ctx.store.splits(ctx.concept))
    if not vids:
        where = f"split {split!r}" if split else "any split"
        raise ValueError(f"no {ctx.concept} videos in {where}; run `autolabel splits` first (or pass --videos)")
    return vids


def _split_guard(ctx, vids: list[str], allowed: tuple[str, ...], why: str) -> None:
    """Refuse videos whose split is not in `allowed` (a video without a split may still be assigned to test)."""
    splits = ctx.store.splits(ctx.concept)
    bad: dict[str, list[str]] = {}
    for v in vids:
        if splits.get(v) not in allowed:
            bad.setdefault(splits.get(v) or "no split", []).append(v)
    if bad:
        found = "; ".join(f"{sp}: {', '.join(vs[:5])}" + (f" (+{len(vs) - 5} more)" if len(vs) > 5 else "")
                          for sp, vs in bad.items())
        raise ValueError(f"{why} (refused {found})")


def _executor(ctx, args):
    return _mod("autolabel.orchestrator.executor").Executor(ctx, manage_models=not args.no_manage_models)


@contextmanager
def _gpu_lock(ctx):
    """The loop's global data/.loop.lock (agent.loop_lock) around a standalone GPU command: label, bakeoff,
    benchmark, rerank, prepare with managed models. They share GPU1 and the compose project with the loop, whose
    exit stops the containers it started, so they never run beside a loop (or each other) on one data dir.
    Like the loop, the command stops on exit the model containers it started (GPU1 is shared: a bake-off left
    Qwen3-VL holding 25 GB after it finished); containers that were running before it keep running."""
    agent = _mod("autolabel.orchestrator.agent")
    lock = getattr(agent, "loop_lock", None) or getattr(agent, "_loop_lock", None)
    if lock is None:   # a stand-in agent module (tests)
        yield
        return
    snapshot, release = getattr(agent, "running_services", None), getattr(agent, "release_models", None)
    with lock(ctx):
        before = snapshot(ctx) if snapshot and release else None
        try:
            yield
        finally:
            if snapshot and release:
                release(ctx, before)


def _pipeline_arg(ctx, value: str | None = "current", required: bool = True):
    """`current` (the bake-off winner) or a pipeline JSON file."""
    from autolabel.orchestrator.pipeline import Pipeline

    if not value or value == "current":
        p = _mod("autolabel.orchestrator.bakeoff").current_pipeline(ctx)
        if p is None:
            if not required:
                return None
            raise ValueError("no current pipeline yet; run `autolabel bakeoff` first (or pass --pipeline <json>)")
        return p if isinstance(p, Pipeline) else Pipeline.from_dict(p)
    d = json.loads(_existing(value).read_text())
    if isinstance(d, dict) and "stages" not in d and isinstance(d.get("pipeline"), dict):
        d = d["pipeline"]  # e.g. a run record
    return Pipeline.from_dict(d)


def _guard_overwrite(path: Path, force: bool) -> None:
    if not force and path.exists() and (path.is_file() or any(path.iterdir())):
        raise ValueError(f"{path} already exists (it may hold reviewers' edits); pass --force or --out")


def _print_md(path: Path | None, since: float) -> bool:
    """Print the tables of a markdown report written by this command (mtime >= since)."""
    if path is None or path.suffix != ".md" or not path.is_file() or path.stat().st_mtime < since - 1:
        return False
    from autolabel.report import md_tables

    lines = md_tables(path.read_text(errors="replace"))
    for line in lines:
        _say(line)
    _say(f"report: {path}")
    return bool(lines)


def _log_approval(ctx, approve_gb: float | None, what: str, plan: dict | None = None) -> None:
    """Raising the network cap is an explicit decision: keep it in the audit log."""
    if approve_gb is not None:
        extra = {"plan": plan} if plan else {}
        ctx.store.log(ctx.concept, "net_approval", {"approve_gb": approve_gb, "for": what, **extra})


def _log_quiet(paths, concept: str, kind: str) -> None:
    concept = concept if re.fullmatch(r"[a-z][a-z0-9_]*", concept) else Path(concept).stem
    try:
        from autolabel.store import Store

        Store(paths.store_db).log(concept, kind, {"stop_file": str(paths.stop_file)})
    except Exception:  # noqa: BLE001 - the STOP file is what matters; the audit entry is best-effort
        pass


def _setup_logging(quiet: bool) -> None:
    """Step modules log progress at INFO (containers starting, bake-off candidates); HTTP clients stay quiet."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("autolabel").setLevel(logging.WARNING if quiet else logging.INFO)
    for noisy in ("httpx", "httpcore", "openai", "urllib3", "requests"):   # else one line per VLM request
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _one_line(e: BaseException) -> str:
    from pydantic import ValidationError

    if isinstance(e, ValidationError):
        errs = e.errors()
        parts = [f"{'.'.join(str(p) for p in x['loc']) or '(root)'}: {x['msg']}" for x in errs[:4]]
        return f"invalid {e.title}: " + "; ".join(parts) + (f"; +{len(errs) - 4} more" if len(errs) > 4 else "")
    msg = str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)
    return " ".join(msg.split()) or type(e).__name__


# ---- spec -------------------------------------------------------------------------------------------------
def _spec_yaml(spec) -> str:
    import yaml

    return yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False, allow_unicode=True, width=110)


def cmd_spec_validate(args) -> int:
    import yaml
    from pydantic import ValidationError

    from autolabel.spec import load_spec, spec_path

    target = args.target or args.concept
    path = spec_path(target)
    if not path.exists():
        raise FileNotFoundError(f"spec not found: {path}")
    try:
        s = load_spec(target)
    except ValidationError as e:
        _say(f"INVALID {path}: {e.error_count()} error(s)")
        for x in e.errors():
            _say(f"  {'.'.join(str(p) for p in x['loc']) or '(root)'}: {x['msg']}")
        return 1
    except yaml.YAMLError as e:
        _say(f"INVALID {path}: YAML error: {' '.join(str(e).split())}")
        return 1
    _say(f"OK {path}: {s.concept} v{s.version} ({s.label_type}), {s.window_s:g} s windows at {s.fps} fps")
    _say(f"labels: {', '.join(s.labels)}")
    for k, v in s.attributes.items():
        _say(f"attribute {k}: {', '.join(v)}")
    return 0


def cmd_spec_show(args) -> None:
    from autolabel.spec import spec_path

    ctx = _ctx(args, concept=args.target)
    notes = ctx.prompt_notes()
    # everything after the YAML is a comment, so `spec show > x.yaml` stays a valid spec
    _say(f"# spec: {spec_path(args.target or args.concept)}")
    print(_spec_yaml(ctx.spec), end="")
    _say(f"# labels: {', '.join(ctx.spec.labels)}")
    _say(f"# VLM window prompt ({len(notes)} feedback notes):")
    for line in ctx.vlm_prompt().splitlines():
        _say(f"#   {line}")


def cmd_spec_draft(args) -> None:
    from autolabel.models.contract import InferRequest
    from autolabel.spec import draft_spec, dump_spec

    out = Path(args.out) if args.out else None
    if out and out.exists() and not args.force:
        raise ValueError(f"{out} already exists; pass --force to overwrite it")
    ctx = _ctx(args, spec=False)
    model_id = ctx.llm_model
    _require_up(ctx, model_id, start=args.up)
    answers: list = []

    def chat_json(prompt: str):
        r = ctx.client(model_id).infer(InferRequest(task="chat_json", texts=[prompt]))
        ans = r.artifacts.get("json")
        if ans is None:
            ans = next((x.text for x in r.results if x.text), None)
        if ans is None:
            raise ValueError(f"{model_id} returned no answer to the draft prompt")
        answers.append(ans)
        return ans

    _say(f"drafting a spec for {args.request!r} with {model_id} ...")
    try:
        spec = draft_spec(args.request, chat_json)
    except ValueError:  # bad JSON or an invalid spec: show the raw answer so a human can fix it by hand
        if answers:
            raw = answers[-1] if isinstance(answers[-1], str) else json.dumps(answers[-1], indent=2)
            _say("raw LLM answer:\n" + raw)
        raise
    print(_spec_yaml(spec), end="")
    if out:
        dump_spec(spec, out)
        _say(f"# draft saved to {out}: review and edit it, then `autolabel spec validate {out}`")
    else:
        _say("# not saved: pass --out <yaml> to keep it for review")


# ---- models / GPU -------------------------------------------------------------------------------------------
def cmd_models_status(args) -> None:
    _print_models(_manager(_ctx(args)).status())


def cmd_models_up(args) -> None:
    ctx = _ctx(args)
    _check_models(ctx, args.ids)
    _say(f"starting {', '.join(args.ids)} on GPU{ctx.cfg['resources']['gpu']} (waits until healthy) ...")
    started = _manager(ctx).up(args.ids, evict=not args.no_evict)
    _say(f"started: {', '.join(started)}" if started else "already healthy: nothing started")


def cmd_models_down(args) -> None:
    ctx = _ctx(args)
    _check_models(ctx, args.ids)
    stopped = _manager(ctx).down(args.ids or None)
    what = ", ".join(stopped) if isinstance(stopped, (list, tuple)) and stopped else "nothing was running"
    _say(f"stopped ({'given models' if args.ids else 'whole project'}): {what}")


def cmd_gpu(args) -> None:
    from autolabel import resources

    ctx = _ctx(args)
    gpu = ctx.cfg["resources"]["gpu"]
    try:
        st = resources.gpu_status(gpu)
    except Exception as e:  # noqa: BLE001 - nvidia-smi missing/failing: still show the containers
        _say(f"GPU{gpu}: status unavailable ({_one_line(e)})")
    else:
        _say(f"GPU{st['index']}: {st['used_mb']}/{st['total_mb']} MB used, {st['free_mb']} MB free, util {st['util']}%")
        for p in st["processes"]:
            _say(f"  pid {p['pid']:>8}  {p['used_mb']:>6} MB  {p['name']}")
        if not st["processes"]:
            _say("  no compute processes")
    try:
        status = _manager(ctx).status()
    except Exception as e:  # noqa: BLE001 - ModelManager unavailable or docker unreachable
        _say(f"project containers: unknown ({_one_line(e)})")
    else:
        _say("project containers:")
        _print_models(status, gpu=False)


# ---- GT / splits --------------------------------------------------------------------------------------------
def cmd_gt_import(args) -> None:
    path = _existing(args.jsonl)
    ctx = _ctx(args)
    res = _mod("autolabel.gt").import_gt_jsonl(ctx, path, source=args.source, replace=args.replace)
    msg = f"imported {args.source} labels from {path}"
    if isinstance(res, dict) and "videos" in res:
        msg += (f": {res['videos']} videos, {res.get('segments', 0)} segments"
                f" ({res.get('skipped', 0)} skipped as already imported, {res.get('replaced', 0)} replaced)")
    _result(msg, res)
    if isinstance(res, dict) and res.get("skipped") and not args.replace:
        _say("note: videos that already have GT are skipped; pass --replace to overwrite them")
    _say("next: autolabel splits")


def cmd_gt_import_video_labels(args) -> None:
    path = _existing(args.csv)
    ctx = _ctx(args)
    pos = tuple(x.strip().lower() for x in args.positive.split(",")) if args.positive else None
    vl = _mod("autolabel.eval.video_level")
    res = vl.import_video_labels(ctx, path, args.label_column, video_column=args.video_column,
                                 **({"positive": pos} if pos else {}), blank_negative=not args.blank_unlabelled)
    _result(f"video labels for {ctx.concept} from {path}", res)
    _say("next: autolabel rank-video-level (scores existing label runs), or autolabel bakeoff --mode video_level")


def cmd_promote_video_level(args) -> None:
    ctx = _ctx(args)
    vl = _mod("autolabel.eval.video_level")
    student = _resolve_student(ctx, args.student)
    if student is None:
        raise ValueError("no trained student; run `autolabel dataset build` + `autolabel train` first")
    with _gpu_lock(ctx):
        dec = vl.video_promote(ctx, getattr(student, "id", student), _executor(ctx, args), k=args.k,
                               keep_within=args.keep_within)
    print(vl.markdown({"concept": ctx.concept, "k": args.k, "n_videos": dec.get("n_heldout", 0),
                       "n_pos": dec.get("n_heldout_pos", 0), "rows": dec.get("rows", [])}))
    _say(f"{'PROMOTED' if dec.get('promoted') else 'not promoted'} {getattr(student, 'id', student)}: "
         f"{dec.get('reason')}")
    if dec.get("promoted"):
        _say("next: autolabel bakeoff --mode video_level (adds fuse:<student>+<vlm> candidates)")


def cmd_rank_video_level(args) -> None:
    ctx = _ctx(args)
    vl = _mod("autolabel.eval.video_level")
    rep = vl.rank_label_runs(ctx, k=args.k)
    print(vl.markdown(rep))


def cmd_gt_export(args) -> None:
    ctx = _ctx(args)
    out = Path(args.jsonl)
    n = _mod("autolabel.gt").export_gt_jsonl(ctx, out, source=args.source)
    _result(f"exported {ctx.concept} {args.source} labels to {out} (videos)", n)


def cmd_gt_stats(args) -> None:
    ctx = _ctx(args)
    _result(f"{args.source} labels of {ctx.concept}", _mod("autolabel.gt").gt_stats(ctx, source=args.source))


def cmd_splits(args) -> None:
    ctx = _ctx(args)
    _result(f"splits for {ctx.concept}", _mod("autolabel.datasets.splits").assign_splits(ctx, force=args.force))


# ---- sourcing / screening -----------------------------------------------------------------------------------
def _fetch_plan(ctx, approve_gb: float | None) -> dict:
    """NetBudget plan for what fetch_accepted would download: 'screened_in' videos without a local .mp4, best
    screen_score first. Admission stops at the first video past the run/day cap, so `within_cap` is the prefix
    that fits. Videos without a known duration cannot be budgeted (fetch skips them): counted, not estimated."""
    from autolabel.netbudget import NetBudget, known_duration

    rows = sorted(ctx.store.concept_videos(ctx.concept, status="screened_in"),
                  key=lambda r: -float(r["info"].get("screen_score") or 0.0))
    durs, no_dur = [], 0
    for cv in rows:
        v = ctx.store.get_video(cv["video_id"]) or {}
        p = v.get("path")
        if p and str(p).endswith(".mp4") and Path(p).exists():
            continue
        d = known_duration(ctx, cv["video_id"])   # the lookup fetch_accepted budgets with
        if d:
            durs.append(d)
        else:
            no_dur += 1
    nb = NetBudget(ctx.store, "(plan)", ctx.cfg, approve_gb)
    plan = nb.plan(durs)
    day_used = ctx.store.net_bytes(since_hours=24)
    room, k, acc = min(nb.cap, nb.day_cap - day_used), 0, 0
    for d in durs:
        if acc + nb.estimate_video(d) > room:
            break
        acc += nb.estimate_video(d)
        k += 1
    plan.update(no_duration=no_dur, within_cap=k, within_cap_gb=acc / 2**30, day_used_gb=day_used / 2**30,
                day_cap_gb=nb.day_cap / 2**30)
    return plan


def _say_budget(ctx, approve_gb: float | None) -> None:
    from autolabel.netbudget import NetBudget

    nb = NetBudget(ctx.store, "(plan)", ctx.cfg, approve_gb)
    _say(f"network budget: run cap {nb.cap / 2**30:.2f} GB{' (approved)' if approve_gb is not None else ''}; "
         f"last 24 h {ctx.store.net_bytes(since_hours=24) / 2**30:.2f} of {nb.day_cap / 2**30:.1f} GB (shared uplink)")


def cmd_discover(args) -> None:
    ctx = _ctx(args)
    n = _mod("autolabel.sourcing.youtube").discover(ctx)
    _result(f"discovered new candidate videos for {ctx.concept} (search metadata only)", n)
    _say("next: autolabel screen")


def cmd_screen(args) -> None:
    """Screen discovered videos. Never downloads a video: that is `fetch`, after its plan has been printed."""
    ctx = _ctx(args)
    if not args.no_fetch:
        _say_budget(ctx, None)  # metadata + storyboards only (~1 MB per video), within the default caps
    out = _call(_mod("autolabel.screening.funnel").run_screen, ctx,
                optional={"fetch": False} if args.no_fetch else None)
    counts = out.get("counts") if isinstance(out, dict) else None
    _say(f"screened: {_tally(counts if counts else (out.get('decisions') if isinstance(out, dict) else out))}")
    for w in (out.get("warnings") or []) if isinstance(out, dict) else []:
        _say(f"warning: {w}")
    if isinstance(out, dict) and out.get("report"):
        _say(f"report: {out['report']}")
    _say("next: autolabel fetch (prints the download plan first)")


def cmd_fetch(args) -> None:
    ctx = _ctx(args)
    plan = _fetch_plan(ctx, args.approve_gb)
    _say(f"fetch plan: {plan['videos']} videos, {plan['minutes']:.1f} min, ~{plan['est_gb']:.2f} GB at 360p "
         f"vs run cap {plan['cap_gb']:.2f} GB{' (approved)' if args.approve_gb is not None else ''}; "
         f"last 24 h {plan['day_used_gb']:.2f} of {plan['day_cap_gb']:.1f} GB (shared uplink)")
    if plan["no_duration"]:
        _say(f"note: {plan['no_duration']} accepted videos have no known duration and cannot be budgeted (skipped)")
    if plan["within_cap"] < plan["videos"]:
        need = math.ceil(plan["est_gb"] * 10 + 1) / 10
        _say(f"warning: only the best {plan['within_cap']} videos (~{plan['within_cap_gb']:.2f} GB) fit the caps; the "
             f"rest are skipped (--approve-gb {need:.1f} would cover all {plan['videos']})")
    _log_approval(ctx, args.approve_gb, "fetch", plan)
    res = _mod("autolabel.sourcing.youtube").fetch_accepted(ctx, approve_gb=args.approve_gb)
    if isinstance(res, dict) and "downloaded" in res:
        _say(f"fetched {res['downloaded']} videos ({res.get('gb', 0):.3f} GB), {res.get('already_local', 0)} "
             f"already local, {len(res.get('failed') or [])} failed, {len(res.get('skipped') or [])} skipped"
             + (f"; stopped: {res['reason']}" if res.get("halt") else ""))
    _result("fetch summary", res)
    _say("next: autolabel splits (fetched videos join the pool)")


def cmd_import_local(args) -> None:
    path = _existing(args.dir)
    ctx = _ctx(args)
    n = _mod("autolabel.sourcing.local").import_local_dir(ctx, path, channel_id=args.channel)
    _result(f"registered local videos from {path}", n)
    _say("next: autolabel splits")


def cmd_import_gcs(args) -> None:
    ctx = _ctx(args)
    _say_budget(ctx, args.approve_gb)
    _log_approval(ctx, args.approve_gb, f"import-gcs {args.prefix}")
    res = _mod("autolabel.sourcing.gcs").import_gcs(ctx, args.prefix, approve_gb=args.approve_gb)
    _result(f"imported from {args.prefix}", res)


# ---- prepare / bake-off / label -------------------------------------------------------------------------------
def cmd_prepare(args) -> None:
    ctx = _ctx(args)
    vids = _videos(ctx, args)
    _say(f"preparing {len(vids)} videos ({ctx.fps} fps frames, {ctx.window_s:g} s window clips) ...")
    if args.no_manage_models:   # no container is started: no need to wait for a running loop
        _result("prepared", _executor(ctx, args).prepare(vids))
        return
    with _gpu_lock(ctx):
        _result("prepared", _executor(ctx, args).prepare(vids))


def cmd_bakeoff(args) -> None:
    ctx = _ctx(args)
    mode = getattr(args, "mode", None) or ctx.spec.selection.mode
    if mode == "video_level":   # per-video yes / no labels (gt import-video-labels): no segment GT, no seed split
        models = _csv(args.models)
        _check_models(ctx, models)
        cands = _mod("autolabel.orchestrator.planner").enumerate_candidates(ctx, include=models)
        vl = _mod("autolabel.eval.video_level")
        _say(f"selection=video_level: {len(cands)} candidate pipelines on the labelled videos ...")
        t0 = time.time()
        with _gpu_lock(ctx):
            report = vl.video_bakeoff(ctx, cands, _executor(ctx, args), k=args.k)
        _print_md(Path(report["paths"]["md"]), t0)
        _say(f"chosen: {report['chosen']} (video-level AP {_cell(report['chosen_metrics']['ap'])}, "
             f"F1 {_cell(report['chosen_metrics']['f1'])})")
        _say("next: autolabel label")
        return
    # zero_shot / auto: a new concept can select a pretrained pipeline before it has seed videos or GT
    vids = _csv(args.videos) if args.videos else ctx.store.split_videos(ctx.concept, args.split)
    if mode == "few_shot" and not vids:
        raise ValueError(f"no {ctx.concept} videos in split {args.split!r}: few_shot selection measures candidates "
                         "on seed GT; import GT and run `autolabel splits`, or start without GT with "
                         "`autolabel bakeoff --mode zero_shot`")
    # calibration, cascade thresholds and the winner are all fitted on these videos' GT: never the frozen test
    # split (the benchmark's honest numbers) nor an unsplit video; the pool's hidden GT only when asked for
    allowed = ("seed", "pool") if args.allow_non_seed else ("seed",)
    _split_guard(ctx, vids, allowed, "the bake-off fits calibration, thresholds and the pipeline choice on its "
                 "videos' GT, so it runs on seed videos only (--allow-non-seed also admits pool videos; test-split "
                 "and unsplit videos never)")
    models = _csv(args.models)
    _check_models(ctx, models)
    planner, bake = _mod("autolabel.orchestrator.planner"), _mod("autolabel.orchestrator.bakeoff")
    cands = planner.enumerate_candidates(ctx, include=models)
    _say(f"selection={mode}, {len(vids)} seed videos: {len(cands)} candidate pipelines, planner={args.planner} ...")
    t0 = time.time()
    opt: dict = {"mode": mode} if getattr(args, "mode", None) else {}
    if args.no_manage_models:
        opt["executor"] = _executor(ctx, args)
    if args.allow_non_seed:
        opt["allow_non_seed"] = True   # run_bakeoff refuses non-seed videos without it (and records it)
    with _gpu_lock(ctx):
        report = _call(bake.run_bakeoff, ctx, video_ids=vids, candidates=cands, planner=args.planner, optional=opt)
    md = (report.get("paths") or {}).get("md") if isinstance(report, dict) else None
    if not _print_md(Path(md) if md else _state_md(ctx, "bakeoff_report"), t0):
        _result("bake-off report", report)
    if isinstance(report, dict) and report.get("mode") == "zero_shot":
        _say(f"chosen: {report['chosen']} (zero_shot, uncalibrated). {report['reason']}")
    elif isinstance(report, dict) and "chosen" in report:
        _say(f"chosen: {report['chosen']} ({report.get('metric')} {_cell(report.get('chosen_value'))}, "
             f"{'meets' if report.get('meets_floor') else 'BELOW'} the floor {_cell(report.get('floor'))})")
    _say("next: autolabel label")


def _state_md(ctx, key: str) -> Path | None:
    """Markdown sibling of a report path kept in concept_state (e.g. bakeoff_report -> bakeoff-<run>.md)."""
    from autolabel.report import state_path

    p = state_path(ctx.store.get_state(ctx.concept, key))
    return p.with_suffix(".md") if p is not None else None


def _is_box(ctx) -> bool:
    return ctx.spec.label_type in ("bbox_track", "mask")


def cmd_label(args) -> None:
    ctx = _ctx(args)
    vids = _videos(ctx, args)
    _split_guard(ctx, vids, ("pool",), "label runs auto-label pool videos only: seed GT feeds the bake-off and "
                 "training, the test split is frozen GT that never receives auto-labels, and an unsplit video may "
                 "still be assigned to test (run `autolabel splits` first)")
    p = _pipeline_arg(ctx, args.pipeline)
    _check_models(ctx, p.models())
    if args.no_manage_models:   # nobody will start them: refuse now instead of failing window by window
        _preflight_models(ctx, p.models())
    _say(f"labelling {len(vids)} videos with pipeline {p.id} ...")
    rk = _mod("autolabel.orchestrator.ranker")
    # the prompt this run is answered with (notes, memory signature): `autolabel rerank` scores with it (R9)
    snap = rk.prompt_snapshot(ctx) if hasattr(rk, "prompt_snapshot") else None
    with _gpu_lock(ctx):
        if _is_box(ctx) or p.label_type in ("bbox_track", "mask"):
            bx = _mod("autolabel.boxes.executor")
            res = bx.label_run(ctx, p, vids, executor=bx.BoxExecutor(ctx, manage_models=not args.no_manage_models))
        else:
            res = _call(_executor(ctx, args).run, p, vids, kind="label",
                        optional={"params": snap} if snap is not None else None)
    run_id = res.get("run_id")
    if run_id and snap is not None and hasattr(rk, "record_label_prompt"):
        rk.record_label_prompt(ctx, run_id, snap)
    rows = res.get("rows")
    n = len(rows) if isinstance(rows, (list, tuple)) else rows
    stats = res.get("stats") or ((ctx.store.run(run_id) or {}).get("stats") if run_id else None)
    _say(f"label run {run_id}: {n} windows on {len(vids)} videos")
    _dump({"run_id": run_id, "stats": stats})
    _say(f"next: autolabel qc route --run {run_id}")


# ---- QC / feedback --------------------------------------------------------------------------------------------
def cmd_qc_route(args) -> None:
    ctx = _ctx(args)
    run_id = _run_id(ctx, args.run)
    _result(f"routed {run_id}", _mod("autolabel.qc.router").route(ctx, run_id))
    _say(f"next: autolabel qc export --run {run_id}")


def cmd_qc_export(args) -> None:
    ctx = _ctx(args)
    run_id = _run_id(ctx, args.run)
    if _is_box(ctx):
        _boxes_export(ctx, run_id, args.out, args.force)
        return
    if args.format == "labelstudio":
        out = Path(args.out) if args.out else ctx.paths.qc / f"{run_id}-labelstudio"
        _guard_overwrite(out, args.force)
        res = _mod("autolabel.qc.labelstudio").export_tasks(ctx, run_id, out)
        _result(f"exported {run_id}'s review set as Label Studio tasks to {out}", res)
        _say(f"next: import the tasks into Label Studio; export its JSON, then `autolabel qc import <file.json> "
             f"--run {run_id}`")
        return
    out = Path(args.out) if args.out else ctx.paths.qc / f"{run_id}-review.csv"
    _guard_overwrite(out, args.force)
    n = _mod("autolabel.qc.reviewfile").export_csv(ctx, run_id, out)
    _say(f"exported {n} windows of {run_id} for review: {out}" if isinstance(n, int) else f"exported to {out}")
    if n == 0:
        _say("note: nothing is routed to review; run `autolabel qc route` first")
    allowed = getattr(_mod("autolabel.qc.reviewfile"), "VERDICT_HELP", None)
    _say(f"next: the team fills in the verdict column{f' ({allowed})' if allowed else ''}, then "
         f"`autolabel qc import {out} --run {run_id}`")


def cmd_qc_import(args) -> None:
    path = _existing(args.file)
    ctx = _ctx(args)
    run_id = _run_id(ctx, args.run)
    if _is_box(ctx):
        _boxes_import(ctx, run_id, path, args.reviewer)
        return
    fmt = args.format or ("labelstudio" if path.is_dir() or path.suffix.lower() == ".json" else "csv")
    if fmt == "labelstudio":
        res = _mod("autolabel.qc.labelstudio").import_annotations(ctx, run_id, path, reviewer=args.reviewer)
    else:
        res = _mod("autolabel.qc.reviewfile").import_csv(ctx, run_id, path, reviewer=args.reviewer)
    if isinstance(res, int):
        _say(f"imported {res} reviews ({fmt}) from {path} into {run_id}")
    else:
        _result(f"imported {fmt} reviews from {path} into {run_id}", res)
    _say(f"next: autolabel feedback --run {run_id}")


def cmd_qc_simulate(args) -> None:
    ctx = _ctx(args)
    run_id = _run_id(ctx, args.run)
    rf, sim = _mod("autolabel.qc.reviewfile"), _mod("autolabel.qc.simulate")
    reviewer = getattr(sim, "REVIEWER", "simulated_gt")  # what the loop and feedback recognise as simulated
    human = [r for r in ctx.store.reviews(run_id) if r["reviewer"] != reviewer]
    if human and not args.force:
        raise ValueError(f"{run_id} already has {len(human)} human reviews; simulating would mix GT-derived "
                         "verdicts into them (pass --force to do it anyway)")
    # own input file: never overwrite the review file handed to the labelling team ({run}-review.csv)
    in_csv = ctx.paths.qc / f"{run_id}-review-simulate-in.csv"
    out_csv = ctx.paths.qc / f"{run_id}-review-simulated.csv"
    exported = rf.export_csv(ctx, run_id, in_csv)
    answered = sim.simulate_review_csv(ctx, run_id, in_csv, out_csv)
    imported = rf.import_csv(ctx, run_id, out_csv, reviewer=reviewer)
    _say(f"simulated review of {run_id} from hidden GT (reviewer {reviewer!r}): {exported} windows routed, "
         f"{answered} answered, {imported} imported -> {out_csv}")
    _say(f"next: autolabel feedback --run {run_id}")


def cmd_feedback(args) -> None:
    from autolabel.report import feedback_summary

    ctx = _ctx(args)
    run_id = _run_id(ctx, args.run)
    if _is_box(ctx):
        rep = _mod("autolabel.boxes.review").feedback(ctx, run_id)
        _result(f"box feedback from {run_id}", {k: rep.get(k) for k in ("verdicts", "summary", "report_path")})
        _say(f"next: autolabel rerank --run {run_id}")
        return
    rep = _mod("autolabel.feedback.loop").apply_feedback(ctx, run_id)
    _say(f"feedback from {run_id} applied:")
    for line in feedback_summary(rep):
        _say(f"  {line}")
    if isinstance(rep, dict) and rep.get("report_path"):
        _say(f"report: {rep['report_path']}")


# ---- datasets / training / benchmark --------------------------------------------------------------------------
def cmd_dataset_build(args) -> None:
    ctx = _ctx(args)
    runs = _csv(args.runs)
    for r in runs or []:
        _run_id(ctx, r)
    info = _mod("autolabel.datasets.build").build_dataset(ctx, label_run_ids=runs, silver_weight=args.silver_weight,
                                                          video_weight=args.video_weight, video_top_k=args.video_top_k,
                                                          video_min_score=args.video_min_score)
    if isinstance(info, dict) and info.get("dataset_id"):
        from autolabel.report import dataset_summary

        _say(f"built dataset {info['dataset_id']}: {dataset_summary(info.get('stats'))}")
        _dump({k: v for k, v in info.items() if k in ("manifest", "sha256")})
        stats = info.get("stats") or {}
        for k in ("leak_videos", "missing_media", "excluded"):
            if stats.get(k):
                _say(f"warning: {k}: {_cut(json.dumps(stats[k]))}")
    else:
        _result("built dataset", info)
    _say("next: autolabel train")


def _kv(d, limit: int = 5) -> str:
    if not isinstance(d, dict):
        return _cell(d)
    return ", ".join(f"{k}={_cell(v)}" for k, v in list(d.items())[:limit] if not isinstance(v, (dict, list)))


def cmd_dataset_list(args) -> None:
    from autolabel.report import dataset_summary

    ctx = _ctx(args)
    rows = ctx.store.datasets(ctx.concept)
    if not rows:
        _say(f"no datasets for {ctx.concept} yet (run `autolabel dataset build`)")
        return
    _table([{"dataset": r["dataset_id"], "created": r["created_at"], "windows": dataset_summary(r["stats"]),
             "sha256": (r["sha256"] or "")[:12], "manifest": r["manifest"]} for r in rows])


def _dataset(ctx, which: str | None) -> dict:
    rows = ctx.store.datasets(ctx.concept)
    if not rows:
        raise ValueError(f"no datasets for {ctx.concept} yet; run `autolabel dataset build` first")
    if which in (None, "", "latest"):
        return rows[-1]
    for r in rows:
        if which in (r["dataset_id"], str(r["version"]), f"v{r['version']}"):
            return r
    raise ValueError(f"unknown dataset {which!r} (known: {', '.join(r['dataset_id'] for r in rows)})")


def cmd_train(args) -> None:
    ctx = _ctx(args)
    ds = _dataset(ctx, args.dataset)
    training = _mod("autolabel.training")
    trainer = training.get_trainer(args.trainer)
    manifest = ds["manifest"]   # trainers read the frozen manifest themselves (sha256-verified)
    out_dir = ctx.paths.models / ctx.concept / f"train-{ds['dataset_id']}-{args.trainer}"
    config = training.generate_config(ctx, manifest, trainer, out_dir=out_dir)
    _say(f"training {args.trainer} on {ds['dataset_id']} (config {config}) ...")
    section = {"student": "student", "temporal_head": "temporal"}.get(args.trainer)
    features = ((yaml_load(config).get(section) or {}).get("features")) if section else None
    with _gpu_lock(ctx):   # in-repo students read the feature model's embeddings: start it, stop it afterwards
        if features:
            _mod("autolabel.orchestrator.executor").ensure_model(ctx, features)
        res = trainer.train(ctx, manifest, config)
    if isinstance(res, dict) and res.get("model_id"):
        summary = (res.get("metrics") or {}).get("summary") or res.get("metrics")
        _say(f"trained {res['model_id']}: {_kv(summary, 8)}")
        _dump({k: res[k] for k in ("model_id", "model_yaml", "n_train", "n_test") if k in res})
        _say("next: autolabel benchmark --promote")
    else:
        _result(f"{args.trainer} trainer result", res)


def yaml_load(path) -> dict:
    """A YAML mapping, {} when the file is missing or not a mapping."""
    import yaml

    try:
        d = yaml.safe_load(Path(path).read_text())
    except (OSError, TypeError):
        return {}
    return d if isinstance(d, dict) else {}


def _student_dirs(ctx) -> list[Path]:
    """Trained students: <models>/<concept>/student-v<N>/model.yaml, oldest first."""
    out = []
    for d in (ctx.paths.models / ctx.concept).glob("student-v*"):
        m = re.fullmatch(r"student-v(\d+)", d.name)
        if m and (d / "model.yaml").is_file():
            out.append((int(m.group(1)), d))
    return [d for _, d in sorted(out)]


def _resolve_student(ctx, which: str | None):
    """--student latest|<model id>|student-v<N> -> the student's ModelEntry, registered for this process the way
    the loop does it (agent.register_student: in memory only; promotion writes the registry overlay)."""
    import yaml

    agent = _mod("autolabel.orchestrator.agent")
    dirs = _student_dirs(ctx)
    latest = which in (None, "", "latest")
    if latest and not dirs:
        return None
    for d in ([dirs[-1]] if latest else dirs):
        entry = yaml.safe_load((d / "model.yaml").read_text()) or {}
        if latest or which in (d.name, entry.get("id")):
            return agent.register_student(ctx, entry)
    if which in ctx.registry:   # promoted earlier: lives in the registry overlay
        return ctx.registry[which]
    raise ValueError(f"unknown student {which!r} (trained: {', '.join(d.name for d in dirs) or 'none'})")


def cmd_benchmark(args) -> None:
    """agent.benchmark_pipelines (current pipeline, student alone, student -> VLM cascade, previously promoted
    student; unique ids): the same pipelines the loop's benchmark step compares, so `autolabel benchmark` and
    `autolabel run` give comparable reports and the promotion gate sees both students on one report."""
    if args.promote and args.split != "test":
        raise ValueError(f"--promote needs --split test, not {args.split!r}: the promotion gate compares on the "
                         "frozen test split only (seed is the student's own training data)")
    ctx = _ctx(args)
    bm, agent = _mod("autolabel.eval.benchmark"), _mod("autolabel.orchestrator.agent")
    cur = _pipeline_arg(ctx, "current", required=False)
    if cur is None:
        raise ValueError("no current pipeline to compare against; run `autolabel bakeoff` first")
    # --student a,b: several trained students (e.g. the linear and the temporal head) on one report
    students = [x for x in (_resolve_student(ctx, w) for w in (_csv(args.student) or ["latest"])) if x is not None]
    student = students[0] if students else None
    if args.promote and student is None:
        raise ValueError("--promote needs a trained student; run `autolabel train` first")
    pipes = {p.id: p for p in agent.benchmark_pipelines(ctx, cur, student)}
    for k, extra in enumerate(students):
        if k or args.fuse:
            for p in agent.student_pipelines(ctx, cur, extra, fuse=args.fuse):
                pipes.setdefault(p.id, p)
    if getattr(args, "candidates", "loop") == "bakeoff":   # the whole measured library, each with the calibration fitted on seed
        Pipeline = _mod("autolabel.orchestrator.pipeline").Pipeline
        path = ctx.store.get_state(ctx.concept, "bakeoff_report")
        if not path or not Path(path).exists():
            raise ValueError("no bake-off report to take candidates from; run `autolabel bakeoff` first")
        for c in json.loads(Path(path).read_text()).get("candidates") or []:
            pipes.setdefault(c["id"], Pipeline.from_dict(c["pipeline"]))
    if student is None:
        _say(f"note: no trained student under {ctx.paths.models / ctx.concept}: benchmarking the current pipeline only")
    _say(f"benchmark on split {args.split!r}: {', '.join(pipes)} ...")
    t0 = time.time()
    with _gpu_lock(ctx):
        report = _call(bm.benchmark, ctx, list(pipes.values()), split=args.split,
                       optional={"executor": _executor(ctx, args)} if args.no_manage_models else None)
    md = (report.get("paths") or {}).get("md") if isinstance(report, dict) else None
    if not _print_md(Path(md) if md else None, t0):
        _result("benchmark report", report)
    if args.promote:   # each listed student in order, through the unchanged gate
        for st in students:
            d = bm.promote_student(ctx, st.id, report)
            if isinstance(d, dict) and "promoted" in d:
                _say(f"{'PROMOTED' if d['promoted'] else 'not promoted'} {st.id}: {d.get('reason')}")
            else:
                _result(f"promotion decision for {st.id}", d)


# ---- loop / report / STOP ------------------------------------------------------------------------------------
LOOP_EXIT = {"done": 0, "waiting_for_review": 0, "stopped": 3}   # anything else (failed) -> 1


def cmd_run(args) -> int:
    ctx = _ctx(args)
    models = _csv(args.models)
    _check_models(ctx, models)
    _log_approval(ctx, args.approve_gb, "run")
    res = _mod("autolabel.orchestrator.agent").run_loop(
        ctx, steps=_csv(args.steps), simulate_review=args.simulate_review, approve_gb=args.approve_gb, models=models,
        planner=args.planner, with_sourcing=args.with_sourcing, release_gpu=not args.keep_models,
        accept_partial=args.accept_partial, training=True if args.training else None,
        force_bakeoff=args.force_bakeoff)
    if not isinstance(res, dict) or "status" not in res:
        _result("loop finished with an unexpected result", res)
        return 1
    # run_loop already printed one line per step and a summary; what is left is the status, next action, exit code
    status = res["status"]
    _say(f"loop status: {status} (round {res.get('round')}, round status {res.get('round_status')})")
    if status == "failed":
        _say(f"failed step: {res.get('failed_step')}: {res.get('error')}")
    elif status == "waiting_for_review":
        _say(f"next: the team reviews {res.get('review_csv') or 'the review file'}; `autolabel qc import <file>`, "
             "then `autolabel run` resumes the round once every routed window has a verdict"
             + (" (`autolabel run --accept-partial` continues with the ones imported so far)"
                if res.get("answered") else ""))
    elif status == "done" and res.get("report"):
        _say(f"report: {res['report']}")
    return LOOP_EXIT.get(status, 1)


def cmd_status(args) -> None:
    """The loop's persisted progress (agent.loop_state): round, status, per-step state, what it is waiting for."""
    ctx = _ctx(args)
    agent = _mod("autolabel.orchestrator.agent")
    if ctx.paths.stop_file.exists():
        _say(f"STOP file present ({ctx.paths.stop_file}): no step starts until `autolabel resume`")
    sel = ctx.store.get_state(ctx.concept, "selection") or {}
    mode = ctx.store.get_state(ctx.concept, "selection_mode") or sel.get("mode")
    if mode:
        cur = ctx.store.get_state(ctx.concept, "current_pipeline") or {}
        cal = "calibrated" if cur.get("calibration") else "uncalibrated"
        _say(f"selection: {mode} (spec mode {ctx.spec.selection.mode}); started with {sel.get('pipeline') or '-'}, "
             f"current {cur.get('id') or '-'} ({cal})")
        if sel.get("reason"):
            _say(f"  why: {_cut(sel['reason'], 300)}")
    else:
        _say(f"selection: none yet (spec mode {ctx.spec.selection.mode})")
    loop = agent.loop_state(ctx)
    if not loop:
        _say(f"no loop has run for {ctx.concept} yet (`autolabel run`)")
        return
    _say(f"loop round {loop.get('round')}: {loop.get('status')} (started {loop.get('started_at')}, "
         f"updated {loop.get('updated_at', '-')})")
    for k in ("label_run", "dataset", "student", "report"):
        v = loop.get(k)
        if isinstance(v, dict):
            v = v.get("dataset_id") or v.get("id") or v
        if v:
            _say(f"  {k}: {_cut(v if isinstance(v, str) else json.dumps(_brief(v)), 160)}")
    steps = loop.get("steps") or {}
    training = bool(loop.get("training", False))
    planned = agent.round_steps(training) if hasattr(agent, "round_steps") else getattr(agent, "CORE_STEPS", ())
    _say(f"  mode: {'label + training' if training else 'label-only'} ({len(planned)} steps per round)")
    order = [s for s in getattr(agent, "ALL_STEPS", ()) if s in steps or s in planned]
    order += [s for s in steps if s not in order]
    _table([{"step": s, "status": (steps.get(s) or {}).get("status", "pending"),
             "attempt": (steps.get(s) or {}).get("attempt"), "elapsed_s": (steps.get(s) or {}).get("elapsed_s"),
             "finished": (steps.get(s) or {}).get("ts"), "error": _cut((steps.get(s) or {}).get("error") or "", 70)}
            for s in order])
    waiting = next((e.get("result") for e in steps.values() if e.get("status") == "waiting"), None)
    if isinstance(waiting, dict) and waiting.get("message"):
        _say(f"waiting: {waiting['message']}")


# ---- model ranking / feedback memory / boxes ------------------------------------------------------------------
def cmd_rerank(args) -> None:
    """orchestrator.ranker.rerank on a label run's reviews (the loop's rerank step)."""
    ctx = _ctx(args)
    run_id = _run_id(ctx, args.run)
    models = _csv(args.models)
    _check_models(ctx, models)
    rk = _mod("autolabel.orchestrator.ranker")
    over = {"max_new_windows": args.max_windows, "max_gpu_s": args.max_gpu_s, "margin": args.margin}
    if args.no_manage_models:
        over["manage_models"] = False
    with _gpu_lock(ctx):
        rep = rk.rerank(ctx, run_id, include=models, dry_run=args.dry_run, **over)
    if rep.get("skipped") and "ranking" not in rep:
        _say(f"rerank skipped: {rep['skipped']}")
        return
    _say(rk.format_ranking(rep))
    if args.dry_run:
        _say("dry run: nothing written, current pipeline unchanged")
    elif rep.get("report_path"):
        _say(f"report: {rep['report_path']}")


def cmd_ranking(args) -> None:
    """The last re-rank decisions (state ranking_history), newest last."""
    ctx = _ctx(args)
    rk = _mod("autolabel.orchestrator.ranker")
    hist = rk.ranking_history(ctx)
    if not hist:
        _say(f"no re-rank yet for {ctx.concept} (the loop's rerank step, or `autolabel rerank`)")
        return
    for h in hist[-max(1, args.history):]:
        _say(rk.format_ranking(h, n=args.n))


def cmd_memory_sync(args) -> None:
    ctx = _ctx(args)
    fs = _mod("autolabel.memory.fewshot")
    _result("memory synced from the reviews", fs.sync(ctx, compute=not args.no_compute))


def cmd_memory_stats(args) -> None:
    ctx = _ctx(args)
    _result(f"feedback memory of {ctx.concept}", _mod("autolabel.memory.fewshot").memory_stats(ctx))


def cmd_memory_show(args) -> None:
    ctx = _ctx(args)
    if args.model:
        _check_models(ctx, [args.model])
    out = _mod("autolabel.memory.fewshot").preview(ctx, args.video, int(args.window), model_id=args.model)
    _say(f"{out.get('model')} prompt for {args.video} window {args.window} "
         f"({len(out.get('examples') or [])} example(s), ~{out.get('tokens', '-')} tokens):")
    _say(out.get("prompt") or "")
    _dump({k: out.get(k) for k in ("examples", "sims", "images", "budget", "prompt_hash")})


def _boxes_export(ctx, run_id: str, out: str | None, force: bool, budget: int | None = None) -> None:
    path = Path(out) if out else ctx.paths.qc / f"{run_id}-boxes-review.jsonl"
    _guard_overwrite(path, force)
    info = _mod("autolabel.boxes.review").export_run(ctx, run_id, path, budget=budget)
    _say(f"exported {info.get('exported')} boxes of {run_id} for review: {path}")
    _say(f"next: fill in each line's verdict (accept / reject / correct + box / missed), then "
         f"`autolabel boxes review-import {path} --run {run_id}`")


def _boxes_import(ctx, run_id: str, path: Path, reviewer: str | None) -> None:
    rv = _mod("autolabel.boxes.review")
    res = rv.import_review(ctx, path, run_id=run_id, reviewer=reviewer)   # the --run (or the latest label run)
    _result(f"imported box verdicts from {path}", res)
    st = rv.review_status(ctx, run_id)
    _say(f"{run_id}: {st['answered']} of {st['exported']} exported boxes answered, {st['pending']} pending")
    _say(f"next: autolabel feedback --run {run_id}")


def cmd_boxes_gt_import(args) -> None:
    path = _existing(args.file)
    ctx = _ctx(args)
    res = _mod("autolabel.boxes.gt").import_box_jsonl(ctx, path, replace=not args.append)
    _result(f"imported box GT from {path}", res)


def cmd_boxes_review_export(args) -> None:
    ctx = _ctx(args)
    _boxes_export(ctx, _run_id(ctx, args.run), args.out, args.force, args.budget)


def cmd_boxes_review_import(args) -> None:
    path = _existing(args.file)
    ctx = _ctx(args)
    _boxes_import(ctx, _run_id(ctx, args.run), path, args.reviewer)


def cmd_boxes_import_images(args) -> None:
    """An image dataset with box / mask GT as pseudo-videos of this concept (autolabel.boxes.imageset)."""
    ctx = _ctx(args)
    ims = _mod("autolabel.boxes.imageset")
    class_map = {}
    for pair in args.classes.split(","):   # concept_class=dataset_name[+other_name]
        cls, _, names = pair.partition("=")
        class_map[cls.strip()] = [n.strip() for n in (names or cls).split("+")]
    if args.format == "coco":
        groups = ims.coco_groups(_existing(args.annotations), args.images, class_map, args.n,
                                 group_size=args.group_size, negatives=args.negatives, prefix=args.prefix)
    else:
        import yaml

        names = {int(k): v for k, v in yaml.safe_load(_existing(args.names).read_text())["names"].items()}
        imgs = sorted(Path(args.images).glob("*.jpg"))
        group = {p.name: f"{i // args.group_size:03d}" for i, p in enumerate(imgs)}
        groups = ims.yolo_groups(imgs, args.labels, names, class_map, group_of=group.get, prefix=args.prefix)
    splits = ims.split_groups(groups, args.test_share) if not args.split else {v: args.split for v in groups}
    _result(f"imported {len(groups)} image groups into {ctx.concept}",
            ims.import_groups(ctx, groups, splits, source=args.prefix, exhaustive=not args.partial))


def cmd_boxes_train_rescorer(args) -> None:
    """Train a box re-scorer on the seed split's box GT and reviews; --benchmark scores it against its detector on
    the test split and runs the promotion gate."""
    ctx = _ctx(args)
    rs, bp = _mod("autolabel.boxes.rescorer"), _mod("autolabel.boxes.pipelines")
    with _gpu_lock(ctx):
        ex = _mod("autolabel.boxes.executor").BoxExecutor(ctx)
        out = rs.train(ctx, args.detector, video_ids=args.videos.split(",") if args.videos else None, C=args.C,
                       executor=ex)
        _result(f"trained {out['model_id']} for {args.detector}", out["metrics"])
        if args.benchmark:
            rs.load_entry(ctx, out["model_yaml"])
            seg = "+seg:sam3" if ctx.spec.label_type == "mask" else ""
            cands = {p.id: p for p in bp.box_candidates(ctx)}
            ps = [cands[f"box:{args.detector}{seg}"], cands[f"box:{args.detector}+rescore:{out['model_id']}{seg}"]]
            rows = _mod("autolabel.boxes.rank").evaluate_candidates(ctx, ps, ctx.store.split_videos(ctx.concept,
                                                                                                    "test"), ex)
            for r in rows:
                _say(f"{r['id']}: {r['primary']}")
            _result("promotion", rs.promote(ctx, out["model_id"], {"split": "test", "rows": rows}))


def cmd_boxes_train_detector(args) -> None:
    """Fine-tune a closed-set detector on the seed split's box GT and reviews; --benchmark scores it alone and
    fused with the zero-shot detectors against the zero-shot candidates on the test split, then runs the gate."""
    ctx = _ctx(args)
    dt, bp = _mod("autolabel.boxes.detector_train"), _mod("autolabel.boxes.pipelines")
    with _gpu_lock(ctx):
        out = dt.train(ctx, video_ids=args.videos.split(",") if args.videos else None, epochs=args.epochs,
                       imgsz=args.imgsz)
        _result(f"trained {out['model_id']}", out["metrics"])
        if args.benchmark:
            dt.load_entry(ctx, out["model_yaml"])
            ex = _mod("autolabel.boxes.executor").BoxExecutor(ctx)
            # detectors (fused or not); no verifier / re-scorer; box concepts: no box-refining segmenter (SAM3's
            # box-prompted server dies on frames with dozens of boxes)
            skip = ("verifier", "rescorer") + (("segmenter",) if ctx.spec.label_type == "bbox_track" else ())
            ps = [p for p in bp.box_candidates(ctx) if not any(s.role in skip for s in p.stages)]
            rows = _mod("autolabel.boxes.rank").evaluate_candidates(ctx, ps, ctx.store.split_videos(ctx.concept,
                                                                                                    "test"), ex)
            for r in sorted(rows, key=lambda r: -(r["primary"] or 0)):
                _say(f"{r['id']}: {r['primary']}")
            _result("promotion", dt.promote(ctx, out["model_id"], {"split": "test", "rows": rows}))


def cmd_boxes_action_boxes(args) -> None:
    """Who / where boxes for an action concept's positive windows (the loop's `boxes` step, for one run)."""
    ctx = _ctx(args)
    with _gpu_lock(ctx):
        out = _mod("autolabel.boxes.labels").action_boxes(ctx, _run_id(ctx, args.run), min_score=args.min_score)
    _result(f"action boxes: {out['n_boxes']} boxes on {out['n_keyframes']} keyframes ({out['pipeline']})",
            {k: out[k] for k in ("run_id", "pipeline", "min_score", "n_keyframes", "n_boxes", "gpu_s")})


def cmd_report(args) -> None:
    ctx = _ctx(args)
    path = Path(_mod("autolabel.report").concept_report(ctx))
    if args.print:
        print(path.read_text(), flush=True)
    _say(str(path))


def cmd_stop(args) -> None:
    from autolabel import resources

    paths = _paths(args)
    resources.request_stop(paths)
    _say(f"STOP requested ({paths.stop_file}): running steps stop at their next check; `autolabel resume` clears it")
    _log_quiet(paths, args.concept, "stop_requested")


def cmd_resume(args) -> None:
    from autolabel import resources

    paths = _paths(args)
    if not paths.stop_file.exists():
        _say("no STOP file: nothing to resume")
        return
    resources.clear_stop(paths)
    _say("STOP cleared: steps may run again")
    _log_quiet(paths, args.concept, "stop_cleared")


# ---- parser ---------------------------------------------------------------------------------------------------
def cmd_serve(args) -> int:
    """The engine HTTP API for the agents (autolabel.service, docs/ENGINE_API.md)."""
    from autolabel.service.__main__ import main as serve

    return serve(["--host", args.host, "--port", str(args.port)])


def build_parser() -> argparse.ArgumentParser:
    concept_help = "concept name or spec YAML path (default: $AUTOLABEL_CONCEPT or shaving_face)"
    runtime_help = "runtime.yaml (default: $AUTOLABEL_RUNTIME or configs/runtime.yaml)"
    # global options again on every subcommand (SUPPRESS: only set when given there)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--concept", default=argparse.SUPPRESS, help=concept_help)
    common.add_argument("--runtime", default=argparse.SUPPRESS, help=runtime_help)
    common.add_argument("--debug", action="store_true", default=argparse.SUPPRESS, help="print tracebacks")
    common.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS,
                        help="no progress logging (warnings only)")

    p = argparse.ArgumentParser(prog="autolabel", description="Concept data engine: find videos, auto-label them "
                                "with a model library on GPU1, route doubtful windows to humans, re-rank models and prompts from their verdicts.",
                                epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--concept", default=os.environ.get("AUTOLABEL_CONCEPT") or DEFAULT_CONCEPT, help=concept_help)
    p.add_argument("--runtime", default=None, help=runtime_help)
    p.add_argument("--debug", action="store_true", help="print tracebacks")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress logging (warnings only)")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND", required=True)

    def add(parent, name: str, func, text: str):
        sp = parent.add_parser(name, help=text, description=text, parents=[common])
        if func:
            sp.set_defaults(func=func)
        return sp

    def group(name: str, text: str):
        return add(sub, name, None, text).add_subparsers(dest=f"{name}_cmd", metavar="SUBCOMMAND", required=True)

    def videos(sp, default: str | None = None, choices: tuple[str, ...] = ("seed", "pool", "test")):
        g = sp.add_mutually_exclusive_group()
        g.add_argument("--split", choices=list(choices), default=default,
                       help=f"videos of this split (default: {default or 'every video with a split'})")
        g.add_argument("--videos", help="comma-separated video ids instead of a split")

    def manage(sp):
        sp.add_argument("--no-manage-models", action="store_true",
                        help="do not start/stop model containers (they must already be up)")

    def approve(sp):
        sp.add_argument("--approve-gb", type=float, help="explicitly raise this run's download cap (GB); logged")

    def run_opt(sp):
        sp.add_argument("--run", help="run id (default: the latest finished label run)")

    def planner(sp):
        sp.add_argument("--planner", choices=["deterministic", "llm"], default="deterministic",
                        help="candidate shortlisting: deterministic priors or the local LLM")

    def no_memory(sp):
        sp.add_argument("--no-memory", action="store_true",
                        help="VLM prompts without retrieved review examples (sets AUTOLABEL_MEMORY=0)")

    g = group("spec", "validate, show or draft a concept spec")
    s = add(g, "validate", cmd_spec_validate, "validate a concept spec")
    s.add_argument("target", nargs="?", help="concept name or YAML path (default: --concept)")
    s = add(g, "show", cmd_spec_show, "print the resolved spec, its labels and the generated VLM prompt")
    s.add_argument("target", nargs="?", help="concept name or YAML path (default: --concept)")
    s = add(g, "draft", cmd_spec_draft, "draft a spec from a one-line request with the local LLM (for human review)")
    s.add_argument("request", help='e.g. "people brushing their teeth"')
    s.add_argument("--out", help="save the draft here (never overwritten without --force)")
    s.add_argument("--force", action="store_true", help="overwrite --out")
    s.add_argument("--up", action="store_true", help="start the LLM container if it is not running")

    g = group("models", "library model containers on GPU1")
    add(g, "status", cmd_models_status, "this project's model containers and their health")
    s = add(g, "up", cmd_models_up, "start model containers")
    s.add_argument("ids", nargs="+", help="registry model ids")
    s.add_argument("--no-evict", action="store_true", help="fail instead of stopping other project containers")
    s = add(g, "down", cmd_models_down, "stop this project's model containers (all of them when no ids are given)")
    s.add_argument("ids", nargs="*", help="registry model ids")
    add(sub, "gpu", cmd_gpu, "GPU1 memory/utilisation and this project's containers")

    def source(sp):
        sp.add_argument("--source", choices=["gt", "review"], default="gt", help="label source (default: gt)")

    g = group("gt", "human GT labels (JSONL interchange, see autolabel/gt.py)")
    s = add(g, "import", cmd_gt_import, "import GT from JSONL (videos that already have GT are skipped)")
    s.add_argument("jsonl")
    source(s)
    s.add_argument("--replace", action="store_true", help="replace this source's existing labels of those videos")
    s = add(g, "import-video-labels", cmd_gt_import_video_labels,
            "per-video yes / no labels from a CSV (a reviewer sheet) for video-level model selection")
    s.add_argument("csv")
    s.add_argument("--label-column", required=True, help="column holding the yes / no answer")
    s.add_argument("--video-column", default="video_id", help="column holding the video id (default: video_id)")
    s.add_argument("--positive", help="comma-separated cell values meaning yes (default: yes,y,1,true,t,x,positive)")
    s.add_argument("--blank-unlabelled", action="store_true",
                   help="treat an empty cell as not reviewed yet (skipped) instead of no")
    s = add(g, "export", cmd_gt_export, "export the concept's GT to JSONL (re-imports to the same state)")
    s.add_argument("jsonl")
    source(s)
    s = add(g, "stats", cmd_gt_stats, "GT videos, channels and windows per label")
    source(s)
    s = add(sub, "promote-video-level", cmd_promote_video_level,
            "promotion gate for a student trained on per-video labels: held-out labelled videos vs the current pipeline")
    s.add_argument("--student", default="latest", help="'latest' or a student model id")
    s.add_argument("--k", type=int, default=3, help="a video's score = mean of its top-k window scores")
    s.add_argument("--keep-within", type=float, default=0.05,
                   help="register the student when its video AP is at most this much below the current pipeline's")
    s.add_argument("--no-manage-models", action="store_true", help="do not start/stop model containers")
    s = add(sub, "rank-video-level", cmd_rank_video_level,
            "score every finished label run of the concept on the per-video labels (no GPU)")
    s.add_argument("--k", type=int, default=3, help="a video's score = mean of its top-k window scores")
    s = add(sub, "splits", cmd_splits, "assign the frozen seed/pool/test splits (by channel)")
    s.add_argument("--force", action="store_true", help="allow moving videos that already have a split")

    add(sub, "discover", cmd_discover, "search YouTube for candidate videos (search metadata only)")
    s = add(sub, "screen", cmd_screen, "screen discovered videos on metadata + storyboards (never downloads videos)")
    s.add_argument("--no-fetch", action="store_true",
                   help="no network: screen only videos whose metadata/storyboards are already local")
    s = add(sub, "fetch", cmd_fetch, "download screened-in videos within the network budget (prints the plan first)")
    approve(s)
    s = add(sub, "import-local", cmd_import_local, "register *.mp4 files under a local directory (recursive)")
    s.add_argument("dir")
    s.add_argument("--channel", help="channel id for every file (split grouping); default from sidecar info.json")
    s = add(sub, "import-gcs", cmd_import_gcs, "import videos under a GCS prefix within the network budget")
    s.add_argument("prefix", help="gs://bucket/path/")
    approve(s)

    s = add(sub, "prepare", cmd_prepare, "extract frames and window clips")
    videos(s)
    manage(s)
    s = add(sub, "bakeoff", cmd_bakeoff, "select a starting pipeline using the concept's selection mode")
    videos(s, "seed", choices=("seed", "pool"))
    s.add_argument("--mode", choices=("auto", "zero_shot", "few_shot", "video_level"),
                   help="few_shot: measure on seed GT; zero_shot: pick from priors without GT; auto: few_shot when the "
                        "seed split has enough GT; video_level: rank on per-video yes / no labels "
                        "(gt import-video-labels) (default: the spec's selection.mode)")
    s.add_argument("--k", type=int, default=3, help="video_level: a video's score = mean of its top-k window scores")
    s.add_argument("--allow-non-seed", action="store_true",
                   help="also fit on pool videos' hidden GT (recorded; the test split is always refused)")
    s.add_argument("--models", help="comma-separated model ids to include (default: the planner's choice)")
    planner(s)
    manage(s)
    no_memory(s)
    s = add(sub, "label", cmd_label, "auto-label pool windows (or boxes) with a pipeline")
    videos(s, "pool", choices=("pool",))
    s.add_argument("--pipeline", default="current", help="'current' (bake-off winner) or a pipeline JSON file")
    manage(s)
    no_memory(s)

    g = group("qc", "route windows to human review, export/import review files")
    s = add(g, "route", cmd_qc_route, "decide which windows humans review (QC band, conflicts, audit)")
    run_opt(s)
    s = add(g, "export", cmd_qc_export, "write the review file for the labelling team")
    run_opt(s)
    s.add_argument("--format", choices=["csv", "labelstudio"], default="csv")
    s.add_argument("--out", help="file (csv) or directory (labelstudio); default under the data qc/ dir")
    s.add_argument("--force", action="store_true", help="overwrite an existing review file")
    s = add(g, "import", cmd_qc_import, "import reviewers' verdicts")
    s.add_argument("file")
    run_opt(s)
    s.add_argument("--format", choices=["csv", "labelstudio"], help="default: from the file extension (.json = LS)")
    s.add_argument("--reviewer", help="reviewer name for verdicts whose file names none")
    s = add(g, "simulate", cmd_qc_simulate, "answer the review file from hidden GT (tests the loop end to end)")
    run_opt(s)
    s.add_argument("--force", action="store_true", help="simulate even if humans already reviewed the run")
    s = add(sub, "feedback", cmd_feedback, "learn from reviews: QC band, thresholds, model scores, prompt notes")
    run_opt(s)

    g = group("dataset", "frozen dataset versions")
    s = add(g, "build", cmd_dataset_build, "build a dataset version from GT + label runs")
    s.add_argument("--runs", help="comma-separated label run ids (default: all eligible)")
    s.add_argument("--silver-weight", type=float, default=0.5, help="training weight of auto-accepted windows")
    s.add_argument("--video-weight", type=float, default=0.5,
                   help="training weight of windows labelled from per-video reviewer labels (gt import-video-labels)")
    s.add_argument("--video-top-k", type=int, default=3,
                   help="a 'yes' video's strongest label-run windows used as positives")
    s.add_argument("--video-min-score", type=float, default=0.3,
                   help="... and only those scoring at least this in the label runs")
    add(g, "list", cmd_dataset_list, "list dataset versions")
    s = add(sub, "train", cmd_train, "train a student (or hand the dataset to the external framework)")
    s.add_argument("--trainer", choices=["student", "temporal_head", "external"], default="student",
                   help="student: linear head; temporal_head: MLP over neighbour windows (both on cached SigLIP "
                        "embeddings, served by the student adapter); external: the external framework")
    s.add_argument("--dataset", default="latest", help="'latest' or a dataset id")
    s = add(sub, "benchmark", cmd_benchmark, "compare the current pipeline, the student and the cascade on frozen GT")
    s.add_argument("--split", choices=["seed", "pool", "test"], default="test")
    s.add_argument("--student", default="latest",
                   help="'latest' or a student model id / directory name; comma-separated for several (each alone "
                        "and as a cascade prefilter; --promote gates them in this order)")
    s.add_argument("--candidates", choices=["loop", "bakeoff"], default="loop",
                   help="loop: current pipeline + student pipelines (default); bakeoff: also every pipeline the "
                        "latest bake-off measured, for the readiness grid of the whole library")
    s.add_argument("--promote", action="store_true",
                   help="promote the student if it beats the previous one (needs --split test)")
    s.add_argument("--fuse", action="store_true",
                   help="also each student fused with the VLM (score combination fitted on seed GT with the "
                        "student's out-of-fold seed scores), on every window and as a cascade")
    manage(s)
    no_memory(s)

    s = add(sub, "run", cmd_run, "run the whole loop with the orchestrator agent")
    s.add_argument("--steps", help="comma-separated steps (default: the agent's full loop)")
    s.add_argument("--simulate-review", action="store_true", help="simulate the team's review from GT")
    approve(s)
    s.add_argument("--models", help="comma-separated model ids for the bake-off")
    planner(s)
    s.add_argument("--with-sourcing", action="store_true", help="also discover/screen/fetch new videos")
    s.add_argument("--keep-models", action="store_true", help="leave model containers up afterwards")
    s.add_argument("--accept-partial", action="store_true",
                   help="continue past review with the verdicts imported so far instead of waiting for the rest")
    s.add_argument("--training", action="store_true",
                   help="include dataset -> train -> benchmark -> promote this round (default: runtime.yaml "
                        "loop.training, off: label-only)")
    s.add_argument("--force-bakeoff", action="store_true",
                   help="re-run the bake-off on seed GT although a current pipeline exists")
    no_memory(s)
    s = add(sub, "rerank", cmd_rerank, "re-rank the model library on a label run's reviews; may switch the pipeline")
    run_opt(s)
    s.add_argument("--models", help="comma-separated model ids the candidates may use")
    s.add_argument("--dry-run", action="store_true", help="rank and decide, but write nothing and never switch")
    s.add_argument("--max-windows", type=int, help="GPU budget: new stage-window (box: stage-frame) model calls")
    s.add_argument("--max-gpu-s", type=float, help="GPU budget: estimated model seconds")
    s.add_argument("--margin", type=float, help="metric gain over the current pipeline needed to switch")
    manage(s)
    s = add(sub, "ranking", cmd_ranking, "show the latest re-rank decisions and model ranking")
    s.add_argument("--n", type=int, default=15, help="pipelines per ranking (default 15)")
    s.add_argument("--history", type=int, default=1, help="how many past re-ranks to show (default 1)")

    g = group("memory", "feedback memory: reviewed windows as few-shot prompt examples")
    s = add(g, "sync", cmd_memory_sync, "refresh the memory from the label store's reviews")
    s.add_argument("--no-compute", action="store_true",
                   help="use cached embeddings only (no model call; missing ones are filled by a later sync)")
    add(g, "stats", cmd_memory_stats, "memory items per verdict, vectors, path")
    s = add(g, "show", cmd_memory_show, "the prompt a VLM would get for one window (examples, tokens, budget)")
    s.add_argument("video", help="video id")
    s.add_argument("window", type=int, help="window index")
    s.add_argument("--model", help="VLM registry id (default: the configured LLM)")

    g = group("boxes", "box / mask concepts: box GT and box review files")
    s = add(g, "gt-import", cmd_boxes_gt_import, "import box GT JSONL (format in autolabel/boxes/gt.py)")
    s.add_argument("file")
    s.add_argument("--append", action="store_true", help="keep the existing GT of those videos")
    s = add(g, "review-export", cmd_boxes_review_export, "write a label run's boxes for review (JSONL)")
    run_opt(s)
    s.add_argument("--out", help="default: <data>/qc/<run>-boxes-review.jsonl")
    s.add_argument("--force", action="store_true", help="overwrite an existing review file")
    s.add_argument("--budget", type=int, help="at most this many boxes (nearest the threshold + an audit share)")
    s = add(g, "review-import", cmd_boxes_review_import, "import answered box review lines")
    s.add_argument("file")
    run_opt(s)
    s.add_argument("--reviewer", help="reviewer name for lines that name none")
    s = add(g, "import-images", cmd_boxes_import_images,
            "an image dataset with box / mask GT (COCO json or YOLO / YOLO-seg) as pseudo-videos")
    s.add_argument("--format", choices=("coco", "yolo"), required=True)
    s.add_argument("--images", required=True, help="image directory")
    s.add_argument("--annotations", help="coco: instances_*.json")
    s.add_argument("--labels", help="yolo: label directory (one .txt per image)")
    s.add_argument("--names", help="yolo: dataset yaml with `names: {id: name}`")
    s.add_argument("--classes", required=True, help="concept_class=dataset_name[+name2],... (e.g. cup=cup,mug=cup)")
    s.add_argument("--n", type=int, default=400, help="coco: images to sample")
    s.add_argument("--group-size", type=int, default=25, help="images per pseudo-video")
    s.add_argument("--negatives", type=float, default=0.15, help="coco: share of images without any class")
    s.add_argument("--test-share", type=float, default=0.5, help="share of groups in the test split")
    s.add_argument("--split", choices=("seed", "test", "pool"), help="put every group in this split instead")
    s.add_argument("--partial", action="store_true", help="the GT lists only some objects (no negative frames)")
    s.add_argument("--prefix", default="images", help="pseudo-video id prefix and source name")
    s = add(g, "action-boxes", cmd_boxes_action_boxes,
            "boxes (who / where) on the positive windows of an action concept's label run (its `boxes:` block)")
    run_opt(s)
    s.add_argument("--min-score", type=float, help="keep boxes >= this (default boxes.segment_min_score, else 0.3)")
    s = add(g, "train-detector", cmd_boxes_train_detector,
            "fine-tune a closed-set detector (YOLO, training.box_detector) on seed box GT + reviews")
    s.add_argument("--videos", help="comma-separated training videos (default: seed videos with box GT)")
    s.add_argument("--epochs", type=int, help="default training.box_detector.epochs")
    s.add_argument("--imgsz", type=int, help="default training.box_detector.imgsz")
    s.add_argument("--benchmark", action="store_true",
                   help="score detector / fused candidates on the test split and run the promotion gate")
    s = add(g, "train-rescorer", cmd_boxes_train_rescorer,
            "train a box re-scorer (SigLIP crop head) for one detector on seed box GT + reviews")
    s.add_argument("--detector", required=True, help="registry id, e.g. gdino-base")
    s.add_argument("--videos", help="comma-separated training videos (default: seed videos with box GT)")
    s.add_argument("--C", type=float, default=0.1, help="crop head regularisation (logistic regression C)")
    s.add_argument("--benchmark", action="store_true", help="score on the test split and run the promotion gate")

    add(sub, "status", cmd_status, "the loop's progress: round, per-step status, what it waits for")
    s = add(sub, "report", cmd_report, "write the concept report (markdown) and print its path")
    s.add_argument("--print", action="store_true", help="also print the report")
    s = add(sub, "serve", cmd_serve, "serve the engine API for the agents (docs/ENGINE_API.md)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=9001)
    add(sub, "stop", cmd_stop, "emergency brake: running steps stop at their next check")
    add(sub, "resume", cmd_resume, "clear the STOP file")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run one command. Returns 0; raises SystemExit(code) on failure (codes in the module docstring)."""
    args = build_parser().parse_args(argv)
    _setup_logging(args.quiet)
    if getattr(args, "no_memory", False):   # read by autolabel.memory.fewshot.memory_config in this process
        os.environ["AUTOLABEL_MEMORY"] = "0"
    try:
        code = int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        code = 130
    except Exception as e:  # noqa: BLE001 - every failure becomes one line (plus the traceback with --debug)
        if args.debug:
            traceback.print_exc()
        if isinstance(e, Stopped):
            print(f"stopped: {_one_line(e)}", file=sys.stderr)
            code = 3
        elif isinstance(e, EXPECTED):
            print(f"error: {_one_line(e)}", file=sys.stderr)
            code = 1
        else:
            hint = "" if args.debug else " (re-run with --debug for the traceback)"
            print(f"error: {type(e).__name__}: {_one_line(e)}{hint}", file=sys.stderr)
            code = 1
    if code:
        raise SystemExit(code)
    return 0
