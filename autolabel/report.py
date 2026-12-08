"""Concept report: one markdown page summarising what the store knows about a concept.

Everything comes from the store (plus the report files other steps leave in data/reports), so the page builds
whatever has run so far: a section without data says "not run yet", and a section that fails to render shows
its error instead of breaking the page.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

NOT_RUN = "_not run yet_"
SPLITS = ("seed", "pool", "test")


def concept_report(ctx) -> Path:
    c = ctx.concept
    out = [f"# {c}: concept report", "",
           f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from `{ctx.paths.store_db}`.", ""]
    for title, fn in SECTIONS:
        try:
            body = fn(ctx)
        except Exception as e:  # noqa: BLE001 - one broken section must not hide the others
            body = [f"_section failed: {type(e).__name__}: {_short(e, 300)}_"]
        out += [f"## {title}", "", *(body or [NOT_RUN]), ""]
    path = ctx.paths.reports / f"{c}-report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out))
    return path


# ---- helpers shared with the CLI --------------------------------------------------------------------------
def state_path(value) -> Path | None:
    """A report path kept in concept_state: a string, or a dict with an md/path entry."""
    if isinstance(value, dict):
        value = next((value[k] for k in ("md", "markdown", "path", "report", "json") if value.get(k)), None)
    return Path(value) if isinstance(value, str) and value else None


def dataset_summary(stats) -> str:
    """'train 105 (42 positive), test 45 (18 positive)' from datasets.build stats; else the scalar stats."""
    if not isinstance(stats, dict):
        return _fmt(stats)
    order = {"train": 0, "val": 1, "test": 2}   # the store keeps JSON keys sorted
    parts = [f"{k} {v['n']}" + (f" ({v['positives']} positive)" if "positives" in v else "")
             for k, v in sorted(stats.items(), key=lambda kv: (order.get(kv[0], 3), kv[0]))
             if isinstance(v, dict) and "n" in v]
    return ", ".join(parts) or _brief_stats(stats)


def md_tables(text: str, max_lines: int = 80) -> list[str]:
    """The markdown tables of a report (a blank line between tables), capped at max_lines."""
    out: list[str] = []
    prev = False
    for line in text.splitlines():
        is_row = line.lstrip().startswith("|")
        if is_row:
            if not prev and out:
                out.append("")
            out.append(line.rstrip())
        prev = is_row
    if len(out) > max_lines:
        out = out[:max_lines] + ["", f"_... {len(out) - max_lines} more table lines_"]
    return out


# ---- formatting --------------------------------------------------------------------------------------------
def _short(x, n: int = 120) -> str:
    s = " ".join(str(x).split())
    return s if len(s) <= n else s[:n - 3] + "..."


def _round(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return x


def _fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        a = abs(x)
        return f"{x:,.0f}" if a >= 1000 else f"{x:.2f}" if a >= 10 else f"{x:.3f}"
    if isinstance(x, (dict, list)):
        return _short(json.dumps(_round(x), sort_keys=True, default=str))
    return str(x)


def _pct(a, b) -> str:
    return f"{100 * a / b:.1f}%" if b else "-"


def _table(header: list[str], rows: list[list]) -> list[str]:
    def cell(v) -> str:
        return _fmt(v).replace("|", "\\|").replace("\n", " ")

    return ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|",
            *("| " + " | ".join(cell(v) for v in r) + " |" for r in rows)]


def _kv(d, limit: int = 15) -> list[str]:
    if not isinstance(d, dict):
        return [f"- {_fmt(d)}"]
    items = list(d.items())
    more = [f"- ... {len(items) - limit} more"] if len(items) > limit else []
    return [f"- {k}: {_fmt(v)}" for k, v in items[:limit]] + more


def _records(x) -> list[str]:
    """A table for [{...}] or {id: {...}}, bullets otherwise."""
    if isinstance(x, dict) and x and all(isinstance(v, dict) for v in x.values()):
        x = [{"id": k, **v} for k, v in x.items()]
    if isinstance(x, list) and x and all(isinstance(v, dict) for v in x):
        cols = list(dict.fromkeys(k for r in x for k in r))[:8]
        return _table(cols, [[r.get(k) for k in cols] for r in x])
    return _kv(x)


def _brief_stats(d, limit: int = 6) -> str:
    if not isinstance(d, dict):
        return _fmt(d)
    return ", ".join(f"{k}={_fmt(v)}" for k, v in list(d.items())[:limit] if not isinstance(v, (dict, list)))


def _num(d, *keys) -> float | None:
    """First numeric value among `keys` in d, else in its nested dicts (e.g. stats["cost"])."""
    if not isinstance(d, dict):
        return None
    for scope in [d, *(v for v in d.values() if isinstance(v, dict))]:
        for k in keys:
            v = scope.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    return None


def _demote(text: str, max_lines: int = 120) -> list[str]:
    """Embed another markdown report under a section: headings two levels down, length capped."""
    out, fence = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        out.append("##" + line if not fence and line.startswith("#") else line)
    if len(out) > max_lines:
        out = out[:max_lines] + ["", f"_... {len(out) - max_lines} more lines in the report file_"]
    return out


def _latest_file(ctx, pattern: str) -> Path | None:
    """Newest reports/<pattern> of this concept (by name or content; any file while the store has one concept)."""
    files = sorted(ctx.paths.reports.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None
    c = ctx.concept
    concepts = {r["concept"] for r in ctx.store.q("SELECT DISTINCT concept FROM runs UNION "
                                                  "SELECT DISTINCT concept FROM concept_state")}
    if concepts <= {c}:
        return files[0]
    runs = [r["run_id"] for r in ctx.store.q("SELECT run_id FROM runs WHERE concept=?", (c,))]
    for f in files:
        head = f.read_text(errors="replace")[:20000]
        if c in f.name or c in head or any(r in head for r in runs):
            return f
    return None


def _recorded_report(ctx, kind: str, suffix: str) -> Path | None:
    """The report file the latest `kind` step recorded in the store (event payload or run stats "report")."""
    ev = ctx.store.q("SELECT payload FROM events WHERE concept=? AND kind=? ORDER BY id DESC LIMIT 1",
                     (ctx.concept, kind))
    path = (json.loads(ev[0]["payload"] or "{}") if ev else {}).get("report")
    if not path:
        run = ctx.store.latest_run(ctx.concept, kind)
        path = ((run or {}).get("stats") or {}).get("report")
    p = Path(path).with_suffix(suffix) if isinstance(path, str) and path else None
    return p if p is not None and p.is_file() else None


def _n_windows(ctx, vid: str) -> tuple[int, bool]:
    """Window count from the extracted frames, else estimated from GT coverage / duration (media not prepared)."""
    n = ctx.n_windows(vid)
    if n:
        return n, False
    r = ctx.store.q("SELECT MAX(t1) AS t FROM gt_coverage WHERE concept=? AND video_id=?", (ctx.concept, vid))
    t = (r[0]["t"] if r else None) or (ctx.store.get_video(vid) or {}).get("duration") or 0
    return int(float(t) // ctx.window_s), True


# ---- sections ----------------------------------------------------------------------------------------------
def _spec(ctx) -> list[str]:
    s = ctx.spec
    lo, hi = s.qc.initial_band
    lines = [f"- **{s.concept}** v{s.version} ({s.label_type}): {s.description}",
             f"- question: {_short(s.question, 400)}",
             f"- windows: {s.window_s:g} s at {s.fps} fps",
             f"- labels: {', '.join(f'`{x}`' for x in s.labels)}"]
    if s.hard_negatives:
        lines.append("- hard negatives: " + "; ".join(f"`{k}` ({v})" for k, v in s.hard_negatives.items()))
    lines += [f"- attribute `{k}`: {', '.join(v)}" for k, v in s.attributes.items()]
    lines += [f"- target: {s.target.metric} >= {s.target.floor:g} (promotion margin {s.target.promote_margin:g})",
              f"- QC: initial band ({lo:g}, {hi:g}), target silver precision {s.qc.target_silver_precision:g}, "
              f"human review {s.budgets.human_review_pct:g}% + audit {s.budgets.audit_pct:g}% of windows",
              f"- download budget: {s.budgets.download_gb:g} GB per run"]
    return lines


def _videos(ctx) -> list[str]:
    rows = ctx.store.q("SELECT origin, status, COUNT(*) AS n FROM concept_videos WHERE concept=? "
                       "GROUP BY origin, status ORDER BY origin, status", (ctx.concept,))
    if not rows:
        return []
    return [f"- {sum(r['n'] for r in rows)} videos linked to the concept", "",
            *_table(["origin", "status", "videos"], [[r["origin"], r["status"], r["n"]] for r in rows])]


def _gt(ctx) -> list[str]:
    c, st = ctx.concept, ctx.store
    vids = st.gt_videos(c, "gt")
    seg = st.q("SELECT source, COUNT(*) AS n, COUNT(DISTINCT video_id) AS v, SUM(t1 - t0) AS dur FROM gt_segments "
               "WHERE concept=? GROUP BY source ORDER BY source", (c,))
    if not vids and not seg:
        return []
    splits = st.splits(c)
    counts: dict[str, Counter] = defaultdict(Counter)
    estimated = 0
    for vid in vids:
        n, est = _n_windows(ctx, vid)
        estimated += est
        sp = splits.get(vid, "unassigned")
        for lab in st.gt_window_labels(c, vid, n, ctx.window_s):
            if lab is not None:
                counts[lab][sp] += 1
    cols = [s for s in (*SPLITS, "unassigned") if any(cnt[s] for cnt in counts.values())]
    known = ctx.spec.labels
    order = [x for x in known if x in counts] + sorted(set(counts) - set(known))
    rows = [[lab if lab in known else f"{lab} (not in spec)", *(counts[lab][s] for s in cols),
             sum(counts[lab].values())] for lab in order]
    lines = [f"- {len(vids)} GT videos; {sum(sum(x.values()) for x in counts.values())} labelled "
             f"{ctx.window_s:g} s windows"]
    lines += [f"- source `{r['source']}`: {r['n']} segment(s) on {r['v']} video(s), {(r['dur'] or 0) / 60:.1f} min"
              for r in seg]
    if estimated:
        lines.append(f"- {estimated} GT videos have no extracted frames yet: their windows are estimated from coverage")
    if rows:
        lines += ["", "Windows per label (human GT only; `unsure` is excluded from scoring and training):", "",
                  *_table(["label", *cols, "total"], rows)]
    return lines


def _splits(ctx) -> list[str]:
    rows = ctx.store.q("SELECT s.split, s.video_id, v.channel_id FROM splits s LEFT JOIN videos v "
                       "ON v.video_id = s.video_id WHERE s.concept=?", (ctx.concept,))
    if not rows:
        return []
    gt = set(ctx.store.gt_videos(ctx.concept, "gt"))
    by, ch_splits = defaultdict(list), defaultdict(set)
    for r in rows:
        by[r["split"]].append(r)
        if r["channel_id"]:
            ch_splits[r["channel_id"]].add(r["split"])
    order = [s for s in SPLITS if s in by] + sorted(set(by) - set(SPLITS))
    lines = _table(["split", "videos", "channels", "GT videos"],
                   [[s, len(by[s]), len({r["channel_id"] for r in by[s] if r["channel_id"]}),
                     sum(r["video_id"] in gt for r in by[s])] for s in order])
    shared = sorted(ch for ch, ss in ch_splits.items() if len(ss) > 1)
    if shared and ctx.spec.gt.split_by == "channel":
        lines += ["", f"- WARNING: {len(shared)} channels span several splits: {', '.join(shared[:10])}"]
    return lines


def _runs(ctx) -> list[str]:
    rows = ctx.store.q("SELECT kind, status, COUNT(*) AS n, MAX(started_at) AS last FROM runs WHERE concept=? "
                       "GROUP BY kind, status ORDER BY kind, status", (ctx.concept,))
    if not rows:
        return []
    return _table(["kind", "status", "runs", "latest start"],
                  [[r["kind"], r["status"], r["n"], r["last"]] for r in rows])


def _bakeoff(ctx) -> list[str]:
    c = ctx.concept
    runs = ctx.store.q("SELECT run_id, status, started_at FROM runs WHERE concept=? AND kind LIKE 'bake%' "
                       "ORDER BY started_at", (c,))
    rep = ctx.store.get_state(c, "bakeoff_report")
    if not runs and rep is None:
        return []
    lines = []
    if runs:
        last = runs[-1]
        lines.append(f"- latest bake-off run `{last['run_id']}` ({last['status']}, started {last['started_at']}; "
                     f"{len(runs)} in total)")
    path = state_path(rep)
    if path is not None:
        md = path if path.suffix == ".md" else path.with_suffix(".md")
        lines.append(f"- report: `{path}`")
        if md.is_file():
            tables = md_tables(md.read_text(errors="replace"))
            lines += ["", *tables] if tables else [f"- no table in `{md}`"]
        else:
            lines.append(f"- markdown report `{md}` not found")
    elif isinstance(rep, dict):
        lines += _kv(rep)
    return lines


def _pipeline(ctx) -> list[str]:
    p = ctx.store.get_state(ctx.concept, "current_pipeline")
    if not p:
        return []
    if not isinstance(p, dict):
        return [f"- {_fmt(p)}"]
    lines = [f"- id: `{p.get('id')}` ({p.get('label_type')})"]
    for s in p.get("stages") or []:
        params = _short(json.dumps(s.get("params") or {}, sort_keys=True, default=str), 160)
        lines.append(f"- {s.get('role')}: `{s.get('model')}` ({s.get('task')}) {params}")
    cal = p.get("calibration")
    lines.append(f"- calibration: {_fmt(cal)}" if cal else "- calibration: none (raw scores)")
    if p.get("notes"):
        lines.append(f"- notes: {_short(p['notes'], 300)}")
    th = ctx.store.thresholds(ctx.concept, p.get("id")) if p.get("id") else None
    lo, hi = ctx.spec.qc.initial_band
    lines.append(f"- QC band: ({th['low']:.3f}, {th['high']:.3f}) v{th['version']} from {th['created_at']}" if th
                 else f"- QC band: spec initial ({lo:g}, {hi:g}); feedback has not recalibrated it yet")
    return lines


def _classified_share(ctx, run_id: str, stats: dict, n: int) -> str:
    """Share of windows that reached the classifier (the rest were cut by the prefilter)."""
    v = _num(stats, "classified_share", "classified_frac")
    if v is not None:
        return f"{100 * v:.1f}%" if v <= 1 else f"{v:.1f}%"
    known = classified = 0
    for r in ctx.store.q("SELECT stage_scores FROM predictions WHERE run_id=?", (run_id,)) if n else []:
        ss = json.loads(r["stage_scores"]) if r["stage_scores"] else {}
        if ss:
            known += 1
            classified += ss.get("classifier") is not None
    return _pct(classified, known) if known else "-"


def _gpu_per_min(ctx, run_id: str, stats: dict) -> float | None:
    v = _num(stats, "gpu_s_per_video_min", "gpu_s_per_min", "gpu_sec_per_video_min")
    if v is not None:
        return v
    gpu = _num(stats, "gpu_s", "gpu_seconds", "gpu_time_s")
    if gpu is None:
        return None
    mins = _num(stats, "video_min", "video_minutes")
    if mins is None:
        r = ctx.store.q("SELECT SUM(duration) AS d FROM videos WHERE video_id IN "
                        "(SELECT DISTINCT video_id FROM predictions WHERE run_id=?)", (run_id,))
        mins = (r[0]["d"] or 0) / 60
    return gpu / mins if mins else None


def _label_runs(ctx) -> list[str]:
    runs = ctx.store.runs(ctx.concept, "label")
    if not runs:
        return []
    rows = []
    for r in runs:
        rid, stats = r["run_id"], r.get("stats") or {}
        a = ctx.store.q("SELECT COUNT(*) AS n, COUNT(DISTINCT video_id) AS v, SUM(score >= 0.5) AS pos "
                        "FROM predictions WHERE run_id=?", (rid,))[0]
        n = a["n"] or 0
        rows.append([rid, r["status"], (r.get("pipeline") or {}).get("id"), a["v"], n,
                     _classified_share(ctx, rid, stats, n), _pct(a["pos"] or 0, n), _gpu_per_min(ctx, rid, stats),
                     r["started_at"]])
    return _table(["run", "status", "pipeline", "videos", "windows", "classified", "p >= 0.5", "GPU s / video-min",
                   "started"], rows)


def _qc(ctx) -> list[str]:
    run = ctx.store.latest_run(ctx.concept, "label")
    if not run:
        return []
    rid = run["run_id"]
    lines = [f"- latest label run `{rid}`"]
    st = ctx.store.get_state(ctx.concept, f"qc_route:{rid}")
    if st is None:
        lines.append("- routing: not run yet for this run")
    elif isinstance(st, dict) and "by_status" in st:   # qc.router stats
        band = st.get("band") or [None, None]
        lines += [f"- band ({_fmt(band[0])}, {_fmt(band[-1])}) from {st.get('band_source', '?')}; "
                  f"{st.get('N', '?')} windows; review share {_fmt(st.get('review_share'))} "
                  f"(audit {_fmt(st.get('audit_share'))}, at most {st.get('max_reviews', '?')} reviews)",
                  f"- routed: {_fmt(st.get('by_status'))}", f"- reasons: {_fmt(st.get('by_reason'))}"]
    else:
        lines += _kv(st)
    by = ctx.store.q("SELECT qc_status, COUNT(*) AS n FROM predictions WHERE run_id=? GROUP BY qc_status "
                     "ORDER BY n DESC", (rid,))
    total = sum(r["n"] for r in by)
    if by:
        lines += ["", *_table(["QC status", "windows", "share"],
                              [[r["qc_status"], r["n"], _pct(r["n"], total)] for r in by])]
    return lines


def _reviews(ctx) -> list[str]:
    rows = ctx.store.q("SELECT r.run_id, r.reviewer, r.verdict, COUNT(*) AS n FROM reviews r JOIN predictions p "
                       "ON p.id = r.prediction_id WHERE p.concept=? GROUP BY r.run_id, r.reviewer, r.verdict",
                       (ctx.concept,))
    if not rows:
        return []
    verdicts, reviewers, runs = Counter(), Counter(), Counter()
    for r in rows:
        verdicts[r["verdict"]] += r["n"]
        reviewers[r["reviewer"]] += r["n"]
        runs[r["run_id"]] += r["n"]
    total = sum(verdicts.values())
    return [f"- {total} reviews on {len(runs)} runs; reviewers: "
            + ", ".join(f"`{k}` ({v})" for k, v in reviewers.most_common()), "",
            *_table(["verdict", "reviews", "share"], [[k, v, _pct(v, total)] for k, v in verdicts.most_common()])]


def feedback_summary(d) -> list[str]:
    """The decisions of a feedback.loop report (QC band, silver quality, prompt notes); other shapes as bullets."""
    if not isinstance(d, dict) or not ({"thresholds", "silver", "verdicts"} & set(d)):
        return _kv(d)
    lines = []
    rv = d.get("reviews") or {}
    if rv:
        lines.append(f"- run `{d.get('run_id')}`: {rv.get('windows', rv.get('rows'))} reviewed windows "
                     f"(reviewers {_fmt(rv.get('reviewers'))}), verdicts {_fmt(d.get('verdicts'))}")
    th = d.get("thresholds") or {}
    if isinstance(th.get("new"), dict):
        old, new = th.get("old") or {}, th["new"]
        lines.append(f"- QC band ({_fmt(old.get('low'))}, {_fmt(old.get('high'))}) -> ({_fmt(new.get('low'))}, "
                     f"{_fmt(new.get('high'))}){'' if th.get('changed') else ' (unchanged)'}")
    sv = d.get("silver") or {}
    for key, name in (("auto_pos_precision", "auto-accepted positives: precision"),
                      ("auto_neg_npv", "auto-rejected windows: NPV")):
        x = sv.get(key)
        if isinstance(x, dict) and x.get("estimate") is not None:
            lines.append(f"- {name} {_fmt(float(x['estimate']))} on {x.get('n')} audited windows, CI95 "
                         f"{_fmt(x.get('ci95'))}, target {_fmt(sv.get('target'))}: "
                         f"{'met' if x.get('meets_target') else 'NOT met'}")
    pn = d.get("prompt_notes") or {}
    if isinstance(pn, dict):
        lines.append(f"- prompt notes added this round: {len(pn.get('added') or [])}")
    for p in d.get("proposed_hard_negatives") or []:   # reviewer-named look-alikes: a human adds them to the YAML
        if isinstance(p, dict):
            lines.append(f"- proposed hard_negative `{p.get('name')}`: named on {p.get('windows')} windows "
                         f"({p.get('false_positives')} false positives{', prompt note' if p.get('prompt_note') else ''})"
                         f"; add `{p.get('yaml')}` to the concept YAML if it is a real look-alike")
    return lines or _kv(d)


def _feedback(ctx) -> list[str]:
    c = ctx.concept
    lines = []
    f = _recorded_report(ctx, "feedback", ".json") or _latest_file(ctx, "feedback-*.json")
    if f:
        lines += [f"- latest feedback report: `{f}`", *feedback_summary(json.loads(f.read_text()))]
    th = ctx.store.q("SELECT t.pipeline_id, t.low, t.high, t.version, t.created_at FROM thresholds t JOIN "
                     "(SELECT pipeline_id, MAX(version) AS v FROM thresholds WHERE concept=? GROUP BY pipeline_id) m "
                     "ON m.pipeline_id = t.pipeline_id AND m.v = t.version WHERE t.concept=? ORDER BY t.pipeline_id",
                     (c, c))
    if th:
        lines += ["", "QC thresholds (latest version per pipeline):", "",
                  *_table(["pipeline", "low", "high", "version", "updated"],
                          [[r["pipeline_id"], r["low"], r["high"], r["version"], r["created_at"]] for r in th])]
    notes = ctx.store.get_state(c, "prompt_notes", []) or []
    if notes:
        lines += ["", f"Prompt notes appended to the VLM prompt ({len(notes)}):", "",
                  *(f"- {_short(n, 300)}" for n in notes)]
    return lines


def _model_scores(ctx) -> list[str]:
    rows = ctx.store.model_scores(ctx.concept)
    if not rows:
        return []
    target = ctx.spec.target.metric
    freq = Counter(r["metric"] for r in rows)
    metrics = sorted(freq, key=lambda m: (m != target, -freq[m], m))[:8]
    grid, ns = defaultdict(dict), Counter()
    for r in rows:
        k = (r["model_id"], r["source"])
        grid[k][r["metric"]] = r["value"]
        ns[k] = max(ns[k], r["n"] or 0)
    keys = sorted(grid, key=lambda k: (-grid[k].get(target, float("-inf")), k))
    lines = _table(["model", "source", *metrics, "n"], [[m, s, *(grid[(m, s)].get(x) for x in metrics), ns[(m, s)]]
                                                         for m, s in keys])
    if len(freq) > len(metrics):
        lines += ["", f"_also measured: {', '.join(sorted(set(freq) - set(metrics)))}_"]
    return lines


def _datasets(ctx) -> list[str]:
    rows = ctx.store.datasets(ctx.concept)
    if not rows:
        return []
    return _table(["dataset", "version", "created", "windows", "sha256", "manifest"],
                  [[r["dataset_id"], r["version"], r["created_at"], dataset_summary(r["stats"]),
                    (r["sha256"] or "")[:12], f"`{r['manifest']}`"] for r in rows])


def _students(ctx) -> list[str]:
    c, st = ctx.concept, ctx.store
    lines = []
    champ = st.get_state(c, "champion")
    if champ is not None:
        lines.append(f"- champion: {_fmt(champ)}")
    studs = st.get_state(c, "students")
    if studs:
        lines += ["", "Students:", "", *_records(studs), ""]
    trained = []
    for p in (ctx.paths.models / c).glob("student-v*/model.yaml"):
        m = re.fullmatch(r"student-v(\d+)", p.parent.name)
        if m:
            trained.append((int(m.group(1)), p.parent.name))
    if trained:
        lines.append(f"- trained students on disk: {', '.join(name for _, name in sorted(trained))}")
    promos = st.events(c, "promotion")
    if promos:
        lines += ["", "Promotions:", "",
                  *_table(["time", "details"],
                          [[e["ts"], _short(json.dumps(e["payload"], sort_keys=True, default=str), 200)]
                           for e in promos[-10:]])]
    return lines


def _benchmark(ctx) -> list[str]:
    lines = []
    runs = ctx.store.q("SELECT run_id, status, started_at FROM runs WHERE concept=? AND kind LIKE 'bench%' "
                       "ORDER BY started_at", (ctx.concept,))
    if runs:
        lines.append(f"- latest benchmark run `{runs[-1]['run_id']}` ({runs[-1]['status']}, started "
                     f"{runs[-1]['started_at']}; {len(runs)} in total)")
    f = _recorded_report(ctx, "benchmark", ".md") or _latest_file(ctx, "benchmark-*.md")
    if f:
        lines += [f"- report: `{f}`", "", *_demote(f.read_text(errors="replace"))]
    return lines


def _network(ctx) -> list[str]:
    st, n = ctx.store, ctx.cfg["network"]
    day = st.net_bytes(since_hours=24)
    lines = [f"- last 24 h, all runs (one shared uplink): {day / 2**30:.2f} GB of the "
             f"{float(n['max_gb_per_day']):g} GB daily cap; per-run cap {float(n['max_gb_per_run']):g} GB"]
    ledger = st.q("SELECT run_id, COUNT(DISTINCT video_id) AS v, COUNT(*) AS k, MIN(ts) AS t0 FROM net_ledger "
                  "GROUP BY run_id ORDER BY t0")
    if not ledger:
        return lines + ["- no downloads recorded yet"]
    mine = {r["run_id"] for r in st.q("SELECT run_id FROM runs WHERE concept=?", (ctx.concept,))}
    rows, other = [], 0
    for r in ledger:
        b = st.net_bytes(run_id=r["run_id"])
        if r["run_id"] in mine:
            rows.append([r["run_id"], r["v"], r["k"], f"{b / 2**20:,.0f} MB",
                         time.strftime("%Y-%m-%d %H:%M", time.localtime(r["t0"]))])
        else:
            other += b
    if rows:
        lines += ["", *_table(["run", "videos", "downloads", "bytes", "first"], rows), ""]
    if other:
        lines.append(f"- {other / 2**30:.2f} GB in runs not recorded under {ctx.concept} (other concepts, sourcing)")
    lines.append(f"- total recorded: {st.net_bytes() / 2**30:.2f} GB")
    return lines


def _gpu(ctx) -> list[str]:
    from autolabel import resources

    gpu = ctx.cfg["resources"]["gpu"]
    try:
        s = resources.gpu_status(gpu)
    except Exception as e:  # noqa: BLE001 - no nvidia-smi, driver busy, ...
        return [f"- GPU{gpu} status unavailable ({type(e).__name__}: {_short(e)})"]
    lines = [f"- GPU{s['index']} at report time: {s['used_mb']:,} / {s['total_mb']:,} MB used "
             f"({s['free_mb']:,} MB free), utilisation {s['util']}%"]
    lines += [f"  - pid {p['pid']}: {p['used_mb']:,} MB `{p['name']}`" for p in s["processes"]]
    return lines


def _events(ctx) -> list[str]:
    rows = ctx.store.q("SELECT ts, kind, payload FROM events WHERE concept=? ORDER BY id DESC LIMIT 15", (ctx.concept,))
    if not rows:
        return []
    return _table(["time", "event", "details"], [[r["ts"], r["kind"], _short(r["payload"] or "", 160)]
                                                 for r in reversed(rows)])


SECTIONS = [("Spec", _spec), ("Videos", _videos), ("GT", _gt), ("Splits", _splits), ("Runs", _runs),
            ("Latest bake-off", _bakeoff), ("Current pipeline", _pipeline), ("Label runs", _label_runs),
            ("QC routing (latest label run)", _qc), ("Reviews", _reviews), ("Feedback", _feedback),
            ("Model scores", _model_scores), ("Datasets", _datasets), ("Students and promotions", _students),
            ("Latest benchmark", _benchmark), ("Network", _network), ("GPU", _gpu), ("Recent events", _events)]
