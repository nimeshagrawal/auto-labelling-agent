# Engine API: how the agents drive the labelling engine

The repo has two halves that run in different environments:

* **`agents/` + `common/`** (LangGraph): chat, YouTube search and screening, review gates. They run in the
  agent server container (`docker-compose.yml`, Aegra on :2026) with the LangChain requirements and no GPU code.
* **`autolabel/`** (the engine): download under the network budget, frame/clip preparation, model choice
  (zero-shot priors or a seed bake-off, then re-rank from reviews), labelling on GPU1, QC routing, review import, feedback, memory. It runs on
  the GPU host (`/usr/bin/python3`, model containers from `docker/docker-compose.models.yml`).

They meet over HTTP: `python -m autolabel.service` serves the API below on the GPU host (default `0.0.0.0:9001`).
Agents reach it at `AUTOLABEL_URL` (falls back to `MODEL_LIBRARY_URL`). An agent never imports `autolabel`.

```
yt_scraper ── reviewed CSV ──> labeling agent ──HTTP──> autolabel.service ──> engine (GPU1, NetBudget, store)
                                 │  gate: approve download (size estimate)
                                 │  gate: review doubtful windows (CSV / inline verdicts)
                                 └─ labels CSV  <── /runs/{id}/labels
```

## Conventions

* Every request names a `concept` (a file in `configs/concepts/`); unknown concept -> 404.
* Long work runs as a **job**: `POST /jobs/...` returns `{"job_id"}` at once; poll `GET /jobs/{id}`. Jobs run one
  at a time in submission order (GPU1 and the network link are shared), and they are stored in
  `data/service/jobs/<id>.json`. If the service restarts, a job that was running is marked `interrupted`. The loop
  state lives in the store, so submitting the same job again resumes where it stopped.
* If `AUTOLABEL_TOKEN` is set on the service, every request except `/health` needs `Authorization: Bearer <token>`.
* Errors: `{"detail": "..."}` with 400 (bad input), 404 (unknown concept / run / job), 409 (conflict, e.g. a round
  is waiting for review of another run) or 503 (busy: `/infer` while a job holds GPU1).

## Endpoints

New concepts default to `selection.mode: auto`: no GT is needed to submit a label job. With too little seed GT
the engine starts zero-shot: it picks a pretrained pipeline from priors (a VLM classifier for window concepts, the
primary detector for box / mask concepts) and keeps its scores uncalibrated. The first review round is then
larger (2x the review and audit budgets). With enough seed GT it runs the measured few-shot bake-off. Label and
review job results, `/infer` and concept status include `selection` (null before the first selection), and
concept status also includes `selection_mode` (`"zero_shot"`, `"few_shot"` or null) and `spec_selection_mode`
(the spec setting: auto / zero_shot / few_shot). Example `selection`:

```json
{"mode":"zero_shot","requested_mode":"auto","pipeline":"vlm:qwen3vl-8b","calibrated":false,
 "reason":"seed GT: 0 videos, 0 positive / 0 negative windows (below the few-shot minimum ...); no prior from other concepts or the registry: ... Quality on this concept is unmeasured"}
```

This describes the **initial** choice. The top-level `pipeline` of a result is the current pipeline, which can
change after review and reranking. A zero-shot selection is not an accuracy result. The labeling agent shows the
rationale and explains the larger first review sample. If a concept that started zero-shot (mode auto) later
gets enough seed GT, the next label job upgrades it to the few-shot bake-off (`selection_mode` becomes
`"few_shot"`). `/infer` makes the same initial choice under the GPU lock when there is no current pipeline. It is
inference only, with no review round.

| Method and path | Body / query | Returns |
|---|---|---|
| `GET /health` | | `{"ok", "concepts": [..], "busy": job_id or null}` |
| `GET /concepts` | | `[{"name", "label_type", "positive_label", "labels", "definition", "window_s", "fps"}]` |
| `GET /concepts/{c}/status` | | `{"pipeline": {"id", "models", "label_type"}, "selection": initial choice or null, "selection_mode": "zero_shot" / "few_shot" / null, "spec_selection_mode": "auto" / "zero_shot" / "few_shot", "loop": {"round", "status", "label_run", "pending", "videos"}, "ranking": latest rerank summary or null, "memory": stats or null, "videos": {split: n}}` |
| `GET /concepts/{c}/progress` | | counts for a progress view (read-only): `{"concept", "positive_label", "label_type", "videos": {"total", "by_status": {discovered / screened_in / screened_out / downloaded / ...: n}, "by_origin": {sourced / gt / local: n}, "by_split": {seed / pool / test: n}}, "labelled_videos", "label_runs_total", "label_runs": [newest first, at most 20: {"run_id", "status", "started_at", "finished_at", "videos", "windows", "positive_windows", "review_pending", "review_answered", "by_qc": {auto_pos / auto_neg / review / reviewed / deferred / known: n}}]}` |
| `POST /estimate` | `{"concept", "videos": [{"video_id", "duration_s"}]}` | `{"videos", "to_download", "already_downloaded", "minutes", "est_gb", "cap_gb", "day_used_gb", "day_cap_gb", "day_left_gb", "run_fits", "day_fits", "fits", "blocked_by": ["run_cap" / "day_cap"], "unknown_duration": [ids], "skipped": [ids]}` |
| `POST /jobs/ingest` | `{"concept", "rows": [scraper CSV rows], "approve_gb": float or null}` | job. Result: `{"registered", "downloaded": [ids], "already": [ids], "failed": [{"video_id", "error"}], "skipped": [ids], "no_duration": [ids], "halt": null or reason, "splits": {...}, "video_ids": [ingested ids now on disk], "gt": [ids], "leaked": [{"video_id", "channel", "reason"}]}` |
| `POST /jobs/label` | `{"concept", "video_ids": [..] or null, "simulate_review": false}` | job. Result: the `run_loop` result (`status`: done / waiting_for_review / stopped / failed, `round`, `label_run`, ...) plus `"review": {"pending", "answered", "by_reason"}` and `"pipeline"` |
| `GET /runs/{run_id}/review` | `?concept=&limit=50` (max 5000) | `{"run_id", "pending", "answered", "csv", "labelstudio", "windows": [{"task_id", "video_id", "t0", "t1", "score", "model_label", "reason", "verdict", "answered", "video_path"}]}` |
| `GET /runs/{run_id}/review` (box / mask concept) | same | `{"run_id", "boxes": true, "classes", "pending", "answered", "total", "windows": [{"task_id", "video_id", "t0", "t1", "score", "model_label": "", "reason", "boxes_pending", "answered", "video_path"}], "keyframes": {video_id: [{"frame", "t", "W", "H", "boxes": [{"label", "box", "score"}]}]}}`: the unanswered boxes of the box review file (`pending`/`answered` count boxes) |
| `GET /runs/{run_id}/review.csv` | `?concept=` | the review CSV (`qc.reviewfile` columns) as a download |
| `POST /jobs/review` | `{"concept", "run_id", "verdicts": {task_id: label} or null, "csv_text": str or null, "reviewer": str, "accept_partial": false}` | job: imports the verdicts, then resumes the loop (review -> feedback -> rerank -> report). Result: the `run_loop` result plus `"rerank": {"current_before", "current_after", "switched", "reasons"}`. Box / mask concepts send `"box_lines"` instead of verdicts / csv_text: `boxes.review` lines (`video_id`, `frame`, `t`, `label`, `pred_box`, `verdict` accept / reject / correct / missed, `box` for correct and missed, `frame_complete`) |
| `GET /runs/{run_id}/labels` | `?concept=` | `{"run_id", "pipeline", "positive_label", "videos": [{"video_id", "url", "title", "positive", "max_confidence", "positive_seconds", "pending_review", "segments": [{"t0", "t1", "label", "confidence", "source": "auto" or "review"}]}]}` |
| `GET /jobs/{id}`, `GET /jobs` | | `{"job_id", "kind", "concept", "status": queued / running / done / failed / interrupted, "created", "started", "finished", "result", "error"}` |
| `POST /infer` | `{"video_url", "task", "concept", "window_s", "fps", ...}` | synchronous one-video labelling with the current pipeline, no QC/review: `{"labels": [{"t0", "t1", "label", "confidence"}], "video_id", "pipeline", "run_id"}`. |

Verdicts follow `qc.reviewfile`: the positive label or `yes`, `background` or `no`, `unsure`, or any label of the
concept. A verdict for an unknown `task_id` is a 400 and nothing is imported. A background window that shows a
look-alike the concept does not list yet can be named: `other:<snake_case_name>` (e.g. `other:towel_hanging`;
case, spaces and hyphens are normalised). It is stored as `background` (GT, scoring, thresholds and `/labels` see
background) with the name kept on the review row; feedback writes a prompt note when the name dominates the false
positives and lists it under `proposed_hard_negatives` in the feedback report for a human to add to the concept
YAML. A name that is already a look-alike of the concept is stored as that label; `other:<positive label>`,
`other:unsure` and names that are not snake_case are a 400. Inline verdicts, `csv_text` and the review CSV
accept the same values.

## Label semantics (`/runs/{id}/labels`)

A window's final label is the consolidated human verdict when it was reviewed (`source: review`, confidence 1.0),
else the QC decision: `auto_pos` -> positive, `auto_neg` -> background (`source: auto`, confidence = calibrated
score). Windows still waiting for review count in `pending_review` and are left out of the segments. Adjacent
windows with the same label merge into one segment. `positive` = at least one positive segment.

## Network and GPU rules the service enforces

* Downloads only through `POST /jobs/ingest` (and one video per `/infer`), via `NetBudget`: whole 360p video-only
  files, `network.max_workers` workers at `network.rate_limit`, run cap `network.max_gb_per_run` unless the job
  carries `approve_gb`, daily cap `network.max_gb_per_day`. On the service `approve_gb` raises the run cap only:
  the daily cap is fixed (unlike the CLI's `--approve-gb`, which lifts both). The labeling agent always shows
  `/estimate` and asks before it submits an ingest job; when `blocked_by` holds `day_cap`, no approval helps
  until the 24-hour window frees `day_left_gb`.
* One download run per data dir at a time, across processes: CLI `autolabel fetch`, an ingest job and the
  `/infer` download all take `data/.net.lock`. An ingest job that finds it held fails at once with
  `error_status` 503 and "another download is running" (its rows are registered; submit it again later);
  `/infer` answers 503.
* Model containers run on GPU1 only. A STOP file (`autolabel stop`) stops the running job between steps and kills
  running downloads.

## Implementation notes (engine side: `autolabel/bridge.py`, `autolabel/service/`)

Everything above holds; these points pin down what the table leaves open. Extra keys may appear in any response.

* Start: `python -m autolabel.service --host 0.0.0.0 --port 9001` (or `autolabel serve`). With `AUTOLABEL_TOKEN`
  set, a missing or wrong bearer token is a 401.
* `/health` also returns `"queued"` (jobs waiting). Request bodies that fail validation are a 400 (not 422).
* `/estimate`: `videos`, `to_download` and `already_downloaded` are counts; an optional `approve_gb` shows the
  run cap that ingest would use (`cap_gb`); `day_cap_gb` never moves. `run_fits` = `est_gb` within the run cap,
  `day_fits` = `day_used_gb + est_gb` within the daily cap, `fits` = both; `blocked_by` names the cap(s) that do
  not fit. Durations use the download's own lookup: the stored duration, else the row's `duration_s`, else the
  media info.json. A video with no duration anywhere counts in `to_download` and is listed in
  `unknown_duration` but adds nothing to `est_gb`; ingest cannot budget it, so it is not downloaded (ingest lists
  it under `no_duration`): send its `duration_s`. Rows (scraper rows are accepted as `videos`) whose
  `review_status` is not approved are listed in `skipped`. Nothing is written (no run, no ledger row).
* Approved rows (ingest and estimate): `review_status` is compared case-insensitively after stripping spaces;
  blank or missing counts as approved. A row without `video_id` takes the id from its YouTube `url`.
* `/jobs/ingest` result: `video_ids` are the batch's videos on disk **in the pool split**, i.e. exactly what
  `/jobs/label` accepts; batch videos that are seed/test GT are listed under `gt` and are never labelled. Pool
  videos whose channel also has test GT (`splits.leaked_channels`) are left out of `video_ids` and listed under
  `leaked` (`{"video_id", "channel", "reason"}`): labelling them would leak the test split into training. Also
  `reason` (why it halted), `fetch_run`, `gb`, `no_duration`. A video is never moved back from downloaded / GT, and a known
  channel id or file path is never overwritten.
* `/jobs/label`: 400 at submission (nothing is saved in the round) unless every id is in the pool split (or a
  downloaded sourced video without a split yet), has its file on disk and is not a test-channel leak; `detail`
  lists each bad id as `<id>: <why>` (its split / status). 409 at submission when the open round already labelled
  other videos (it names the waiting run).
  A round's batch is kept: re-submitting with the same `video_ids` or with `null` resumes it (no re-labelling).
  The job is `done` whenever the loop returned; the loop's own outcome is `result.status` (a failed step gives
  `result.status: failed` with `failed_step` / `error`). `pipeline` is the current pipeline id (a string, also in
  `/infer` and `/runs/{id}/labels`); `review` also has `by_status`; the result carries `videos` (the batch).
* 409 `detail` texts name the blocking run as `run <run_id>` (the labeling agent parses that, else reads
  `loop.label_run` from `/concepts/{c}/status`). A round that is `done` never blocks: the next label job opens a
  fresh round. `loop.videos` in the status is the round's batch (null = the whole pool) and `loop.status` its
  state, so after a detour the agent relabels only ids that are not in `loop.videos`.
* A batch saved by the CLI (`autolabel run --videos`) that turns out not to be in the pool fails the prepare
  step, and while the round has no label run the batch is dropped from the round: a plain resume then labels
  the whole pool, or a new batch can be given. It never wedges the loop.
* `/runs/{id}/review`, `/review.csv`, `/labels`: `concept` may be omitted (looked up from the run). `windows`
  are the routed windows, unanswered first, each with `answered`; `total` = all routed windows; `csv` /
  `labelstudio` are null until those files exist. `review.csv` holds the unanswered windows only.
* `/jobs/review`: validated at submission (400 for any unknown task id or bad verdict, nothing imported; 404 for
  an unknown run; 409 when `run_id` is not the label run of the concept's open round). Exactly one of `verdicts` /
  `csv_text`, with at least one non-empty verdict. Exception: with `accept_partial: true` and at least one
  verdict already imported for the run, no new verdict is needed (`verdicts: {}`, an empty CSV, or neither): the
  loop continues with the answers so far (`imported: 0`, `review_file: null`). `task_id`s must be integers ("12"
  or "12.0"); "1.5", "inf", "nan" are a 400. The imported file is kept as
  `data/qc/<run>-review-<reviewer>-<time>.csv`. If the round is already
  done the verdicts are stored and `resumed` is false (no new round starts). Result extras: `imported`,
  `review_file`, `review`, `resumed`; `rerank` is null until the rerank step has run.
* `/runs/{id}/labels`: windows answered with a tie or only `unsure`, windows `deferred` by the review budget and
  unrouted windows count as `pending_review` too. Windows judged in an earlier round (`known`) take that review
  verdict. Segment confidence = mean of its windows (auto positive: calibrated score; auto background:
  1 - score; review: 1.0); `source` is `review` only when every window of the segment was answered by a human,
  else `auto`, and `reviewed` counts the answered windows. `max_confidence` = highest
  P(positive) over decided windows (score for auto, 1/0 for reviewed), null when none is decided. Box concepts
  (bbox_track / mask) are a 400.
* Jobs: a job that was queued (not only running) when the service stopped is also marked `interrupted`. A failed
  job has `error` and `error_status` (the HTTP code a synchronous call would have given). Jobs list newest first.
  Results are stored JSON-safe (NaN / inf -> null, numpy -> numbers), so `GET /jobs/{id}` is always a 200. A
  response the server cannot encode is a 500 (`internal error: ...`), never a 400.
* `/infer`: a video in the seed or test split (frozen GT) is a 400 ("frozen GT video") and no prediction is
  stored for it. Optional `duration_s` (skips the info.json request) and `approve_gb` (run cap only). 409 when
  the concept has no
  current pipeline yet; 503 also when a CLI loop holds `data/.loop.lock`. The run is of kind `infer`, so QC,
  review, datasets and reports of label runs never see it; the video is registered as a sourced video (pool).
