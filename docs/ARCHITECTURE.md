# Architecture

This document explains how the concept data engine works and why it is built this way. The README has the
overview and the commands; [INTERFACES.md](INTERFACES.md) lists the public API of every module.

The engine labels with a library of pretrained models and does not train by default: selection uses seed GT
when available or pretrained priors when starting without GT. Reviewers' verdicts then re-rank the library (section 4.5) and feed the VLM prompts as
retrieved few-shot examples (section 4.6). Building datasets and training students (section 8) is optional.
Temporal concepts label 4 s windows; box and mask concepts label keyframes (section 10).

Three principles shape the design:

1. **One concept = one spec, with optional GT.** Everything concept-specific (prompts, vocabularies, QC
   policy, targets) is generated from the spec. Everything model-specific comes from the registry.
2. **Measure, do not assume.** The shaving trial found good defaults (Qwen3-VL at 4 fps, a SigLIP prefilter,
   a 12% review band). They are priors only. Every concept re-measures model choice, calibration, cascade
   thresholds and the QC band on its own GT and reviews.
3. **A shared machine.** GPU1 only, capped CPU, RAM headroom, one throttled 100 Mbps uplink, and a STOP file
   that every long loop honours.

## 1. Concept spec

`configs/concepts/<concept>.yaml`, validated by `autolabel.spec.ConceptSpec` (pydantic). `spec draft` asks the
local LLM for a first version; a human reviews it before it is used.

| Field | Meaning | Used by |
|---|---|---|
| `concept`, `version` | snake_case id; bump `version` when the meaning changes | every store key, dataset ids, reports |
| `description` | "a person actively shaving their face or neck" | text-screen prompt, prompt notes ("X is NOT <description>") |
| `question` | the yes/no question about one clip | first line of the VLM window prompt, SFT prompt |
| `label_type` | `temporal_segment`, `bbox_track`, `mask` (`caption` reserved, see section 10) | planner builder per label type; registry `label_types` |
| `window_s`, `fps` | 4 s windows, `fps >= 4` (validation error below 4); short events may use `window_s: 2` and `fps: 8`; `window_s x fps` must be a whole number of frames | window grid, cache dirs (`fps4/`, `w4_fps4/`), VLM sampling (the denser of the registry fps and the concept fps) |
| `positive_label` | the concept's label | metrics, QC conflicts, datasets |
| `hard_negatives` | look-alike label -> one-line description | VLM prompt ("These do NOT count"), activity vocabulary, GT classes, false-positive rate per class, QC activity conflicts, prompt notes |
| `attributes` | one attribute (e.g. `tool`) and its values | third field of the VLM answer |
| `prompts.positive` | photo captions | dual-encoder zero-shot scores (max over captions), storyboard screen |
| `prompts.negative` | look-alike captions | kept for analysis; trials: negative margins hurt, so scores do not use them |
| `detect` | open-vocabulary prompt, `focus`, `context` | crops stage: square crop around the focus plus touching context boxes |
| `boxes` | box classes -> detector queries, `det_fps` (>= 1), thresholds, `verifiers`, `segmenters`, `detectors`, `segment_min_score`, `review_max_per_class` (typed `spec.Boxes`, rules in `boxes.spec`) | box / mask concepts (section 10) |
| `keywords` | title words | keyword fallback of the text screen |
| `sources` | YouTube queries + limits, local dirs | discovery |
| `gt` | `split_by: channel`, `seed_videos`, `pool_videos`, `random_seed` | splits |
| `selection` | `mode` (auto / zero_shot / few_shot), `min_gt_videos`, `min_gt_pos_windows`, `min_gt_neg_windows`, `zero_shot_pipeline`, `zero_shot_review_factor`, `initial_review_pct`, `initial_audit_pct` | first pipeline choice (section 4.2), first zero-shot review round |
| `budgets` | `human_review_pct`, `audit_pct`, `download_gb` | QC router budget and audit; `download_gb` is reported, the enforced cap is `runtime.yaml network.max_gb_per_run` |
| `qc` | `initial_band`, `target_silver_precision`, `review_on_activity_conflict` | router band before feedback, feedback target |
| `target` | `metric` (ap), `floor`, `promote_margin` | bake-off selection and floor, promotion gate |

Generated from the spec, never hand-written per model:

* **VLM window prompt** (`ConceptSpec.vlm_prompt(notes)`): question, look-alikes that do not count, the feedback
  loop's prompt notes, and the answer format `<yes|no>; <activity>; <attribute>` with both vocabularies.
  `parse_vlm_answer` (and the VLM adapter's equivalent) reads that format back.
* **Text-screen prompt** (`text_screen_prompt(meta)`): title, channel, duration, tags, description and a
  transcript excerpt, then "does this video contain on-camera footage of <description>?".
* **Label vocabulary** (`labels`): positive, look-alikes, `background`, `unsure`. GT, review verdicts and the
  Label Studio config are validated against it.
* **Training config**: label vocabulary, window geometry, SFT prompt and answers.

## 2. Windows, segments and GT

* Window `i` covers `[i * window_s, (i + 1) * window_s)`. Its clip is `{i:05d}.mp4` in `ctx.clips_dir(vid)`;
  its frames are frames `[16i, 16i + 16)` (4 fps x 4 s; in general `window_s x fps` per window) of the JPEGs in
  `ctx.frames_dir(vid)`. The number of
  windows of a video is `n_frames // (fps * window_s)`: a trailing partial window is dropped.
* Every label is a **segment** `(video, t0, t1, label)`. `schema.segments_to_window_labels` rasterises segments:
  a window takes the label covering at least half of it, else the default (`background`).
* **Coverage** records what a human actually looked at (`gt_coverage`). A window outside coverage has GT `None`
  ("no human looked"), which is different from `background` ("a human looked, nothing there"). Metrics and
  datasets skip `None` and `unsure`.
* **Sources**: `gt` (annotated videos, imported) and `review` (QC verdicts, written by the feedback loop).
  `store.gt_window_labels(..., sources=("gt", "review"))` lets review labels override GT where they overlap.

### GT interchange (`autolabel/gt.py`)

GT enters and leaves the store only through one JSONL format, so every external source (the trial's contact
sheets, the labelling team's tool, Label Studio, other projects) converts once and the store keeps one validator.

```json
{"kind": "video", "video_id": "7nYGwpofDVo", "duration": 148.0, "channel_id": "UC...", "title": "...", "annotator": "a"}
{"kind": "segment", "video_id": "7nYGwpofDVo", "t0": 76.0, "t1": 92.0, "label": "shaving_face"}
```

* A `video` line declares `[0, duration)` fully annotated. Optional `coverage: [[t0, t1], ...]` narrows that
  (export writes it for partially covered videos, e.g. reviews); `source`, `uri`, `meta` pass through to `videos`.
* Validation happens before any write and reports every problem with `file:line`: unknown keys (a typo such as
  `chanel_id` would silently break channel-grouped splits), labels outside the vocabulary, segments past the
  duration, segments without a `video` line, duplicate videos, bad JSON.
* Import is idempotent per `(video, source)`: a video that already has GT of that source is skipped unless
  `replace=True`, which clears only that source's segments and coverage. Video rows get only the fields given.
  A new concept member gets origin `gt`, status `downloaded` when its media file exists locally.
* Export writes the store back out; importing an export into an empty store reproduces it exactly, and exporting
  again gives the same file.
* `gt_stats` counts videos, channels, windows per label (frames when extracted, else `duration // window_s`),
  positive and annotated minutes.

## 3. Model contract and registry

Every model speaks one contract (`autolabel/models/contract.py`):

```
POST /infer     InferRequest(task, video_id, frames_dir, clips_dir, fps, windows, window_ids, images, texts, params)
                -> InferResponse(model_id, version, task, results: [WindowResult(t0, t1, score, label, attributes, text)],
                                 artifacts, timing_s, n_items)
GET  /health    {"ok": true, "model_id", "version"}
GET  /manifest  capabilities, inputs, GPU memory
```

Tasks: `embed_windows`, `zero_shot_windows`, `zero_shot_images`, `detect_boxes`, `segment_boxes`, `classify_windows`,
`text_yesno`, `chat_json`. Media travel as absolute paths under `/data`, which every container mounts, so no frame is ever
sent over HTTP.

**Registry** (`configs/registry.yaml` + `data/registry.local.yaml`): one entry per model with `kind`, `adapter`,
`version`, `tasks`, `roles` (`prefilter`, `classifier`, `crops`, `features`, `screen`, `llm`), `label_types`,
`gpu_mem_gb`, `endpoint`, `docker_service`, `params`, and `concept` for concept-specific models. The orchestrator
knows models only through the registry. `find(task, role, label_type, concept)` filters it; a concept-specific
entry (a student) is visible only to its own concept. `add_overlay` writes promoted students to the data dir's
overlay, never to `configs/`.

**Kinds and clients** (`ctx.client(model_id).infer(...)` for all of them):

| kind | Runs where | Client | Examples |
|---|---|---|---|
| `http` | `autolabel.models.server` container: one generic FastAPI app per registry id, adapter loaded before `/health` answers, `/infer` serialised by a lock | `HttpClient` (or in-process with `AUTOLABEL_INPROCESS=1` for debugging) | SigLIP, CLIP, Grounding-DINO base, mm-grounding-dino large, OWLv2 large / base, SAM3 (box-prompted masks and concept detections) |
| `openai_vlm` | vLLM container (OpenAI API) | `LocalClient` + `VLMAdapter`: builds the multimodal message, sends `fps=4` (`mm_processor_kwargs`), score = p(yes) from the first answer token's top-10 logprobs | Qwen3-VL-8B, InternVL3.5-8B, Qwen2.5-VL-7B |
| `inprocess` | orchestrator process | `LocalClient` + adapter | promoted students (a linear head over cached embeddings) |

**ModelManager** (`autolabel models up/down/status`) plans GPU1 memory from `gpu_mem_gb` + `gpu_reserve_mb`
against nvidia-smi, stops only this compose project's unrequested services (largest first) when short, starts
small servers before each vLLM container alone (vLLM profiles free memory at start-up), and always passes
`--profile '*'` so `down` cannot miss profile services. The default labelling set (qwen3vl, siglip, gdino) fits
on the 46 GB L40 together; the 33 GB VLMs need qwen3vl stopped.

## 4. Orchestrator

A **pipeline** (`orchestrator/pipeline.py`) is an ordered list of stages, JSON-serialisable and stored with
every run:

| Role | Job |
|---|---|
| `prefilter` | cheap scorer on every window; only windows with score >= `params.thr` reach the classifier |
| `crops` | detector that yields a crop box per window; the classifier sees crop clips |
| `classifier` | final per-window score + activity label + attributes |

plus `calibration` (Platt `{a, b, x, eps}`: `p = sigmoid(a * z + b)`, z = logit(score) or the raw score). Box and
mask pipelines use the roles `detector`, `segmenter` and `verifier` instead and carry `{"score_thr"}` as their
calibration; they have no classifier stage, so code that needs the deciding model uses `Pipeline.main_stage`.

### 4.1 Planner: candidate enumeration

`planner.enumerate_candidates` generates every pipeline shape the registry supports for the concept's
`label_type`, so a new model or a promoted student becomes a candidate without code changes:

| Candidate id | Pipeline |
|---|---|
| `zs:<m>` | zero-shot dual encoder as the classifier (the spec's positive captions) |
| `vlm:<v>` | VLM on every whole-frame window clip |
| `cascade:<p>><v>@r0.95` | prefilter (zero-shot or student) keeping 95% of GT-positive windows, VLM on the rest |
| `crops:<d>><v>` | detector crop clips (spec `detect` focus + context) classified by the VLM |
| `student:<s>` | promoted student head as the classifier |

Builders are registered per label type (`CANDIDATE_BUILDERS`, `register_candidate_builder`); importing the planner
registers the box / mask builders (`box:<det>`, `box:<det>+seg:<sam>`, `box:<det>+verify:<vlm>`, section 10).
`prior_rank` orders candidates by the best known score for `spec.target.metric` (feedback_ranked > feedback >
bake-off; unknown last). Frozen-test benchmark scores are excluded. `llm_shortlist` (planner `llm`) lets the local LLM narrow the list to `max_n`; it can
never invent a pipeline and always keeps a cheap zero-shot baseline.

### 4.2 Bake-off: measurement, calibration, tie-break by cost

`bakeoff.run_bakeoff` first resolves the selection mode (`spec.selection.mode`, or `mode=` / `bakeoff --mode`)
in `orchestrator.selection`:

* `auto` (default for new concepts): `few_shot` when the seed split has at least `min_gt_videos` (3) GT videos,
  `min_gt_pos_windows` (30) positive and `min_gt_neg_windows` (30) negative windows; box / mask concepts count GT
  frames with boxes (mask: only frames whose every box has a mask) and need no negatives. Only seed-split GT of
  source `gt` counts, from the store, without media. Otherwise `zero_shot`.
* `zero_shot` (`zero_shot_choice`, no GT read, no model run): `selection.zero_shot_pipeline` if the spec names one;
  else the preferred shape first: one VLM classifier (`vlm:<v>`) for window concepts; for box / mask concepts the
  detector alone (`bbox_track`) or detector + segmenter (`mask`). A box concept with 2+ box classes and a VLM in
  `boxes.verifiers` prefers detector + VLM verifier (`box:<det>+verify:<vlm>`; mask: `box:<det>+verify:<vlm>+seg:<sam>`):
  detectors alone confuse the classes (dispenser test: mm-Grounding-DINO 87-88% type confusion, Grounding-DINO +
  Qwen3-VL verify AP 0.92 / 0.85); the reason is in the report (`shape_reason`). Other VLM verifiers, cascades (their
  prefilter threshold is fitted on GT), students and pre-calibrated pipelines are not usable. Dual-encoder `zs:` candidates rank last:
  their raw scores are logits, which uncalibrated do not fit the QC band. Within the shape the best prior wins:
  per OTHER concept its most trusted score (feedback_ranked > feedback > bakeoff), averaged across concepts, else a
  registry `metrics.selection_prior` with `source: published|seed|feedback` and a matching label type. This
  concept's own scores and every frozen-test benchmark row are ignored. Priors within 0.005 of the best go to the
  smaller GPU footprint. Without priors: the configured LLM VLM (`llm.model`, qwen3vl-8b) or `mmgdino-large`, then
  fewer and smaller models. Planner `llm` lets `planner.llm_shortlist` narrow the candidates first.
* `few_shot`: the measured bake-off below. Without seed GT it fails, and the error points to `zero_shot`.

A zero-shot choice is recorded like a bake-off: a store run of kind `bakeoff` (params `mode: zero_shot`),
`reports/zeroshot-<run>.json` + `.md` (candidates, shape tier, priors, rule, QC settings), state
`current_pipeline` (calibration None), `selection` (mode, reason, `calibrated: false`), `selection_mode` and
`bakeoff_report`, and a `bakeoff` event. No `model_scores` are written. QC then uses `qc.initial_band`, and
`qc.router.route` takes its shares from `selection.review_policy`: the first zero-shot round (selection_mode
zero_shot, pipeline without calibration or feedback thresholds) reviews `budgets.human_review_pct x
zero_shot_review_factor` (2) and audits `budgets.audit_pct x` the same factor, raised to `initial_review_pct` /
`initial_audit_pct` when set and capped at 100. After that round, feedback fits the band and rerank learns from
the verdicts (section 4.5).

Upgrade: in mode `auto`, once a concept that started zero-shot has enough seed GT, the loop's bakeoff step runs the
few-shot bake-off on the next round without `--force-bakeoff` (`selection.upgrade_due`). If that fails, the step
records why and the zero-shot pipeline keeps labelling. A few-shot selection sets `selection_mode: few_shot`.

In few-shot mode, `bakeoff.run_bakeoff` runs every candidate on the **seed** GT videos (write=False) and:

1. **Order of work.** Non-VLM stages run over all windows first (zero-shot, detector, students, crop clips). Then,
   per VLM, the plain `vlm:<m>` candidate fills that VLM's cache on all windows, crops candidates add the crop
   variant, and cascades only re-read the cache. Each VLM container comes up once.
2. **Cascade thresholds**: `thr = np.quantile(prefilter scores of GT-positive windows, 1 - recall)`.
3. **Platt calibration** per candidate, fitted on the candidate's raw classifier scores against GT
   (`eval.metrics.fit_platt`). Prefilter-stopped windows enter the fit as `min(raw) - 1` and always score 0.0.
4. **Metrics** on calibrated scores: window AUC / AP / F1 (unsure and uncovered windows excluded), false-positive
   rate per look-alike class, event-level segment F1 (IoU matching), and the **measured cost** (GPU seconds per
   window, share of windows reaching a VLM).
5. **Selection**: the best `spec.target.metric`; among candidates within `tie_eps` (0.005) of it, the one with
   the lowest measured seconds per window. The winner becomes state `current_pipeline`; a warning is logged when
   it misses `spec.target.floor`. Model and pipeline scores go to `model_scores` (source `bakeoff`).

Calibration and thresholds are fitted on the videos they are scored on, so bake-off numbers are in-sample. The
honest comparison is `eval.benchmark` on the frozen test split (section 8).

The bake-off makes the first choice only: once a current pipeline exists the loop skips it (the ranker decides
from reviews) unless `run --force-bakeoff` or the step is listed, or a zero-shot start is due its upgrade. For `bbox_track` / `mask` concepts
`run_bakeoff` dispatches to `run_box_bakeoff`: `boxes.rank.evaluate_candidates` on the seed videos' box GT, best
AP50 (mask AP50), ties within `tie_eps` to the lowest GPU seconds per frame, same report files and state.

### 4.3 Executor: stage-major runs with a cache

`Executor.run(pipeline, vids, kind, write)` runs one stage over all videos before the next stage, because GPU1
cannot hold every model at once: a cascade starts each container once per run instead of swapping per video.

* **Cache key** per stage: `sha1({model, version, task, params, fps, window_s, clips variant})[:16]`; outputs live
  in `data/cache/stages/<key>/<video>.json`. The generated prompt (including feedback notes) is part of `params`,
  so a prompt change invalidates exactly the outputs it affects. Orchestration-only params (`thr`, `recall`) are
  not in the key: re-tuning a threshold recomputes nothing. Failed windows (`ERR ...` answers) are returned but
  never cached, so they are retried.
* **Crops fallback**: the detector yields a square box per window; crop clips are cut in a CPU pool. A window
  without a box (no face) or with a failed crop is classified on its whole-frame clip
  (`fallback_clips_dir`), so crops can only add information.
* **Per-window prompts** (section 4.6): a VLM classifier may get the base prompt plus retrieved review examples.
  The examples are not in the stage key; each cached window records the hash of the prompt it was answered with
  and is re-asked only when that changes.
* **Rows**: `{video_id, t0, t1, window_id, score, raw_score, label, attributes, stage_scores}`. The final score
  is the calibrated classifier score, 0.0 for prefilter-stopped windows. A window whose model call failed keeps
  score None in label runs (QC sends it to a human first) and counts as 0.5 (maximally uncertain) in evaluations.
  A `label` run writes the rows to `predictions`.

### 4.4 Agent: the resumable loop

`orchestrator/agent.py` runs the loop as a fixed sequence: `[discover -> screen -> fetch] -> splits -> prepare ->
bakeoff -> label -> qc_route -> qc_export -> review -> feedback -> rerank -> [dataset -> train -> benchmark ->
promote] -> report`. The bracketed training steps run only with `run --training` / `run_loop(training=True)` or
`runtime.yaml loop.training: true`; a round keeps its choice when resumed (`round_steps(training)`, shown by
`autolabel status`). For box concepts the label, qc_export, review and feedback steps use `autolabel.boxes`
(BoxExecutor label run, box review JSONL, wait for box verdicts, verdict summary). Judgement lives inside the steps, so the loop is deterministic and auditable (one `loop_step` event per
step). Progress is saved in state `loop` after each step: a crash, a STOP or a review that takes days costs
nothing, and the next `run` continues from the first unfinished step. Explicitly re-run steps mark the later steps
they invalidate as stale. One loop per concept at a time (flock); RAM is checked before heavy steps; this
project's containers are stopped whenever the loop exits.

### 4.5 Ranker: re-ranking the library on review feedback (`orchestrator/ranker.py`)

After the feedback step, `rerank(ctx, run_id)`:

1. Takes the consolidated reviewed windows of the round (majority over reviewers, test split dropped,
   inverse-sampling weight from the QC route) plus earlier rounds in the decay horizon.
2. Shadow-scores the current pipeline and every candidate (the last bake-off's fitted pipelines plus the planner's
   enumeration) on exactly those windows. Stage outputs are cached, so known pipelines cost nothing; new work is
   capped by `ranking.max_new_windows` and `ranking.max_gpu_s`, cheapest candidates first.
3. Computes `spec.target.metric` per pipeline with weight = inverse-sampling weight x decay, decay =
   `0.5 ** (rounds_ago / half_life_rounds) x 0.5 ** (days_ago / half_life_days)`; written to `model_scores`
   (source `feedback_ranked`, the planner's most trusted prior).
4. Switches `current_pipeline` only to the top eligible candidate (enough decayed support, positives, negatives)
   whose paired gain over the current one on common windows is >= `ranking.margin` with a video-bootstrap lower
   bound > 0; Platt is refitted on the reviewed windows when each class has `calib_min_per_class`.
   After a zero-shot start (calibration None) this is how calibration first arrives. A switch that would leave
   dual-encoder logits uncalibrated (too few reviews per class) is refused. A kept uncalibrated pipeline stays
   uncalibrated, because its feedback QC thresholds are fitted on its raw scores.

Every decision goes to state `ranking_history`, the `rerank` event and `reports/rerank-<run>.json`
(`autolabel ranking` prints it). `SHADOW_SCORERS[label_type]` holds the scorer: for box concepts
`shadow_score_boxes` runs the BoxExecutor on the reviewed keyframes and `rerank_boxes` ranks by AP50 on the box
verdicts (`boxes.review.verdict_scores`), with the same switch rule. Concept students are excluded by default
(their scores on reviewed pool windows can be in-sample).

### 4.6 Retrieval memory: few-shot prompts from reviews (`autolabel/memory/`)

Reviewed windows are stored in `data/memory.sqlite` (consolidated verdict, the model's answer, reviewers, time,
mean SigLIP embedding). For each window a VLM classifier labels, `FewShot` retrieves the `k` most similar items
from other, non-test videos (balanced across verdicts, confusable negatives first, `min_sim` floor) and
`build_prompt` adds them as lines like "A similar clip was reviewed: model answered yes/shaving_face,
reviewer said beard_trimmer (...); correct answer: no; beard_trimmer." The registry's `params.context` (max model length, tokens per clip and
image, image limit) is the budget: the least similar examples are dropped first until the prompt fits.
Configuration: `runtime.yaml memory:` (`enabled`, `k`, `max_example_images`, `emb_model`, `min_sim`, `sync`);
`AUTOLABEL_MEMORY=0` or `--no-memory` turns it off. The feedback step syncs the memory from cached embeddings
(no container start); the label step's sync embeds what is still missing. `autolabel memory show VIDEO WINDOW`
prints the exact prompt one window would get.

## 5. Label store

SQLite (`data/store.sqlite`, WAL), one schema for every label with lineage:

| Table | Holds |
|---|---|
| `videos` | one row per source video, any concept: source, uri, title, channel_id, duration, local path, meta |
| `concept_videos` | concept membership: origin `gt` or `sourced` (YouTube, local and GCS imports are all `sourced`; provenance is `videos.source` and `info.via`), status (`discovered` -> screened -> `downloaded` -> `labelled`), info |
| `gt_segments` | human labels: (concept, video, t0, t1, label, annotator, source `gt`/`review`) |
| `gt_coverage` | time ranges a human looked at (absence of a segment there = background) |
| `splits` | frozen seed / pool / test per video; changing an assignment needs `force=True` |
| `runs` | every bake-off, label and benchmark execution, with its pipeline JSON, params and stats |
| `predictions` | per-window score, label, attributes, per-stage scores, QC status and reason |
| `reviews` | verdicts per (prediction, reviewer); a reviewer's second verdict replaces the first |
| `thresholds` | QC band per (concept, pipeline), versioned: every recalibration is a new version with its evidence |
| `model_scores` | measured quality per (concept, model or pipeline, metric, source `bakeoff`/`feedback`/`benchmark`) |
| `concept_state` | key/value: `current_pipeline`, `champion`, `students`, `prompt_notes`, `loop`, `qc_route:<run>`, ... |
| `datasets` | frozen dataset versions: manifest path + sha256 + stats |
| `net_ledger` | bytes downloaded per run and video (the bandwidth budget reads it) |
| `events` | append-only audit log (imports, splits, routing, feedback, loop steps, promotions) |

## 6. QC routing policy (`qc/router.py`)

Each predicted window of a label run gets a status, in review-priority order:

| Status | Reason | Rule |
|---|---|---|
| review | `error` | no score (model failure) |
| review | `activity_conflict` | score >= 0.5 but the VLM named a look-alike, or score < 0.5 but it named the concept (`qc.review_on_activity_conflict`) |
| review | `uncertain` | `low < score < high`, closest to 0.5 first |
| deferred | same reason | needed review but the cap `ceil(budgets.human_review_pct% of N)` ran out; never silver, waits for a later round |
| auto_pos | - | `score >= high`: silver positive |
| auto_neg | - | `score <= low`: silver background |
| review | `audit` | uniform random `budgets.audit_pct%` of each auto side (at least one per non-empty side), on top of the cap |

`(low, high)` is the latest `thresholds` version for the run's pipeline, else `spec.qc.initial_band` (0.1, 0.9).
The router stores its sampling design (population and reviewed counts per region: errors, conflicts, band, each
auto side) in state `qc_route:<run>`; the feedback loop needs it for inverse-probability weights. Route a run
once, before its reviews come back. Reviews come back through the review CSV (`qc/reviewfile.py`: one row per
window, clip path, allowed labels, yes/no shortcuts, `other:<name>` for a background window that is a named
look-alike, Excel-safe) or Label Studio (`qc/labelstudio.py`: video
timeline with each routed window pre-annotated). `qc/simulate.py` answers a review file from the pool's hidden GT
to test the loop end to end.

## 7. Feedback loop (`feedback/loop.py`)

Every verdict pays back five ways:

1. **GT**: verdicts become segments of source `review` (annotator = reviewer). Several reviewers on one window:
   majority, `unsure` abstains, ties dropped. Re-running is idempotent; a changed verdict replaces the
   reviewer's earlier GT for that window.
2. **QC band.** Reviewed windows are not a random sample, so each gets weight `w = 1 / sampling rate of its region`
   (band, auto_pos audit, auto_neg audit, from the route stats). With reviewed scores `s_i`, positive indicators
   `y_i` and weights `w_i`:

   ```
   precision(t) = sum_{s_i >= t} w_i y_i / sum_{s_i >= t} w_i
   NPV(t)       = sum_{s_i <= t} w_i (1 - y_i) / sum_{s_i <= t} w_i
   high = the smallest reviewed score t >= 0.5 with precision(t) >= target and support sum w_i >= min_support
   low  = the largest  reviewed score t <= 0.5 with NPV(t)       >= target and support sum w_i >= min_support
   ```

   `target = spec.qc.target_silver_precision` (0.95), `min_support = 5`. When no candidate qualifies, the old
   value stays. A change is a new `thresholds` version with its evidence. The band widens when the auto sides are
   too noisy and narrows when they are clean, so the human budget follows where the model is wrong.
3. **Silver quality**: precision of `auto_pos` and NPV of `auto_neg` measured on the random audit, with a 95%
   Wilson interval. This is the number that says whether silver is safe to train on.
4. **Model re-ranking**: every pipeline stage and the pipeline itself are scored (AP against the verdicts, same
   weights) into `model_scores` (source `feedback`); the planner's prior prefers feedback scores over bake-off
   scores in the next round.
5. **Prompt notes**: when one look-alike dominates the reviewed false positives (count >= 3 and share >= 20%), a
   line "Important: <look-alike> is NOT <description> - answer no." is added to state `prompt_notes`. It changes
   the generated VLM prompt and therefore the stage cache key, so the next label run asks the improved question.
   Look-alikes are the spec's `hard_negatives` and the ones reviewers name with an `other:<name>` verdict (stored
   as background, name in `reviews.lookalike`; the note uses the name in words). Every reviewer-named look-alike
   is listed in the report's `proposed_hard_negatives` (count, false positives, example windows) for a human to
   add to the concept YAML; configs are never edited automatically.

A summary goes to `data/reports/feedback-<run>.json` and the event log. The pipeline switch itself is the ranker's
job (section 4.5), and the retrieval memory is synced at the end (section 4.6).

## 8. Datasets, training and promotion (optional)

These steps run only when training is enabled (section 4.4); the default engine labels with the library.

**Splits** (`datasets/splits.py`): grouped by channel (in the trials, splitting by video leaked the same person
and bathroom into train and test). A re-run only places new videos: a new GT video joins its channel's split;
after the freeze an unseen channel goes to test unless the channel already feeds training. Sourced videos are
always pool. `force=True` re-splits from scratch.

**Dataset build** (`datasets/build.py`): one frozen version per build, `data/datasets/<concept>/v<N>/manifest.json`:

| Part | Content | Weight |
|---|---|---|
| train | seed GT windows | 1 |
| train | pool windows a human reviewed (source `review`) | 1 |
| train | pool windows auto-accepted by QC (silver), from the chosen label runs | `silver_weight` (0.5) |
| test | frozen GT test split; never receives auto-labels | - |

`unsure` and uncovered windows are dropped. Train videos whose channel is also in test are dropped (a sourced
video that arrived after the freeze). The manifest records lineage (label runs + pipelines, QC thresholds,
prompt notes, model versions) and a sha256 over its items, so every trained model traces back to its windows.

**Training** (`training/`): `generate_config` writes `train_config.yaml` (manifest + sha256, vocabulary, window
geometry) and framework-ready files (`sft.jsonl` in the VLM answer format, `train_windows.csv`,
`test_windows.csv`). Both trainers read the same files:

* `student`: a logistic head on mean-pooled per-frame embeddings of a feature model (SigLIP), reusing the
  embedding cache. Output: `model.yaml`, a registry entry served in-process by the student adapter.
* `temporal_head`: a small MLP ensemble on the same embeddings (optionally neighbour windows i-c..i+c), with a
  class-balanced loss, GT look-alike windows weighted up and early stopping on seed channels it does not train on
  (one member per seed fold). Same registry entry shape (adapter `student`, `params.head: temporal`), so the
  benchmark, cascades, crossfit (`crossfit_temporal` re-runs the recipe per fold) and the promotion gate apply.
* `external`: runs `runtime.yaml training.external.command` with `{config}`, `{manifest}`, `{out_dir}`
  substituted (shlex-split, no shell), on GPU1 only, killed by the STOP file. Empty command = dry run.

**Benchmark and promotion gate** (`eval/benchmark.py`): pipelines, the student and the student-prefiltered cascade
are compared on the **test** split, where nothing is fitted (a cascade threshold still comes from seed GT). A
student enters the registry overlay only if its metric beats the previously promoted student by
`spec.target.promote_margin`; if it also beats the champion pipeline by that margin, it becomes `champion`. A
promoted student is a candidate (classifier or cascade prefilter) in the next bake-off. `benchmark --fuse` adds
fused pipelines: the VLM's and the student's scores combined by a 2-input logistic fitted on seed GT with the
student's out-of-fold seed scores. The bake-off enumerates the same fused candidates for every promoted student
(`fuse:<s>+<vlm>` on every window, `fuse:<s>><vlm>@r0.95` as a cascade) and fits their weights the same way, so
it can adopt one as the labelling pipeline; the re-ranker keeps those weights (reviewed windows carry no student
score to refit them).

## 9. Budgets

| Budget | Default | Where |
|---|---|---|
| Download per run | 2 GB, refused before the download starts; `--approve-gb` raises it (logged) | `runtime.yaml network.max_gb_per_run`, `NetBudget.reserve` |
| Download per day | 5 GB across runs (ledger, last 24 h) | `network.max_gb_per_day` |
| Download rate | 2 workers x 500K, `--sleep-requests 2`; estimate 1.8 MB per minute of 360p | `network.*`, `sourcing.youtube` |
| Human review | 12% of a run's windows (cap), plus 5% audit of each auto side | `spec.budgets.human_review_pct`, `audit_pct` |
| GPU memory | registry `gpu_mem_gb` + 2 GB reserve on GPU1 | `ModelManager` |
| CPU / RAM | 8 workers, ffmpeg 2 threads; heavy steps need 32 GB available | `runtime.yaml resources`, `resources.py` |
| Time | none: every long loop checks the STOP file; the agent resumes where it stopped | `ctx.check_stop()` |

Screening keeps the download budget for videos that matter: metadata and subtitles (~0.5 MB), then storyboards
(~0.3 MB) only for text survivors, then the whole 360p file only for accepted videos. Thresholds are calibrated on
the concept's GT videos with local metadata (text: `min(0.5, P10 of positive GT videos)`; storyboard: P10).

## 10. Label types: boxes, masks and what is still reserved

`bbox_track` and `mask` are implemented in `autolabel/boxes/`; `caption` is reserved.

| Piece | `bbox_track` / `mask` (implemented) |
|---|---|
| Spec | `boxes:` block (`spec.Boxes`, built into `boxes.spec.BoxSpec`): classes -> detector queries, `det_fps` >= 1, `box_threshold`, `max_dets`, `iou`, `merge_iou`, `verifiers`, `segment_min_score`, `segmenters`, `detectors`, `review_max_per_class` |
| GT / reviews | box JSONL (`frame`, `box`, `track`, `mask`, `review` lines) in tables `box_gt`, `box_coverage`, `box_reviews`; verdicts `accept`, `reject`, `correct` (+ box), `missed`, `frame_complete` |
| Contract | `detect_boxes` (boxes, scores, query labels, optional RLE masks), `segment_boxes` (box-prompted masks); VLM verifier = `classify_windows` on box crops |
| Candidates | `box:<det>`, `box:<det>+seg:<sam>`, `box:<det>+verify:<vlm>` (bbox_track), `box:<det>+verify:<vlm>+seg:<sam>` (mask: masks only for verified boxes with score >= `segment_min_score`, else `verify_min_score`) from every registry model listing the label type (mm-grounding-dino large, OWLv2 large / base, Grounding-DINO base, SAM3) |
| Executor | `BoxExecutor`: keyframes every `round(fps / det_fps)` frames, same-class boxes from different queries merged, per-stage cache under `cache/boxes/` |
| Metrics | AP50, AP50:95, mean IoU, recall / precision at the best-F1 threshold, frame-level AP; mask AP50 for `mask` |
| Bake-off | `evaluate_candidates` on box GT, best AP50 (mask AP50), cheapest per frame among ties |
| Label run | one prediction row per window: best box score, boxes in `attributes.frames`, so QC routing and reports work unchanged |
| Review | `boxes.review.export_run`: one JSONL line per box of the windows routed to review, at most `review_max_per_class` (2; 0 = all) per class and keyframe after an NMS at `merge_iou`; `import_review` stores verdicts and turns confirmed boxes into review GT |
| Re-ranking | AP50 on reviewed boxes (`verdict_scores`): a match to a confirmed box is a TP, a match to a rejected box or any box on a complete frame is an FP, the rest is unknown |

`caption` would follow the same rule: the spec declares the type, the registry declares which models produce it,
a builder registered with `planner.register_candidate_builder` enumerates candidates, a `SHADOW_SCORERS` entry lets
the ranker score them on reviews, and the router spends the human budget where the measured uncertainty is
highest.
