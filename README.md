# Agentic Auto-Labelling for Video Datasets

Turn a one-line request such as *"find and label 50 videos of people shaving their face"* into a labelled video
dataset. A team of **LangGraph agents** plans YouTube searches, screens the results, asks a human to approve the list,
then hands the videos to a **concept data engine** that picks the best vision model for the concept, labels every
clip, auto-accepts what it is confident about and sends only the doubtful clips to human review. Reviewer answers
flow back into prompts, calibration and model ranking, and can distil a cheap student model.

```
                     main agent (supervisor)
                    /                       \
     yt_scraper agent                      labeling agent ──HTTP──> autolabel engine (GPU host)
     plan -> search -> screen ->           estimate -> approve download -> label -> review -> feedback
     thumbnail check -> human review       (human-in-the-loop gates, resumable checkpointed runs)
```

* **Agents** (`agents/`, `common/`): LangGraph graphs served by an Aegra/LangGraph server with Postgres checkpoints
  and a chat UI. Every decision a human must own (which videos, how much to download, doubtful labels) is a review
  gate (approve / edit / reject). See [agents/README.md](agents/README.md).
* **Engine** (`autolabel/`): concept spec in YAML, model library behind one HTTP contract (VLMs on vLLM, SigLIP,
  Grounding DINO, OWLv2, SAM3), bake-off and re-ranking, QC routing, feedback loop, students. Described below.
* **One-command pipeline** (`run_pipeline.py`): prompt to labelled clips without the chat UI.

Generic by design: a new concept is a YAML file (`configs/concepts/`), not new code.

## The concept data engine

> **Just want labelled clips from a prompt?** Edit `pipeline.yaml` (GPUs, model paths), then
> `python3 run_pipeline.py "find 40 videos of <action>: <what must be visible>. Not: <look-alikes>"`.
> It searches YouTube, screens, asks you to approve the list, downloads, labels every 8 s window with Reviso and cuts
> the clips. See [pipeline/README.md](pipeline/README.md). The rest of this file is the full engine.

autolabel builds labelled video datasets for one **concept** at a time. It finds videos, screens them before
downloading, auto-labels them with a library of pretrained models on one GPU (fixed 4 s windows for temporal
concepts, boxes or masks on keyframes for object concepts), sends the doubtful labels to humans and learns from
their verdicts without training anything:

* **Label-only by default.** The loop labels, routes, collects verdicts, feeds them back and re-ranks. Building
  dataset versions and training a student (dataset -> train -> benchmark -> promote) is optional
  (`run --training` or `runtime.yaml loop.training: true`).
* **Start with or without GT.** `selection.mode: auto` uses a seed-GT bake-off when support is sufficient,
  otherwise a pretrained pipeline with uncalibrated scores and a larger initial review sample.
* **Feedback-driven model re-ranking.** Selection makes the first model choice. After each review
  round the ranker shadow-scores the library on the reviewed windows (or boxes), weights recent rounds more, and
  switches the labelling pipeline only when another candidate is clearly better.
* **Retrieval memory.** Reviewed windows become few-shot examples: each VLM window prompt gets the most similar
  reviewed windows from other videos (SigLIP embedding), within the model's context budget.
* **Model types.** VLMs (Qwen3-VL, InternVL, Qwen2.5-VL), dual encoders (SigLIP, CLIP), open-vocabulary detectors
  (mm-grounding-dino large, OWLv2 large / base, Grounding-DINO base) and SAM3 masks, all behind one contract.

Concept #1 is **`shaving_face`** (a person actively shaving their face or neck, `temporal_segment`), described
entirely by `configs/concepts/shaving_face.yaml`. `razor_box` (`configs/concepts/razor_box.yaml`, `bbox_track`) is
the first box concept. A new concept is a new YAML file plus some GT (ground truth), not new code.

Words used throughout:

* **GT**: labels a human made. A fully annotated video has GT for every second; time without a segment is
  `background`. `unsure` windows are excluded from scoring and training.
* **Window**: window `i` of a video covers `[4i, 4i + 4)` seconds. Models score windows; labels are segments
  rasterised onto the window grid (a window takes the label covering at least half of it).
* **Silver**: an auto-label the QC router trusted without a human.
* **Splits**: `seed` (GT the engine may use), `pool` (unlabelled to the engine; humans only via QC), `test`
  (frozen GT, never trained on). Splits are by channel and never change silently.

## Architecture

```
                    configs/concepts/<concept>.yaml  (concept spec)
     labels + look-alikes, VLM question, prompts, queries, budgets, QC band, target metric
                 |                                                  |
                 v                                                  v
   sourcing: YouTube search (metadata),                   GT import: autolabel/gt.py
   local dir, GCS prefix                                  (GT JSONL -> label store)
                 |
                 v
   screening: LLM text screen -> storyboard SigLIP -> fetch whole 360p video (bandwidth budget)
                 |
                 v
   +------------------- orchestrator agent (deterministic, resumable loop) -------------------+
   |  planner                    bake-off on seed GT             executor                     |       model library
   |  candidates from    ---->   (first choice only):    ---->   prefilter -> crops ->        | <---> Docker on GPU1,
   |  the registry               measure, calibrate, keep the    classifier (VLM prompt +     |       one POST /infer
   |  (windows or boxes)         cheapest of the tied            memory examples); boxes:     |       contract
   |                             ranker: re-rank on reviews ---> detector -> SAM3 / verifier  |
   +----------------------------------------------+-------------------------------------------+
                                                  |
                                                  v
                label store (SQLite): videos, GT, runs, predictions, reviews, lineage
                                                  |
                                                  v
       human QC router: QC band, activity conflicts, review budget cap, random audit of silver
              |                                                                  ^
              v                                                                  | new QC band,
       review CSV / Label Studio --> labelling team --> verdicts                 | prompt notes,
                                                           |                     | model scores
                                                           v                     |
       feedback loop: verdicts -> GT (source 'review'), recalibrated band, prompt notes, memory sync
                                                  |
                                                  v
       ranker: shadow-score the library on reviewed windows / boxes, recency-weighted; switch when clearly better
                                                  |
                         (optional, --training)   v
       datasets (frozen channel splits, manifest + sha256) -> train -> benchmark on test -> promote
```

## Components

| Component | Module(s) | Job |
|---|---|---|
| Concept spec | `autolabel/spec.py`, `configs/concepts/*.yaml` | Validates a concept; generates the VLM and text-screen prompts and the label vocabulary |
| Windows + labels | `autolabel/schema.py` | Segment <-> window conversion, `background` / `unsure` |
| GT interchange | `autolabel/gt.py` | GT JSONL import (validated, idempotent), export, stats |
| Sourcing | `autolabel/sourcing/youtube.py`, `local.py`, `gcs.py` | Search YouTube, register local files, import from GCS |
| Screening | `autolabel/screening/text_screen.py`, `storyboard.py`, `funnel.py` | Decide what to download before any video byte moves |
| Media | `autolabel/media/video.py` | 4 fps frames, 4 s window clips, detector crops (ffmpeg, CPU-capped) |
| Model library | `configs/registry.yaml`, `autolabel/models/` (`contract`, `registry`, `client`, `server`, `manager`, `adapters/`), `docker/` | One contract for every model; containers on GPU1 |
| Orchestrator agent | `autolabel/orchestrator/agent.py` | Runs the whole loop step by step, resumable; label-only unless training is on |
| Planner | `autolabel/orchestrator/planner.py` | Candidate pipelines from the registry per label type (+ optional LLM shortlist) |
| Bake-off / selection | `autolabel/orchestrator/bakeoff.py`, `selection.py` | First choice: few-shot measures candidates on seed GT and calibrates; zero-shot picks from priors without GT |
| Ranker | `autolabel/orchestrator/ranker.py` | Re-ranks the library on recent review verdicts; switches the pipeline when clearly better |
| Executor | `autolabel/orchestrator/executor.py`, `pipeline.py` | Runs a pipeline stage by stage with a cache of every model output |
| Retrieval memory | `autolabel/memory/` | Reviewed windows as few-shot examples in VLM prompts, within context budgets |
| Boxes / masks | `autolabel/boxes/` | Box spec, box GT + verdict JSONL, box pipelines, BoxExecutor, AP50 / mask AP metrics, review files |
| Label store | `autolabel/store.py` | SQLite: every label, run and verdict with lineage |
| QC router | `autolabel/qc/router.py`, `reviewfile.py`, `labelstudio.py`, `simulate.py` | Silver vs human review; CSV / Label Studio round trip |
| Feedback loop | `autolabel/feedback/loop.py` | Verdicts -> GT, QC band, model scores, prompt notes |
| Datasets | `autolabel/datasets/splits.py`, `build.py` | Frozen channel splits; versioned manifests |
| Training | `autolabel/training/`, `autolabel/models/temporal_head.py` | Generated config; in-repo students (linear, temporal_head MLP); external framework adapter |
| Benchmark + promotion | `autolabel/eval/benchmark.py`, `metrics.py`, `thresholds.py` | Honest numbers on the held-out test split: AP, a threshold grid (precision / recall / F1 per threshold, also per data source) and a ready / not ready verdict; promotion gate |
| Guards | `autolabel/resources.py`, `autolabel/netbudget.py` | GPU1 pinning, CPU/RAM limits, STOP file, bandwidth budget |
| CLI + report | `autolabel/cli.py`, `autolabel/report.py` | `python3 -m autolabel ...`; one markdown page per concept |

Deeper design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Module contracts: [docs/INTERFACES.md](docs/INTERFACES.md).
Containers: [docker/README.md](docker/README.md).

## Shared-machine rules (and how they are enforced)

The engine is built to run politely on a shared GPU host: one GPU (`resources.gpu` in `configs/runtime.yaml`,
written as GPU1 below), capped CPU and RAM, and a throttled shared uplink.

| Resource | Rule | Enforced by |
|---|---|---|
| GPU | One GPU: `resources.gpu` (default 1, env `AUTOLABEL_GPU`); called GPU1 in the rest of the docs | Compose `device_ids: ["${AUTOLABEL_GPU}"]`; `resources.pin_process` sets `CUDA_VISIBLE_DEVICES` for in-process models and the external trainer |
| GPU memory | Plan before starting: registry `gpu_mem_gb` + 2 GB reserve vs free memory | `ModelManager.up` stops only this project's unrequested services, largest first, else refuses |
| Containers | Never touch other people's containers | `models down` acts on compose project `autolabel` only; the agent stops our models whenever the loop exits |
| CPU | Pools <= 8 workers, ffmpeg `-threads 2`, torch/BLAS 8 threads | `resources.cpu_pool` / `cpu_workers`, `media/video.py` |
| RAM | Heavy steps refuse to start below 32 GB available | `resources.require_ram` (agent: before prepare, bakeoff, train) |
| Network | 2 GB per run, 5 GB per day, 2 workers x 500K, estimate before, record after | `netbudget.NetBudget`; yt-dlp `--limit-rate` / `--sleep-requests`; raising a cap needs `--approve-gb` (logged) |
| Emergency brake | `autolabel stop` writes `data/STOP`; long loops check it | `resources.check_stop` / `ctx.check_stop()`; `autolabel resume` clears it |

## Configure for your machine

The engine starts its model containers itself (`docker/docker-compose.models.yml`, `pull_policy: never`), so the
images must already be on the host: `docker pull vllm/vllm-openai:v0.12.0` (Qwen3-VL and the autolabel model servers)
and `vllm/vllm-openai:latest` (Reviso needs vLLM >= 0.19). Host-specific values are environment variables; the
defaults assume the repo at `/opt/autolabel` and data plus weights under `/data`:

| Variable | Default | Meaning |
|---|---|---|
| `AUTOLABEL_GPU` | `1` (`runtime.yaml resources.gpu`) | The one GPU the engine and its containers use |
| `AUTOLABEL_ROOT` | `/opt/autolabel` | This repo's absolute path (model servers bind-mount the code from it) |
| `AUTOLABEL_MOUNT` | `/data` | Host directory mounted into the containers; the repo's `data/`, clips and local weights must be under it. vLLM may read media only below it, and the engine sends clips only from below it |
| `AUTOLABEL_UID` | `1008:1008` | `uid:gid` the model servers run as: use `$(id -u):$(id -g)` |
| `AUTOLABEL_HF_HOME` | `/data/hf_cache` | Hugging Face cache of the model servers (also `runtime.yaml paths.hf_home`) |
| `QWEN3VL_MODEL`, `REVISO_MODEL` | Hugging Face ids | A local snapshot directory instead (offline hosts) |
| `REVISO_MOUNT` | `/data2` | Extra read-only mount when Reviso's weights live outside `AUTOLABEL_MOUNT` |

For example, with the repo at `/srv/autolabel` and weights in `/srv/hf`:

```bash
export AUTOLABEL_GPU=0 AUTOLABEL_ROOT=/srv/autolabel AUTOLABEL_MOUNT=/srv AUTOLABEL_UID=$(id -u):$(id -g) \
       AUTOLABEL_HF_HOME=/srv/hf
```

The one-command pipeline (`run_pipeline.py`) does not use these: its settings are all in `pipeline.yaml`.

## Quickstart

```bash
pip install -e .[dev]                                # engine (add .[gpu] for in-process models)
export AUTOLABEL_DATA=$PWD/data                      # optional: default is data/ (runtime.yaml paths.data_root)
                                                     # --concept defaults to shaving_face ($AUTOLABEL_CONCEPT)
# 1. one-time: private yt-dlp + deno (~50 MB from PyPI, asks first); if the deno wheel fails to build,
#    point it at a newer Python: PYTHON=python3.12 scripts/setup_ytdlp.sh
scripts/setup_ytdlp.sh

# 2. optional: your own GT (JSONL, format below); without GT a concept with selection.mode auto starts
#    zero-shot. The bundled shaving_face spec pins few_shot (it needs seed GT): set `selection: {mode: auto}`
#    in configs/concepts/shaving_face.yaml when you have none (see Zero-shot vs few-shot)
python3 -m autolabel gt import gt.jsonl
python3 -m autolabel gt stats

# 3. inspect GPU capacity
# The executor starts the models it needs and refuses models that do not fit.
python3 -m autolabel models status

# 4. one round by hand
python3 -m autolabel splits                          # frozen seed / pool / test, by channel
python3 -m autolabel prepare                         # frames + clips
python3 -m autolabel bakeoff --models siglip-so400m,gdino-base,qwen3vl-8b   # first choice (--mode zero_shot: no GT)
python3 -m autolabel label                           # current pipeline on the pool (--no-memory: base prompt)
python3 -m autolabel qc route
python3 -m autolabel qc export                       # data/qc/<run>-review.csv for the labelling team
python3 -m autolabel qc import data/qc/<run>-review.csv --reviewer alice
python3 -m autolabel feedback                        # QC band, prompt notes, memory sync
python3 -m autolabel rerank                          # may switch the pipeline; `ranking` shows the table
python3 -m autolabel report                          # data/reports/<concept>-report.md

# optional training
python3 -m autolabel dataset build
python3 -m autolabel train                           # linear student; --trainer temporal_head: MLP student;
                                                     # --trainer external: the external training framework
python3 -m autolabel benchmark --promote             # --student a,b compares several; --fuse adds student+VLM fusion

# accuracy on held-out GT: every bake-off pipeline on the frozen test split, with a threshold grid and a
# ready / not ready verdict per pipeline (data/reports/benchmark-*.md, section "Readiness on held-out GT")
python3 -m autolabel benchmark --split test --candidates bakeoff

# or the whole loop (resumable; review simulated from the pool's hidden GT)
python3 -m autolabel run --simulate-review           # --training adds the training steps, --force-bakeoff re-measures
python3 -m autolabel status
python3 -m autolabel models down
```

Other commands: `memory sync [--no-compute] | stats | show VIDEO WINDOW [--model M]` (what a VLM would be sent
for one window), `ranking [--n N]`, `rerank [--run R] [--models a,b] [--dry-run] [--max-windows N] [--max-gpu-s S]
[--margin M] [--no-manage-models]`, `boxes gt-import FILE | review-export [--run R] | review-import FILE [--run R]`.

New videos: `discover`, then `screen` (fetches accepted videos within the budget), or `fetch --approve-gb GB`.

## Adding a concept

1. **Draft the spec**: `python3 -m autolabel spec draft "people brushing their teeth" --out
   configs/concepts/brushing_teeth.yaml --up` asks the local Qwen for a first version.
2. **Review the YAML by hand.** The question must be precise about what counts. Look-alikes (`hard_negatives`)
   matter most: they are told to the VLM, become GT classes, and trigger QC review on activity conflicts. Keep
   `fps >= 4` (enforced) and `window_s: 4` for most actions. Short events (a one-second towel tear) can use
   `window_s: 2` and `fps: 8` (or 4): a 4 s window shows a short event in only one or two of its keyframes, and
   those were the misses in the towel-taking test. `window_s x fps` must be a whole number of frames; frames and
   clips go to their own `fps8/` and `w2_fps8/` dirs, and the VLM samples clips at the concept fps. Check it with
   `spec validate` and `spec show` (prints the generated VLM prompt).
3. **Choose how to start.** Leave `selection.mode: auto`, or use `zero_shot` to start without GT. Import approved
   local videos with `import-local /path/to/clips`, then `splits`. For measured selection, import human GT with
   `gt import gt.jsonl`, then `gt stats` and `splits`; the format is below.
4. Run `python3 -m autolabel --concept brushing_teeth run`. Selection records the chosen pipeline and why;
   the loop labels pool videos and pauses for review. No GT is needed for the zero-shot path.

### Zero-shot vs few-shot

A concept can start with no GT at all. `spec.selection` decides how the first pipeline is chosen:

```yaml
selection:
  mode: auto                 # auto | zero_shot | few_shot
  min_gt_videos: 3           # auto -> few_shot needs this many seed GT videos ...
  min_gt_pos_windows: 30     # ... this many positive windows (box / mask: GT frames with boxes) ...
  min_gt_neg_windows: 30     # ... and this many negative windows (window concepts only)
  zero_shot_pipeline: null   # e.g. vlm:qwen3vl-8b; default: chosen from priors
  zero_shot_review_factor: 2 # first zero-shot round reviews budgets x this (review and audit shares)
  initial_review_pct: null   # optional floors for that first round
  initial_audit_pct: null
```

* **few_shot** is the bake-off: every candidate measured on seed GT, Platt calibration fitted there, the cheapest
  of the best wins. `shaving_face` (27 seed GT videos) stays here.
* **zero_shot** reads no GT and runs no model. It takes `zero_shot_pipeline` if set. Otherwise it prefers one VLM
  classifier for window concepts, and for box / mask concepts the primary detector (`mmgdino-large`, plus a
  segmenter for mask; VLM verifiers off). A box concept with two or more classes and a VLM in `boxes.verifiers`
  instead starts with detector + VLM verifier (mask: masks only on the verified boxes), because detectors alone
  confuse the classes. Within that shape it ranks by priors: other concepts' bake-off and review
  scores, or a registry `selection_prior` (never frozen-test scores). Ties go to the smaller GPU footprint.
  `--planner llm` lets the local LLM shortlist first. Scores are uncalibrated, so QC uses `qc.initial_band` and the
  first round reviews twice the budget (`budgets.human_review_pct` and `audit_pct` x 2).
* **auto** (the default for new concepts) is few_shot when the seed split meets all minima, else zero_shot.
  When a concept that started zero-shot gains enough seed GT, the next loop round upgrades it to the few-shot
  bake-off by itself (or use `run --force-bakeoff`).

After the first review round the normal loop learns from the verdicts: feedback fits the QC band per pipeline,
and rerank switches to a clearly better pipeline, refitting Platt calibration on the reviewed windows. It never
switches to dual-encoder logits it cannot calibrate yet. `autolabel bakeoff --mode zero_shot|few_shot|auto`
overrides the spec for one selection; `few_shot` without seed GT fails with a pointer to `zero_shot`. The choice
and the reason are in `data/reports/zeroshot-<run>.json/.md` (a store run of kind `bakeoff` with mode
`zero_shot`), `autolabel status` and the engine's `/concepts/{c}/status` (`selection_mode`). Zero-shot can label,
but it cannot say how good the labels are: readiness still needs frozen test GT (`autolabel benchmark`).

### GT format

GT JSONL, one object per line ([autolabel/gt.py](autolabel/gt.py) has the full format):

```json
{"kind": "video", "video_id": "abc123", "duration": 148.0, "channel_id": "UC...", "title": "...", "annotator": "alice"}
{"kind": "segment", "video_id": "abc123", "t0": 76.0, "t1": 92.0, "label": "brushing_teeth"}
```

A `video` line declares the whole `[0, duration)` annotated. Labels must be the spec's labels. Re-imports skip
videos that already have GT unless `--replace`.

Review verdicts (review CSV, inline verdicts) take the same labels plus yes / no, and `other:<snake_case_name>`
for a background window that shows a look-alike the spec does not list (e.g. `other:towel_hanging`). It counts as
background; feedback turns a name that dominates the false positives into a prompt note and lists it under
`proposed_hard_negatives` in `data/reports/feedback-<run>.json`, for a human to add to `hard_negatives`.

## Box and mask concepts

A concept with `label_type: bbox_track` (or `mask`) and a `boxes:` block (classes -> detector text queries,
keyframe rate `det_fps >= 1`, score / IoU thresholds, optional VLM verifiers) labels objects on keyframes:

* **Candidates** (`boxes/pipelines.py`): `box:<detector>`, `box:<detector>+seg:sam3` (box-prompted SAM3 masks; for
  `bbox_track` the box becomes the mask's tight box), `box:<detector>+verify:<vlm>` (a VLM re-scores each box crop)
  and, for `mask`, `box:<detector>+verify:<vlm>+seg:sam3` (SAM3 only on boxes whose verified score is >=
  `boxes.segment_min_score`, default `verify_min_score`, so segmentation time follows the verified boxes).
* **GT**: box JSONL (`frame` / `box` / `track` / `mask` / `review` lines, format in `autolabel/boxes/gt.py`):
  `python3 -m autolabel --concept razor_box boxes gt-import boxes.jsonl`.
* **Bake-off**: AP50 (mask AP50 for `mask`) on the seed videos' box GT; ties within 0.005 go to the lowest GPU
  seconds per frame; the operating score threshold is the best-F1 one. Without box GT (zero-shot) the primary
  detector `mmgdino-large` starts (plus SAM3 masks for `mask`), with no score threshold until reviews arrive;
  with two or more classes and a VLM in `boxes.verifiers` it starts with `mmgdino-large` + that VLM verifier.
* **Label + review**: a label run stores one row per window (best box score, boxes in `attributes.frames`), QC
  routes windows, and `qc export` / `boxes review-export` writes one JSONL line per box (at most
  `boxes.review_max_per_class`, default 2, per class and keyframe after an NMS; 0 = every box) for reviewers to mark
  `accept`, `reject`, `correct` (+ box) or add `missed` objects; `qc import` / `boxes review-import` reads it back.
* **Re-ranking**: the ranker shadow-runs the box library on the reviewed keyframes and ranks it by AP50 on the
  verdicts (confirmed boxes are TPs, rejected boxes and unmatched boxes on complete frames are FPs).
* **Training (box re-scorer)**: `autolabel boxes train-rescorer --detector <id> [--benchmark]` learns, per class,
  which of a detector's boxes are right from the SigLIP embedding of a crop around each box plus the detector score
  (logistic regression on the seed split's box GT and confirmed review boxes; CPU, seconds). `--benchmark` scores
  `box:<det>+rescore:<id>` (mask: `...+seg:sam3`, SAM3 only on boxes it keeps) against the detector on the test
  split; the gate promotes it when it wins by `target.promote_margin`, and it then joins the box candidates.
  Recall stays the detector's (a box it never proposed cannot be re-scored); the gain is precision.
  `autolabel/boxes/rescorer.py`.
* **Image datasets**: `autolabel boxes import-images --format coco|yolo ...` turns an image set with box (YOLO),
  polygon (YOLO-seg) or mask (COCO) GT into pseudo-videos of N images (one image per frame; set `boxes.det_fps` to
  the concept's fps), split into seed / test by group. `--partial` for GT that lists only some objects (no
  negative frames). `autolabel/boxes/imageset.py`.
* **Crop checker (look-alike classes)**: a Qwen3-VL LoRA that answers "which class, or none, is in the centre of
  this box crop?"; a box's score becomes detector score x p(class). On the broom / mop / dustpan GT it doubled box
  F1 over the fused candidates (0.39 -> 0.62; the SigLIP re-scorer head reached 0.57). See
  `autolabel/boxes/crop_checker.py`; not yet an engine pipeline.
* **Second VLM pass on windows**: `scripts/window_recheck.py --concept <c> --run <label run>` re-asks every pass-1
  positive window, per 4 s half, "is it clearly happening, tool in use?" and "is it real camera footage?" (drops
  animation, slideshows, adverts). End to end on YouTube mopping / sweeping / vacuuming: precision 60% -> 71% with
  Qwen3-VL.
* **Tarsier2-7B** (`tarsier2-7b`, compose service `tarsier2`, profile extra): same precision as Qwen3-VL on those
  windows with recall 100% vs 75%, about 1.8x slower; prepare the gated checkpoint with `scripts/prepare_tarsier2.py`.

## Adding a model

1. **Adapter**: subclass `autolabel.models.adapters.base.Adapter`, implement the task methods (each returns
   `(list[WindowResult], artifacts)`), register it in `ADAPTERS`.
2. **Registry entry** in `configs/registry.yaml`: `kind`, `adapter`, `version`, `endpoint`, `docker_service`,
   `tasks`, `roles`, `label_types` and a realistic `gpu_mem_gb` (`ModelManager` plans GPU1 from it).
3. **Compose service** in `docker/docker-compose.models.yml` with the GPU1 reservation anchor and a
   `127.0.0.1` port.

The planner turns any registry entry into bake-off candidates by its tasks, roles and `label_types`, so no
orchestrator code changes. A VLM's `params.context` sets its prompt budget for memory examples. Details and a smoke test: [docker/README.md](docker/README.md).

## Training students (optional)

Two in-repo trainers read the same frozen dataset manifest (`autolabel dataset build`: seed GT + reviewed + silver
windows; the test split only for evaluation) and the same cached SigLIP frame embeddings, train on CPU in seconds
to a minute, and write the same kind of registry entry (`data/models/<concept>/student-v<N>/model.yaml`, adapter
`student`, head sha256 + feature-model fingerprint). So both are benchmarked, used as cascade prefilters, re-fitted
out of fold on seed (crossfit) and promoted by the same gate.

| Trainer | Model | Notes |
|---|---|---|
| `student` | logistic head on the window's mean embedding | `training.student` in runtime.yaml (C, class_weight) |
| `box_rescorer` (boxes / masks) | per-class logistic head on SigLIP box-crop embeddings + detector score | `autolabel boxes train-rescorer`; see "Box and mask concepts" |
| `temporal_head` | small MLP ensemble (`autolabel/models/temporal_head.py`), optional neighbour windows i-c..i+c | class-balanced loss, GT look-alike windows weighted x2, early stopping on seed channels only, one member per seed fold; `training.temporal` overrides `TEMPORAL_DEFAULTS` |

`temporal_head` options: `context` (windows on each side, default 0: on shaving_face neighbours did not improve the
seed out-of-fold AP), `context_mode` (concat: every neighbour + delta to the centre; pool: neighbour mean),
`stats` (mean, optionally std), `proj`, `hidden`, `dropout`, `members`, `val_folds`, `hard_negative_weight` or
`hard_negative_weights` (per class), `max_epochs`, `patience`. Its `metrics.json` records the validation folds,
best epochs and the seed out-of-fold AP; the test numbers there are diagnostic only. The loop trains
`runtime.yaml training.trainer` (student by default, or temporal_head).

`autolabel benchmark --student temporal-<concept>-vN,student-v2 --fuse` compares students on the test split, each
alone, as a prefilter for the current VLM (threshold at 95% recall of out-of-fold seed positives) and, with
`--fuse`, fused with the VLM: `sigmoid(a logit(vlm) + c logit(student) + b)`, fitted on seed GT with the
student's out-of-fold seed scores, on every window (`fuse:<s>+<vlm>`) or as a cascade (`fuse:<s>><vlm>@r0.95`).
Nothing is fitted on the test split. `--promote` passes the listed students through the gate in order.

## The external training framework

`python3 -m autolabel train --trainer external` generates `train_config.yaml` (dataset manifest + sha256, label
vocabulary, window geometry) plus `sft.jsonl` (video SFT in the VLM answer format), `train_windows.csv` and
`test_windows.csv`, then runs `training.external.command` from `configs/runtime.yaml` with `{config}`,
`{manifest}` and `{out_dir}` substituted. An empty command is a dry run that prints what to set. The child process
sees only GPU1 and is killed by the STOP file.

## Trial findings behind the defaults

From the overnight trial (55 YouTube videos, 49 channels, 6132 windows of GT, 1332 of them `shaving_face`):

| Finding | Default it set |
|---|---|
| Qwen3-VL-8B on 4 s windows at 4 fps: AUC 0.95, AP 0.86, F1 0.78 (best labeller) | Default classifier; 4 s windows at 4 fps |
| vLLM samples video at 2 fps unless told (AP 0.859 vs 0.864 at 4 fps) | VLM requests always pass `fps=4`; spec rejects `fps < 4` |
| SigLIP zero-shot: AUC 0.93 at about 1/100 of the cost | Cheap baseline candidate in every bake-off |
| SigLIP prefilter at 95% recall: VLM runs on 45% of windows, F1 0.782 vs 0.783 | Cascade candidates `cascade:<prefilter>><vlm>@r0.95` |
| Face/hand crops: +0.004 AUC | Crops are only a candidate; windows without a crop fall back to the whole frame |
| InternVL3.5-8B (AUC 0.936) and Qwen2.5-VL-7B (0.914) worse, with 81% false positives on lather | Kept as optional profile models, not defaults |
| Best model still calls 68% of trimmer and 61% of manikin windows "shaving" | Look-alikes in the spec; activity conflicts go to review |
| Reviewing the uncertain band (11.5% of windows) recovers ~85% of the gain of full labelling (AP 0.822 vs 0.828; seed only 0.782) | QC band (0.1, 0.9), 12% review budget |
| Silver labels alone hurt (AP 0.763 < 0.782 seed only); a weaker teacher's silver hurt too | Datasets always combine seed GT + reviewed + silver (silver weight 0.5) |
| Storyboards: 49x fewer bytes, same video-level AUC (0.850 vs 0.848) | Screening uses storyboards, never for window labels |
| Whole 360p download: 1.8 MB/min; `--download-sections`: 3.1 MB/min | Accepted videos are downloaded whole; budget estimate 1.8 MB/min |
| LLM text screen AUC 0.84 vs keywords 0.59; search hits 59% relevant vs channel crawl 10% | Search-only discovery; LLM text screen first, keywords as fallback |

## Agents and the engine service

The repo has a second half: LangGraph agents (`agents/`, `common/`, see [agents/README.md](agents/README.md)) that
talk to the user, search YouTube, screen results with an LLM and put every decision in front of a human through
review gates in the chat UI. They run in their own container (`docker-compose.yml`: Aegra server on :2026, chat UI
on :3000, Postgres), without GPU code, and reach the engine over HTTP:

```
main agent ── yt_scraper ── reviewed CSV ── labeling agent ──HTTP──> python -m autolabel.service (GPU host, :9001)
                                              gates: approve download size, review doubtful windows
```

After the scraper's CSV is approved, the `labeling` agent drives the whole engine round: download estimate and
approval (NetBudget), throttled download and registration (pool split), preparation, labelling with the current
pipeline (bake-off choice, re-ranked from reviews), QC routing, the review gate (team CSV or inline verdicts),
feedback, re-ranking and memory, then the labels CSV. The contract is [docs/ENGINE_API.md](docs/ENGINE_API.md).

```bash
python3 -m autolabel.service --port 9001          # GPU host; model containers start on demand (GPU1)
docker compose up -d                                        # agents + UI; AUTOLABEL_URL points at the service
```

## Directory layout

```
autolabel/            the package (see Components)
configs/
  runtime.yaml        resources, network budget, tools, docker, local LLM, loop / ranking / memory, training hook
  registry.yaml       the model library
  concepts/           one spec per concept
docker/               docker-compose.models.yml (GPU1 only), model_server.Dockerfile, README.md
scripts/              setup_ytdlp.sh, window_recheck.py, render_labels_video.py, scenario_*.py (benchmarks on public data)
docs/                 ARCHITECTURE.md, INTERFACES.md, ENGINE_API.md
tests/                pytest, no GPU / network / containers (models are faked)
agents/, common/      LangGraph agents (yt_scraper, labeling, main) and their tests; agents/README.md
langgraph.json, docker-compose.yml, Dockerfile*, requirements.txt   agent server, chat UI, Postgres
data/                 git-ignored; AUTOLABEL_DATA overrides the location
  store.sqlite        label store
  memory.sqlite       retrieval memory (one item per reviewed window, with its SigLIP embedding)
  STOP                emergency brake (present = stop)
  registry.local.yaml promoted students (configs/ is never written)
  media/<video>/      source video + yt-dlp sidecars
  cache/frames/fps4/<video>/        4 fps JPEG frames
  cache/clips/w4_fps4/<video>/      one {i:05d}.mp4 per window
  cache/crops/<model>/...           detector crop clips
  cache/stages/<key>/<video>.json   cached model outputs per stage
  cache/boxes/<key>/<video>.json    cached box / mask stage outputs per keyframe
  cache/emb/<model>/<video>.npy     per-frame embeddings (students reuse them)
  cache/tiles/<video>/              storyboard tiles
  gt/<concept>.jsonl  GT interchange files
  datasets/<concept>/v<N>/manifest.json
  models/<concept>/   trained students and training runs
  qc/                 review files for the labelling team
  reports/            bake-off, benchmark, feedback, screening and concept reports
```

## Tests

```bash
python -m pytest -q                         # engine + agents (no GPU, network or containers: models are faked)
python -m pytest -q tests/test_core_*.py    # foundation + GT interchange
```

Tests marked `xfail(strict=True)` pin known bugs in the foundation; they turn into failures once the bug is fixed,
as a reminder to drop the marker.
