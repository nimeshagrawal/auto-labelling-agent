# Module interfaces (contract between packages)

Shared foundation (already implemented, do not change signatures without updating every caller):

| Module | Public API |
|---|---|
| `autolabel.config` | `ROOT`, `load_runtime()`, `get_paths(cfg) -> Paths`, `resolve(path)`, `tool(cfg, name)` |
| `autolabel.context` | `Ctx.load(concept=None) -> Ctx` with `.cfg .paths .store .registry .spec`, `.concept .fps .window_s`, `.frames_dir(vid) .clips_dir(vid) .crops_dir(model, vid) .n_windows(vid) .windows(vid)`, `.client(model_id)`, `.vlm_prompt() .vlm_vocab() .prompt_notes()`, `.llm_model`, `.check_stop()` |
| `autolabel.resources` | `pin_process(cfg)`, `gpu_status(i)`, `require_gpu_free(cfg, mb)`, `require_ram(cfg)`, `cpu_pool(cfg, n)`, `cpu_workers(cfg, n)`, `check_stop(paths)`, `request_stop/clear_stop(paths)`, `Stopped`, `ResourceError` |
| `autolabel.schema` | `BACKGROUND`, `UNSURE`, `window_grid`, `segments_to_window_labels`, `window_labels_to_segments`, `scores_to_segments` |
| `autolabel.spec` | `ConceptSpec` (`window_s x fps` must be whole frames, e.g. `window_s: 2`, `fps: 8` for short events; `.labels`, `.boxes: Boxes | None`, `.vlm_prompt(notes)`, `.parse_vlm_answer(text)`, `.text_screen_prompt(meta)`, `.example_line(...)`), `Boxes.settings()`, `load_spec`, `dump_spec`, `draft_spec(request, chat_json)`; `Selection` (`spec.selection`: `mode` auto/zero_shot/few_shot, `min_gt_videos`, `min_gt_pos_windows`, `min_gt_neg_windows`, `zero_shot_pipeline`, `zero_shot_review_factor`, `initial_review_pct`, `initial_audit_pct`) |
| `autolabel.store` | `Store` (see module docstring for tables); `add_reviews(rows)` rows may carry `lookalike` (reviewer-named look-alike of a background verdict), `reviews(run_id)` returns it |
| `autolabel.netbudget` | `NetBudget(store, run_id, cfg, approved_gb, lift_day_cap=True)` (False: the approval raises the run cap only, as on the service), `.estimate_video(s) .plan(durs) .reserve(n, what) .record(vid, kind, n, reserved)`, `BudgetExceeded`; `known_duration(ctx, vid, hint=None)` (store, else hint, else info.json); `net_lock(data_dir, wait_s=0)` (`<data>/.net.lock`, one download run at a time across processes), `NetBusy` |
| `autolabel.media.video` | `probe_duration`, `extract_frames`, `cut_clips`, `clip_path(dir, i)`, `window_frames`, `crop_clip`, `n_frames` |
| `autolabel.models.contract` | `InferRequest`, `InferResponse`, `WindowResult`, `Manifest`, `TASKS` |
| `autolabel.models.registry` | `Registry.load(base, overlay)`, `.find(task, role, label_type, concept)`, `.add_overlay(entry)`, `ModelEntry`, `health(entry)` |
| `autolabel.models.client` | `client_for(entry, cfg, paths, registry)`, `HttpClient`, `LocalClient`, `reset_clients()` |
| `autolabel.models.adapters.base` | `Adapter` (task methods return `(list[WindowResult], artifacts_dict)`), `load_adapter`, `ADAPTERS` |
| `autolabel.models.features` | `frame_range`, `window_means(E, windows, fps)`, `sigmoid` |
| `autolabel.orchestrator.pipeline` | `Stage(model, task, role, params)`, `Pipeline(id, label_type, stages, calibration, notes)`, `.classifier` (window pipelines), `.main_stage` (classifier, else detector), `.is_box` |
| `autolabel.eval.metrics` | `window_metrics(labels, scores, positive, thr, weights=None)`, `segment_metrics(...)`, `fit_platt(scores, y, x=None) -> {a, b, x: logit|raw, eps} | None`, `apply_platt(score, cal)`; fused pipelines: `fit_fusion(cls_scores, pre_scores, y) -> {x: "fuse", a, c, b, eps} | None`, `apply_fusion(score, pre, cal)`, `is_fused(cal)`, `FUSE` |

Packages built on top:

| Module | Public API |
|---|---|
| `models.adapters.vlm` | `VLMAdapter`: `classify_windows` (params: `prompt`, `vocab`, `mode`, `fps`, `fallback_clips_dir`; video fps = params.fps, else the denser of the entry fps and the request fps), `text_yesno`, `chat_json` |
| `models.adapters.student` | `StudentAdapter.classify_windows` (params from registry entry: `weights`, `feature_model`, `weights_sha256`, `feature_fingerprint`; `head` logistic (default) or temporal with `context`, `context_mode`, `stats`, `window_s`) |
| `models.temporal_head` | numpy only: `context_features(E, windows, fps, window_s, context, stats) -> (X [N, 2c+1, F], ok)` (edge-padded neighbours), `combine(h, mode)`, `member_logits(X, w, mode)`, `predict(X, w, mode)` (mean member probability), `load_weights(path)`, `STATS`, `MODES` |
| `models.server` | `create_app(model_id)`, `python -m autolabel.models.server --model ID --port 8000` |
| `models.manager` | `ModelManager(ctx).status() .up(ids, evict=True) .down(ids=None) .ensure(ids)` |
| `orchestrator.executor` | `Executor(ctx, manage_models=True).prepare(vids) .stage_outputs(stage, vid, window_ids) .run(pipeline, vids, kind, write) -> {"run_id", "rows", "cost"}` |
| `orchestrator.planner` | `enumerate_candidates(ctx, include=None, recall_targets=(0.95,))` (per concept student also `fuse:<s>+<vlm>` and `fuse:<s>><vlm>@r<recall>`), `CANDIDATE_BUILDERS`, `register_candidate_builder(label_type, fn)`, `llm_shortlist(ctx, cands, max_n)`, `prior_rank(ctx, cands)` |
| `orchestrator.bakeoff` | `evaluate_pipeline(ctx, ex, pipeline, gt, kind, fit=False, keep_scores=False)` (a `fuse:` candidate is fitted with `fit_fusion_rows(rows, gt, positive)`), `run_bakeoff(ctx, video_ids=None, candidates=None, planner="deterministic", tie_eps=0.005, executor=None, allow_non_seed=False, mode=None) -> report` (resolves the selection mode first; report `mode` zero_shot / few_shot; box / mask few-shot: `run_box_bakeoff`), `current_pipeline(ctx)` |
| `orchestrator.selection` | `decision(ctx, videos, mode=None) -> {mode, requested_mode, reason, seed_support?}`, `seed_support(ctx, videos)`, `zero_shot_choice(ctx, candidates=None, planner, manage_models) -> {chosen, rows, dropped, rule, shortlist, shape_reason}` (`shape_reason`: why detector + VLM verifier is the preferred box shape, else None; also in the zero-shot report), `verify_preference(ctx) -> str | None` (2+ box classes and a VLM in `boxes.verifiers`), `shape_tier(ctx, p, verify=None)`, `run_zero_shot(ctx, choice, candidates, planner, executor) -> report` (run kind `bakeoff`, `reports/zeroshot-<run>.json/.md`), `selection_mode(ctx)`, `upgrade_due(ctx)`, `review_policy(ctx, run) -> {first_zero_shot_round, human_review_pct, audit_pct}`, `review_pcts(ctx)`, `PRIMARY_DETECTOR` |
| `orchestrator.ranker` | `rerank(ctx, run_id, include=None, candidates=None, executor=None, dry_run=False, **ranking_overrides) -> report`, `ranking_history(ctx)`, `format_ranking(entry, n)`, `SHADOW_SCORERS[label_type]`, `ranking_config(ctx)` |
| `orchestrator.agent` | `run_loop(ctx, steps=None, simulate_review=False, approve_gb=None, models=None, planner=..., with_sourcing=False, release_gpu=True, accept_partial=False, training=None, force_bakeoff=False, videos=None)` (videos: the round's pool batch, kept on resume), `round_steps(training)`, `loop_state(ctx)`, `check_batch(loop, videos)`, `RoundConflict`, `loop_lock(ctx)`; `student_pipelines(ctx, current, student, models=None, recall=0.95, fuse=False)` (`student:<s>`, `cascade:<s>><vlm>@r0.95`; fuse adds `fuse:<s>+<vlm>` and `fuse:<s>><vlm>@r0.95`), `benchmark_pipelines(ctx, current, student, models=None)`; step `train` uses `runtime.yaml training.trainer` (`IN_REPO_TRAINERS`: student, temporal_head) |
| `memory` | `memory_config(ctx, stage_params) -> MemoryConfig(enabled, k, max_example_images, emb_model, min_sim, sync)`, `FewShot(ctx).window_prompts(...)`, `budget_for(entry, params, window_s, fps)` (clip tokens scale with frames per window above 16), `fewshot.sync(ctx, compute=True)`, `fewshot.memory_stats(ctx)`, `fewshot.preview(ctx, video, window, model_id)`, `MemoryStore`, `retrieve`, `build_prompt` |
| `boxes.spec` | `BoxSpec` (incl. `segment_min_score`, `review_max_per_class`, `.seg_min_score`), `from_dict(d)`, `box_spec(ctx)` |
| `boxes.gt` | `import_box_jsonl(ctx, path, replace=True)`, `gt_frames(ctx, video_ids, sources)`, `box_reviews(ctx, run_id, pipeline_id)`, `gt_videos(ctx)`, `export_box_jsonl(ctx, path)` |
| `boxes.pipelines` | `box_candidates(ctx, include=None)` (mask + listed verifier: also `box:<det>+verify:<vlm>+seg:<sam>`), `register()` |
| `boxes.executor` | `BoxExecutor(ctx, manage_models=True).run(pipeline, vids, frames=None)` (stage order = execution order; verifier before segmenter: masks only for boxes >= the segmenter's `min_score`; result has `n_seg_skipped`), `frame_preds(result)`, `window_rows(ctx, result, score_thr)`, `label_run(ctx, pipeline, vids)`, `result_from_predictions(rows)` |
| `boxes.metrics` | `evaluate(preds, gt, iou_thr, score_thr, use_masks)`, `primary(metrics, label_type)` |
| `boxes.review` | `export_review(ctx, result, path, run_id, budget, score_thr=0.3, audit_frac=0.1, max_per_class=None)` (cap: `boxes.review_max_per_class` unless given), `cap_boxes(result, max_per_class, merge_iou)`, `n_boxes(result)`, `export_run(ctx, run_id, path)` (state also has `boxes`, `capped`, `max_per_class`), `import_review(ctx, path, reviewer)`, `review_status(ctx, run_id)`, `verdict_scores(preds, reviews, iou)`, `verdict_summary(reviews)`, `feedback(ctx, run_id)` |
| `boxes.rank` | `evaluate_candidates(ctx, candidates, video_ids, executor)`, `rank_on_reviews(ctx, candidates, run_id, executor)` |
| `eval.benchmark` | `benchmark(ctx, pipelines, split="test") -> report` (fits a fused pipeline's calibration on seed GT first: `fit_fused(ctx, ex, p, seed_gt, oof) -> note`), `promote_student(ctx, model_id, report)` |
| `orchestrator.crossfit` | `crossfit(ctx, entry, seed_videos, k=5, manage_models=True) -> {scores, k, folds, dataset_id, ...}` (a temporal head re-runs its own recipe: `crossfit_temporal`), `channel_folds(ctx, videos, k)`, `student_oof_scores(...)`, `is_concept_student(ctx, model_id)`, `NoTrainingManifest` |
| `eval.thresholds` | `readiness(ctx, gt, scores, groups) -> {verdict, checks, reasons, overall, by_source, grid}`, `grid_rows(y, s)`, `recall_at_precision(y, s, target)`, `video_sources(ctx, vids)`, `readiness_markdown(report)`; every benchmark pipeline carries `readiness` (criteria: `spec.target.floor`, `ready_precision`, `ready_recall`, `min_group_pos`) |
| `qc.router` | `route(ctx, run_id) -> stats` (review / audit shares from `selection.review_policy`, in `stats.review_policy`) |
| `qc.reviewfile` | `export_csv(ctx, run_id, path)`, `import_csv(ctx, run_id, path, reviewer=None)`, `parse_verdict(spec, raw) -> (label, lookalike) | None` (`other:<name>` -> background + name), `normalise_verdict(spec, raw)`, `verdict_text(label, lookalike)`, `VERDICT_HELP` |
| `qc.labelstudio` | `export_tasks(ctx, run_id, out_dir)`, `import_annotations(ctx, run_id, path)` |
| `qc.simulate` | `simulate_review_csv(ctx, run_id, in_csv, out_csv)` |
| `feedback.loop` | `apply_feedback(ctx, run_id) -> report` (ends with `sync_memory(ctx)`; report also has `lookalikes` and `proposed_hard_negatives: [{name, words, windows, false_positives, prompt_note, yaml, examples}]`), `consolidated_windows(ctx, run_id)` (windows carry `lookalike`) |
| `datasets.splits` | `assign_splits(ctx, force=False) -> counts` (incl. `leaked_channels`), `leaked_videos(ctx, splits=None) -> {vid: channel}` (pool videos of a channel with test videos) |
| `datasets.build` | `build_dataset(ctx, label_run_ids=None, silver_weight=0.5) -> info`, `load_manifest(path)` |
| `training` | `get_trainer(name)` (`student`, `temporal_head`, `external`), `generate_config(ctx, manifest, trainer, out_dir)` (config sections `student`, `temporal`, `external`), `StudentTrainer`, `TemporalHeadTrainer`, `ExternalTrainer`, `config_gen.TEMPORAL_DEFAULTS` |
| `training.temporal_trainer` | `TemporalHeadTrainer().train(ctx, manifest, config) -> {model_id, model_yaml, entry, metrics, n_train, n_test}` (id `temporal-<concept>-v<N>`, dir `student-v<N>`), `temporal_config(cfg)`, `context_window_features(ctx, model_id, items, fps, window_s, context, stats)`, `sample_weights(items, positive, hard_negatives, t)`, `fit_ensemble(X, y, w, groups, is_val_candidate, val_folds, t, fit_mask=None) -> (weights, info)`, `seed_val_candidates(ctx, items)`, `val_folds_for(ctx, items, cand, k)` |
| `sourcing.youtube` | `YouTube(ctx, run_id)`, `discover(ctx) -> n`, `fetch_accepted(ctx, approve_gb=None, run_id=None, video_ids=None, lift_day_cap=True, lock_wait_s=0.0)` (holds `net_lock` while downloading; NetBusy) |
| `sourcing.local` | `import_local_dir(ctx, path)` |
| `sourcing.gcs` | `import_gcs(ctx, prefix, approve_gb=None)` |
| `screening.text_screen` | `screen_text(ctx, vids)` |
| `screening.storyboard` | `storyboard_tiles(ctx, vid)`, `screen_storyboards(ctx, vids, model_id)` |
| `screening.funnel` | `run_screen(ctx, vids=None) -> decisions` |
| `bridge` | `load_ctx(concept)`, `list_concepts()`, `concept_status(ctx)` (incl. `selection`, `selection_mode`), `estimate(ctx, videos, approve_gb=None)`, `ingest_rows(ctx, rows, approve_gb=None)`, `check_label(ctx, video_ids)` (ValueError unless pool + file on disk + no test-channel leak; `label_problems(ctx, vids)`), `label(ctx, video_ids=None, simulate_review=False)`, `review_window_list(ctx, run_id, limit)`, `review_csv_text(ctx, run_id)`, `check_review(ctx, run_id, verdicts, csv_text, reviewer, accept_partial=False)` (rows carry `lookalike`), `submit_review(ctx, run_id, verdicts=None, csv_text=None, reviewer="agent", accept_partial=False)`, `run_labels(ctx, run_id)`, `infer_url(ctx, video_url, task, window_s, fps, duration_s, approve_gb)`; errors `NotFound` / `Conflict` / `Busy` (+ ValueError) |
| `service` | `python -m autolabel.service --host 0.0.0.0 --port 9001` (`autolabel serve`), `app.create_app(data_root=None, token=None, start_worker=True)`, `jobs.JobQueue(dir, gpu_lock)`; HTTP contract in docs/ENGINE_API.md |

Conventions
* Windows: window `i` of a video covers `[i*w, (i+1)*w)`; clip file `{i:05d}.mp4` in `ctx.clips_dir(vid)`.
* Prediction rows: `{"video_id", "t0", "t1", "window_id", "score" (calibrated 0..1), "raw_score", "label",
  "attributes", "stage_scores": {"prefilter": x, "classifier": y, "crops": z}}`. Box label runs use the same rows:
  score = best box score in the window, `attributes.frames` = the window's keyframes and boxes.
* Box: `{"box": [x1, y1, x2, y2] pixels, "score", "det_score", "label" (box class), "query", "mask"? (COCO RLE),
  "verify"?}`; frames are 0-based indices on the 4 fps grid.
* GT window label `None` = no human looked; `unsure` = excluded from scoring and training.
* Splits: `seed` (GT for bake-off + training), `pool` (unlabelled to the engine; human review only via QC),
  `test` (frozen GT, never trained on). Sourced videos are always `pool`.
* All model calls go through `ctx.client(model_id).infer(InferRequest(...))`.
* GPU: only GPU1 (`resources.pin_process`, compose `device_ids: ["1"]`). CPU pools via `resources.cpu_pool`.
  Network via `NetBudget`. Long loops call `ctx.check_stop()`.
