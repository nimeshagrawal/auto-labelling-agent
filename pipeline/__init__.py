"""One-command pipeline: prompt -> YouTube search + screening (agents/yt_scraper) -> download -> window labels -> clips.
Started by run_pipeline.py (repo root), which reads pipeline.yaml and starts the model containers; this package runs
inside the pipeline image (docker/pipeline.Dockerfile) as `python -m pipeline`."""
