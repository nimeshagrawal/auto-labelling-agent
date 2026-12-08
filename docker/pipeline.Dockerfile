# Image for `python3 run_pipeline.py` (pipeline/): the agents' Python packages plus ffmpeg (cuts the label windows)
# and yt-dlp with deno (YouTube's JS challenge). The repo is mounted at /app at run time, so code changes need no
# rebuild; run_pipeline.py rebuilds this image by itself when this file or requirements.txt change.
FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && pip install --no-cache-dir -U "yt-dlp[default]" deno pyyaml
WORKDIR /app
