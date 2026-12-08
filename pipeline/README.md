# One-command pipeline: prompt → labelled clips

```bash
git clone https://github.com/<you>/auto-labelling-agent && cd auto-labelling-agent
# 1. edit pipeline.yaml: free GPUs, model weight paths, docker images (once per machine)
# 2. run:
python3 run_pipeline.py "find 40 videos of face shaving: a person shaving their face or neck with a razor, blade on skin. Not: beard trimming with clippers, applying shaving foam only, product reviews"
```

Needs only `python3` and `docker` with NVIDIA GPUs on the host. Nothing else to install or start: the script builds its
own image and starts and stops the model containers.

## What happens

| Step | What | Model (`pipeline.yaml` → `use`) |
|---|---|---|
| 1. Search | Plans YouTube queries from the prompt, searches, screens titles and descriptions, then checks 3 YouTube thumbnails per video for hands-on footage (drops ads, talking heads, animation, close-ups without hands). Shows the list; answer `approve`, `edit {"remove_ids": "id1,id2"}` or `reject <what was wrong>` (searches again). | Qwen3-VL (queries, text screen), Reviso (thumbnails) |
| 2. Download | Approved videos, 360p, through yt-dlp. | – |
| 3. Label | Cuts each video into 8 s windows (4 fps) and asks, per window, "does it show <definition>?" (the hard negatives named as not counting). Score = p(yes). Windows with p ≥ 0.5 are positive; neighbouring ones merge into segments and are cut out as clips. | Reviso |

How to write the prompt: `find <N> videos of <action>: <what must be visible>. Not: <look-alikes>`. The definition and
the look-alikes are reused for the labels.

## Results: `outputs/runs/<time>_<action>/`

| File | Content |
|---|---|
| `videos.csv` | Every video found, with `relevant`, `reason`, `visual_score`, `review_status` (`approved` = downloaded) |
| `plan.json` | Concept, definition, hard negatives and queries the search used |
| `videos/<id>.mp4` | The downloaded videos |
| `labels.csv` | Per video: `positive`, `max_score`, `positive_seconds`, `segments` (JSON `[[start, end, score], ...]`) |
| `windows.csv` | p(yes) of every window, to choose another threshold |
| `segments/<id>_<start>-<end>.mp4` | **The data:** a clip of every segment where the action was found |
| `label_prompt.txt`, `summary.json` | The exact labelling question; counts |

## Other commands

```bash
python3 run_pipeline.py --yes "find 20 videos of ..."      # no review question: approve the list as found
python3 run_pipeline.py --resume outputs/runs/<run>        # finish a stopped run (only the missing steps run)
python3 run_pipeline.py --stop-models                      # stop the model containers
```

## Settings (`pipeline.yaml`)

- `models.<name>`: `image`, `weights` (a Hugging Face repo id such as `Qwen/Qwen3-VL-8B-Instruct`, or a model
  directory / Hugging Face snapshot dir), `gpu`, `port`,
  `gpu_memory_utilization`, extra vLLM `args`. Containers are named `<docker.name_prefix>-<name>`.
  A busy GPU is refused before anything starts.
- `hf_home`: the Hugging Face cache for repo-id weights (empty: `$HF_HOME`, else `~/.cache/huggingface`). A model
  already in it is loaded offline from its snapshot; otherwise vLLM downloads it there on the first start
  (set `HF_TOKEN` for gated models).
- `use`: which model does the search, the thumbnail check and the labels. Each model needs its own GPU, or one
  GPU with room for both (lower `gpu_memory_utilization`).
- `stop_models_when_done: false` keeps the models up between prompts (start-up takes ~5 min).
- `label.threshold`, `label.window_s`, `search.thumbnail_min`, `download.max_gb`.

**"Sign in to confirm you're not a bot"**: YouTube refuses downloads from this machine's IP. Put a `cookies.txt`
(Netscape format, exported from a browser logged in to YouTube, ideally a spare account) in `download.cookies`, or a
proxy in `download.proxy`, then `--resume` the run. The search and the thumbnail check still work while it is blocked.

## Relation to the rest of the repo

The search is the scraper agent (`agents/yt_scraper`). The labelling is a simple version of the engine's
(`autolabel`, see the main README): the same 8 s / 4 fps window cut, p(yes) from the first answer token, and the same
default model (Reviso), but a plain yes/no question and no QC, human review of doubtful windows, or model re-ranking.
Use the engine when the labels need that review loop.
