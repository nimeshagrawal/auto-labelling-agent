# Agents

Multi-agent auto-labelling system on LangChain and LangGraph.

```
                     Main agent  (agents/main)
           /                     |                      \
 YT scraper agent          Labeling agent             next agent ...
 (agents/yt_scraper)       (agents/labeling)          (agents/<name>)
        |                        |
 scraper tool              engine tool  --HTTP-->  autolabel.service on the GPU host
 (yt-dlp search)           (docs/ENGINE_API.md)    (download, label, QC, review, feedback, re-rank)
```

## Folder layout

```
agents/
  main/                  # talks to the user, delegates to sub-agents
    agent.py             # SUBAGENTS list + system prompt
    __main__.py          # python -m agents.main
    tests/
  yt_scraper/            # request -> search plan -> YouTube search -> rule filter -> LLM screen -> thumbnail check (-> more queries) -> CSV -> review
    agent.py
    tools.py             # scraper tool
    __main__.py
    tests/
  labeling/              # reviewed CSV -> estimate -> approve download -> ingest -> label -> review doubtful windows
    agent.py             #   -> feedback + re-rank -> labels CSV
    tools.py             # engine tool (HTTP client for autolabel.service)
    __main__.py
    tests/
  tests/                 # end-to-end pipeline tests (main -> yt_scraper -> labeling)
common/                  # shared by all agents: llm.py, messages.py (review gate helpers), cli.py
langgraph.json           # every agent is its own graph on the server
docker-compose.yml       # Postgres pg18 + agent server (:2026) + chat UI (:3000)
Dockerfile, Dockerfile.ui
```

## Rules that keep agents independent

1. **One folder per agent.** It holds `agent.py` (the graph), `tools.py` (its tools), `__main__.py` and `tests/`. An agent never imports another agent. Only `agents/main` knows the others.
2. **Same contract for every agent.** Messages go in and messages come out. The final message states the result, including file paths. Each agent's `__init__.py` exports `NAME`, `DESCRIPTION`, `build()` and `graph`.
3. **Review gates use one shape.** They go through `common.messages.review_request()` and are answered with `{"decisions": [{"type": "approve" | "edit" | "reject"}]}`. The chat UI shows them as buttons, and they work the same when an agent runs alone or under the main agent.
4. **Shared code only in `common/`:** the LLM choice, message helpers and the terminal runner.

## Run an agent on its own

```bash
docker compose up -d postgres
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env && set -a && . ./.env && set +a
export LLM_BASE_URL=http://localhost:11434/v1 AUTOLABEL_URL=http://localhost:9001   # host addresses

.venv/bin/python -m agents.yt_scraper "find 50 videos of men shaving their face"
.venv/bin/python -m agents.labeling "label outputs/shaving_face_20261001-120000.csv"
.venv/bin/python -m agents.main "build a face-shaving dataset of 50 videos"
.venv/bin/python -m agents.yt_scraper --thread <id>        # answer a paused review later
```

On the server, each agent is also its own assistant: `main`, `yt_scraper` and `labeling`.

## Engine

`labeling` drives the auto-labelling engine (`autolabel/`) over HTTP; it never imports it, because the agent
container has no torch or GPU code. The contract is [`docs/ENGINE_API.md`](../docs/ENGINE_API.md). Start the engine
on the GPU host:

```bash
python3 -m autolabel.service --port 9001     # set AUTOLABEL_TOKEN on both sides to require a token
```

The agent finds it at `AUTOLABEL_URL` and labels the concept in
`AUTOLABEL_CONCEPT` (default `shaving_face`; a request can say `concept: <name>`). The bundled `shaving_face` spec
pins `selection: {mode: few_shot}`, which needs seed GT: without your own GT set it to `auto` (zero-shot start)
or label another concept. The engine's host settings (GPU, mounts, weights) are in the main README under
"Configure for your machine". Its two review gates:

- **approve_download** always comes first when anything needs downloading, including videos with no known
  duration (they add 0 GB to the estimate but still download; the card lists them). It shows the videos, minutes, estimated GB and which cap blocks: `approve_gb` lifts the run cap only, never
  the daily cap (remove videos or wait). Approve, edit `approve_gb` / `remove_ids`, or reject to download nothing.
- **review_labels** shows the windows QC could not settle. The review CSV is saved next to the input CSV as
  `<input>_review.csv`: fill its `verdict` column (yes / no / unsure / a concept label) and approve, or edit with
  inline `verdicts` `{task_id: label}` (`accept_partial` continues with the answers so far, also with no new
  ones once some windows are answered). Reject leaves the review pending; resume the same chat later.
  Box / mask concepts have no window CSV: answer the engine's box review file with `autolabel boxes review-import`.

If another round is open (409), the agent reads the concept's loop: a round waiting for review goes to the review
gate, a stopped or failed one is resumed first; then it labels only the CSV's videos that round did not label.
Each engine job is sent once and then polled, so a restarted chat waits on the same job instead of queueing it again.
Input rows: `review_status` blank or any case of `approved` is approved; a missing `video_id` is read from a YouTube
url; rows with neither are reported and skipped.

The result is `<input>_labels.csv` with columns `video_id, url, title, positive_label, positive, max_confidence,
positive_seconds, pending_review, segments, error` (the same for every concept; `segments` is JSON). The final
message says which model pipeline labelled it and whether the review feedback switched it.

## Run everything with Docker

### 1. One-time: let Docker containers reach Ollama

By default Ollama listens only on `127.0.0.1`, which containers can't reach. Its default context window is also too small for the screening prompts. 8192 tokens is enough for them and still fits a 4 GB laptop GPU. With 16384, `ollama ps` showed the model running partly on the CPU, which made it several times slower.

```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
printf '[Service]\nEnvironment="OLLAMA_HOST=0.0.0.0:11434"\nEnvironment="OLLAMA_CONTEXT_LENGTH=8192"\n' \
  | sudo tee /etc/systemd/system/ollama.service.d/override.conf
sudo systemctl daemon-reload
sudo systemctl restart ollama

ss -ltn | grep 11434                          # expect *:11434 or 0.0.0.0:11434
curl -s http://<docker-bridge-ip>:11434/api/tags   # e.g. 172.17.0.1; expect JSON listing your model, e.g. qwen3.5:2b
```

If you use `sudo systemctl edit ollama` instead, type the lines above the `### Lines below this comment will be discarded` marker, or they are not saved.

`0.0.0.0` also exposes Ollama to your local network. If that's a concern, block port 11434 from outside with your firewall.

### 2. Docker permission

Pick one:

- **Prefix every command with `sudo`:** `sudo docker compose up -d --build`. This needs no setup.
- **One-time group setup**, so you can run `docker` without `sudo`:

  ```bash
  sudo usermod -aG docker $USER
  newgrp docker      # applies to this terminal; log out and back in to apply everywhere
  docker ps          # works without sudo
  ```

  Membership in the `docker` group is root-equivalent on this machine.

### 3. Configure and start

```bash
cd auto-labelling-agent
cp .env.example .env     # defaults: Ollama at host.docker.internal:11434, LLM_MODEL=qwen3.5:2b
mkdir -p outputs
docker compose up -d --build          # first build takes a few minutes (mostly the UI)
docker compose ps                     # postgres, agent, ui should be running / healthy
```

Settings in `.env`:

| Variable | Default | Change when |
| --- | --- | --- |
| `LLM_BASE_URL` | `http://host.docker.internal:11434/v1` | vLLM: `http://host.docker.internal:8000/v1` |
| `LLM_MODEL` | `qwen3.5:2b` | You pull a different Ollama model (`ollama list`) |
| `MODEL_BACKEND` | `openai` | `gemini`, plus `GOOGLE_API_KEY` |
| `AUTOLABEL_URL` | `http://host.docker.internal:9001` | The engine (`autolabel.service`) runs elsewhere |
| `AUTOLABEL_CONCEPT` | `shaving_face` | You label another concept from `configs/concepts/` |
| `SCRAPER_VISUAL` | `1` | `0` turns off the scraper's thumbnail check (it needs an LLM that accepts images) |
| `SCRAPER_VISUAL_MIN` | `0.9` | Lower keeps more videos with fewer hands-on frames |
| `VISION_LLM_BASE_URL`, `VISION_LLM_MODEL` | `LLM_BASE_URL`, `LLM_MODEL` | The thumbnail check should use another vision model |
| `PUBLIC_API_URL` | `http://localhost:2026` | Others open the UI from other machines; then run `docker compose up -d --build ui` |

### 4. Use it

Open **http://localhost:3000**. The UI talks to the main agent. Try "find 20 videos of men shaving their face". When the scraper reaches its review, a card appears with three choices:

- **Approve** keeps every relevant row.
- **Edit** takes comma-separated `remove_ids` and/or `add_ids`.
- **Reject** with a message, e.g. "no product reviews or ads, only real shaving". The scraper starts again with that feedback: it re-plans the queries, screens with your feedback as a rule, never shows the rejected videos again and writes a new CSV. It then asks for review again. After 3 rejected rounds it stops (`SCRAPER_MAX_ROUNDS` in `.env`).

After the review, the main agent continues with labelling: it asks before downloading, then asks you to review the
doubtful windows (see [Engine](#engine)). CSVs land in `./outputs`.

To run a single agent, open the UI settings and set the assistant ID to `yt_scraper` or `labeling`.

Labelling needs the engine at `AUTOLABEL_URL`. If it is not running, the labeling agent says so and stops before
anything is downloaded. Ask only for videos, or use the `yt_scraper` assistant.

### Where results and reviews are

- **CSV files:** `./outputs/` on this machine, written as soon as screening finishes and before the review. File names use UTC time, for example `..._20261012-050425.csv`. The `relevant`, `confidence` and `reason` columns come from the AI screen. `visual_score` (0-1) and `visual_frames` come from the thumbnail check: YouTube's three auto-generated frames of each text-relevant video, judged one by one; a video with no hands-on frame is set `relevant=False` with reason `visual: no hands-on frame (...)`, and one that could not be checked keeps its text verdict. `review_status` is `pending` until you review, then `approved`, `removed`, `not_relevant` or `rejected`.
- **Reviews:** a paused run waits in its chat. To get back to it, open the UI's thread history (sidebar icon, top left) and click the chat. The review card is at the bottom. You can also open a chat directly: `http://localhost:3000/?threadId=<thread_id>`.
- **Paused chats, from the API:**

  ```bash
  curl -s -X POST localhost:2026/threads/search -H 'content-type: application/json' -d '{"status": "interrupted"}'
  ```

- **Answer a review without the UI:**

  ```bash
  curl -s -X POST localhost:2026/threads/<thread_id>/runs/wait -H 'content-type: application/json' \
    -d '{"assistant_id": "main", "command": {"resume": {"decisions": [{"type": "approve"}]}}}'
  ```

### 5. See what the AI is doing

| Where | What you see |
| --- | --- |
| **Chat UI** (http://localhost:3000) | Each agent's messages: the plan, the search queries, the table of videos found, the review card. Tool calls from the main agent to sub-agents appear as expandable blocks. |
| **Phoenix** (http://localhost:6006) | Every run as a trace tree: main agent, then sub-agent, then each step (`plan_queries`, `search`, `screen` ...). Each LLM call shows the exact prompt, the model's answer, tokens and time. Open the `default` project and click a trace. |
| `docker compose logs -f agent` | Server log: runs started and finished, errors with full stack traces. |
| `journalctl -u ollama -f` | Requests reaching Ollama and how long each took. |
| `ollama ps` | Whether the model runs on the GPU or has spilled to the CPU (slow). |

### 6. Check, debug, stop

```bash
docker compose logs -f agent          # agent server logs: LLM calls, errors
docker compose logs --tail 50 ui
docker compose restart agent          # after editing .env
docker compose up -d --build agent    # after changing agent code
docker compose down                   # stop (Postgres data is kept)
docker compose down -v                # stop and DELETE Postgres data
```

Speed with `qwen3.5:2b` on a laptop GPU: each LLM step takes about 5-50 s. A run of 20 videos takes a few minutes.

## Add a new agent

1. Copy `agents/labeling/` (or `agents/yt_scraper/`) to `agents/<name>/` and change `NAME`, `DESCRIPTION`, the graph and `tools.py`.
2. Add `"<name>": "./agents/<name>/agent.py:graph"` to `langgraph.json` so it runs on its own.
3. Add it to `SUBAGENTS` in `agents/main/agent.py` so the main agent can use it.

## Tests

```bash
.venv/bin/python -m pytest -q    # per-agent tests + end-to-end pipeline; no LLM, no network, no GPU
```

## Not built yet

- **YouTube Data API connector** in `yt_scraper/tools.py`.
- **Transcripts in the screen.**
- **A second search round when there are too few relevant videos.**
- **Login on the server and UI.**
- **Calls to agents running on other servers (A2A).** Today all agents run in one server process.
