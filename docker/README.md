# Model containers (one GPU: GPU1 by default, `AUTOLABEL_GPU`)

Every library model is reached through one contract (`autolabel/models/contract.py`): `POST /infer`,
`GET /health`, `GET /manifest`. Two kinds of containers implement it:

* **autolabel model server**: `python -m autolabel.models.server --model <registry id>`. One generic FastAPI app
  loads the model's adapter (`autolabel/models/adapters/`) and serves it. Used by SigLIP, CLIP and Grounding-DINO.
* **vLLM** (`vllm serve`, OpenAI API): the VLMs. The orchestrator talks to them through the in-process
  `VLMAdapter` (`autolabel/models/adapters/vlm.py`), which turns `/infer` requests into chat completions.

Both use the local image `vllm/vllm-openai:v0.12.0` (it already has torch, transformers, fastapi and uvicorn).
The autolabel code is bind-mounted from the repo, so nothing is built or pulled (`pull_policy: never`).

## Services

| service | registry id | host port | planned (`gpu_mem_gb`) | measured on GPU1 | start-up | profile |
|---|---|---|---|---|---|---|
| siglip | siglip-so400m | 8101 | 4 GB | 2.2 GB idle, 3.8 GB after embedding | ~20 s | default |
| gdino | gdino-base | 8102 | 8 GB | 1.3 GB idle, **7.7 GB after detection** | ~20 s | default |
| clip | clip-vit-l14 | 8103 | 3 GB | not measured | | extra |
| qwen3vl | qwen3vl-8b | 8021 (`/v1`) | 26 GB (`--gpu-memory-utilization 0.55`) | 20.2 GB idle, 24.0 GB under load | ~2 min | default |
| internvl | internvl3.5-8b | 8022 (`/v1`) | 33 GB (0.7) | 31.0 GB | ~1.5 min | extra |
| qwen25vl | qwen2.5vl-7b | 8023 (`/v1`) | 33 GB (0.7) | 30.2 GB | ~1.5 min | extra |

Box / mask labelling services (profile `boxes`, measured 2026-10-07 on GPU1 with 640x360 frames):

| service | registry id | host port | `gpu_mem_gb` | measured | latency (warm) |
|---|---|---|---|---|---|
| mmgdino | mmgdino-large | 8104 | 11 | 10.5 GB at batch 1 (35 GB at batch 4) | ~0.45 s/frame |
| owlv2 | owlv2-large | 8105 | 7 | 6.5 GB at batch 1 (19 GB at batch 4) | ~0.47 s/frame |
| owlv2b | owlv2-base | 8106 | 8 | 7.4 GB at batch 4 | ~0.19 s/frame |
| sam3 | sam3 (image `sam3:latest`) | 8107 | 7 | 6.2 GB after box + text prompts | ~0.1 s/frame (box prompts or text concepts), healthy in ~15 s |

transformers 4.57 has no SAM3 classes, so the sam3 service runs our model server inside the local `sam3:latest`
image (Meta's sam3 package; its env adds USER/LOGNAME because uid 1008 has no passwd entry there). On the host,
AUTOLABEL_INPROCESS=1 loads the same sam3.pt through ultralytics (box prompts only, 4.0 GB, 0.04 s/box).

Measured 2026-10-02. gdino's caching allocator keeps its detection peak, so the registry plans 8 GB
(3 GB was too low). The default set fits, at 35.6 GB measured.

Ports bind to 127.0.0.1 only. vLLM may read any image or video under `/data` (`--allowed-local-media-path`),
so these endpoints must never face the network.

## GPU1 policy and memory plan

* One GPU is used, GPU1 by default: `deploy.resources.reservations.devices: device_ids: ["1"]` (set `AUTOLABEL_GPU`
  and `resources.gpu` in `configs/runtime.yaml` for another one). Inside a container that GPU is `cuda:0`.
* The L40 has 46 GB. **qwen3vl 26 GB + siglip 4 GB + gdino 8 GB fit together** (38 GB + 2 GB reserve), which is the default labelling
  set. internvl and qwen25vl (33 GB each) need qwen3vl stopped. Only one vLLM container can run at a time.
* `ModelManager.up()` plans memory from the registry's `gpu_mem_gb`, plus `resources.gpu_reserve_mb` (2 GB),
  against nvidia-smi's free memory. If memory is short, it stops this project's services that were not
  requested. It stops the largest first, and only as many as the estimates say are needed. If the measured free
  memory is still short, it stops the rest of them. If that is still not enough, it raises `ResourceError`. It
  never touches other containers. Example: `up(["internvl3.5-8b"])` with the default set running first stops
  qwen3vl. Because gdino holds 7.7 GB, that leaves 34.5 GB free, short of the 35.8 GB needed, so it then stops
  siglip and gdino too.
* Starts are staged. The small servers go first, then each vLLM container on its own. vLLM measures free memory
  while it profiles at start-up, and a neighbour loading at the same moment corrupts that measurement.

## Running

Use `ModelManager` (or `autolabel models ...`, which wraps it):

```python
from autolabel.context import Ctx
from autolabel.models.manager import ModelManager

m = ModelManager(Ctx.load("shaving_face"))
m.up(["siglip-so400m", "gdino-base", "qwen3vl-8b"])   # waits for /health (timeout docker.health_timeout_s)
m.status()                                            # {"gpu": {...}, "models": [{id, service, running, healthy, ...}]}
m.down()                                              # whole project; m.down(["qwen3vl-8b"]) for one model
```

`ModelManager` forwards `AUTOLABEL_DATA` and `AUTOLABEL_RUNTIME`, so the containers use the same data root
(embedding cache: `$AUTOLABEL_DATA/cache/emb/<model>/<video>.npy`) and the same runtime config as the caller.

By hand, **always pass `--profile '*'`**. Without it, `down` silently skips the profile services (clip,
internvl, qwen25vl) and leaves them holding GPU memory:

```bash
cd /opt/autolabel
AUTOLABEL_DATA=$PWD/data docker compose -f docker/docker-compose.models.yml -p autolabel --profile '*' up -d siglip gdino qwen3vl
docker compose -f docker/docker-compose.models.yml -p autolabel --profile '*' ps
docker compose -f docker/docker-compose.models.yml -p autolabel --profile '*' logs --tail 30 qwen3vl
docker compose -f docker/docker-compose.models.yml -p autolabel --profile '*' down    # then: nvidia-smi --id=1 shows 0 MiB
```

`up()` for the default set took 143 s: siglip and gdino were healthy after about 20 s, then qwen3vl started on
its own. vLLM loads, compiles and profiles at every start.

vLLM 0.12 warns that the `--model` flag will be removed in v0.13. If you upgrade the image, pass the model path
as the first positional argument of `vllm serve` instead.

## VLM notes

* vLLM samples video at **2 fps** unless told otherwise. `VLMAdapter` always sends
  `extra_body={"mm_processor_kwargs": {"fps": 4}}`, as the project rule requires (>= 4 fps). Measured on a 4 s,
  360p clip with the shaving_face prompt: 2017 prompt tokens at fps 4, against 1105 at fps 2 and 1105 with no
  kwargs. The video part alone is about 1.8k tokens against 0.9k.
* Images mode (16 frames as separate images) costs about 1.9x the tokens of video mode for Qwen3-VL (3764 vs 2017
  per window). Use it for models without video support (InternVL).
* Throughput: Qwen3-VL scores about 3 windows/s in video mode at concurrency 16 (37 windows in 11.7 s).
* Media are sent as `file://` URLs of absolute paths under `/data`. The vLLM containers mount `/data`
  read-only.
* The score is p(yes) from the answer's top-10 logprobs, not the yes/no text.

## Adding a model

1. **Adapter**: subclass `autolabel.models.adapters.base.Adapter` and implement the task methods. Each one returns
   `(list[WindowResult], artifacts_dict)`. Register it in `ADAPTERS` in `adapters/base.py`. Load weights in
   `__init__` from the local HF cache. Containers run with `HF_HUB_OFFLINE=1`, because the box shares one
   100 Mbps link, so download weights once and only with approval.
2. **Registry entry** in `configs/registry.yaml`: `kind: http`, `adapter`, `version`, `endpoint:
   http://localhost:<port>`, `docker_service`, `tasks`, `roles`, `label_types`, and a realistic `gpu_mem_gb`
   (`ModelManager` plans GPU1 from it). For a vLLM model use `kind: openai_vlm`, `adapter: vlm`, `endpoint:
   http://localhost:<port>/v1` and `params: {served_name, mode: video|images, fps: 4, n_frames, concurrency,
   max_tokens}`.
3. **Compose service** in `docker-compose.models.yml`. Use `<<: *server` with
   `command: ["--model", "<registry id>", "--port", "8000"]`, or `<<: *vllm` with the `vllm serve` flags. Add
   `ports: ["127.0.0.1:<port>:8000"]`, and `profiles: ["extra"]` if it is not part of the default set. Keep the
   GPU1 reservation from the anchors.
4. Smoke-test it: `ModelManager(ctx).up(["<id>"])`, then `curl localhost:<port>/manifest`, then
   `ctx.client("<id>").infer(InferRequest(...))`, then `down`.

Promoted students (`kind: inprocess`, `adapter: student`) need no container. They reuse the feature model's
cached embeddings.

## Standard inference servers (study, opt-in ONNX Runtime prototype)

Should the library move to Triton, ONNX Runtime or Ray Serve instead of one container per model? See
Short version: keep this scheme. The adapter
`onnx_dual_encoder` lets a registry entry serve SigLIP/CLIP on ONNX Runtime through the same generic server
and `/infer` contract (`kind: http`, nothing else changes; commented example in `configs/registry.yaml`).

Measured on GPU1 for SigLIP so400m:
* **Parity**: cosine >= 0.99985 vs torch.
* **CUDA EP**: about half of torch's throughput, 5.2 GB vs 3.0 GB.
* **TensorRT EP**: +10-25% over torch, cosine 0.9978.

No local image has both onnxruntime-gpu and `tokenizers`, so a real service needs a new image (approval).

## Frozen image (optional)

`model_server.Dockerfile` bakes `autolabel/` and `configs/` into the vLLM base image, for reproducible runs or
other hosts. It is not built by default:

```bash
docker build -f docker/model_server.Dockerfile -t autolabel-models:$(git rev-parse --short HEAD) .
```

Set `AUTOLABEL_DATA` at run time. Otherwise the data root resolves inside the image.
