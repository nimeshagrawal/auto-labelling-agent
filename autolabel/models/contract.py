"""The one contract every library model speaks (container or in-process).

POST /infer  InferRequest -> InferResponse
GET  /health {"ok": true, "model_id": ..., "version": ...}
GET  /manifest Manifest (capabilities, inputs, GPU memory)

Tasks
  embed_windows      per-frame embeddings for a video (written to a shared cache path) -> artifacts.frame_emb
  zero_shot_windows  text-prompted score per window (dual encoders)
  zero_shot_images   text-prompted score per image (storyboard tiles)
  detect_boxes       open-vocabulary boxes for text queries: per image (images), per keyframe of each window
                     (params.return_frames) or a crop box per window for the VLM (temporal crops role)
  segment_boxes      box-prompted masks per image (SAM family): params.boxes, one list per image -> RLE masks
  classify_windows   p(concept) per window (+ activity label + attributes) from clips or frames
  text_yesno         p(yes) for text prompts (metadata screening)
  chat_json          free-form JSON answer (spec drafting, planning)
"""
from __future__ import annotations

from pydantic import BaseModel

TASKS = ("embed_windows", "embed_images", "zero_shot_windows", "zero_shot_images", "detect_boxes", "segment_boxes",
         "classify_windows", "text_yesno", "chat_json", "rescore_boxes")


class InferRequest(BaseModel):
    task: str
    video_id: str | None = None
    frames_dir: str | None = None     # 4 fps JPEG frames (absolute path, visible inside containers)
    clips_dir: str | None = None      # one clip per window, {i:05d}.mp4
    fps: int = 4
    windows: list[tuple[float, float]] = []
    window_ids: list[int] = []        # index of each window on the video's window grid
    images: list[str] = []
    texts: list[str] = []
    params: dict = {}
    files: dict[str, str] = {}        # image path -> base64 bytes, for a model server on another machine


class WindowResult(BaseModel):
    t0: float | None = None
    t1: float | None = None
    score: float | None = None
    label: str | None = None
    attributes: dict = {}
    text: str | None = None


class InferResponse(BaseModel):
    model_id: str
    version: str
    task: str
    results: list[WindowResult] = []
    artifacts: dict = {}
    timing_s: float = 0.0
    n_items: int = 0


class Manifest(BaseModel):
    model_id: str
    version: str
    kind: str
    adapter: str
    tasks: list[str]
    roles: list[str]
    label_types: list[str]
    gpu_mem_gb: float
    inputs: dict = {}
    params: dict = {}
