# ComfyUI-MuseVideo2

Standalone ComfyUI custom nodes for **Meta Muse Video 2 (`muse-video-2.0`)** — 4–30s 720p cinematic video generation with synchronized native audio, up to **20 reference images**, **5 reference audio clips**, **5 reference videos**, and shot-to-shot **`previous_video`** continuation.

Supports **both** backends out of the box (no Comfy.org Partner Proxy lock-in):
- **`meta_direct`** — Meta Model API (`https://api.meta.ai/v1/videos`) using `MODEL_API_KEY` or `META_API_KEY`
- **`comfy_router`** — Comfy Router (`https://api.comfy.org/v2/models/meta/muse-video-2.0/requests`) using `COMFY_API_KEY`

## Nodes

### `MuseVideo2Generate` (*Meta Muse Video 2 (muse-video-2.0)*)
- **Inputs:** `prompt` (with `@Image1..20`, `@Audio1..5`, `@Video1..5` tag validation), `provider`, `duration` (`4–30s`), `ratio` (`16:9`, `9:16`, `21:9`, `4:3`, `3:4`, `1:1`), optional `image_1..image_6` (accepts batched `IMAGE` tensors up to 20 total), optional `audio_1..audio_5` (native ComfyUI `AUDIO`), `previous_video_id` (zero-upload chaining from a prior node), `previous_video_path` (auto-conformed via `ffmpeg` to exact 720p ratio + 24fps + rotation stripped), `reference_video_paths`.
- **Outputs:** `(frames: IMAGE, audio: AUDIO, video_path: STRING, video_id: STRING, info_json: STRING)` — plugs directly into `VHS_VideoCombine`, `CineVSR`, or another `MuseVideo2Generate` (`previous_video_id`).

### `MuseVideo2ImagePack` (*Meta Muse Video 2 Image Pack*)
- Packs up to 8 `IMAGE` inputs into a single `IMAGE` batch to easily feed up to 20 reference images into `MuseVideo2Generate`.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/farazshaikh/ComfyUI-MuseVideo2.git
pip install -r ComfyUI-MuseVideo2/requirements.txt
```

Set `MODEL_API_KEY` (or `META_API_KEY`) for Meta Direct, or `COMFY_API_KEY` for Comfy Router, or pass `api_key` directly on the node.
