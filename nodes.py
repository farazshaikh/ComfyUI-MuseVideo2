"""ComfyUI custom nodes for Meta Muse Video 2 (muse-video-2.0).

Supports both:
  - meta_direct:  Meta Model API (https://api.meta.ai/v1/videos) via MODEL_API_KEY / META_API_KEY
  - comfy_router: Comfy Router  (https://api.comfy.org/v2/models/meta/muse-video-2.0/requests) via COMFY_API_KEY
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import tempfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from PIL import Image

try:
    import folder_paths  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - standalone import outside ComfyUI
    folder_paths = None

META_BASE_URL = "https://api.meta.ai/v1"
COMFY_ROUTER_BASE_URL = "https://api.comfy.org/v2/models/meta/muse-video-2.0"

MAX_REFERENCE_IMAGES = 20
MAX_REFERENCE_AUDIOS = 5
MAX_REFERENCE_VIDEOS = 5

RATIO_TO_SIZE: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "21:9": (1680, 720),
    "4:3": (960, 720),
    "3:4": (720, 960),
    "1:1": (720, 720),
}

_TAG_RE = re.compile(r"@(Image|Audio|Video)(\d+)\b")


def _resolve_api_key(provider: str, api_key: str) -> str:
    key = (api_key or "").strip()
    if key:
        return key
    if provider == "meta_direct":
        for env_name in ("MODEL_API_KEY", "META_API_KEY"):
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        raise ValueError(
            "Meta API key not provided. Pass `api_key` or set MODEL_API_KEY / META_API_KEY."
        )
    if provider == "comfy_router":
        val = os.environ.get("COMFY_API_KEY", "").strip()
        if val:
            return val
        raise ValueError(
            "Comfy Router API key not provided. Pass `api_key` or set COMFY_API_KEY."
        )
    raise ValueError(f"Unsupported provider: {provider}")


def _tensor_to_png_data_url(image_tensor: torch.Tensor) -> str:
    arr = image_tensor.detach().cpu().clamp(0.0, 1.0).numpy()
    if arr.ndim == 4:
        arr = arr[0]
    arr_u8 = (arr[..., :3] * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _audio_to_wav_data_url(audio: dict[str, Any]) -> str:
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    if isinstance(waveform, torch.Tensor):
        wf = waveform.detach().cpu().float().numpy()
    else:
        wf = np.asarray(waveform, dtype=np.float32)
    # ComfyUI AUDIO waveform shape is [B, C, T]
    if wf.ndim == 3:
        wf = wf[0]
    elif wf.ndim == 1:
        wf = wf[None, :]
    channels = int(wf.shape[0])
    interleaved = np.clip(wf.T, -1.0, 1.0)
    pcm16 = (interleaved * 32767.0).round().astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _normalize_video_for_muse(video_path: str, ratio: str) -> str:
    """Conform a local video to Muse Video 2's strict 720p ratio, 24fps, no-rotation rules."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src}")
    w, h = RATIO_TO_SIZE[ratio]
    out_fd, out_path = tempfile.mkstemp(prefix="muse_in_", suffix=".mp4")
    os.close(out_fd)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vf",
        f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps=24",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-metadata:s:v:0",
        "rotate=0",
        out_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        try:
            os.remove(out_path)
        except OSError:
            pass
        raise RuntimeError(f"ffmpeg normalization failed for {src}: {res.stderr[-500:]}")
    return out_path


def _upload_meta_file(file_path: str, api_key: str, base_url: str) -> str:
    headers = {"Authorization": f"Bearer {api_key}"}
    with open(file_path, "rb") as f:
        resp = requests.post(
            f"{base_url.rstrip('/')}/files",
            headers=headers,
            files={"file": (Path(file_path).name, f, "video/mp4")},
            data={"purpose": "user_data"},
            timeout=180,
        )
    if not resp.ok:
        raise RuntimeError(f"Meta Files API upload failed ({resp.status_code}): {resp.text[:500]}")
    data = resp.json()
    file_id = data.get("id")
    if not file_id:
        raise RuntimeError(f"Meta Files API returned no file id: {data}")
    return str(file_id)


def _video_ref_spec(
    raw_ref: str,
    ratio: str,
    provider: str,
    api_key: str,
    base_url: str,
    temp_files: list[str],
) -> dict[str, str]:
    ref = raw_ref.strip()
    if ref.startswith("video_id:"):
        return {"video_id": ref.split(":", 1)[1].strip()}
    if ref.startswith("file_id:"):
        return {"file_id": ref.split(":", 1)[1].strip()}
    if ref.startswith("video_"):
        return {"video_id": ref}
    if ref.startswith("file-"):
        return {"file_id": ref}
    if ref.startswith(("http://", "https://", "data:")):
        return {"video_url": ref}

    # Local path: normalize to 24fps + exact 720p ratio
    norm_path = _normalize_video_for_muse(ref, ratio)
    temp_files.append(norm_path)
    if provider == "meta_direct":
        file_id = _upload_meta_file(norm_path, api_key, base_url)
        return {"file_id": file_id}
    # Comfy Router accepts video_url (or base64 data URL within body limit)
    raw_bytes = Path(norm_path).read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return {"video_url": f"data:video/mp4;base64,{b64}"}


def _validate_prompt_tags(
    prompt: str, n_images: int, n_audios: int, n_videos: int
) -> None:
    limits = {"Image": n_images, "Audio": n_audios, "Video": n_videos}
    for kind, idx_str in _TAG_RE.findall(prompt):
        idx = int(idx_str)
        count = limits[kind]
        if idx < 1 or idx > count:
            raise ValueError(
                f"Prompt references @{kind}{idx}, but only {count} {kind.lower()} reference(s) were supplied."
            )


def _get_output_dir() -> Path:
    if folder_paths is not None:
        out_dir = Path(folder_paths.get_output_directory())
    else:
        out_dir = Path(tempfile.gettempdir()) / "comfyui_muse_video_2"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _decode_mp4_to_tensors(mp4_path: str) -> tuple[torch.Tensor, dict[str, Any]]:
    """Decode MP4 into ComfyUI IMAGE [N, H, W, 3] float32 and AUDIO {'waveform': [1, C, T], 'sample_rate': sr}."""
    frames: list[np.ndarray] = []
    audio_chunks: list[np.ndarray] = []
    sample_rate = 44100

    try:
        import av  # type: ignore[import-not-found]

        with av.open(mp4_path) as container:
            for frame in container.decode(video=0):
                frames.append(frame.to_ndarray(format="rgb24"))
            if container.streams.audio:
                container.seek(0)
                stream = container.streams.audio[0]
                sample_rate = int(stream.rate or 44100)
                for aframe in container.decode(audio=0):
                    arr = aframe.to_ndarray()
                    if arr.ndim == 1:
                        arr = arr[None, :]
                    if np.issubdtype(arr.dtype, np.integer):
                        max_val = float(np.iinfo(arr.dtype).max)
                        arr = arr.astype(np.float32) / max_val
                    else:
                        arr = arr.astype(np.float32)
                    # PyAV planar audio is (C, T); packed is (1, T*C)
                    if aframe.format.is_packed and stream.channels and stream.channels > 1:
                        arr = arr.reshape(-1, stream.channels).T
                    audio_chunks.append(arr)
    except Exception:
        # Fallback to ffmpeg raw extraction if PyAV isn't available
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0:s=x",
                mp4_path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        w_str, h_str = probe.stdout.strip().split("x")
        w, h = int(w_str), int(h_str)
        raw = subprocess.run(
            ["ffmpeg", "-i", mp4_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True,
            check=True,
        ).stdout
        frame_bytes = w * h * 3
        n_frames = len(raw) // frame_bytes
        arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(
            n_frames, h, w, 3
        )
        frames = [arr[i] for i in range(n_frames)]

    if not frames:
        raise RuntimeError(f"Decoded 0 video frames from {mp4_path}")

    video_tensor = torch.from_numpy(np.stack(frames, axis=0)).float() / 255.0

    if audio_chunks:
        waveform_np = np.concatenate(audio_chunks, axis=1)
        waveform_tensor = torch.from_numpy(waveform_np).unsqueeze(0).float()
    else:
        waveform_tensor = torch.zeros((1, 2, sample_rate), dtype=torch.float32)

    return video_tensor, {"waveform": waveform_tensor, "sample_rate": sample_rate}


def _run_meta_direct(
    payload: dict[str, Any],
    api_key: str,
    base_url: str,
    poll_interval_sec: int,
    timeout_sec: int,
    out_path: Path,
) -> tuple[str, dict[str, Any]]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    root = base_url.rstrip("/")

    create_resp = requests.post(f"{root}/videos", headers=headers, json=payload, timeout=120)
    if not create_resp.ok:
        raise RuntimeError(
            f"Meta Muse Video 2 create failed ({create_resp.status_code}): {create_resp.text[:800]}"
        )
    job = create_resp.json()
    video_id = str(job["id"])

    deadline = time.time() + timeout_sec
    while job.get("status") in ("queued", "in_progress"):
        if time.time() > deadline:
            raise TimeoutError(
                f"Muse Video 2 job {video_id} timed out after {timeout_sec}s (status={job.get('status')})."
            )
        time.sleep(max(2, poll_interval_sec))
        poll = requests.get(f"{root}/videos/{video_id}", headers=headers, timeout=60)
        if not poll.ok:
            raise RuntimeError(
                f"Meta Muse Video 2 poll failed ({poll.status_code}): {poll.text[:500]}"
            )
        job = poll.json()

    if job.get("status") != "completed":
        err = job.get("error") or {}
        raise RuntimeError(
            f"Muse Video 2 job {video_id} failed: code={err.get('code')} message={err.get('message') or job}"
        )

    dl = requests.get(
        f"{root}/videos/{video_id}/content",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=300,
    )
    if not dl.ok:
        raise RuntimeError(f"Failed downloading video {video_id} ({dl.status_code}): {dl.text[:400]}")
    out_path.write_bytes(dl.content)
    return video_id, job


def _run_comfy_router(
    payload: dict[str, Any],
    api_key: str,
    base_url: str,
    poll_interval_sec: int,
    timeout_sec: int,
    out_path: Path,
) -> tuple[str, dict[str, Any]]:
    router_payload = dict(payload)
    router_payload.pop("model", None)  # supplied from path on Comfy Router
    root = base_url.rstrip("/")
    headers = {
        "X-API-Key": api_key,
        "Idempotency-Key": str(uuid.uuid4()),
        "Content-Type": "application/json",
    }

    submit = requests.post(f"{root}/requests", headers=headers, json=router_payload, timeout=120)
    if not submit.ok:
        raise RuntimeError(
            f"Comfy Router submit failed ({submit.status_code}): {submit.text[:800]}"
        )
    admitted = submit.json()
    request_id = admitted.get("request_id")
    if not request_id:
        raise RuntimeError(f"Comfy Router returned no request_id: {admitted}")

    poll_headers = {"X-API-Key": api_key}
    deadline = time.time() + timeout_sec
    while True:
        if time.time() > deadline:
            raise TimeoutError(f"Comfy Router request {request_id} timed out after {timeout_sec}s.")
        status_resp = requests.get(
            f"{root}/requests/{request_id}/status", headers=poll_headers, timeout=60
        )
        if not status_resp.ok:
            raise RuntimeError(
                f"Comfy Router status failed ({status_resp.status_code}): {status_resp.text[:500]}"
            )
        st_data = status_resp.json()
        status = str(st_data.get("status", "")).upper()
        if status == "COMPLETED":
            break
        if status in ("FAILED", "CANCELLED", "CANCELED"):
            raise RuntimeError(f"Comfy Router request {request_id} {status}: {st_data}")
        retry_after = status_resp.headers.get("Retry-After")
        wait_s = int(float(retry_after)) if retry_after else max(2, poll_interval_sec)
        time.sleep(max(2, wait_s))

    res_resp = requests.get(f"{root}/requests/{request_id}", headers=poll_headers, timeout=120)
    if not res_resp.ok:
        raise RuntimeError(
            f"Comfy Router collect failed ({res_resp.status_code}): {res_resp.text[:500]}"
        )
    job = res_resp.json()
    if job.get("status") == "failed":
        err = job.get("error") or {}
        raise RuntimeError(f"Muse Video 2 failed: {err.get('code')} - {err.get('message')}")
    url = job.get("url")
    if not url:
        raise RuntimeError(f"Comfy Router response missing signed video `url`: {job}")

    dl = requests.get(url, timeout=300)
    if not dl.ok:
        raise RuntimeError(f"Failed downloading signed MP4 ({dl.status_code})")
    out_path.write_bytes(dl.content)
    return str(job.get("id") or request_id), job


class MuseVideo2ImagePack:
    """Pack up to 8 IMAGE inputs (individual or batched) into a single IMAGE batch for MuseVideo2Generate."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_1": ("IMAGE",),
            },
            "optional": {
                f"image_{i}": ("IMAGE",) for i in range(2, 9)
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "pack"
    CATEGORY = "Meta/Muse Video 2"

    def pack(self, image_1: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor]:
        tensors = [image_1] + [kwargs[f"image_{i}"] for i in range(2, 9) if kwargs.get(f"image_{i}") is not None]
        # Resize to match image_1 spatial dims only when packing into one tensor batch
        target_h, target_w = int(tensors[0].shape[1]), int(tensors[0].shape[2])
        aligned: list[torch.Tensor] = []
        for t in tensors:
            if t.shape[1] != target_h or t.shape[2] != target_w:
                t_nchw = t[..., :3].permute(0, 3, 1, 2)
                t_nchw = torch.nn.functional.interpolate(
                    t_nchw, size=(target_h, target_w), mode="bilinear", align_corners=False
                )
                aligned.append(t_nchw.permute(0, 2, 3, 1))
            else:
                aligned.append(t[..., :3])
        return (torch.cat(aligned, dim=0),)


class MuseVideo2Generate:
    """Generate, continue, or edit 4-30s 720p videos with synchronized audio via Meta Muse Video 2 (muse-video-2.0)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Shot description with optional @Image1..20, @Audio1..5, @Video1..5 tags and dialogue in quotes.",
                    },
                ),
                "provider": (["meta_direct", "comfy_router"], {"default": "meta_direct"}),
                "duration": ("INT", {"default": 10, "min": 4, "max": 30, "step": 1}),
                "ratio": (list(RATIO_TO_SIZE.keys()), {"default": "16:9"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
            },
            "optional": {
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional API key override. Defaults to MODEL_API_KEY / META_API_KEY (meta_direct) or COMFY_API_KEY (comfy_router).",
                    },
                ),
                "base_url": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional custom API base URL override.",
                    },
                ),
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "image_5": ("IMAGE",),
                "image_6": ("IMAGE",),
                "audio_1": ("AUDIO",),
                "audio_2": ("AUDIO",),
                "audio_3": ("AUDIO",),
                "audio_4": ("AUDIO",),
                "audio_5": ("AUDIO",),
                "previous_video_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "video_id from a prior MuseVideo2Generate node to continue from its final frame.",
                    },
                ),
                "previous_video_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Local MP4/MOV path (or URL) to continue from its final frame (auto-conformed to 720p 24fps).",
                    },
                ),
                "reference_video_paths": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Up to 5 newline-separated local MP4/MOV paths, URLs, or video_id:... entries for @Video1..5.",
                    },
                ),
                "safety_identifier": ("STRING", {"default": ""}),
                "poll_interval_sec": ("INT", {"default": 10, "min": 2, "max": 60}),
                "timeout_sec": ("INT", {"default": 600, "min": 60, "max": 1800}),
                "save_prefix": ("STRING", {"default": "muse_video_2"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("frames", "audio", "video_path", "video_id", "info_json")
    FUNCTION = "generate"
    CATEGORY = "Meta/Muse Video 2"

    def generate(
        self,
        prompt: str,
        provider: str,
        duration: int,
        ratio: str,
        seed: int,
        api_key: str = "",
        base_url: str = "",
        image_1: torch.Tensor | None = None,
        image_2: torch.Tensor | None = None,
        image_3: torch.Tensor | None = None,
        image_4: torch.Tensor | None = None,
        image_5: torch.Tensor | None = None,
        image_6: torch.Tensor | None = None,
        audio_1: dict[str, Any] | None = None,
        audio_2: dict[str, Any] | None = None,
        audio_3: dict[str, Any] | None = None,
        audio_4: dict[str, Any] | None = None,
        audio_5: dict[str, Any] | None = None,
        previous_video_id: str = "",
        previous_video_path: str = "",
        reference_video_paths: str = "",
        safety_identifier: str = "",
        poll_interval_sec: int = 10,
        timeout_sec: int = 600,
        save_prefix: str = "muse_video_2",
    ) -> tuple[torch.Tensor, dict[str, Any], str, str, str]:
        del seed  # cache-busting input for ComfyUI graph execution
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("`prompt` must not be empty.")

        resolved_key = _resolve_api_key(provider, api_key)
        resolved_base = (base_url or "").strip() or (
            META_BASE_URL if provider == "meta_direct" else COMFY_ROUTER_BASE_URL
        )

        # Collect reference images (unrolling any batched IMAGE tensors, up to 20)
        ref_images: list[dict[str, str]] = []
        for img_input in (image_1, image_2, image_3, image_4, image_5, image_6):
            if img_input is None:
                continue
            if img_input.ndim == 4:
                for b in range(int(img_input.shape[0])):
                    ref_images.append({"image_url": _tensor_to_png_data_url(img_input[b])})
            else:
                ref_images.append({"image_url": _tensor_to_png_data_url(img_input)})
        if len(ref_images) > MAX_REFERENCE_IMAGES:
            raise ValueError(
                f"Muse Video 2 supports at most {MAX_REFERENCE_IMAGES} reference images; got {len(ref_images)}."
            )

        # Collect reference audios (up to 5)
        ref_audios: list[dict[str, str]] = []
        for aud_input in (audio_1, audio_2, audio_3, audio_4, audio_5):
            if aud_input is not None:
                ref_audios.append({"audio_url": _audio_to_wav_data_url(aud_input)})
        if len(ref_audios) > MAX_REFERENCE_AUDIOS:
            raise ValueError(
                f"Muse Video 2 supports at most {MAX_REFERENCE_AUDIOS} reference audios; got {len(ref_audios)}."
            )

        ref_video_lines = [
            line.strip() for line in (reference_video_paths or "").splitlines() if line.strip()
        ]
        if len(ref_video_lines) > MAX_REFERENCE_VIDEOS:
            raise ValueError(
                f"Muse Video 2 supports at most {MAX_REFERENCE_VIDEOS} reference videos; got {len(ref_video_lines)}."
            )

        _validate_prompt_tags(clean_prompt, len(ref_images), len(ref_audios), len(ref_video_lines))

        temp_files: list[str] = []
        try:
            payload: dict[str, Any] = {
                "model": "muse-video-2.0",
                "prompt": clean_prompt,
                "duration": int(duration),
                "ratio": ratio,
                "resolution": "720p",
            }
            if ref_images:
                payload["reference_images"] = ref_images
            if ref_audios:
                payload["reference_audios"] = ref_audios
            if ref_video_lines:
                payload["reference_videos"] = [
                    _video_ref_spec(line, ratio, provider, resolved_key, resolved_base, temp_files)
                    for line in ref_video_lines
                ]

            prev_ref = (previous_video_id or "").strip() or (previous_video_path or "").strip()
            if prev_ref:
                payload["previous_video"] = _video_ref_spec(
                    prev_ref, ratio, provider, resolved_key, resolved_base, temp_files
                )
            if (safety_identifier or "").strip():
                payload["safety_identifier"] = safety_identifier.strip()[:64]

            out_dir = _get_output_dir()
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_path = out_dir / f"{save_prefix}_{ts}_{uuid.uuid4().hex[:6]}.mp4"

            if provider == "meta_direct":
                video_id, job_info = _run_meta_direct(
                    payload, resolved_key, resolved_base, poll_interval_sec, timeout_sec, out_path
                )
            else:
                video_id, job_info = _run_comfy_router(
                    payload, resolved_key, resolved_base, poll_interval_sec, timeout_sec, out_path
                )
        finally:
            for tmp in temp_files:
                try:
                    os.remove(tmp)
                except OSError:
                    pass

        frames, audio = _decode_mp4_to_tensors(str(out_path))
        return (frames, audio, str(out_path), video_id, json.dumps(job_info, indent=2))


NODE_CLASS_MAPPINGS = {
    "MuseVideo2Generate": MuseVideo2Generate,
    "MuseVideo2ImagePack": MuseVideo2ImagePack,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MuseVideo2Generate": "Meta Muse Video 2 (muse-video-2.0)",
    "MuseVideo2ImagePack": "Meta Muse Video 2 Image Pack",
}
