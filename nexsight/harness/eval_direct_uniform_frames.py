#!/usr/bin/env python3
"""Evaluate a video model directly on fixed, uniformly sampled video frames."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import requests


from nexsight.answer_grading import (
    effective_answer_spec,
    extract_choice_label,
    judge_answer_spec_prediction,
)


ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
LABEL_RE = re.compile(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])")
FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
FILE_SHA256_LOCK = threading.Lock()
STORYBOARD_SYSTEM_PROMPT = """You are evaluating a direct long-video understanding baseline.
You receive fixed, uniformly sampled storyboard sheets from the entire video.
All sheets and cells are chronological. Each cell has its timestamp burned in.
Answer only from the supplied frames. You have no tools and cannot inspect
additional frames. Do not use outside knowledge or infer the answer from the
order in which choices are listed. Return only the requested concise answer
inside <answer>...</answer> tags."""
FRAME_SYSTEM_PROMPT = """You are evaluating a direct long-video understanding baseline.
You receive fixed, uniformly sampled individual frames from the entire video.
All images are chronological, from the beginning to the end of the video.
Answer only from the supplied frames. You have no tools and cannot inspect
additional frames. Do not use outside knowledge or infer the answer from the
order in which choices are listed. Return only the requested concise answer
inside <answer>...</answer> tags."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_no}")
            yield value


def error_question_ids(path: Path) -> set[str]:
    latest: dict[str, dict[str, Any]] = {}
    for item in iter_jsonl(path):
        question_id = item.get("question_id")
        if question_id:
            latest[str(question_id)] = item
    return {
        question_id
        for question_id, item in latest.items()
        if item.get("status") != "ok"
    }


def append_jsonl(path: Path, value: dict[str, Any], lock: threading.Lock) -> None:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    stat = path.stat()
    cache_key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    with FILE_SHA256_LOCK:
        cached = FILE_SHA256_CACHE.get(cache_key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with FILE_SHA256_LOCK:
        FILE_SHA256_CACHE[cache_key] = value
    return value


def resolve_video_path(videos_root: Path, video_name: str) -> Path:
    raw = Path(video_name.strip())
    if raw.is_absolute():
        return raw
    candidates = [videos_root / raw, videos_root / "videos" / raw, videos_root / "data" / raw]
    if not raw.suffix:
        for base in (videos_root, videos_root / "videos", videos_root / "data"):
            for extension in (".mp4", ".webm", ".mkv", ".mov", ".avi", ".flv", ".ts"):
                candidates.append(base / f"{raw}{extension}")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def fit_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    source_h, source_w = frame.shape[:2]
    scale = min(width / max(1, source_w), height / max(1, source_h))
    resized_w = max(1, int(round(source_w * scale)))
    resized_h = max(1, int(round(source_h * scale)))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    x0 = (width - resized_w) // 2
    y0 = (height - resized_h) // 2
    canvas[y0 : y0 + resized_h, x0 : x0 + resized_w] = resized
    return canvas


def add_timestamp(frame: np.ndarray, timestamp: float, index: int) -> np.ndarray:
    result = frame.copy()
    minutes = int(timestamp // 60)
    seconds = timestamp - minutes * 60
    label = f"#{index:02d}  {minutes:02d}:{seconds:05.2f}"
    cv2.rectangle(result, (0, 0), (195, 28), (0, 0, 0), thickness=-1)
    cv2.putText(result, label, (7, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def select_frame_indices(total_frames: int, num_frames: int, nested_base_frames: int = 0) -> list[int]:
    if total_frames <= 0 or num_frames <= 0:
        raise ValueError("Frame counts must be positive")
    if not nested_base_frames:
        return np.linspace(0, total_frames - 1, num=num_frames, dtype=np.int64).tolist()
    if nested_base_frames > num_frames:
        raise ValueError("--nested-base-frames cannot exceed --num-frames")
    if total_frames < num_frames:
        raise ValueError("Nested sampling requires at least as many source frames as sampled frames")

    selected = set(
        np.linspace(0, total_frames - 1, num=nested_base_frames, dtype=np.int64).tolist()
    )
    if len(selected) != nested_base_frames:
        raise ValueError("Nested base sampling produced duplicate source frame indices")

    # Preserve every base index and fill the largest remaining temporal gap first.
    while len(selected) < num_frames:
        ordered = sorted(selected)
        gaps = [
            (right - left, -left, left, right)
            for left, right in zip(ordered, ordered[1:])
            if right - left > 1
        ]
        if not gaps:
            raise ValueError("Unable to add enough unique nested frame indices")
        _, _, left, right = max(gaps)
        selected.add((left + right) // 2)
    return sorted(selected)


def read_cv2_frame_with_backoff(
    cap: cv2.VideoCapture,
    requested_index: int,
) -> tuple[np.ndarray, int] | None:
    """Read a requested frame, tolerating containers that over-report their tail."""
    attempted: set[int] = set()
    for backoff in (0, 1, 2, 3, 4, 5, 10, 25, 50):
        frame_index = max(0, int(requested_index) - backoff)
        if frame_index in attempted:
            continue
        attempted.add(frame_index)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if ok and frame is not None:
            actual_index = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            return frame, actual_index
    return None


def read_video_frames_pyav(
    video_path: Path,
    num_frames: int,
    nested_base_frames: int = 0,
) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    """Decode uniform frames with PyAV, including software AV1 via libdav1d."""
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on the runtime extras
        raise RuntimeError(
            f"PyAV is required to decode this video but is not installed: {video_path}"
        ) from exc

    container = av.open(str(video_path))
    try:
        if not container.streams.video:
            raise RuntimeError(f"No video stream found in {video_path}")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        fps = float(rate) if rate is not None else 0.0
        if fps <= 0:
            raise RuntimeError(f"Invalid PyAV frame rate for {video_path}: fps={fps}")
        if stream.duration is not None and stream.time_base is not None:
            duration_sec = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration_sec = float(container.duration / av.time_base)
        else:
            raise RuntimeError(f"Invalid PyAV duration for {video_path}")
        if duration_sec <= 0:
            raise RuntimeError(f"Invalid PyAV duration for {video_path}: {duration_sec}")

        estimated_total_frames = max(num_frames, int(round(duration_sec * fps)))
        requested_indices = select_frame_indices(
            estimated_total_frames,
            num_frames,
            nested_base_frames,
        )
        requested_times = [
            min(index / fps, max(0.0, duration_sec - 1.0 / fps))
            for index in requested_indices
        ]

        frames: list[np.ndarray] = []
        timestamps: list[float] = []
        actual_indices: list[int] = []
        for requested_time in requested_times:
            decoded = None
            # Container durations can over-run the final decodable frame. Increasing
            # seek backoff still returns the true tail frame without transcoding.
            for seek_backoff in (0.0, 1.0 / fps, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0):
                seek_time = max(0.0, requested_time - seek_backoff)
                container.seek(
                    max(0, int(seek_time * av.time_base)),
                    any_frame=False,
                    backward=True,
                )
                last_decoded = None
                for frame in container.decode(stream):
                    frame_time = float(frame.time) if frame.time is not None else None
                    if frame_time is None:
                        continue
                    last_decoded = (frame, frame_time)
                    if frame_time + 0.5 / fps >= requested_time:
                        decoded = last_decoded
                        break
                if decoded is None and last_decoded is not None:
                    decoded = last_decoded
                if decoded is not None:
                    break
            if decoded is None:
                raise RuntimeError(
                    f"PyAV failed to decode timestamp {requested_time:.3f} from {video_path}"
                )
            frame, actual_time = decoded
            frames.append(frame.to_ndarray(format="bgr24"))
            timestamps.append(actual_time)
            actual_indices.append(max(0, int(round(actual_time * fps))))

        codec_name = getattr(stream.codec_context, "name", None)
        width = int(stream.codec_context.width or frames[0].shape[1])
        height = int(stream.codec_context.height or frames[0].shape[0])
        return frames, timestamps, {
            "fps": fps,
            "total_frames": estimated_total_frames,
            "duration_sec": duration_sec,
            "width": width,
            "height": height,
            "codec": codec_name,
            "decoder_backend": "pyav",
            "sampling_strategy": "nested_gap_fill" if nested_base_frames else "uniform_linspace",
            "nested_base_frames": nested_base_frames,
            "sampled_frame_indices": actual_indices,
        }
    finally:
        container.close()


def read_video_frames(
    video_path: Path,
    num_frames: int,
    nested_base_frames: int = 0,
) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    fallback_reason: str | None = None
    try:
        if not cap.isOpened():
            fallback_reason = f"Failed to open video: {video_path}"
            return read_video_frames_pyav(video_path, num_frames, nested_base_frames)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or total_frames <= 0:
            fallback_reason = f"Invalid metadata for {video_path}: fps={fps}, frames={total_frames}"
            return read_video_frames_pyav(video_path, num_frames, nested_base_frames)
        indices = select_frame_indices(total_frames, num_frames, nested_base_frames)
        frames: list[np.ndarray] = []
        timestamps: list[float] = []
        actual_indices: list[int] = []
        for frame_index in indices:
            result = read_cv2_frame_with_backoff(cap, frame_index)
            if result is None:
                fallback_reason = f"Failed to decode frame {frame_index} from {video_path}"
                break
            frame, actual_index = result
            frames.append(frame)
            timestamps.append(actual_index / fps)
            actual_indices.append(actual_index)
        if fallback_reason is None:
            return frames, timestamps, {
                "fps": fps,
                "total_frames": total_frames,
                "duration_sec": (actual_indices[-1] if actual_indices else total_frames - 1) / fps,
                "width": width,
                "height": height,
                "decoder_backend": "opencv",
                "sampling_strategy": "nested_gap_fill" if nested_base_frames else "uniform_linspace",
                "nested_base_frames": nested_base_frames,
                "sampled_frame_indices": actual_indices,
            }
    finally:
        cap.release()
    try:
        return read_video_frames_pyav(video_path, num_frames, nested_base_frames)
    except Exception as exc:
        raise RuntimeError(fallback_reason or f"Failed to decode video: {video_path}") from exc


def build_storyboards(
    video_path: Path,
    cache_root: Path,
    num_frames: int,
    frames_per_sheet: int,
    tile_width: int,
    tile_height: int,
    nested_base_frames: int = 0,
) -> dict[str, Any]:
    output_dir = cache_root / f"{video_path.stem}_{sha256_text(str(video_path))[:12]}"
    manifest_path = output_dir / "manifest.json"
    stat = video_path.stat()
    expected_config = {
        "video_path": str(video_path),
        "video_size": stat.st_size,
        "video_mtime_ns": stat.st_mtime_ns,
        "num_frames": num_frames,
        "frames_per_sheet": frames_per_sheet,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "nested_base_frames": nested_base_frames,
    }
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config") == expected_config:
            sheets = [Path(item["path"]) for item in manifest.get("sheets", [])]
            if sheets and all(path.is_file() for path in sheets):
                return manifest

    output_dir.mkdir(parents=True, exist_ok=True)
    frames, timestamps, metadata = read_video_frames(video_path, num_frames, nested_base_frames)
    cols = 4
    rows = (frames_per_sheet + cols - 1) // cols
    sheets: list[dict[str, Any]] = []
    for sheet_index, start in enumerate(range(0, len(frames), frames_per_sheet), 1):
        subset = frames[start : start + frames_per_sheet]
        subset_times = timestamps[start : start + frames_per_sheet]
        sheet = np.zeros((rows * tile_height, cols * tile_width, 3), dtype=np.uint8)
        for local_index, (frame, timestamp) in enumerate(zip(subset, subset_times)):
            tile = add_timestamp(fit_frame(frame, tile_width, tile_height), timestamp, start + local_index + 1)
            row, col = divmod(local_index, cols)
            y0, x0 = row * tile_height, col * tile_width
            sheet[y0 : y0 + tile_height, x0 : x0 + tile_width] = tile
        sheet_path = output_dir / f"sheet_{sheet_index:02d}.jpg"
        temp_path = output_dir / f"sheet_{sheet_index:02d}.tmp.jpg"
        if not cv2.imwrite(str(temp_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise RuntimeError(f"Failed to write storyboard: {temp_path}")
        os.replace(temp_path, sheet_path)
        sheets.append(
            {
                "path": str(sheet_path.resolve()),
                "frame_numbers": list(range(start + 1, start + len(subset) + 1)),
                "timestamps_sec": [round(value, 3) for value in subset_times],
            }
        )
    manifest = {
        "schema_version": "direct-uniform-storyboard-v1",
        "created_at": utc_now(),
        "config": expected_config,
        "video_metadata": metadata,
        "sheets": sheets,
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def build_frame_images(
    video_path: Path,
    cache_root: Path,
    num_frames: int,
    jpeg_quality: int,
    max_width: int,
    max_height: int,
    nested_base_frames: int = 0,
) -> dict[str, Any]:
    output_dir = cache_root / f"{video_path.stem}_{sha256_text(str(video_path))[:12]}"
    manifest_path = output_dir / "manifest.json"
    stat = video_path.stat()
    expected_config = {
        "video_path": str(video_path),
        "video_size": stat.st_size,
        "video_mtime_ns": stat.st_mtime_ns,
        "num_frames": num_frames,
        "jpeg_quality": jpeg_quality,
        "max_width": max_width,
        "max_height": max_height,
        "nested_base_frames": nested_base_frames,
    }
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config") == expected_config:
            images = [Path(item["path"]) for item in manifest.get("images", [])]
            if len(images) == num_frames and all(path.is_file() for path in images):
                return manifest

    output_dir.mkdir(parents=True, exist_ok=True)
    frames, timestamps, metadata = read_video_frames(video_path, num_frames, nested_base_frames)
    images: list[dict[str, Any]] = []
    for index, (frame, timestamp) in enumerate(zip(frames, timestamps), 1):
        if max_width > 0 and max_height > 0 and (frame.shape[1] > max_width or frame.shape[0] > max_height):
            scale = min(max_width / frame.shape[1], max_height / frame.shape[0])
            resized_width = max(1, int(round(frame.shape[1] * scale)))
            resized_height = max(1, int(round(frame.shape[0] * scale)))
            frame = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        frame_path = output_dir / f"frame_{index:03d}.jpg"
        temp_path = output_dir / f"frame_{index:03d}.tmp.jpg"
        if not cv2.imwrite(str(temp_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
            raise RuntimeError(f"Failed to write sampled frame: {temp_path}")
        os.replace(temp_path, frame_path)
        images.append(
            {
                "path": str(frame_path.resolve()),
                "frame_number": index,
                "timestamp_sec": round(timestamp, 3),
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
            }
        )
    manifest = {
        "schema_version": "direct-uniform-frames-v1",
        "created_at": utc_now(),
        "config": expected_config,
        "video_metadata": metadata,
        "images": images,
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def image_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def render_question(
    record: dict[str, Any],
    manifest: dict[str, Any],
    input_mode: str,
    prompt_profile: str = "nexsight",
) -> str:
    if prompt_profile == "lvbench_official":
        return (
            f"{record.get('question', '').strip()}\n"
            "Please select the best answer from the options above and directly provide "
            "the letter representing your choice without giving any explanation."
        )
    answer_spec = record.get("answer_spec") or {}
    if answer_spec.get("kind") == "ordered_list":
        format_instruction = (
            'Return a valid JSON array inside the tags, for example '
            '<answer>["B","D","A","C"]</answer>. Preserve exact visible text '
            "when the requested items are text."
        )
    elif answer_spec.get("kind") == "choice":
        labels = answer_spec.get("labels") or ["A", "B", "C", "D"]
        choices = ", ".join(str(label) for label in labels)
        format_instruction = (
            f"Return only one choice label ({choices}) inside the tags, "
            "for example <answer>A</answer>."
        )
    else:
        format_instruction = "Return only the short answer inside the tags, for example <answer>CASEMIRO</answer>."
    duration = float(manifest.get("video_metadata", {}).get("duration_sec", 0.0))
    num_frames = int(manifest.get("config", {}).get("num_frames", 0))
    if input_mode == "frames":
        visual_instruction = (
            f"The following {num_frames} individual images uniformly sample the full video.\n"
            "They are in chronological order, from the beginning to the end of the video."
        )
    else:
        num_sheets = len(manifest.get("sheets", []))
        visual_instruction = (
            f"The following {num_sheets} storyboard sheets uniformly sample the full video.\n"
            f"They contain {num_frames} frames in chronological order. Read each sheet row-major,\n"
            "left-to-right then top-to-bottom. Timestamps are shown as MM:SS.ss."
        )
    return f"""{visual_instruction}
Full video duration: {duration:.3f} seconds.

Question:
{record.get("question", "").strip()}

{format_instruction}
Do not provide an explanation outside the answer tags."""


def build_payload(
    record: dict[str, Any],
    manifest: dict[str, Any],
    model: str,
    reasoning_effort: str,
    max_completion_tokens: int,
    input_mode: str,
    image_detail: str,
    temperature: float | None,
    prompt_profile: str = "nexsight",
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {"type": "text", "text": render_question(record, manifest, input_mode, prompt_profile)}
    ]
    visual_items = manifest["images"] if input_mode == "frames" else manifest["sheets"]
    for item in visual_items:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_data_uri(Path(item["path"])), "detail": image_detail},
            }
        )
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": max_completion_tokens,
    }
    if prompt_profile != "lvbench_official":
        system_prompt = FRAME_SYSTEM_PROMPT if input_mode == "frames" else STORYBOARD_SYSTEM_PROMPT
        payload["messages"].insert(0, {"role": "system", "content": system_prompt})
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def build_request_audit(
    question_id: str,
    payload: dict[str, Any],
    manifest: dict[str, Any],
    input_mode: str,
    run_id: str,
    image_detail: str,
) -> dict[str, Any]:
    visual_items = manifest["images"] if input_mode == "frames" else manifest["sheets"]
    visuals = []
    for index, item in enumerate(visual_items, 1):
        path = Path(item["path"])
        visuals.append(
            {
                "index": index,
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "frame_number": item.get("frame_number"),
                "frame_numbers": item.get("frame_numbers"),
                "timestamp_sec": item.get("timestamp_sec"),
                "timestamps_sec": item.get("timestamps_sec"),
                "width": item.get("width"),
                "height": item.get("height"),
                "detail": image_detail,
            }
        )
    messages = payload.get("messages") or []
    system_message = next((item for item in messages if item.get("role") == "system"), None)
    user_message = next((item for item in messages if item.get("role") == "user"), {})
    user_content = user_message.get("content") or []
    query_text = next(
        (
            item.get("text")
            for item in user_content
            if isinstance(item, dict) and item.get("type") == "text"
        ),
        None,
    )
    request = {
        "model": payload.get("model"),
        "messages": [
            *(
                [{"role": "system", "content": system_message.get("content")}]
                if system_message
                else []
            ),
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": query_text},
                    *[
                        {
                            "type": "image_file",
                            "path": item["path"],
                            "sha256": item["sha256"],
                            "detail": item["detail"],
                        }
                        for item in visuals
                    ],
                ],
            },
        ],
        "max_completion_tokens": payload.get("max_completion_tokens"),
        "reasoning_effort": payload.get("reasoning_effort"),
    }
    request_sha256 = sha256_text(json.dumps(request, ensure_ascii=False, sort_keys=True))
    wire_payload_sha256 = sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    request_audit_id = f"{question_id}-{time.time_ns()}-{threading.get_ident()}"
    return {
        "schema_version": "direct-request-audit-v1",
        "created_at": utc_now(),
        "question_id": question_id,
        "run_id": run_id,
        "request_audit_id": request_audit_id,
        "request_sha256": request_sha256,
        "wire_payload_sha256": wire_payload_sha256,
        "request": request,
        "visuals": visuals,
        "wire_encoding": {
            "image_type": "image_url",
            "url_format": "data:image/jpeg;base64,<file bytes>",
            "base64_omitted": True,
            "reconstruction": "Read each image_file path, verify sha256, then encode as a JPEG data URI.",
        },
    }


def post_completion(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: int,
    retries: int,
    attempt_callback: Any | None = None,
) -> tuple[dict[str, Any], int]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_error: Exception | None = None
    for attempt in range(1, retries + 2):
        attempt_recorded = False
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            try:
                response_body: Any = response.json()
            except ValueError:
                response_body = response.text
            if attempt_callback is not None:
                attempt_callback(
                    {
                        "attempt": attempt,
                        "completed_at": utc_now(),
                        "http_status": response.status_code,
                        "response_headers": {
                            key: value
                            for key, value in response.headers.items()
                            if key.casefold() in {"content-type", "request-id", "x-request-id"}
                        },
                        "response_text": response.text,
                        "response_body": response_body,
                    }
                )
                attempt_recorded = True
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:2000]}")
            value = response_body
            if not isinstance(value, dict):
                raise ValueError(f"Expected response object, got {type(value).__name__}")
            return value, attempt
        except Exception as exc:
            if attempt_callback is not None and not attempt_recorded:
                attempt_callback(
                    {
                        "attempt": attempt,
                        "completed_at": utc_now(),
                        "exception_type": type(exc).__name__,
                        "exception": str(exc),
                    }
                )
            last_error = exc
            if attempt > retries:
                break
            time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(f"Completion failed after {retries + 1} attempts: {last_error}")


def response_text(payload: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError(f"Response has no choices: {payload.get('error') or payload}")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    reasoning = message.get("reasoning_content") or ""
    if not isinstance(content, str):
        content = ""
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    text = content.strip() or reasoning.strip()
    if not text:
        raise ValueError("Response has no content or reasoning_content")
    metadata = {
        "response_id": payload.get("id"),
        "response_model": payload.get("model"),
        "finish_reason": choice.get("finish_reason"),
        "usage": payload.get("usage"),
    }
    return text, reasoning, metadata


def extract_answer(text: str, answer_spec: dict[str, Any] | None = None) -> str | None:
    match = ANSWER_RE.search(text)
    if match:
        return match.group(1).strip()
    if isinstance(answer_spec, dict) and answer_spec.get("kind") == "choice":
        labels = answer_spec.get("labels")
        return extract_choice_label(text, labels if isinstance(labels, list) else None)
    return None


def canonical_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(text.split())


def loose_text(value: Any) -> str:
    return "".join(char for char in canonical_text(value) if char.isalnum())


def parse_prediction(answer: str | None, answer_spec: dict[str, Any]) -> Any:
    if answer is None:
        return None
    value = answer.strip()
    fence = chr(96) * 3
    if value.startswith(fence) and value.endswith(fence):
        value = value[len(fence) : -len(fence)].strip()
        if value.startswith("json"):
            value = value[4:].strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = None
    expected = answer_spec.get("value")
    if isinstance(expected, list):
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed]
        if answer_spec.get("unit") == "labels":
            return LABEL_RE.findall(value.upper())
        if " | " in value:
            return [item.strip() for item in value.split(" | ")]
        return None
    if isinstance(parsed, str):
        return parsed.strip()
    return value


def score_prediction(predicted: Any, answer_spec: dict[str, Any]) -> dict[str, bool]:
    expected = answer_spec.get("value")
    if predicted is None:
        return {"exact": False, "normalized": False}
    if isinstance(expected, list):
        if not isinstance(predicted, list) or len(predicted) != len(expected):
            return {"exact": False, "normalized": False}
        exact = all(canonical_text(left) == canonical_text(right) for left, right in zip(predicted, expected))
        normalized = all(loose_text(left) == loose_text(right) for left, right in zip(predicted, expected))
        return {"exact": exact, "normalized": normalized}
    return {
        "exact": canonical_text(predicted) == canonical_text(expected),
        "normalized": loose_text(predicted) == loose_text(expected),
    }


def run_probe(
    base_url: str,
    api_key: str,
    model: str,
    timeout: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK only."}],
        "max_tokens": 64,
        "temperature": 0,
    }
    response, attempts = post_completion(base_url, api_key, payload, timeout, retries=1)
    text, _, metadata = response_text(response)
    return {"text": text[:200], "attempts": attempts, **metadata}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--videos-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", ""))
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("LLM_API_KEY", ""))
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--nested-base-frames", type=int, default=0)
    parser.add_argument("--input-mode", choices=("frames", "storyboard"), default="storyboard")
    parser.add_argument(
        "--prompt-profile",
        choices=("nexsight", "lvbench_official"),
        default="nexsight",
        help="Prompt contract; lvbench_official reproduces the benchmark paper's choice-only instruction",
    )
    parser.add_argument("--frame-jpeg-quality", type=int, default=95)
    parser.add_argument("--image-detail", choices=("low", "high"), default="high")
    parser.add_argument("--frame-max-width", type=int, default=0)
    parser.add_argument("--frame-max-height", type=int, default=0)
    parser.add_argument("--frames-per-sheet", type=int, default=8)
    parser.add_argument("--tile-width", type=int, default=384)
    parser.add_argument("--tile-height", type=int, default=216)
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--post-time-tolerance-sec", type=float, default=2.0)
    parser.add_argument("--max-completion-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only-errors-from", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()

    if not args.model or not args.base_url or not args.api_key:
        raise RuntimeError("LLM_MODEL, LLM_BASE_URL, and LLM_API_KEY are required")
    if args.num_frames <= 0 or args.frames_per_sheet <= 0:
        raise ValueError("Frame counts must be positive")
    if args.nested_base_frames < 0 or args.nested_base_frames > args.num_frames:
        raise ValueError("--nested-base-frames must be between 0 and --num-frames")
    if args.input_mode == "storyboard" and args.num_frames % args.frames_per_sheet != 0:
        raise ValueError("--num-frames must be divisible by --frames-per-sheet")
    if not 1 <= args.frame_jpeg_quality <= 100:
        raise ValueError("--frame-jpeg-quality must be between 1 and 100")

    records = list(iter_jsonl(args.data.resolve()))
    error_source = None
    if args.only_errors_from:
        error_source = args.only_errors_from.resolve()
        selected_question_ids = error_question_ids(error_source)
        records = [
            record
            for record in records
            if str(record.get("question_id")) in selected_question_ids
        ]
    if args.limit:
        records = records[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = args.out_dir / "preds.jsonl"
    raw_path = args.out_dir / "raw.jsonl"
    requests_path = args.out_dir / "requests.jsonl"
    http_attempts_path = args.out_dir / "http_attempts.jsonl"
    summary_path = args.out_dir / "summary.json"
    run_config_path = args.out_dir / "run_config.json"
    run_invocations_path = args.out_dir / "run_invocations.jsonl"
    visuals_root = args.out_dir / ("frames" if args.input_mode == "frames" else "storyboards")
    run_config = {
        "schema_version": "direct-uniform-run-config-v1",
        "created_at": utc_now(),
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "max_completion_tokens": args.max_completion_tokens,
        "data": str(args.data.resolve()),
        "only_errors_from": str(error_source) if error_source else None,
        "videos_root": str(args.videos_root.resolve()),
        "prompt_profile": args.prompt_profile,
        "sampling": {
            "input_mode": args.input_mode,
            "num_frames": args.num_frames,
            "nested_base_frames": args.nested_base_frames,
            "sampling_strategy": "nested_gap_fill" if args.nested_base_frames else "uniform_linspace",
            "frame_jpeg_quality": args.frame_jpeg_quality,
            "image_detail": args.image_detail,
            "frame_max_width": args.frame_max_width,
            "frame_max_height": args.frame_max_height,
            "frames_per_sheet": args.frames_per_sheet,
            "tile_width": args.tile_width,
            "tile_height": args.tile_height,
        },
        "threads": args.threads,
        "timeout": args.timeout,
        "retries": args.retries,
        "post_time_tolerance_sec": args.post_time_tolerance_sec,
        "expected_total": len(records),
        "api_key_saved": False,
    }
    atomic_write_json(run_config_path, run_config)
    run_id = f"run-{time.time_ns()}"
    append_jsonl(
        run_invocations_path,
        {"run_id": run_id, **run_config},
        threading.Lock(),
    )

    completed: set[str] = set()
    if args.resume and preds_path.is_file():
        for item in iter_jsonl(preds_path):
            if item.get("status") == "ok" and item.get("question_id"):
                completed.add(str(item["question_id"]))
    todo = [item for item in records if str(item.get("question_id")) not in completed]

    probe = None
    if not args.skip_probe:
        probe = run_probe(args.base_url, args.api_key, args.model, min(args.timeout, 120))
        print(f"Model probe passed: model={args.model} response_model={probe.get('response_model')}", flush=True)
    print(f"Processing {len(todo)} of {len(records)} samples with threads={args.threads}", flush=True)

    output_lock = threading.Lock()
    visual_guard = threading.Lock()
    visual_locks: dict[str, threading.Lock] = {}

    def process(record: dict[str, Any]) -> dict[str, Any]:
        qid = str(record.get("question_id"))
        started = time.monotonic()
        request_audit_id = None
        request_sha256 = None
        try:
            video_path = resolve_video_path(args.videos_root.resolve(), str(record.get("video", "")))
            if not video_path.is_file():
                raise FileNotFoundError(video_path)
            lock_key = str(video_path)
            with visual_guard:
                video_lock = visual_locks.setdefault(lock_key, threading.Lock())
            with video_lock:
                if args.input_mode == "frames":
                    manifest = build_frame_images(
                        video_path,
                        visuals_root,
                        args.num_frames,
                        args.frame_jpeg_quality,
                        args.frame_max_width,
                        args.frame_max_height,
                        args.nested_base_frames,
                    )
                else:
                    manifest = build_storyboards(
                        video_path,
                        visuals_root,
                        args.num_frames,
                        args.frames_per_sheet,
                        args.tile_width,
                        args.tile_height,
                        args.nested_base_frames,
                    )
            payload = build_payload(
                record,
                manifest,
                args.model,
                args.reasoning_effort,
                args.max_completion_tokens,
                args.input_mode,
                args.image_detail,
                args.temperature,
                args.prompt_profile,
            )
            request_audit = build_request_audit(qid, payload, manifest, args.input_mode, run_id, args.image_detail)
            request_audit_id = request_audit["request_audit_id"]
            request_sha256 = request_audit["request_sha256"]
            append_jsonl(requests_path, request_audit, output_lock)

            def record_attempt(attempt: dict[str, Any]) -> None:
                append_jsonl(
                    http_attempts_path,
                    {
                        "schema_version": "direct-http-attempt-v1",
                        "question_id": qid,
                        "run_id": run_id,
                        "request_audit_id": request_audit_id,
                        "request_sha256": request_sha256,
                        **attempt,
                    },
                    output_lock,
                )

            response, attempts = post_completion(
                args.base_url,
                args.api_key,
                payload,
                args.timeout,
                args.retries,
                record_attempt,
            )
            text, reasoning, metadata = response_text(response)
            answer_spec = effective_answer_spec(record)
            answer = extract_answer(text, answer_spec)
            parsed = parse_prediction(answer, answer_spec)
            score = score_prediction(parsed, answer_spec)
            judge_result = judge_answer_spec_prediction(
                answer_spec=answer_spec,
                question=str(record.get("question", "")),
                question_type=str(record.get("type", "")),
                ground_truth=str(record.get("answer", "")),
                prediction=answer,
                time_tolerance_sec=args.post_time_tolerance_sec,
            )
            append_jsonl(
                raw_path,
                {
                    "question_id": qid,
                    "run_id": run_id,
                    "request_audit_id": request_audit_id,
                    "request_sha256": request_sha256,
                    "content": text,
                    "reasoning_content": reasoning,
                    "response": metadata,
                },
                output_lock,
            )
            return {
                "status": "ok",
                "question_id": qid,
                "run_id": run_id,
                "request_audit_id": request_audit_id,
                "request_sha256": request_sha256,
                "video": record.get("video"),
                "type": record.get("type"),
                "question": record.get("question"),
                "ground_truth": record.get("answer"),
                "answer_spec": answer_spec,
                "pred_answer": answer,
                "parsed_prediction": parsed,
                "correct": bool(judge_result["correct"]),
                "judge_reason": str(judge_result["reason"]),
                "judge_confidence": float(judge_result["confidence"]),
                "exact_correct": score["exact"],
                "normalized_correct": score["normalized"],
                "attempts": attempts,
                "elapsed_sec": round(time.monotonic() - started, 3),
                "response": metadata,
                "visual_manifest": str(
                    visuals_root
                    / f"{video_path.stem}_{sha256_text(str(video_path))[:12]}"
                    / "manifest.json"
                ),
                "sampling": {
                    "input_mode": args.input_mode,
                    "num_frames": args.num_frames,
                    "nested_base_frames": args.nested_base_frames,
                    "sampling_strategy": "nested_gap_fill" if args.nested_base_frames else "uniform_linspace",
                    "frame_jpeg_quality": args.frame_jpeg_quality,
                    "image_detail": args.image_detail,
                    "frame_max_width": args.frame_max_width,
                    "frame_max_height": args.frame_max_height,
                },
            }
        except Exception as exc:
            return {
                "status": "error",
                "question_id": qid,
                "run_id": run_id,
                "request_audit_id": request_audit_id,
                "request_sha256": request_sha256,
                "video": record.get("video"),
                "type": record.get("type"),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "correct": False,
                "judge_reason": f"推理失败：{type(exc).__name__}",
                "judge_confidence": 1.0,
                "exact_correct": False,
                "normalized_correct": False,
                "elapsed_sec": round(time.monotonic() - started, 3),
            }

    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        future_map = {executor.submit(process, record): record for record in todo}
        for future in as_completed(future_map):
            result = future.result()
            append_jsonl(preds_path, result, output_lock)
            print(
                f"[{result['status']}] {result['question_id']} "
                f"correct={result.get('correct')} "
                f"normalized_correct={result.get('normalized_correct')} "
                f"elapsed={result.get('elapsed_sec')}s",
                flush=True,
            )

    latest: dict[str, dict[str, Any]] = {}
    if preds_path.is_file():
        for item in iter_jsonl(preds_path):
            latest[str(item.get("question_id"))] = item
    selected = [latest[str(item.get("question_id"))] for item in records if str(item.get("question_id")) in latest]
    record_by_qid = {str(item.get("question_id")): item for item in records}

    def canonical_judgment(item: dict[str, Any]) -> dict[str, Any]:
        if item.get("status") != "ok":
            return {"correct": False, "reason": "推理失败", "confidence": 1.0}
        if "correct" in item and "judge_reason" in item:
            return {
                "correct": bool(item.get("correct")),
                "reason": str(item.get("judge_reason", "")),
                "confidence": float(item.get("judge_confidence", 1.0)),
            }
        record = record_by_qid.get(str(item.get("question_id")), {})
        answer_spec = item.get("answer_spec")
        if not isinstance(answer_spec, dict) or "value" not in answer_spec:
            answer_spec = effective_answer_spec(record)
        return judge_answer_spec_prediction(
            answer_spec=answer_spec,
            question=str(record.get("question", "")),
            question_type=str(record.get("type", "")),
            ground_truth=str(record.get("answer", "")),
            prediction=item.get("pred_answer"),
            time_tolerance_sec=args.post_time_tolerance_sec,
        )

    canonical_results = {
        str(item.get("question_id")): canonical_judgment(item)
        for item in selected
    }
    correct = sum(bool(result.get("correct")) for result in canonical_results.values())
    exact_correct = sum(bool(item.get("exact_correct")) for item in selected)
    normalized_correct = sum(bool(item.get("normalized_correct")) for item in selected)
    errors = sum(item.get("status") != "ok" for item in selected)
    by_type: dict[str, dict[str, int | float]] = {}
    for item in selected:
        key = str(item.get("type", "unknown"))
        bucket = by_type.setdefault(
            key,
            {"total": 0, "correct": 0, "exact_correct": 0, "normalized_correct": 0},
        )
        bucket["total"] = int(bucket["total"]) + 1
        judgment = canonical_results[str(item.get("question_id"))]
        bucket["correct"] = int(bucket["correct"]) + int(bool(judgment.get("correct")))
        bucket["exact_correct"] = int(bucket["exact_correct"]) + int(bool(item.get("exact_correct")))
        bucket["normalized_correct"] = int(bucket["normalized_correct"]) + int(bool(item.get("normalized_correct")))
    for bucket in by_type.values():
        total = int(bucket["total"])
        bucket["accuracy"] = int(bucket["correct"]) / total if total else 0.0
        bucket["exact_accuracy"] = int(bucket["exact_correct"]) / total if total else 0.0
        bucket["normalized_accuracy"] = int(bucket["normalized_correct"]) / total if total else 0.0
    summary = {
        "schema_version": "direct-uniform-eval-v3",
        "updated_at": utc_now(),
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "max_completion_tokens": args.max_completion_tokens,
        "data": str(args.data.resolve()),
        "videos_root": str(args.videos_root.resolve()),
        "sampling": {
            "input_mode": args.input_mode,
            "num_frames": args.num_frames,
            "nested_base_frames": args.nested_base_frames,
            "sampling_strategy": "nested_gap_fill" if args.nested_base_frames else "uniform_linspace",
            "frame_jpeg_quality": args.frame_jpeg_quality,
            "image_detail": args.image_detail,
            "frame_max_width": args.frame_max_width,
            "frame_max_height": args.frame_max_height,
        },
        "threads": args.threads,
        "expected_total": len(records),
        "completed_total": len(selected),
        "errors": errors,
        "correct": correct,
        "accuracy": correct / len(records) if records else 0.0,
        "exact_correct": exact_correct,
        "normalized_correct": normalized_correct,
        "exact_accuracy": exact_correct / len(records) if records else 0.0,
        "normalized_accuracy": normalized_correct / len(records) if records else 0.0,
        "grading": {
            "primary_metric": "correct",
            "implementation": "answer_grading.judge_answer_spec_prediction",
            "deterministic": True,
            "llm_judge": False,
            "legacy_diagnostic_metrics": ["exact_correct", "normalized_correct"],
        },
        "by_type": by_type,
        "probe": probe,
        "artifacts": {
            "predictions": str(preds_path.resolve()),
            "responses": str(raw_path.resolve()),
            "requests": str(requests_path.resolve()),
            "http_attempts": str(http_attempts_path.resolve()),
            "visuals_root": str(visuals_root.resolve()),
            "run_config": str(run_config_path.resolve()),
            "run_invocations": str(run_invocations_path.resolve()),
        },
    }
    atomic_write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if len(selected) == len(records) and errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
