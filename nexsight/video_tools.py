# Copyright (c) Nex-AGI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Video Tools for Video Understanding Agent

These tools enable the agent to:
1. Get video metadata (duration, fps, resolution, etc.)
2. Glance through a video by sampling frames at low resolution
3. Embed video frames for semantic retrieval (embed_video_frames)
4. Retrieve relevant frames by text query (retrieve_video_frames)
"""

import base64
import io
import json
import logging
import os
import time
import hashlib
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

try:
    import cv2
    import numpy as np
except ImportError:
    raise ImportError("OpenCV is required. Install it with: pip install opencv-python")

try:
    from PIL import Image
except ImportError:
    raise ImportError("PIL is required. Install it with: pip install Pillow")

try:
    import requests
except ImportError:
    requests = None  # Will raise error when embedding tools are used

from .artifact_store import get_artifact_store, get_question_id
from .paths import runtime_root

logger = logging.getLogger(__name__)


SAVE_FRAME_CENTER_CROP_RATIO = 1.0


def _encode_frame_to_jpeg(
    frame: np.ndarray,
    *,
    target_height: int = 180,
    jpeg_quality: int = 75,
) -> bytes:
    """Encode a frame once; the same JPEG bytes feed the model and artifact store."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    h, w = rgb_frame.shape[:2]
    if h > target_height:
        scale = target_height / h
        new_w = int(w * scale)
        new_h = target_height
        rgb_frame = cv2.resize(rgb_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    pil_image = Image.fromarray(rgb_frame)
    buffer = io.BytesIO()
    quality = max(1, min(100, jpeg_quality))
    pil_image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def _jpeg_bytes_to_data_uri(jpeg_bytes: bytes) -> str:
    """Build the transient request payload without persisting Base64."""
    encoded = base64.b64encode(jpeg_bytes).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def _encode_frame_to_base64(frame: np.ndarray, target_height: int = 180, jpeg_quality: int = 75) -> str:
    """Backward-compatible wrapper for callers that only need a transient data URI."""
    return _jpeg_bytes_to_data_uri(
        _encode_frame_to_jpeg(frame, target_height=target_height, jpeg_quality=jpeg_quality),
    )


def _persist_frame_artifact(
    jpeg_bytes: bytes,
    *,
    tool_name: str,
    video_path: str | Path,
    frame_index: int,
    timestamp_sec: float,
    agent_state: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Persist encoded bytes directly; never reconstruct an image from Base64."""
    mode = (
        agent_state.get_context_value("artifact_mode", None)
        if agent_state is not None
        else None
    ) or os.getenv("NEXVIDEO_ARTIFACT_MODE", "off")
    if str(mode).strip().lower() not in {"path", "reference", "on", "true", "1"}:
        return None

    try:
        store = get_artifact_store(agent_state)
        return store.put_jpeg(
            jpeg_bytes,
            tool_name=tool_name,
            video_path=video_path,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            question_id=get_question_id(agent_state),
            extra=extra,
        )
    except Exception as exc:  # keep observation tools backward-compatible
        logger.warning("Could not persist frame artifact: %s", exc)
        return None


def _center_crop_frame(frame: np.ndarray, keep_ratio: float = SAVE_FRAME_CENTER_CROP_RATIO) -> np.ndarray:
    """Crop a frame to the centered content region using a fixed keep ratio."""
    if frame is None:
        return frame

    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return frame

    keep_ratio = max(0.1, min(1.0, float(keep_ratio)))
    if keep_ratio >= 0.999:
        return frame

    crop_w = max(1, int(round(w * keep_ratio)))
    crop_h = max(1, int(round(h * keep_ratio)))
    x0 = max(0, (w - crop_w) // 2)
    y0 = max(0, (h - crop_h) // 2)
    x1 = min(w, x0 + crop_w)
    y1 = min(h, y0 + crop_h)
    return frame[y0:y1, x0:x1]


def _format_duration(seconds: float) -> str:
    """Format duration in seconds to HH:MM:SS.ms format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
    return f"{minutes:02d}:{secs:05.2f}"


def _decode_frames_pyav_at_times(
    video_path: str | Path,
    requested_times: List[float],
) -> Generator[Tuple[np.ndarray, float], None, None]:
    """Decode requested timestamps with PyAV as a software-codec fallback.

    OpenCV metadata can remain readable while random frame decoding fails for
    AV1 and some VP9 containers. PyAV/libdav1d decodes the original source
    directly, without transcoding it or lowering the configured output quality.
    """
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on runtime extras
        raise RuntimeError("PyAV is unavailable for software video decoding") from exc

    container = av.open(str(video_path))
    try:
        if not container.streams.video:
            raise RuntimeError(f"No video stream found in {video_path}")
        stream = container.streams.video[0]
        # libdav1d's automatic thread count can retain many 8K reference frames
        # at once on large CPU hosts. Two decode threads keep the per-worker
        # memory bounded without changing source pixels or JPEG output quality.
        stream.codec_context.thread_count = 2
        rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        video_fps = float(rate) if rate is not None else 0.0
        if video_fps <= 0:
            raise RuntimeError(f"Invalid PyAV frame rate for {video_path}: {video_fps}")

        for requested_time_raw in requested_times:
            requested_time = max(0.0, float(requested_time_raw))
            decoded = None
            for seek_backoff in (0.0, 1.0 / video_fps, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0):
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
                    if frame_time + 0.5 / video_fps >= requested_time:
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
            # Yield one source frame at a time so an 8K clip never retains a
            # whole 30-frame sampling window as raw BGR arrays in memory.
            yield frame.to_ndarray(format="bgr24"), actual_time
    finally:
        container.close()


def _normalize_embedding_instruction(instruction: Optional[str]) -> str:
    """Normalize embedding instruction with punctuation, aligned with Qwen3-VL official style."""
    text = (instruction or "Represent the user's input.").strip()
    if text and not unicodedata.category(text[-1]).startswith("P"):
        text = f"{text}."
    return text


def _resize_with_padding(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """
    Resize while preserving full field-of-view, then pad to target size.
    This avoids center-crop information loss for edge objects.
    """
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((target_height, target_width, 3), dtype=np.uint8)

    scale = min(target_width / w, target_height / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    x0 = (target_width - new_w) // 2
    y0 = (target_height - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def _frames_to_video_data_uri(
    frames: List[np.ndarray],
    clip_duration: float,
    max_frames: int = 16,
    target_height: int = 224,
) -> Optional[str]:
    """
    Encode sampled clip frames into a compact MP4 data URI for native video embedding.
    Returns None if encoding fails.
    """
    if not frames:
        return None

    if max_frames > 0 and len(frames) > max_frames:
        step = len(frames) / max_frames
        selected = [frames[int(i * step)] for i in range(max_frames)]
    else:
        selected = frames

    fps = len(selected) / max(clip_duration, 1e-6)
    fps = max(1.0, min(12.0, fps))

    src_h, src_w = selected[0].shape[:2]
    if src_h <= 0 or src_w <= 0:
        return None
    scale = target_height / src_h if src_h > target_height else 1.0
    out_h = int(round(src_h * scale))
    out_w = int(round(src_w * scale))
    out_w = max(2, out_w - (out_w % 2))
    out_h = max(2, out_h - (out_h % 2))

    temp_path = None
    writer = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            temp_path = tmp.name

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(temp_path, fourcc, fps, (out_w, out_h))
        if not writer.isOpened():
            return None

        for frame in selected:
            frame_resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(frame_resized)
        writer.release()
        writer = None

        with open(temp_path, "rb") as f:
            mp4_b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:video/mp4;base64,{mp4_b64}"
    except Exception as e:
        logger.warning(f"Failed to build clip video payload: {e}")
        return None
    finally:
        if writer is not None:
            writer.release()
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def get_video_metadata(video_path: str) -> dict[str, Any]:
    """
    Get metadata information about a video file.
    
    This tool extracts basic properties of a video without processing all frames.
    Use this FIRST when analyzing a new video to understand its characteristics.
    
    Args:
        video_path: Absolute path to the video file
        
    Returns:
        Dictionary containing video metadata:
        - duration: Video length in seconds
        - duration_formatted: Human-readable duration (HH:MM:SS)
        - total_frames: Total number of frames
        - fps: Frames per second
        - width: Video width in pixels
        - height: Video height in pixels
        - resolution: Resolution string (e.g., "1920x1080")
        - aspect_ratio: Width/height ratio
        - codec: Video codec (if available)
        - file_size_mb: File size in megabytes
    """
    try:
        video_path = Path(video_path)
        if not video_path.exists():
            return {
                "success": False,
                "error": f"Video file not found: {video_path}",
            }
        
        # Check file extension
        # Note: OpenCV supports formats based on FFmpeg backend capabilities
        # .ts (MPEG Transport Stream) is supported if FFmpeg has the required codecs
        valid_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v", ".ts", ".mts", ".m2ts"}
        if video_path.suffix.lower() not in valid_extensions:
            return {
                "success": False,
                "error": f"Unsupported video format: {video_path.suffix}. Supported: {valid_extensions}",
                "note": "OpenCV uses FFmpeg backend. Some formats may require specific codecs to be installed."
            }
        
        # Open video with OpenCV
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {
                "success": False,
                "error": f"Failed to open video file: {video_path}",
            }
        
        try:
            # Extract properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Calculate duration
            duration = total_frames / fps if fps > 0 else 0
            
            # Get codec info
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
            
            # Get file size
            file_size_bytes = video_path.stat().st_size
            file_size_mb = file_size_bytes / (1024 * 1024)
            
            return {
                "success": True,
                "path": str(video_path),
                "duration": round(duration, 2),
                "duration_formatted": _format_duration(duration),
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "resolution": f"{width}x{height}",
                "aspect_ratio": round(width / height, 2) if height > 0 else 0,
                "codec": codec.strip(),
                "file_size_mb": round(file_size_mb, 2),
            }
            
        finally:
            cap.release()
            
    except Exception as e:
        logger.error(f"Error getting video metadata: {e}")
        return {
            "success": False,
            "error": f"Failed to get video metadata: {str(e)}",
        }


def glance_video(
    video_path: str,
    max_frames: int = 8,
    target_height: int = 180,
    agent_state: Any | None = None,
) -> dict[str, Any]:
    """
    Sample frames from a video to get a quick visual overview.
    
    This tool extracts key frames from the video at regular intervals,
    allowing the agent to visually understand the video content without
    processing every frame. Frames are returned at moderate resolution
    for better visual clarity while maintaining reasonable token usage.
    
    Sampling strategy:
    - Samples at approximately 1 FPS
    - If total samples exceed max_frames, uniformly samples to stay within limit
    - Each frame is resized to target_height (default 360p) maintaining aspect ratio
    - Uses moderate quality JPEG (75) for balanced quality and token consumption
    
    IMPORTANT: Each frame consumes significant tokens. For a typical video:
    - 8 frames at 360p ≈ 120k-180k tokens (improved from 180p)
    - Higher resolution provides better visual detail for analysis
    - Keep max_frames low to avoid context overflow
    
    Args:
        video_path: Absolute path to the video file
        max_frames: Maximum number of frames to sample (default: 8, recommended: 4-12)
        target_height: Target height in pixels for frame resizing (default: 360)
            - 360: Balanced quality and token usage (recommended)
            - 180: Lower quality, saves tokens (for very long videos)
            - 540-720: Higher quality, more tokens (for detailed analysis)
        
    Returns:
        Dictionary containing:
        - images: List of image blocks for the agent to see
        - frame_info: List of metadata for each sampled frame
        - summary: Text description of the sampling process
    """
    try:
        video_path = Path(video_path)
        if not video_path.exists():
            return {
                "success": False,
                "error": f"Video file not found: {video_path}",
            }
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {
                "success": False,
                "error": f"Failed to open video file: {video_path}",
            }
        
        try:
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps if fps > 0 else 0
            
            if total_frames == 0:
                return {
                    "success": False,
                    "error": "Video has no frames",
                }
            
            # Calculate sampling rate
            # First, sample at 1 FPS
            frames_at_1fps = int(duration)  # Number of frames if sampling at 1 FPS
            
            if frames_at_1fps <= max_frames:
                # Can sample at 1 FPS
                sample_interval = int(fps)  # Sample every fps frames = 1 per second
                actual_sample_rate = "1 FPS"
            else:
                # Need to sample less frequently
                sample_interval = total_frames // max_frames
                actual_sample_rate = f"~{max_frames} frames uniformly distributed"
            
            # Collect frame indices to sample
            frame_indices = list(range(0, total_frames, max(1, sample_interval)))
            if len(frame_indices) > max_frames:
                # Uniformly sample to get exactly max_frames
                step = len(frame_indices) / max_frames
                frame_indices = [frame_indices[int(i * step)] for i in range(max_frames)]
            
            # Sample frames
            images = []
            frame_info = []
            decoder_backend = "opencv"
            
            for idx, frame_idx in enumerate(frame_indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                
                # Verify actual position after seeking
                actual_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                
                # If positioning is inaccurate, try to read forward to target frame
                if actual_pos < frame_idx:
                    # Read forward to reach target frame
                    while actual_pos < frame_idx:
                        ret_temp, _ = cap.read()
                        if not ret_temp:
                            break
                        actual_pos += 1
                
                ret, frame = cap.read()
                
                if not ret:
                    logger.warning(f"Failed to read frame {frame_idx}")
                    continue
                
                # Use actual position for timestamp calculation (more accurate)
                actual_frame_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1  # -1 because read() advances position
                if actual_frame_pos < 0:
                    actual_frame_pos = frame_idx  # Fallback to requested frame_idx
                
                # Warn if positioning mismatch is significant (> 0.5 seconds)
                position_offset = abs(actual_frame_pos - frame_idx) / fps if fps > 0 else 0
                if position_offset > 0.5:
                    logger.warning(
                        f"Frame positioning mismatch: requested frame {frame_idx} "
                        f"({frame_idx/fps:.2f}s), got frame {actual_frame_pos} "
                        f"({actual_frame_pos/fps:.2f}s), offset: {position_offset:.2f}s"
                    )
                
                # Encode frame to base64 with improved quality
                # Use higher JPEG quality (75) for better visual clarity
                jpeg_bytes = _encode_frame_to_jpeg(frame, target_height=target_height, jpeg_quality=75)
                data_uri = _jpeg_bytes_to_data_uri(jpeg_bytes)
                
                # Calculate timestamp based on actual frame position (more accurate)
                timestamp = actual_frame_pos / fps if fps > 0 else 0
                artifact_ref = _persist_frame_artifact(
                    jpeg_bytes,
                    tool_name="glance_video",
                    video_path=video_path,
                    frame_index=actual_frame_pos,
                    timestamp_sec=timestamp,
                    agent_state=agent_state,
                    extra={"requested_frame_index": frame_idx, "target_height": target_height, "jpeg_quality": 75},
                )
                
                # Dynamically set detail level based on resolution
                # Higher resolution gets "high" detail for better visual analysis
                detail_level = "high" if target_height >= 360 else "low"
                
                # Add image block.  Base64 is transient; trace persistence uses artifact_ref.
                image_payload: dict[str, Any] = {
                    "type": "image",
                    "image_url": data_uri,
                    "detail": detail_level,
                }
                if artifact_ref is not None:
                    image_payload["artifact_ref"] = artifact_ref
                images.append(image_payload)
                
                frame_record: dict[str, Any] = {
                    "frame_number": idx + 1,
                    "frame_index": actual_frame_pos,
                    "requested_frame_index": frame_idx,
                    "timestamp": round(timestamp, 2),
                    "timestamp_formatted": _format_duration(timestamp),
                    "position_offset_seconds": round(position_offset, 2) if position_offset > 0.1 else 0,
                }
                if artifact_ref is not None:
                    frame_record["artifact_ref"] = artifact_ref
                frame_info.append(frame_record)

            # Some OpenCV builds can inspect AV1/VP9 metadata but cannot decode
            # frames. Fall back only when OpenCV produced no usable image so the
            # normal fast path and its exact output remain unchanged.
            if not images:
                decoder_backend = "pyav"
                decoded_frames = _decode_frames_pyav_at_times(
                    video_path,
                    [frame_idx / fps for frame_idx in frame_indices],
                )
                for idx, (req_frame_idx, (frame, timestamp)) in enumerate(
                    zip(frame_indices, decoded_frames)
                ):
                    actual_frame_pos = int(round(timestamp * fps))
                    jpeg_bytes = _encode_frame_to_jpeg(
                        frame,
                        target_height=target_height,
                        jpeg_quality=75,
                    )
                    data_uri = _jpeg_bytes_to_data_uri(jpeg_bytes)
                    artifact_ref = _persist_frame_artifact(
                        jpeg_bytes,
                        tool_name="glance_video",
                        video_path=video_path,
                        frame_index=actual_frame_pos,
                        timestamp_sec=timestamp,
                        agent_state=agent_state,
                        extra={
                            "requested_frame_index": req_frame_idx,
                            "target_height": target_height,
                            "jpeg_quality": 75,
                            "decoder_backend": decoder_backend,
                        },
                    )
                    image_payload: dict[str, Any] = {
                        "type": "image",
                        "image_url": data_uri,
                        "detail": "high" if target_height >= 360 else "low",
                    }
                    if artifact_ref is not None:
                        image_payload["artifact_ref"] = artifact_ref
                    images.append(image_payload)

                    position_offset = abs(actual_frame_pos - req_frame_idx) / fps if fps > 0 else 0
                    frame_record = {
                        "frame_number": idx + 1,
                        "frame_index": actual_frame_pos,
                        "requested_frame_index": req_frame_idx,
                        "timestamp": round(timestamp, 2),
                        "timestamp_formatted": _format_duration(timestamp),
                        "position_offset_seconds": round(position_offset, 2) if position_offset > 0.1 else 0,
                    }
                    if artifact_ref is not None:
                        frame_record["artifact_ref"] = artifact_ref
                    frame_info.append(frame_record)
            
            # Calculate output resolution
            scale = target_height / height if height > target_height else 1
            output_width = int(width * scale)
            output_height = int(height * scale) if height > target_height else height
            
            # Build summary text
            summary = f"""Video Glance Summary:
- Source: {video_path.name}
- Duration: {_format_duration(duration)} ({duration:.2f}s)
- Original resolution: {width}x{height}
- Output resolution: {output_width}x{output_height} (resized for preview, improved quality)
- Total frames in video: {total_frames}
- FPS: {fps:.2f}
- Sampling strategy: {actual_sample_rate}
- Frames sampled: {len(images)}
- Frame interval: ~{sample_interval} frames ({sample_interval/fps:.2f}s)
- Image quality: JPEG quality 75 (improved from 50 for better visual clarity)

Frame timestamps:
"""
            for info in frame_info:
                summary += f"  Frame {info['frame_number']}: {info['timestamp_formatted']} (frame #{info['frame_index']})\n"
            
            # Return mixed content: text summary + images
            result_content = [
                {"type": "text", "text": summary},
            ]
            result_content.extend(images)
            
            return {
                "type": "mixed",
                "content": result_content,
                "metadata": {
                    "success": True,
                    "num_frames_sampled": len(images),
                    "video_duration": duration,
                    "sample_interval_frames": sample_interval,
                    "output_resolution": f"{output_width}x{output_height}",
                    "frame_info": frame_info,
                    "decoder_backend": decoder_backend,
                },
            }
            
        finally:
            cap.release()
            
    except Exception as e:
        logger.error(f"Error glancing video: {e}")
        return {
            "success": False,
            "error": f"Failed to glance video: {str(e)}",
        }


def watch_clip(
    video_path: str,
    start_time: float,
    end_time: float,
    fps: float = 1.0,
    target_height: int = 640,
    max_frames: int = 30,
    agent_state: Any | None = None,
) -> dict[str, Any]:
    """
    Watch a specific clip of the video with detailed frame sampling.

    Fixes vs original:
    - Prevent huge frame_indices explosion when fps is large
    - Deduplicate frames when fps > video_fps
    - More robust seeking: handle both undershoot and overshoot after cap.set()
    - Better uniform sampling that covers start/end
    - Warning message shows original planned count
    - Keeps the same return schema as glance_video (type=mixed, metadata.success=True)
    """
    try:
        video_path = Path(video_path)
        if not video_path.exists():
            return {"success": False, "error": f"Video file not found: {video_path}"}

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"success": False, "error": f"Failed to open video file: {video_path}"}

        try:
            # ---- Video properties ----
            video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            if total_frames <= 0:
                return {"success": False, "error": "Video has no frames"}
            if video_fps <= 0:
                return {"success": False, "error": f"Invalid video FPS: {video_fps}"}

            duration = total_frames / video_fps

            # ---- Validate time range ----
            try:
                start_time = float(start_time)
            except Exception:
                start_time = 0.0
            try:
                end_time = float(end_time)
            except Exception:
                end_time = 0.0

            if start_time < 0:
                start_time = 0.0
            if end_time > duration:
                end_time = duration
            if start_time >= end_time:
                return {
                    "success": False,
                    "error": f"Invalid time range: start_time ({start_time:.3f}s) must be less than end_time ({end_time:.3f}s)",
                }

            clip_duration = end_time - start_time

            # ---- Limit clip duration to 10 minutes ----
            MAX_CLIP_DURATION = 120
            duration_adjusted = False
            original_end_time = end_time
            if clip_duration > MAX_CLIP_DURATION:
                end_time = start_time + MAX_CLIP_DURATION
                clip_duration = MAX_CLIP_DURATION
                duration_adjusted = True
                logger.warning(
                    f"Clip duration ({original_end_time - start_time:.2f}s) exceeds maximum ({MAX_CLIP_DURATION}s). "
                    f"Automatically adjusted to {start_time:.2f}s - {end_time:.2f}s"
                )

            # ---- Sanitize sampling fps ----
            try:
                fps = float(fps)
            except Exception:
                fps = 1.0
            if fps <= 0:
                fps = 1.0

            # sample fps
            effective_fps = min(fps, video_fps)

            # ---- Decide how many frames to sample (apply limit BEFORE generating indices) ----
            max_frames_limit = max(1, min(int(max_frames), 30))
            # 预计帧数：包含起点
            planned = int(clip_duration * effective_fps) + 1
            if planned <= 0:
                planned = 1

            if planned > max_frames_limit:
                num_samples = max_frames_limit
                sampling_mode = "uniform_limited"
            else:
                num_samples = planned
                sampling_mode = "fps"

            # ---- Generate sample times covering start/end ----
            # uniform_limited
            sample_times: list[float] = []
            if num_samples <= 1:
                sample_times = [start_time]
            elif sampling_mode == "uniform_limited":
                # include both endpoints
                for i in range(num_samples):
                    t = start_time + (end_time - start_time) * (i / (num_samples - 1))
                    sample_times.append(t)
            else:
                step = 1.0 / effective_fps
                t = start_time

                for _ in range(num_samples):
                    if t > end_time + 1e-6:
                        break
                    sample_times.append(t)
                    t += step
                if not sample_times:
                    sample_times = [start_time]

            # ---- Convert to frame indices + clamp + dedupe ----
            start_frame = int(start_time * video_fps)
            end_frame = int(end_time * video_fps)
            if start_frame < 0:
                start_frame = 0
            if end_frame > total_frames - 1:
                end_frame = total_frames - 1
            if end_frame < start_frame:
                end_frame = start_frame

            frame_indices: list[int] = []
            last = None
            for t in sample_times:
                fi = int(round(t * video_fps))
                if fi < start_frame:
                    fi = start_frame
                if fi > end_frame:
                    fi = end_frame
                if last is None or fi != last:
                    frame_indices.append(fi)
                    last = fi

            if not frame_indices:
                return {"success": False, "error": "No frames to sample in the specified time range"}

            # ---- Warning when limited ----
            if planned > max_frames_limit:
                logger.warning(f"⚠️ Clip would produce ~{planned} frames, limited to {max_frames_limit}")

            # ---- Helper: robust read frame at specific index (handles undershoot & overshoot) ----
            def _read_frame_at(target_idx: int):
                """
                Best-effort to decode the frame at target_idx.
                Strategy:
                1) cap.set(POS_FRAMES, target)
                2) if overshoot, back off a bit and read forward
                3) if undershoot, read forward to target
                4) cap.read() to get the frame
                Returns: (frame, actual_frame_pos) or (None, None)
                """
                target_idx = int(target_idx)
                if target_idx < 0:
                    target_idx = 0
                if target_idx > total_frames - 1:
                    target_idx = total_frames - 1

                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                # If seek lands AFTER target, back off ~1s (or at least 10 frames), then read forward
                if pos > target_idx:
                    backoff = max(int(video_fps), 10)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(target_idx - backoff, 0))
                    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                # If still behind, read forward to target
                if pos < target_idx:
                    # read until we reach target_idx (do not store frames)
                    while pos < target_idx:
                        ok, _ = cap.read()
                        if not ok:
                            return None, None
                        pos += 1

                # Now read the target frame
                ok, frame = cap.read()
                if not ok or frame is None:
                    return None, None

                actual_frame_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                if actual_frame_pos < 0:
                    actual_frame_pos = target_idx
                return frame, actual_frame_pos

            # ---- Sample frames ----
            images: list[dict[str, Any]] = []
            frame_info: list[dict[str, Any]] = []
            decoder_backend = "opencv"

            if target_height >= 640:
                jpeg_q = 100
            elif target_height >= 360:
                jpeg_q = 90
            else:
                jpeg_q = 80

            for idx, req_frame_idx in enumerate(frame_indices):
                frame, actual_frame_pos = _read_frame_at(req_frame_idx)
                if frame is None:
                    logger.warning(f"Failed to read frame {req_frame_idx}")
                    continue

                # Encode frame
                jpeg_bytes = _encode_frame_to_jpeg(frame, target_height=target_height, jpeg_quality=jpeg_q)
                data_uri = _jpeg_bytes_to_data_uri(jpeg_bytes)

                # Timestamp based on actual frame position (consistent with your other tools)
                timestamp = actual_frame_pos / video_fps if video_fps > 0 else 0.0
                artifact_ref = _persist_frame_artifact(
                    jpeg_bytes,
                    tool_name="watch_clip",
                    video_path=video_path,
                    frame_index=actual_frame_pos,
                    timestamp_sec=timestamp,
                    agent_state=agent_state,
                    extra={"requested_frame_index": req_frame_idx, "target_height": target_height, "jpeg_quality": jpeg_q},
                )

                # Offset (sec) between requested frame and actual frame
                position_offset = abs(actual_frame_pos - req_frame_idx) / video_fps if video_fps > 0 else 0.0
                if position_offset > 0.5:
                    logger.warning(
                        f"Frame positioning mismatch: requested frame {req_frame_idx} "
                        f"({req_frame_idx/video_fps:.2f}s), got frame {actual_frame_pos} "
                        f"({actual_frame_pos/video_fps:.2f}s), offset: {position_offset:.2f}s"
                    )

                image_payload: dict[str, Any] = {
                    "type": "image",
                    "image_url": data_uri,
                    "detail": "high" if target_height >= 360 else "low",
                }
                if artifact_ref is not None:
                    image_payload["artifact_ref"] = artifact_ref
                images.append(image_payload)

                frame_record: dict[str, Any] = {
                    "frame_number": len(images),
                    "frame_index": actual_frame_pos,
                    "requested_frame_index": req_frame_idx,
                    "timestamp": round(timestamp, 2),
                    "timestamp_formatted": _format_duration(timestamp),
                    "position_offset_seconds": round(position_offset, 2) if position_offset > 0.1 else 0,
                }
                if artifact_ref is not None:
                    frame_record["artifact_ref"] = artifact_ref
                frame_info.append(frame_record)

            if not images:
                decoder_backend = "pyav"
                decoded_frames = _decode_frames_pyav_at_times(
                    video_path,
                    [req_frame_idx / video_fps for req_frame_idx in frame_indices],
                )
                for req_frame_idx, (frame, timestamp) in zip(frame_indices, decoded_frames):
                    actual_frame_pos = int(round(timestamp * video_fps))
                    jpeg_bytes = _encode_frame_to_jpeg(
                        frame,
                        target_height=target_height,
                        jpeg_quality=jpeg_q,
                    )
                    data_uri = _jpeg_bytes_to_data_uri(jpeg_bytes)
                    artifact_ref = _persist_frame_artifact(
                        jpeg_bytes,
                        tool_name="watch_clip",
                        video_path=video_path,
                        frame_index=actual_frame_pos,
                        timestamp_sec=timestamp,
                        agent_state=agent_state,
                        extra={
                            "requested_frame_index": req_frame_idx,
                            "target_height": target_height,
                            "jpeg_quality": jpeg_q,
                            "decoder_backend": decoder_backend,
                        },
                    )
                    position_offset = (
                        abs(actual_frame_pos - req_frame_idx) / video_fps
                        if video_fps > 0
                        else 0.0
                    )
                    image_payload = {
                        "type": "image",
                        "image_url": data_uri,
                        "detail": "high" if target_height >= 360 else "low",
                    }
                    if artifact_ref is not None:
                        image_payload["artifact_ref"] = artifact_ref
                    images.append(image_payload)

                    frame_record = {
                        "frame_number": len(images),
                        "frame_index": actual_frame_pos,
                        "requested_frame_index": req_frame_idx,
                        "timestamp": round(timestamp, 2),
                        "timestamp_formatted": _format_duration(timestamp),
                        "position_offset_seconds": round(position_offset, 2) if position_offset > 0.1 else 0,
                    }
                    if artifact_ref is not None:
                        frame_record["artifact_ref"] = artifact_ref
                    frame_info.append(frame_record)

            if not images:
                return {"success": False, "error": "Failed to extract any frames from the clip"}

            # ---- Output resolution ----
            if height > 0 and height > target_height:
                scale = target_height / height
                output_width = int(width * scale)
                output_height = int(height * scale)
            else:
                output_width = width
                output_height = height

            # ---- Summary ----
            duration_note = ""
            if duration_adjusted:
                duration_note = (
                    f"\n⚠️  Note: Requested duration ({original_end_time - start_time:.2f}s) exceeded 2min limit. "
                    f"Automatically adjusted to {clip_duration:.2f}s."
                )

            frame_interval_frames = (video_fps / effective_fps) if effective_fps > 0 else 0.0
            frame_interval_sec = (1.0 / effective_fps) if effective_fps > 0 else 0.0

            summary = f"""Clip Watch Summary:
- Source: {video_path.name}
- Clip duration: {_format_duration(clip_duration)} ({clip_duration:.2f}s){duration_note}
- Time range: {_format_duration(start_time)} to {_format_duration(end_time)}
- Original resolution: {width}x{height}
- Output resolution: {output_width}x{output_height}
- Requested sampling FPS: {fps:.2f}
- Effective sampling FPS: {effective_fps:.2f}
- Sampling mode: {sampling_mode}
- Frames captured: {len(images)}
- Frame interval: ~{frame_interval_frames:.1f} video frames ({frame_interval_sec:.2f}s)
- JPEG quality: {jpeg_q}

Frame timestamps:
"""
            for info in frame_info:
                summary += f"  Frame {info['frame_number']}: {info['timestamp_formatted']} (frame #{info['frame_index']})\n"

            result_content = [{"type": "text", "text": summary}]
            for info, image in zip(frame_info, images):
                result_content.append(
                    {
                        "type": "text",
                        "text": f"Frame {info['frame_number']} @ {info['timestamp_formatted']} (frame #{info['frame_index']})",
                    }
                )
                result_content.append(image)

            return {
                "type": "mixed",
                "content": result_content,
                "metadata": {
                    "success": True,
                    "num_frames_captured": len(images),
                    "clip_duration": clip_duration,
                    "start_time": start_time,
                    "end_time": end_time,
                    "sampling_fps": fps,
                    "effective_sampling_fps": effective_fps,
                    "sampling_mode": sampling_mode,
                    "output_resolution": f"{output_width}x{output_height}",
                    "frame_info": frame_info,
                    "decoder_backend": decoder_backend,
                },
            }

        finally:
            cap.release()

    except Exception as e:
        logger.error(f"Error watching clip: {e}")
        return {"success": False, "error": f"Failed to watch clip: {str(e)}"}



def save_frame(video_path: str, timestamp: float, output_path: str = None, target_height: int = None) -> dict[str, Any]:
    """
    Save a frame from a video to disk as an image file.
    
    This tool is essential for using MCP vision tools (OCR, object detection) which require
    file paths rather than base64-encoded images. By default it keeps the full frame
    (center-crop keep ratio 1.0) before saving.
    
    ⚠️  IMPORTANT: If Agent and MCP server run on different machines/containers, use a shared
    storage path instead of /tmp. The file must be accessible by both Agent and MCP server.
    
    Args:
        video_path: Absolute path to the video file
        timestamp: Time in seconds (decimal allowed) to extract the frame from
        output_path: Absolute path where the frame should be saved.
                    If None, uses SHARED_FRAMES_DIR or the NexSight runtime frames directory.
                    Default: <runtime_root>/frames/frame_{timestamp}s.png
                    ⚠️  DO NOT use /tmp/ as it's not shared between Agent and MCP server machines.
        target_height: Optional target height for resizing after optional center crop
                      (default: save the frame at its native resolution)
        
    Returns:
        Dictionary containing:
        - success: Boolean indicating if frame was saved
        - output_path: Path where frame was saved
        - timestamp: The timestamp that was extracted
        - resolution: Resolution of saved frame after optional center crop / optional resize
        - error: Error message if failed
    """
    try:
        video_path = Path(video_path)
        if not video_path.exists():
            return {
                "success": False,
                "error": f"Video file not found: {video_path}",
            }
        
        # Determine output path
        if output_path is None:
            # Use shared storage when configured, otherwise the local runtime root
            import os
            # The MCP server must mount the same directory when it runs remotely
            shared_dir = os.getenv("SHARED_FRAMES_DIR") or str(runtime_root() / "frames")
            # Ensure the directory exists
            Path(shared_dir).mkdir(parents=True, exist_ok=True)
            output_path = Path(shared_dir) / f"frame_{timestamp:.1f}s.png"
            logger.info(f"No output_path provided, using configured frame path: {output_path}")
        else:
            output_path = Path(output_path)
        
        # Ensure output directory exists
        output_dir = output_path.parent
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to create output directory {output_dir}: {str(e)}",
                "suggestion": "Ensure the directory path is writable and accessible. If using shared storage, verify the mount point is correct."
            }
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {
                "success": False,
                "error": f"Failed to open video file: {video_path}",
            }
        
        try:
            # Get video properties
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / video_fps if video_fps > 0 else 0
            
            # Validate timestamp
            if timestamp < 0:
                timestamp = 0
            if timestamp > duration:
                timestamp = duration
            
            # Calculate frame index
            frame_idx = int(timestamp * video_fps)
            if frame_idx >= total_frames:
                frame_idx = total_frames - 1
            
            # Seek to the frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            
            # Verify actual position after seeking
            actual_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            
            # If positioning is inaccurate, try to read forward to target frame
            if actual_pos < frame_idx:
                # Read forward to reach target frame
                while actual_pos < frame_idx:
                    ret_temp, _ = cap.read()
                    if not ret_temp:
                        break
                    actual_pos += 1
            
            ret, frame = cap.read()
            
            decoder_backend = "opencv"
            if not ret or frame is None:
                decoder_backend = "pyav"
                decoded_frames = _decode_frames_pyav_at_times(video_path, [timestamp])
                try:
                    frame, actual_timestamp = next(decoded_frames)
                finally:
                    decoded_frames.close()
                actual_frame_pos = int(round(actual_timestamp * video_fps))
            else:
                # Use actual position for verification
                actual_frame_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1  # -1 because read() advances position
                if actual_frame_pos < 0:
                    actual_frame_pos = frame_idx  # Fallback to requested frame_idx
            
            # Warn if positioning mismatch is significant
            position_offset = abs(actual_frame_pos - frame_idx) / video_fps if video_fps > 0 else 0
            if position_offset > 0.5:
                logger.warning(
                    f"Frame positioning mismatch in save_frame: requested frame {frame_idx} "
                    f"({timestamp:.2f}s), got frame {actual_frame_pos} "
                    f"({actual_frame_pos/video_fps:.2f}s), offset: {position_offset:.2f}s"
                )
                # Use actual timestamp for accuracy
                timestamp = actual_frame_pos / video_fps if video_fps > 0 else timestamp
            
            # Apply the configured center-crop keep ratio (default 1.0 keeps full frame).
            frame = _center_crop_frame(frame)
            cropped_height, cropped_width = frame.shape[:2]

            # Resize if target_height is specified
            if target_height and target_height > 0 and cropped_height > target_height:
                scale = target_height / cropped_height
                new_width = int(cropped_width * scale)
                new_height = target_height
                frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
                saved_width, saved_height = new_width, new_height
            else:
                saved_width, saved_height = cropped_width, cropped_height
            
            # Convert BGR to RGB for PIL
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            
            # Determine format from extension
            ext = output_path.suffix.lower()
            if ext in ['.jpg', '.jpeg']:
                pil_image.save(str(output_path), format='JPEG', quality=95)
            elif ext == '.png':
                pil_image.save(str(output_path), format='PNG')
            else:
                # Default to PNG
                output_path = output_path.with_suffix('.png')
                pil_image.save(str(output_path), format='PNG')
            
            logger.info(f"✅ Saved frame at {timestamp}s to {output_path}")
            
            return {
                "success": True,
                "output_path": str(output_path),
                "timestamp": timestamp,
                "timestamp_formatted": _format_duration(timestamp),
                "frame_index": actual_frame_pos,  # Use actual position
                "requested_frame_index": frame_idx,  # Keep requested for reference
                "requested_timestamp": frame_idx / video_fps if video_fps > 0 else timestamp,
                "position_offset_seconds": round(position_offset, 2) if position_offset > 0.1 else 0,
                "resolution": f"{saved_width}x{saved_height}",
                "original_resolution": f"{width}x{height}",
                "cropped_resolution": f"{cropped_width}x{cropped_height}",
                "center_crop_ratio": SAVE_FRAME_CENTER_CROP_RATIO,
                "decoder_backend": decoder_backend,
                "message": f"Frame saved successfully. You can now use this path with MCP tools: {output_path}",
            }
            
        finally:
            cap.release()
            
    except Exception as e:
        logger.error(f"Error saving frame: {e}")
        return {
            "success": False,
            "error": f"Failed to save frame: {str(e)}",
        }


# ============================================================================
# Video Embedding & Retrieval Tools
# ============================================================================

# Global cache for video clip embeddings (in-memory, per-session)
# Key includes embedding-sensitive params to avoid stale cache collisions.
# Changed from frame-level to clip-level embedding (VideoDeepResearch style)
_VIDEO_EMBEDDING_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_video_cache_key(
    video_path: str,
    start_time: float = 0.0,
    end_time: float = -1.0,
    clip_duration: float = 5.0,
    frames_per_clip: int = 8,
    instruction: Optional[str] = None,
    use_native_video: bool = True,
) -> str:
    """Generate a unique cache key for clip embeddings of a video segment."""
    video_hash = hashlib.md5(str(video_path).encode()).hexdigest()[:12]
    instruction_hash = hashlib.md5(_normalize_embedding_instruction(instruction).encode()).hexdigest()[:8]
    mode = "video" if use_native_video else "image"
    return (
        f"{video_hash}_{start_time:.3f}_{end_time:.3f}_{clip_duration:.4f}"
        f"_f{int(frames_per_clip)}_{mode}_{instruction_hash}"
    )


def _get_video_cache_prefix(
    video_path: str,
    start_time: float = 0.0,
    end_time: float = -1.0,
    clip_duration: float = 5.0,
) -> str:
    """Prefix for locating cache entries across different embedding configs."""
    video_hash = hashlib.md5(str(video_path).encode()).hexdigest()[:12]
    return f"{video_hash}_{start_time:.3f}_{end_time:.3f}_{clip_duration:.4f}_"


def _frame_to_base64_for_embedding(frame: np.ndarray, target_size: int = 448) -> str:
    """Convert frame to base64 for embedding API (full-FOV resize + pad)."""
    frame = _resize_with_padding(frame, target_size, target_size)
    
    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Encode to base64
    pil_image = Image.fromarray(rgb_frame)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _extract_clip_frames(
    cap: cv2.VideoCapture,
    start_time: float,
    end_time: float,
    video_fps: float,
    frames_per_clip: int = 8,
) -> List[np.ndarray]:
    """
    Extract frames from a clip for embedding.
    
    Similar to VideoDeepResearch's approach: uniformly sample frames_per_clip frames
    from the clip duration to capture temporal information.
    
    Args:
        cap: OpenCV VideoCapture object
        start_time: Clip start time in seconds
        end_time: Clip end time in seconds
        video_fps: Video frames per second
        frames_per_clip: Number of frames to sample per clip (default: 8, like VideoDeepResearch)
        
    Returns:
        List of frames (BGR numpy arrays)
    """
    clip_duration = end_time - start_time
    if clip_duration <= 0:
        return []
    
    # Calculate frame indices to sample
    start_frame = int(start_time * video_fps)
    end_frame = int(end_time * video_fps)
    total_clip_frames = end_frame - start_frame
    
    if total_clip_frames <= 0:
        return []
    
    # Uniformly sample frames_per_clip frames from the clip
    if total_clip_frames <= frames_per_clip:
        # If clip has fewer frames than needed, sample all and pad
        frame_indices = list(range(start_frame, end_frame))
    else:
        # Uniformly sample
        step = total_clip_frames / frames_per_clip
        frame_indices = [start_frame + int(i * step) for i in range(frames_per_clip)]
    
    frames = []
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
    
    # Pad with last frame if needed (like VideoDeepResearch)
    while len(frames) < frames_per_clip and len(frames) > 0:
        frames.append(frames[-1].copy())
    
    return frames[:frames_per_clip]


def _frames_to_clip_embedding_input(
    frames: List[np.ndarray],
    target_size: int = 448,
) -> str:
    """
    Convert multiple frames into a single base64 representation for clip embedding.
    
    Strategy: Create a grid/mosaic of frames to capture temporal information in one image.
    This allows using image embedding APIs while preserving some temporal context.
    
    For 8 frames, creates a 4x2 grid.
    
    Args:
        frames: List of BGR frames
        target_size: Size of the output mosaic image
        
    Returns:
        Base64-encoded mosaic image
    """
    if not frames:
        return ""
    
    num_frames = len(frames)
    
    # Determine grid layout (prefer wider grids for video)
    if num_frames <= 2:
        cols, rows = num_frames, 1
    elif num_frames <= 4:
        cols, rows = 2, 2
    elif num_frames <= 6:
        cols, rows = 3, 2
    elif num_frames <= 8:
        cols, rows = 4, 2
    else:
        cols, rows = 4, 3  # Max 12 frames
    
    # Calculate individual frame size
    frame_size = target_size // max(cols, rows)
    
    # Create mosaic
    mosaic_width = cols * frame_size
    mosaic_height = rows * frame_size
    mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.uint8)
    
    for i, frame in enumerate(frames[:cols * rows]):
        row = i // cols
        col = i % cols
        
        # Preserve full frame with letterbox resize to avoid dropping edge details.
        resized = _resize_with_padding(frame, frame_size, frame_size)
        
        # Place in mosaic
        y_start = row * frame_size
        x_start = col * frame_size
        mosaic[y_start:y_start + frame_size, x_start:x_start + frame_size] = resized
    
    # Convert to RGB and encode
    rgb_mosaic = cv2.cvtColor(mosaic, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_mosaic)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _call_embedding_api(
    items: Optional[List[Dict[str, Any]]] = None,
    images_base64: Optional[List[str]] = None,
    texts: Optional[List[str]] = None,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    batch_size: int = 8,
    instruction: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Call embedding API with a unified messages schema for both query and document.

    Supported item fields:
    - text: str
    - image_url: data URI / URL string
    - video_url: data URI / URL string
    - instruction: optional per-item instruction override
    """
    if requests is None:
        return None, "requests library not installed. Install with: pip install requests"

    # Backward compatibility: legacy args -> unified items
    normalized_items: List[Dict[str, Any]] = list(items or [])
    for img_b64 in images_base64 or []:
        normalized_items.append({"image_url": f"data:image/jpeg;base64,{img_b64}"})
    for text in texts or []:
        normalized_items.append({"text": text})

    if not normalized_items:
        return None, "No embedding inputs provided"

    api_base_url = api_base_url or os.getenv("EMBEDDING_API_BASE_URL", "http://localhost:8000/v1")
    api_key = api_key or os.getenv("EMBEDDING_API_KEY", "empty")
    model = model or os.getenv("EMBEDDING_MODEL", "qwen3-vl-8b-embedding")
    api_base_url = api_base_url.rstrip("/")
    endpoint = f"{api_base_url}/embeddings"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    default_instruction = _normalize_embedding_instruction(instruction)

    def _build_payload(item: Dict[str, Any]) -> Dict[str, Any]:
        item_instruction = _normalize_embedding_instruction(item.get("instruction") or default_instruction)
        content: List[Dict[str, Any]] = []

        image_url = item.get("image_url")
        video_url = item.get("video_url")
        text = item.get("text")

        if video_url:
            content.append({"type": "video_url", "video_url": {"url": video_url}})
        if image_url:
            content.append({"type": "image_url", "image_url": {"url": image_url}})
        if text is not None:
            content.append({"type": "text", "text": str(text)})
        if not content:
            content.append({"type": "text", "text": ""})

        return {
            "model": model,
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": item_instruction}]},
                {"role": "user", "content": content},
            ],
            "encoding_format": "float",
        }

    def _request_one(item: Dict[str, Any]) -> Tuple[Optional[List[float]], Optional[str]]:
        payload = _build_payload(item)
        timeout = 180 if item.get("video_url") else 120
        try:
            response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
            if not response.ok:
                return None, f"Embedding API request failed: {response.status_code} {response.text[:500]}"
            result = response.json()
            data = result.get("data", [])
            if not data or "embedding" not in data[0]:
                return None, f"Embedding API error: unexpected response format: {json.dumps(result)[:500]}"
            return data[0]["embedding"], None
        except requests.exceptions.RequestException as e:
            detail = ""
            if getattr(e, "response", None) is not None:
                detail = f" | status={e.response.status_code} body={e.response.text[:500]}"
            return None, f"Embedding API request failed: {str(e)}{detail}"
        except Exception as e:
            return None, f"Embedding API error: {str(e)}"

    batch_size = max(1, int(batch_size))
    max_workers = max(1, min(batch_size, 8))
    all_embeddings: List[List[float]] = []

    for i in range(0, len(normalized_items), batch_size):
        batch = normalized_items[i:i + batch_size]
        batch_embeddings: List[Optional[List[float]]] = [None] * len(batch)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {executor.submit(_request_one, item): idx for idx, item in enumerate(batch)}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                embedding, error = future.result()
                if error:
                    return None, error
                batch_embeddings[idx] = embedding

        all_embeddings.extend([emb for emb in batch_embeddings if emb is not None])

    if not all_embeddings:
        return None, "No embeddings returned from API"

    return np.array(all_embeddings, dtype=np.float32), None


def _cosine_similarity(query_embedding: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between query and all embeddings."""
    # Normalize
    query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
    embeddings_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    
    # Compute similarity
    similarities = np.dot(embeddings_norm, query_norm)
    return similarities


def _contains_cjk(text: str) -> bool:
    """Return True if text contains common CJK ideographs."""
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _build_context_query_from_focus(focus_query: str) -> str:
    """
    Build a coarse-grained context query from a focus query.

    The goal is to align with full-scene visual embeddings first, then let the
    focus query do fine-grained discrimination.
    """
    focus = (focus_query or "").strip()
    if not focus:
        return "Describe the overall scene, primary objects, and key activities in the clip."
    if _contains_cjk(focus):
        return f"请描述与该目标相关的整体场景、主要对象和关键动作：{focus}"
    return f"Describe the overall scene, primary objects, and key activities related to: {focus}"


def _rank_with_context_then_focus(
    embeddings: np.ndarray,
    focus_embedding: np.ndarray,
    context_embedding: Optional[np.ndarray],
    top_k: int,
    context_weight: float = 0.3,
    context_recall_multiplier: int = 8,
    context_min_candidates: int = 24,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """
    Two-stage retrieval:
    1) context query performs broad recall
    2) focus query performs fine-grained ranking in recalled candidates
    """
    focus_similarities = _cosine_similarity(focus_embedding, embeddings)

    if context_embedding is None:
        return focus_similarities, focus_similarities, None, {
            "mode": "focus_only",
            "context_weight": 0.0,
            "candidate_pool_size": len(focus_similarities),
        }

    context_similarities = _cosine_similarity(context_embedding, embeddings)
    weight = float(max(0.0, min(0.8, context_weight)))
    fused_scores = (1.0 - weight) * focus_similarities + weight * context_similarities

    candidate_pool_size = min(
        len(fused_scores),
        max(int(top_k) * max(1, int(context_recall_multiplier)), int(context_min_candidates)),
    )

    if candidate_pool_size >= len(fused_scores):
        return fused_scores, focus_similarities, context_similarities, {
            "mode": "context_then_focus",
            "context_weight": weight,
            "candidate_pool_size": len(fused_scores),
        }

    # Gate by context recall pool, but keep a small focus backdoor to avoid hard misses.
    gated_scores = np.full_like(fused_scores, -1e9, dtype=np.float32)
    context_top_idx = np.argsort(context_similarities)[::-1][:candidate_pool_size]
    gated_scores[context_top_idx] = fused_scores[context_top_idx]

    focus_backdoor_k = min(len(fused_scores), max(int(top_k) * 2, 8))
    focus_top_idx = np.argsort(focus_similarities)[::-1][:focus_backdoor_k]
    gated_scores[focus_top_idx] = np.maximum(gated_scores[focus_top_idx], fused_scores[focus_top_idx])

    return gated_scores, focus_similarities, context_similarities, {
        "mode": "context_then_focus",
        "context_weight": weight,
        "candidate_pool_size": int(candidate_pool_size),
    }


def embed_video_frames(
    video_path: str,
    start_time: float = 0.0,
    end_time: float = -1.0,
    clip_duration: float = 5.0,
    frames_per_clip: int = 8,
    force_recompute: bool = False,
    sample_fps: Optional[float] = None,
    instruction: Optional[str] = None,
    use_native_video: bool = True,
    embedding_batch_size: int = 8,
) -> dict[str, Any]:
    """
    Embed video clips for semantic retrieval (clip-level, VideoDeepResearch style).
    
    This tool allows the agent to SELECTIVELY embed specific time ranges of a video.
    Each clip within the segment is represented by a single embedding vector that 
    captures temporal information from multiple frames.
    
    **Key Features:**
    1. SELECTIVE: Only embed the segment you're interested in (saves compute)
    2. CLIP-LEVEL: Each clip (e.g., 5 seconds) → 1 embedding (not per-frame)
    3. TEMPORAL: Multiple frames per clip capture motion/action information
    
    **Recommended Workflow:**
    1. Use glance_video to get a quick overview of the video
    2. Identify interesting time ranges based on the overview
    3. Call embed_video_frames on those specific ranges
    4. Use retrieve_video_frames to find relevant clips by text query
    5. Use watch_clip to examine the retrieved clips in detail
    
    Args:
        video_path: Absolute path to the video file
        start_time: Start time of segment to embed in seconds (default: 0.0 = video start)
                   Set this to focus on specific parts of the video
        end_time: End time of segment to embed in seconds (default: -1.0 = video end)
                 Set this to limit the embedding range
        clip_duration: Duration of each clip in seconds (default: 5.0)
                      - Shorter clips (2-3s) = finer temporal resolution, more embeddings
                      - Longer clips (10s) = coarser resolution, fewer embeddings
                      - Recommended: 5s for general use, 2-3s for action-dense videos
        frames_per_clip: Number of frames to sample per clip (default: 8)
                        These frames are combined into a mosaic for embedding
        force_recompute: If True, recompute embeddings even if cached
        
    Returns:
        Dictionary containing:
        - success: Boolean indicating if embedding was successful
        - num_clips_embedded: Number of clips that were embedded
        - segment_duration: Duration of the embedded segment in seconds
        - segment_range: Human-readable time range string
        - clip_duration: Duration of each clip
        - clip_info: List of clip time ranges with details
        - cache_key: Key to reference these embeddings
        - message: Status message with next steps
        
    Examples:
        # Embed only the first 2 minutes of a video (24 clips at 5s each)
        embed_video_frames(video_path, start_time=0, end_time=120, clip_duration=5)
        
        # Embed a specific interesting segment with finer granularity
        embed_video_frames(video_path, start_time=45, end_time=90, clip_duration=3)
        
        # Embed entire video (use with caution for long videos)
        embed_video_frames(video_path)  # start_time=0, end_time=-1 (full video)
    """
    try:
        video_path = Path(video_path)
        if not video_path.exists():
            return {"success": False, "error": f"Video file not found: {video_path}"}

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"success": False, "error": f"Failed to open video file: {video_path}"}

        try:
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            video_duration = total_frames / video_fps if video_fps > 0 else 0

            if total_frames == 0:
                return {"success": False, "error": "Video has no frames"}

            if start_time < 0:
                start_time = 0.0
            if end_time < 0 or end_time > video_duration:
                end_time = video_duration
            if start_time >= end_time:
                return {
                    "success": False,
                    "error": f"Invalid time range: start_time ({start_time:.2f}s) must be less than end_time ({end_time:.2f}s)",
                }

            # Legacy compatibility: sample_fps in prompts -> map to clip duration.
            # This prevents tool-call mismatch when old prompts pass sample_fps.
            sample_fps_used = False
            if sample_fps is not None:
                try:
                    sample_fps = float(sample_fps)
                except Exception:
                    sample_fps = None
                if sample_fps and sample_fps > 0:
                    clip_duration = 1.0 / sample_fps
                    frames_per_clip = 1
                    sample_fps_used = True

            segment_duration = end_time - start_time
            if clip_duration <= 0:
                clip_duration = 5.0
            if clip_duration > segment_duration:
                clip_duration = segment_duration

            frames_per_clip = max(1, int(frames_per_clip))
            instruction_text = _normalize_embedding_instruction(instruction)

            # Limit total clips BEFORE cache key generation, so key matches actual embedded range.
            num_clips = int(np.ceil(segment_duration / clip_duration))
            max_clips = 120
            if num_clips > max_clips:
                logger.warning(
                    f"Segment would produce {num_clips} clips, limiting to {max_clips}. "
                    f"Consider using a smaller time range or larger clip_duration."
                )
                end_time = start_time + max_clips * clip_duration
                segment_duration = end_time - start_time
                num_clips = max_clips

            cache_key = _get_video_cache_key(
                str(video_path),
                start_time,
                end_time,
                clip_duration,
                frames_per_clip=frames_per_clip,
                instruction=instruction_text,
                use_native_video=use_native_video,
            )

            if not force_recompute and cache_key in _VIDEO_EMBEDDING_CACHE:
                cached = _VIDEO_EMBEDDING_CACHE[cache_key]
                return {
                    "success": True,
                    "num_clips_embedded": cached["num_clips"],
                    "segment_duration": cached["segment_duration"],
                    "segment_range": f"{_format_duration(cached['segment_start'])} - {_format_duration(cached['segment_end'])}",
                    "clip_duration": cached["clip_duration"],
                    "cache_key": cache_key,
                    "message": (
                        f"Segment already embedded with {cached['num_clips']} clips. "
                        f"Use retrieve_video_frames(video_path, query, start_time={start_time}, "
                        f"end_time={end_time}, clip_duration={clip_duration}) to search."
                    ),
                    "cached": True,
                }

            clip_info: List[Dict[str, Any]] = []
            primary_items: List[Dict[str, Any]] = []
            fallback_image_items: List[Dict[str, Any]] = []

            logger.info(
                f"Embedding {num_clips} clips from {video_path.name} "
                f"[{_format_duration(start_time)} - {_format_duration(end_time)}]"
            )

            native_video_attempted = False
            for i in range(num_clips):
                clip_start = start_time + i * clip_duration
                clip_end = min(clip_start + clip_duration, end_time)
                frames = _extract_clip_frames(cap, clip_start, clip_end, video_fps, frames_per_clip)
                if not frames:
                    logger.warning(f"Failed to extract frames for clip {i} [{clip_start:.1f}s - {clip_end:.1f}s]")
                    continue

                mosaic_b64 = _frames_to_clip_embedding_input(frames)
                if not mosaic_b64:
                    continue
                image_data_uri = f"data:image/jpeg;base64,{mosaic_b64}"

                item: Dict[str, Any]
                if use_native_video:
                    video_data_uri = _frames_to_video_data_uri(
                        frames,
                        clip_duration=clip_end - clip_start,
                        max_frames=min(30, max(frames_per_clip, 1)),
                        target_height=224,
                    )
                    if video_data_uri:
                        native_video_attempted = True
                        item = {"video_url": video_data_uri, "instruction": instruction_text}
                    else:
                        item = {"image_url": image_data_uri, "instruction": instruction_text}
                else:
                    item = {"image_url": image_data_uri, "instruction": instruction_text}

                primary_items.append(item)
                fallback_image_items.append({"image_url": image_data_uri, "instruction": instruction_text})
                clip_info.append({
                    "clip_index": i,
                    "start_time": round(clip_start, 2),
                    "end_time": round(clip_end, 2),
                    "start_formatted": _format_duration(clip_start),
                    "end_formatted": _format_duration(clip_end),
                    "num_frames": len(frames),
                })

            if not primary_items:
                return {"success": False, "error": "Failed to extract any clips from the segment"}

            logger.info(f"Calling embedding API for {len(primary_items)} clips...")
            start_embed_time = time.time()
            embeddings, error = _call_embedding_api(
                items=primary_items,
                instruction=instruction_text,
                batch_size=embedding_batch_size,
            )
            used_native_video = use_native_video and any("video_url" in item for item in primary_items)

            if error and native_video_attempted:
                logger.warning(f"Native video embedding failed, fallback to image mosaic mode: {error}")
                embeddings, error = _call_embedding_api(
                    items=fallback_image_items,
                    instruction=instruction_text,
                    batch_size=embedding_batch_size,
                )
                used_native_video = False

            if error:
                return {"success": False, "error": f"Embedding failed: {error}"}

            embed_time = time.time() - start_embed_time
            logger.info(f"Clip embedding completed in {embed_time:.2f}s")

            _VIDEO_EMBEDDING_CACHE[cache_key] = {
                "embeddings": embeddings,
                "clip_info": clip_info,
                "video_path": str(video_path),
                "video_fps": video_fps,
                "video_duration": video_duration,
                "segment_start": start_time,
                "segment_end": end_time,
                "segment_duration": segment_duration,
                "clip_duration": clip_duration,
                "frames_per_clip": frames_per_clip,
                "instruction": instruction_text,
                "use_native_video": used_native_video,
                "num_clips": len(clip_info),
                "width": width,
                "height": height,
                "embed_time": embed_time,
            }

            sample_note = ""
            if sample_fps_used and sample_fps:
                sample_note = f" (mapped from sample_fps={sample_fps:.2f})"

            return {
                "success": True,
                "num_clips_embedded": len(clip_info),
                "segment_duration": round(segment_duration, 2),
                "segment_range": f"{_format_duration(start_time)} - {_format_duration(end_time)}",
                "video_duration": round(video_duration, 2),
                "clip_duration": clip_duration,
                "frames_per_clip": frames_per_clip,
                "instruction": instruction_text,
                "use_native_video": used_native_video,
                "embedding_time_seconds": round(embed_time, 2),
                "cache_key": cache_key,
                "clip_info": clip_info[:5] if len(clip_info) > 5 else clip_info,
                "message": (
                    f"Successfully embedded {len(clip_info)} clips (each {clip_duration}s with "
                    f"{frames_per_clip} frames){sample_note} from "
                    f"[{_format_duration(start_time)} - {_format_duration(end_time)}]. "
                    f"Use retrieve_video_frames(video_path, query, start_time={start_time}, "
                    f"end_time={end_time}, clip_duration={clip_duration}, frames_per_clip={frames_per_clip}) to search."
                ),
                "cached": False,
            }
        finally:
            cap.release()
    except Exception as e:
        logger.error(f"Error embedding video clips: {e}")
        return {"success": False, "error": f"Failed to embed video clips: {str(e)}"}


def retrieve_video_frames(
    video_path: str,
    query: str,
    start_time: float = 0.0,
    end_time: float = -1.0,
    clip_duration: float = 5.0,
    top_k: int = 10,
    return_images: bool = True,
    target_height: int = 360,
    frames_per_clip: int = 8,
    sample_fps: Optional[float] = None,
    instruction: Optional[str] = None,
    use_native_video: bool = True,
    embedding_batch_size: int = 8,
    context_query: Optional[str] = None,
    enable_context_focus_retrieval: bool = True,
    context_query_weight: float = 0.3,
) -> dict[str, Any]:
    """
    Retrieve the most relevant video clips based on a text query.
    
    This tool searches through clip-level embeddings to find time segments
    that best match your text description. You MUST call embed_video_frames first
    with the SAME parameters (start_time, end_time, clip_duration).
    
    **Key Features:**
    1. Returns TIME SEGMENTS (e.g., 10s-15s) not individual frames
    2. Each result represents a clip with temporal context
    3. Better for finding actions/events that span multiple frames
    
    After finding relevant clips, use watch_clip to examine them in detail.
    
    Args:
        video_path: Absolute path to the video file (must be previously embedded)
        query: Text description of what you're looking for
               Examples: "red car turning left", "person crossing the street",
                        "traffic light changing to green", "congested intersection"
        start_time: Start time of the embedded segment (MUST match embed_video_frames)
        end_time: End time of the embedded segment (MUST match embed_video_frames)
        clip_duration: Clip duration used during embedding (MUST match embed_video_frames)
        top_k: Number of most relevant clips to return (default: 3)
        return_images: Whether to return preview frames from each clip (default: True)
                      Set to False to only get timestamps without images
        target_height: Height of returned preview images (default: 360)
        context_query: Optional coarse-grained scene query. If omitted and
                      enable_context_focus_retrieval=True, a context query is
                      auto-built from `query`.
        enable_context_focus_retrieval: Whether to use two-stage retrieval
                                       (context recall + focus rerank).
        context_query_weight: Fusion weight for context similarity in [0, 0.8].
        
    Returns:
        Dictionary containing:
        - success: Boolean indicating if retrieval was successful
        - results: List of retrieved clips with time ranges and similarity scores
        - images: (if return_images=True) Preview frames from each clip
        - message: Summary with suggested next steps (use watch_clip)
        
    Examples:
        # First embed the segment
        embed_video_frames(video_path, start_time=0, end_time=120, clip_duration=5)
        
        # Then retrieve relevant clips
        result = retrieve_video_frames(
            video_path, 
            query="car running red light",
            start_time=0, end_time=120, clip_duration=5,
            top_k=10
        )
        
        # Examine the top result in detail
        watch_clip(video_path, result['results'][0]['start_time'], result['results'][0]['end_time'])
    """
    try:
        video_path = Path(video_path)
        if not video_path.exists():
            return {"success": False, "error": f"Video file not found: {video_path}"}

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"success": False, "error": f"Failed to open video file: {video_path}"}

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_duration = total_frames / video_fps if video_fps > 0 else 0

        if start_time < 0:
            start_time = 0.0
        if end_time < 0 or end_time > video_duration:
            end_time = video_duration

        if sample_fps is not None:
            try:
                sample_fps = float(sample_fps)
            except Exception:
                sample_fps = None
            if sample_fps and sample_fps > 0:
                clip_duration = 1.0 / sample_fps
                frames_per_clip = 1

        frames_per_clip = max(1, int(frames_per_clip))
        instruction_text = _normalize_embedding_instruction(instruction)
        cache_key = _get_video_cache_key(
            str(video_path),
            start_time,
            end_time,
            clip_duration,
            frames_per_clip=frames_per_clip,
            instruction=instruction_text,
            use_native_video=use_native_video,
        )

        cached = _VIDEO_EMBEDDING_CACHE.get(cache_key)
        resolved_cache_key = cache_key

        # Fallback: same segment but different embedding config.
        if cached is None:
            prefix = _get_video_cache_prefix(str(video_path), start_time, end_time, clip_duration)
            matched = [k for k in _VIDEO_EMBEDDING_CACHE.keys() if k.startswith(prefix)]
            if len(matched) == 1:
                resolved_cache_key = matched[0]
                cached = _VIDEO_EMBEDDING_CACHE[resolved_cache_key]
                logger.warning(
                    f"Exact cache key not found. Using compatible cache entry: {resolved_cache_key}"
                )
            elif len(matched) > 1:
                cap.release()
                return {
                    "success": False,
                    "error": (
                        "Multiple cached embeddings found for this segment with different configs. "
                        "Please specify matching frames_per_clip/instruction/use_native_video."
                    ),
                    "num_candidates": len(matched),
                }

        if cached is None:
            cap.release()
            return {
                "success": False,
                "error": "Segment not embedded yet. Please call embed_video_frames first with matching parameters.",
                "suggestion": (
                    f"embed_video_frames('{video_path}', start_time={start_time}, end_time={end_time}, "
                    f"clip_duration={clip_duration}, frames_per_clip={frames_per_clip})"
                ),
            }

        embeddings = cached["embeddings"]
        clip_info = cached["clip_info"]
        cached_clip_duration = cached.get("clip_duration", clip_duration)

        query = (query or "").strip()
        if not query:
            cap.release()
            return {"success": False, "error": "Query cannot be empty"}

        context_query_text: Optional[str] = None
        if enable_context_focus_retrieval:
            context_query_text = (context_query or "").strip() or _build_context_query_from_focus(query)

        query_items: List[Dict[str, Any]] = []
        if context_query_text:
            query_items.append({"text": context_query_text, "instruction": instruction_text})
        query_items.append({"text": query, "instruction": instruction_text})

        query_embeddings, error = _call_embedding_api(
            items=query_items,
            instruction=instruction_text,
            batch_size=max(1, min(int(embedding_batch_size), 4)),
        )
        if error:
            cap.release()
            return {"success": False, "error": f"Failed to embed query: {error}"}

        top_k = max(1, min(int(top_k), len(clip_info)))
        if context_query_text:
            context_embedding = query_embeddings[0]
            focus_embedding = query_embeddings[1]
        else:
            context_embedding = None
            focus_embedding = query_embeddings[0]

        (
            ranking_scores,
            focus_similarities,
            context_similarities,
            retrieval_meta,
        ) = _rank_with_context_then_focus(
            embeddings=embeddings,
            focus_embedding=focus_embedding,
            context_embedding=context_embedding,
            top_k=top_k,
            context_weight=context_query_weight,
        )
        top_indices = np.argsort(ranking_scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            clip = clip_info[idx]
            result_item = {
                "rank": rank + 1,
                "clip_index": clip["clip_index"],
                "start_time": clip["start_time"],
                "end_time": clip["end_time"],
                "time_range": f"{clip['start_formatted']} - {clip['end_formatted']}",
                "similarity_score": round(float(ranking_scores[idx]), 4),
                "focus_similarity": round(float(focus_similarities[idx]), 4),
            }
            if context_similarities is not None:
                result_item["context_similarity"] = round(float(context_similarities[idx]), 4)
            results.append(result_item)

        images = []
        if return_images and results:
            try:
                for res in results:
                    mid_time = (res["start_time"] + res["end_time"]) / 2
                    frame_idx = int(mid_time * video_fps)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        data_uri = _encode_frame_to_base64(frame, target_height, jpeg_quality=80)
                        images.append({
                            "type": "image",
                            "image_url": data_uri,
                            "detail": "high" if target_height >= 360 else "low",
                        })
            except Exception as e:
                logger.warning(f"Failed to extract preview frames: {e}")

        cap.release()

        summary = f"""Clip Retrieval Results for query: "{query}"

Searched {len(clip_info)} clips (each {cached_clip_duration}s) in segment [{_format_duration(start_time)} - {_format_duration(end_time)}]
Retrieval mode: {retrieval_meta.get("mode", "focus_only")}
"""
        if context_query_text:
            summary += (
                f'Context query: "{context_query_text}"\n'
                f"Context recall pool: {retrieval_meta.get('candidate_pool_size', len(clip_info))} clips\n"
            )
        summary += f"""
Found {len(results)} most relevant clips:
"""
        for res in results:
            summary += f"  #{res['rank']}: {res['time_range']} (similarity: {res['similarity_score']:.3f})\n"

        if results:
            summary += f"""
Next steps - Use watch_clip to examine these clips in detail:
  watch_clip("{video_path}", {results[0]['start_time']}, {results[0]['end_time']})
"""

        if return_images and images:
            result_content = [{"type": "text", "text": summary}]
            for res, img in zip(results, images):
                result_content.append({
                    "type": "text",
                    "text": f"\n--- Clip #{res['rank']}: {res['time_range']} (score: {res['similarity_score']:.3f}) ---",
                })
                result_content.append(img)

            return {
                "type": "mixed",
                "content": result_content,
                "metadata": {
                    "success": True,
                    "query": query,
                    "context_query": context_query_text,
                    "num_results": len(results),
                    "results": results,
                    "segment_range": f"{_format_duration(start_time)} - {_format_duration(end_time)}",
                    "clip_duration": cached_clip_duration,
                    "cache_key": resolved_cache_key,
                    "retrieval_mode": retrieval_meta.get("mode", "focus_only"),
                    "context_query_weight": retrieval_meta.get("context_weight", 0.0),
                    "candidate_pool_size": retrieval_meta.get("candidate_pool_size", len(clip_info)),
                },
            }

        return {
            "success": True,
            "query": query,
            "context_query": context_query_text,
            "num_results": len(results),
            "results": results,
            "segment_range": f"{_format_duration(start_time)} - {_format_duration(end_time)}",
            "clip_duration": cached_clip_duration,
            "cache_key": resolved_cache_key,
            "retrieval_mode": retrieval_meta.get("mode", "focus_only"),
            "context_query_weight": retrieval_meta.get("context_weight", 0.0),
            "candidate_pool_size": retrieval_meta.get("candidate_pool_size", len(clip_info)),
            "message": summary,
        }
    except Exception as e:
        logger.error(f"Error retrieving video clips: {e}")
        return {"success": False, "error": f"Failed to retrieve video clips: {str(e)}"}


def clear_video_embedding_cache(
    video_path: Optional[str] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    clip_duration: Optional[float] = None,
    frames_per_clip: Optional[int] = None,
    instruction: Optional[str] = None,
    use_native_video: Optional[bool] = None,
) -> dict[str, Any]:
    """
    Clear the video clip embedding cache.
    
    This tool clears cached clip embeddings to free memory. Use when:
    - You're done analyzing a video segment and want to free memory
    - You want to re-embed a segment with different clip_duration
    - You want to embed a different time range of the same video
    
    Args:
        video_path: Optional path to clear specific video's cache
        start_time: Optional start time (requires video_path, end_time, clip_duration)
        end_time: Optional end time (requires video_path, start_time, clip_duration)
        clip_duration: Optional clip duration (requires video_path, start_time, end_time)
        
        Behavior:
        - If no parameters: clears ALL cached embeddings
        - If only video_path: clears all segments for that video
        - If all parameters: clears only that specific segment
        
    Returns:
        Dictionary with success status and cleared cache info.
    """
    global _VIDEO_EMBEDDING_CACHE
    
    if video_path is None:
        # Clear all
        num_cleared = len(_VIDEO_EMBEDDING_CACHE)
        _VIDEO_EMBEDDING_CACHE = {}
        return {
            "success": True,
            "message": f"Cleared all {num_cleared} cached clip embeddings.",
            "num_cleared": num_cleared,
        }
    
    video_hash = hashlib.md5(str(video_path).encode()).hexdigest()[:12]
    
    if start_time is not None and end_time is not None and clip_duration is not None:
        # Clear specific segment. If full config is provided, clear exact key; otherwise clear all variants for the segment.
        keys_to_delete: List[str] = []
        if frames_per_clip is not None and use_native_video is not None:
            exact_key = _get_video_cache_key(
                str(video_path),
                start_time,
                end_time,
                clip_duration,
                frames_per_clip=int(frames_per_clip),
                instruction=instruction,
                use_native_video=bool(use_native_video),
            )
            if exact_key in _VIDEO_EMBEDDING_CACHE:
                keys_to_delete = [exact_key]
        else:
            prefix = _get_video_cache_prefix(str(video_path), start_time, end_time, clip_duration)
            keys_to_delete = [k for k in _VIDEO_EMBEDDING_CACHE.keys() if k.startswith(prefix)]

        for k in keys_to_delete:
            del _VIDEO_EMBEDDING_CACHE[k]

        return {
            "success": True,
            "message": (
                f"Cleared {len(keys_to_delete)} cached clip embeddings for segment "
                f"[{_format_duration(start_time)} - {_format_duration(end_time)}] with clip_duration={clip_duration}s"
                if keys_to_delete else
                "No cached clip embeddings found for the specified segment"
            ),
            "num_cleared": len(keys_to_delete),
        }
    else:
        # Clear all segments for this video
        keys_to_delete = [k for k in _VIDEO_EMBEDDING_CACHE.keys() if k.startswith(video_hash)]
        for k in keys_to_delete:
            del _VIDEO_EMBEDDING_CACHE[k]
        return {
            "success": True,
            "message": f"Cleared {len(keys_to_delete)} cached clip embeddings for {video_path}",
            "num_cleared": len(keys_to_delete),
        }
