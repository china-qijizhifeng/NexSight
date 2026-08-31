#!/usr/bin/env python3
"""Convert video-backed SFT messages to image-only messages.

Direct QA records contain a ``type=video`` block.  This converter replaces each
such block with uniformly sampled image blocks while preserving all historical
messages, tool calls, and loss-mask fields in agent trajectories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nexsight.harness.eval_direct_uniform_frames import build_frame_images


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield record


def frame_blocks(video_path: Path, frames_root: Path, num_frames: int, jpeg_quality: int) -> list[dict[str, str]]:
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    manifest = build_frame_images(video_path, frames_root, num_frames, jpeg_quality, 0, 0, 0)
    images = manifest.get("images") or []
    if len(images) != num_frames:
        raise ValueError(f"Expected {num_frames} frames for {video_path}, got {len(images)}")
    return [{"type": "image", "image": str(item["path"])} for item in images]


def convert_message(message: dict[str, Any], frames_root: Path, num_frames: int, jpeg_quality: int) -> tuple[dict[str, Any], int]:
    content = message.get("content")
    if not isinstance(content, list):
        return message, 0

    converted: list[dict[str, Any]] = []
    inserted_images: list[dict[str, str]] = []
    video_count = 0
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "video":
            converted.append(block)
            continue
        video_path = Path(str(block.get("video", ""))).resolve()
        inserted_images.extend(frame_blocks(video_path, frames_root, num_frames, jpeg_quality))
        video_count += 1

    if not video_count:
        return message, 0

    # Match the direct-eval request layout: question text first, then images.
    converted = [block for block in converted if block.get("type") != "image"]
    converted.extend(inserted_images)
    updated = dict(message)
    updated["content"] = converted
    return updated, video_count


def convert_record(record: dict[str, Any], frames_root: Path, num_frames: int, jpeg_quality: int) -> tuple[dict[str, Any], int]:
    updated = dict(record)
    messages = record.get("messages")
    if not isinstance(messages, list):
        raise ValueError("Record has no messages list")
    converted_messages: list[dict[str, Any]] = []
    video_blocks = 0
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Message is not an object")
        converted, count = convert_message(message, frames_root, num_frames, jpeg_quality)
        converted_messages.append(converted)
        video_blocks += count
    updated["messages"] = converted_messages
    return updated, video_blocks


def validate_record(record: dict[str, Any]) -> tuple[int, int]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Invalid messages")
    image_count = 0
    video_count = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "video":
                video_count += 1
            if block.get("type") == "image":
                image_path = Path(str(block.get("image", "")))
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                image_count += 1
    return image_count, video_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--frame-jpeg-quality", type=int, default=95)
    args = parser.parse_args()
    if args.num_frames <= 0:
        raise ValueError("--num-frames must be positive")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.frames_root.mkdir(parents=True, exist_ok=True)
    rows = 0
    converted_rows = 0
    total_images = 0
    total_videos = 0
    with args.output.open("w", encoding="utf-8") as out:
        for record in iter_jsonl(args.input):
            converted, video_count = convert_record(record, args.frames_root, args.num_frames, args.frame_jpeg_quality)
            image_count, remaining_videos = validate_record(converted)
            if remaining_videos:
                raise ValueError(f"Video media remains in record {rows + 1}")
            out.write(json.dumps(converted, ensure_ascii=False, separators=(",", ":")) + "\n")
            rows += 1
            converted_rows += int(video_count > 0)
            total_images += image_count
            total_videos += video_count

    print(json.dumps({
        "rows": rows,
        "converted_video_records": converted_rows,
        "replaced_video_blocks": total_videos,
        "image_blocks": total_images,
        "num_frames": args.num_frames,
        "output": str(args.output.resolve()),
        "frames_root": str(args.frames_root.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
