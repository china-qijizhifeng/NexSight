#!/usr/bin/env python3
"""Extract reproducible timestamped overview storyboards for selected videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def sampling_timestamps(
    duration: float,
    frames: int,
    method: str,
    seed: str,
    video_id: str,
    jitter_margin: float,
) -> list[float]:
    if duration <= 0 or frames <= 0:
        raise ValueError("Duration and frame count must be positive")
    if method == "uniform_midpoint":
        return [duration * (index + 0.5) / frames for index in range(frames)]
    if method != "stratified_jittered":
        raise ValueError(f"Unknown sampling method: {method}")
    if not seed:
        raise ValueError("stratified_jittered sampling requires --sampling-seed")
    if not 0 <= jitter_margin < 0.5:
        raise ValueError("--jitter-margin must be in [0, 0.5)")

    usable_width = 1.0 - 2.0 * jitter_margin
    timestamps: list[float] = []
    for index in range(frames):
        payload = f"stratified-jittered-v1\0{seed}\0{video_id}\0{index}".encode()
        integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        unit_random = integer / 2**64
        offset = jitter_margin + usable_width * unit_random
        timestamps.append(duration * (index + offset) / frames)
    return timestamps


def resize_and_label(frame: np.ndarray, width: int, timestamp: float) -> np.ndarray:
    height, source_width = frame.shape[:2]
    scale = width / max(1, source_width)
    resized_height = max(2, int(round(height * scale)))
    resized = cv2.resize(frame, (width, resized_height), interpolation=cv2.INTER_AREA)
    label_height = 30
    canvas = np.zeros((resized_height + label_height, width, 3), dtype=np.uint8)
    canvas[label_height:, :] = resized
    cv2.putText(
        canvas,
        format_timestamp(timestamp),
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def extract_frames(video_path: Path, timestamps: list[float], width: int) -> list[dict[str, Any]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    results: list[dict[str, Any]] = []
    try:
        for requested in timestamps:
            capture.set(cv2.CAP_PROP_POS_MSEC, requested * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"Could not read {video_path} at {requested:.3f}s")
            actual = float(capture.get(cv2.CAP_PROP_POS_MSEC) or requested * 1000.0) / 1000.0
            results.append(
                {
                    "requested_sec": round(requested, 3),
                    "actual_sec": round(actual, 3),
                    "image": resize_and_label(frame, width, requested),
                }
            )
    finally:
        capture.release()
    return results


def make_sheet(images: list[np.ndarray], columns: int) -> np.ndarray:
    rows = math.ceil(len(images) / columns)
    cell_height = max(image.shape[0] for image in images)
    cell_width = max(image.shape[1] for image in images)
    sheet = np.full((rows * cell_height, columns * cell_width, 3), 24, dtype=np.uint8)
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        y = row * cell_height
        x = column * cell_width
        sheet[y : y + image.shape[0], x : x + image.shape[1]] = image
    return sheet


def atomic_write_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=72)
    parser.add_argument("--frames-per-sheet", type=int, default=12)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--frame-width", type=int, default=320)
    parser.add_argument(
        "--sampling-method",
        choices=("uniform_midpoint", "stratified_jittered"),
        default="uniform_midpoint",
    )
    parser.add_argument("--sampling-seed", default="")
    parser.add_argument("--jitter-margin", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.frames <= 0 or args.frames_per_sheet <= 0 or args.columns <= 0:
        raise ValueError("Frame and layout counts must be positive")
    selection_path = args.selection.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = list(iter_jsonl(selection_path))
    if args.limit:
        records = records[: args.limit]

    run_records: list[dict[str, Any]] = []
    for index, record in enumerate(records, 1):
        video_id = str(record["video_id"])
        video_path = Path(record["video_path"])
        duration = float(record["probe"]["duration_sec"])
        timestamps = sampling_timestamps(
            duration=duration,
            frames=args.frames,
            method=args.sampling_method,
            seed=args.sampling_seed,
            video_id=video_id,
            jitter_margin=args.jitter_margin,
        )
        print(f"[{index:02d}/{len(records):02d}] storyboard {video_id}", flush=True)
        frames = extract_frames(video_path, timestamps, args.frame_width)
        video_dir = output_dir / video_id
        video_dir.mkdir(parents=True, exist_ok=True)

        artifacts: list[dict[str, Any]] = []
        for sheet_index, offset in enumerate(range(0, len(frames), args.frames_per_sheet), 1):
            chunk = frames[offset : offset + args.frames_per_sheet]
            sheet = make_sheet([x["image"] for x in chunk], args.columns)
            artifact_path = video_dir / f"overview_{sheet_index:02d}.jpg"
            ok = cv2.imwrite(str(artifact_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError(f"Could not write {artifact_path}")
            artifacts.append(
                {
                    "path": str(artifact_path),
                    "sha256": sha256_file(artifact_path),
                    "frames": [
                        {"requested_sec": x["requested_sec"], "actual_sec": x["actual_sec"]}
                        for x in chunk
                    ],
                }
            )
        index_payload = {
            "schema_version": "1.0",
            "video_id": video_id,
            "video_path": str(video_path),
            "video_sha256": record.get("video_sha256"),
            "duration_sec": duration,
            "sampling": {
                "method": args.sampling_method,
                "algorithm_version": (
                    "stratified-jittered-v1"
                    if args.sampling_method == "stratified_jittered"
                    else "uniform-midpoint-v1"
                ),
                "seed": args.sampling_seed or None,
                "jitter_margin": (
                    args.jitter_margin
                    if args.sampling_method == "stratified_jittered"
                    else None
                ),
                "frames": args.frames,
                "frames_per_sheet": args.frames_per_sheet,
                "columns": args.columns,
                "frame_width": args.frame_width,
            },
            "artifacts": artifacts,
        }
        index_path = video_dir / "index.json"
        atomic_write_json(index_path, index_payload)
        run_records.append(
            {"video_id": video_id, "index_path": str(index_path), "index_sha256": sha256_file(index_path)}
        )

    run_payload = {
        "schema_version": "1.0",
        "run_type": "overview_storyboards",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "parameters": {
            "frames": args.frames,
            "frames_per_sheet": args.frames_per_sheet,
            "columns": args.columns,
            "frame_width": args.frame_width,
            "sampling_method": args.sampling_method,
            "sampling_seed": args.sampling_seed or None,
            "jitter_margin": (
                args.jitter_margin
                if args.sampling_method == "stratified_jittered"
                else None
            ),
        },
        "runtime": {"python": platform.python_version(), "opencv": cv2.__version__},
        "videos": run_records,
    }
    atomic_write_json(output_dir / "storyboard_run.json", run_payload)
    print(json.dumps({"videos": len(run_records), "output_dir": str(output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
