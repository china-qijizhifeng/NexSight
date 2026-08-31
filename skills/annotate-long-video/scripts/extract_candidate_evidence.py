#!/usr/bin/env python3
"""Extract dense timestamped evidence sheets for candidate QA annotations."""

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


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temp, path)


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def resize_and_label(frame: np.ndarray, width: int, timestamp: float) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    scale = width / max(1, source_width)
    height = max(2, int(round(source_height * scale)))
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height + 30, width, 3), dtype=np.uint8)
    canvas[30:, :] = resized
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


def extract_frames(
    video_path: Path, start: float, end: float, frame_count: int, width: int
) -> list[dict[str, Any]]:
    timestamps = [
        start + (end - start) * (i + 0.5) / frame_count
        for i in range(frame_count)
    ]
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    output: list[dict[str, Any]] = []
    try:
        for requested in timestamps:
            capture.set(cv2.CAP_PROP_POS_MSEC, requested * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"Could not read {video_path} at {requested:.3f}s")
            actual = float(capture.get(cv2.CAP_PROP_POS_MSEC) or requested * 1000.0) / 1000.0
            output.append(
                {
                    "requested_sec": round(requested, 3),
                    "actual_sec": round(actual, 3),
                    "image": resize_and_label(frame, width, requested),
                }
            )
    finally:
        capture.release()
    return output


def make_sheet(images: list[np.ndarray], columns: int) -> np.ndarray:
    rows = math.ceil(len(images) / columns)
    cell_height = max(image.shape[0] for image in images)
    cell_width = max(image.shape[1] for image in images)
    sheet = np.full((rows * cell_height, columns * cell_width, 3), 24, dtype=np.uint8)
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        y, x = row * cell_height, column * cell_width
        sheet[y : y + image.shape[0], x : x + image.shape[1]] = image
    return sheet


def expanded_window(
    start: float,
    end: float,
    duration: float,
    padding: float,
    minimum_window: float,
) -> tuple[float, float]:
    if end < start:
        start, end = end, start
    start = max(0.0, start - padding)
    end = min(duration, end + padding)
    if end - start < minimum_window:
        center = (start + end) / 2
        start = max(0.0, center - minimum_window / 2)
        end = min(duration, start + minimum_window)
        start = max(0.0, end - minimum_window)
    return round(start, 3), round(end, 3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames-per-evidence", type=int, default=16)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--frame-width", type=int, default=360)
    parser.add_argument("--padding-sec", type=float, default=3.0)
    parser.add_argument("--minimum-window-sec", type=float, default=8.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    selection_path = args.selection.resolve()
    candidates_path = args.candidates.resolve()
    output_dir = args.output_dir.resolve()
    selection = {str(x["video_id"]): x for x in iter_jsonl(selection_path)}
    candidates = list(iter_jsonl(candidates_path))
    if args.limit:
        candidates = candidates[: args.limit]

    output_path = output_dir / "candidates_with_evidence.jsonl"
    existing_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and output_path.exists():
        existing_by_id = {
            str(row["candidate_id"]): row for row in iter_jsonl(output_path)
        }
    enriched: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for candidate_index, candidate in enumerate(candidates, 1):
        candidate_id = str(candidate["candidate_id"])
        video_id = str(candidate["video_id"])
        if candidate_id in existing_by_id:
            enriched.append(existing_by_id[candidate_id])
            print(
                f"[{candidate_index:03d}/{len(candidates):03d}] reuse {candidate_id}",
                flush=True,
            )
            continue
        print(
            f"[{candidate_index:03d}/{len(candidates):03d}] evidence {candidate_id}",
            flush=True,
        )
        try:
            source = selection[video_id]
            video_path = Path(source["video_path"])
            duration = float(source["probe"]["duration_sec"])
            evidence_values = candidate.get("evidence")
            if not isinstance(evidence_values, list) or not evidence_values:
                raise ValueError("Candidate has no evidence intervals")
            candidate_dir = output_dir / "artifacts" / video_id / candidate_id
            updated_evidence: list[dict[str, Any]] = []
            for evidence_index, evidence in enumerate(evidence_values, 1):
                if not isinstance(evidence, dict):
                    raise ValueError(f"Evidence {evidence_index} is not an object")
                claimed_start = float(evidence["start_sec"])
                claimed_end = float(evidence["end_sec"])
                if claimed_start < 0 or claimed_end > duration:
                    raise ValueError(
                        f"Evidence {evidence_index} outside video bounds: "
                        f"{claimed_start}-{claimed_end} vs {duration}"
                    )
                start, end = expanded_window(
                    claimed_start,
                    claimed_end,
                    duration,
                    args.padding_sec,
                    args.minimum_window_sec,
                )
                frames = extract_frames(
                    video_path,
                    start,
                    end,
                    args.frames_per_evidence,
                    args.frame_width,
                )
                sheet = make_sheet([x["image"] for x in frames], args.columns)
                artifact_path = candidate_dir / f"evidence_{evidence_index:02d}.jpg"
                artifact_path.parent.mkdir(parents=True, exist_ok=True)
                ok = cv2.imwrite(
                    str(artifact_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]
                )
                if not ok:
                    raise RuntimeError(f"Could not write {artifact_path}")
                updated_evidence.append(
                    {
                        **evidence,
                        "claimed_start_sec": claimed_start,
                        "claimed_end_sec": claimed_end,
                        "extracted_start_sec": start,
                        "extracted_end_sec": end,
                        "artifact_path": str(artifact_path.relative_to(output_dir)),
                        "artifact_sha256": sha256_file(artifact_path),
                        "sampled_frames": [
                            {
                                "requested_sec": x["requested_sec"],
                                "actual_sec": x["actual_sec"],
                            }
                            for x in frames
                        ],
                    }
                )
            enriched.append(
                {
                    **candidate,
                    "evidence": updated_evidence,
                    "evidence_extraction": {
                        "source_candidates_sha256": sha256_file(candidates_path),
                        "frames_per_evidence": args.frames_per_evidence,
                        "columns": args.columns,
                        "frame_width": args.frame_width,
                        "padding_sec": args.padding_sec,
                        "minimum_window_sec": args.minimum_window_sec,
                    },
                }
            )
        except Exception as exc:
            errors.append(
                {
                    "candidate_id": candidate_id,
                    "video_id": video_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    atomic_write_jsonl(output_path, enriched)
    manifest = {
        "schema_version": "1.0",
        "run_type": "candidate_evidence_extraction",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "candidates_path": str(candidates_path),
        "candidates_sha256": sha256_file(candidates_path),
        "script_sha256": sha256_file(Path(__file__)),
        "runtime": {"python": platform.python_version(), "opencv": cv2.__version__},
        "parameters": {
            "sampling_positions": "equal_bin_midpoints_v1",
            "frames_per_evidence": args.frames_per_evidence,
            "columns": args.columns,
            "frame_width": args.frame_width,
            "padding_sec": args.padding_sec,
            "minimum_window_sec": args.minimum_window_sec,
            "resume": args.resume,
            "reused_candidates": len(existing_by_id),
        },
        "requested_candidates": len(candidates),
        "successful_candidates": len(enriched),
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "errors": errors,
    }
    atomic_write_json(output_dir / "evidence_run.json", manifest)
    print(
        json.dumps(
            {
                "requested": len(candidates),
                "successful": len(enriched),
                "errors": len(errors),
            }
        )
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
