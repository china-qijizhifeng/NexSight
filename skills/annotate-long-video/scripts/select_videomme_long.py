#!/usr/bin/env python3
"""Deterministically select and fingerprint a stratified Video-MME long subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2

ALGORITHM_VERSION = "videomme-long-stratified-v1"
FINE_GRAINED_WEIGHTS = {
    "Counting Problem": 5,
    "OCR Problems": 5,
    "Temporal Perception": 4,
    "Temporal Reasoning": 4,
    "Spatial Perception": 3,
    "Spatial Reasoning": 3,
    "Attribute Perception": 3,
    "Action Recognition": 2,
    "Action Reasoning": 2,
    "Object Recognition": 1,
    "Object Reasoning": 1,
    "Information Synopsis": 0,
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(seed: str, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def allocate_domains(domain_sizes: dict[str, int], count: int) -> dict[str, int]:
    total = sum(domain_sizes.values())
    if count > total:
        raise ValueError(f"Requested {count} videos, but only {total} are available")
    exact = {domain: count * size / total for domain, size in domain_sizes.items()}
    allocation = {domain: math.floor(value) for domain, value in exact.items()}
    remaining = count - sum(allocation.values())
    order = sorted(domain_sizes, key=lambda d: (-(exact[d] - allocation[d]), d))
    for domain in order[:remaining]:
        allocation[domain] += 1
    return allocation


def round_robin_subcategories(
    candidates: list[dict[str, Any]], allocation: int, seed: str
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        groups[candidate["sub_category"]].append(candidate)
    for values in groups.values():
        values.sort(key=lambda x: (-x["fine_grained_score"], x["stable_rank"]))
    subcategories = sorted(groups, key=lambda x: stable_hash(seed, x))
    selected: list[dict[str, Any]] = []
    while len(selected) < allocation:
        made_progress = False
        for subcategory in subcategories:
            if groups[subcategory] and len(selected) < allocation:
                selected.append(groups[subcategory].pop(0))
                made_progress = True
        if not made_progress:
            break
    if len(selected) != allocation:
        raise ValueError(f"Could only select {len(selected)} of {allocation} candidates")
    return selected


def probe_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fourcc_value = int(capture.get(cv2.CAP_PROP_FOURCC) or 0)
    finally:
        capture.release()
    if fps <= 0 or frame_count <= 0:
        raise RuntimeError(f"Invalid video metadata for {path}: fps={fps}, frames={frame_count}")
    fourcc = "".join(chr((fourcc_value >> (8 * i)) & 0xFF) for i in range(4)).rstrip("\x00")
    return {
        "duration_sec": round(frame_count / fps, 3),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "fps": round(fps, 6),
        "video_codec_fourcc": fourcc,
        "audio_status": "unknown_not_probed",
    }


def atomic_write_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", default="nexvideoagent-v1")
    parser.add_argument("--skip-video-hash", action="store_true")
    args = parser.parse_args()

    source_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in iter_jsonl(source_path):
        metadata = record.get("metadata") or {}
        if metadata.get("duration") != "long":
            continue
        video_id = str(metadata.get("video_id") or "").strip()
        if not video_id:
            raise ValueError("Long record is missing metadata.video_id")
        grouped[video_id].append(record)

    candidates: list[dict[str, Any]] = []
    missing: list[str] = []
    for video_id, records in grouped.items():
        first = records[0]
        metadata = first.get("metadata") or {}
        video_path = Path(str(first.get("video") or "")).resolve()
        if not video_path.is_file():
            missing.append(str(video_path))
            continue
        original_types = [str(x.get("type") or "unknown") for x in records]
        candidates.append(
            {
                "video_id": video_id,
                "youtube_id": metadata.get("videoID"),
                "video_path": str(video_path),
                "domain": str(metadata.get("domain") or "unknown"),
                "sub_category": str(metadata.get("sub_category") or "unknown"),
                "fine_grained_score": sum(FINE_GRAINED_WEIGHTS.get(x, 0) for x in original_types),
                "stable_rank": stable_hash(args.seed, video_id),
                "source_metadata": metadata,
                "original_questions": [
                    {
                        "question_id": x.get("question_id"),
                        "type": x.get("type"),
                        "question": x.get("question"),
                        "answer": x.get("answer"),
                    }
                    for x in records
                ],
            }
        )

    domain_sizes: dict[str, int] = defaultdict(int)
    for candidate in candidates:
        domain_sizes[candidate["domain"]] += 1
    allocation = allocate_domains(dict(domain_sizes), args.count)

    selected: list[dict[str, Any]] = []
    for domain in sorted(allocation):
        domain_candidates = [x for x in candidates if x["domain"] == domain]
        selected.extend(
            round_robin_subcategories(
                domain_candidates,
                allocation[domain],
                f"{args.seed}:{domain}",
            )
        )
    selected.sort(key=lambda x: (x["domain"], x["sub_category"], x["stable_rank"]))

    source_sha256 = sha256_file(source_path)
    output_records: list[dict[str, Any]] = []
    for index, candidate in enumerate(selected, 1):
        video_path = Path(candidate["video_path"])
        print(f"[{index:02d}/{len(selected):02d}] probing {candidate['video_id']} {video_path.name}", flush=True)
        probe = probe_video(video_path)
        video_sha256 = None if args.skip_video_hash else sha256_file(video_path)
        output_records.append(
            {
                "schema_version": "1.0",
                "selection_index": index,
                **candidate,
                "video_size_bytes": video_path.stat().st_size,
                "video_sha256": video_sha256,
                "probe": probe,
                "selection_reason": {
                    "algorithm": ALGORITHM_VERSION,
                    "domain_quota": allocation[candidate["domain"]],
                    "fine_grained_signal_score": candidate["fine_grained_score"],
                    "sub_category_balancing": True,
                },
            }
        )

    selection_path = output_dir / "selection.jsonl"
    atomic_write_jsonl(selection_path, output_records)
    selection_sha256 = sha256_file(selection_path)
    run_manifest = {
        "schema_version": "1.0",
        "run_type": "videomme_long_selection",
        "algorithm_version": ALGORITHM_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "seed": args.seed,
        "requested_count": args.count,
        "selected_count": len(output_records),
        "source_jsonl": str(source_path),
        "source_jsonl_sha256": source_sha256,
        "selection_jsonl": str(selection_path),
        "selection_jsonl_sha256": selection_sha256,
        "video_hashes_included": not args.skip_video_hash,
        "domain_population": dict(sorted(domain_sizes.items())),
        "domain_allocation": allocation,
        "missing_source_videos": sorted(missing),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "opencv": cv2.__version__,
        },
    }
    atomic_write_json(output_dir / "selection_run.json", run_manifest)
    print(json.dumps({"selected": len(output_records), "allocation": allocation}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
