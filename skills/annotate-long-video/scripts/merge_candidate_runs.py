#!/usr/bin/env python3
"""Merge candidate runs, deduplicate questions, and assign stable draft IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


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


def normalize_question(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-videos", type=int, default=30)
    parser.add_argument("--items-per-video", type=int, default=2)
    parser.add_argument(
        "--per-video-items",
        default="",
        help="Comma-separated target overrides such as 764=2,820=3",
    )
    parser.add_argument("--similarity-threshold", type=float, default=0.85)
    args = parser.parse_args()

    per_video_items: dict[str, int] = {}
    for value in (x.strip() for x in args.per_video_items.split(",")):
        if not value:
            continue
        try:
            video_id, raw_count = value.split("=", 1)
            count = int(raw_count)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid --per-video-items value: {value!r}") from exc
        video_id = video_id.strip()
        if not video_id or count < 1:
            raise ValueError(f"Invalid --per-video-items value: {value!r}")
        per_video_items[video_id] = count

    input_paths = [path.resolve() for path in args.inputs]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected_duplicates: list[dict[str, Any]] = []
    for source_index, path in enumerate(input_paths):
        for record in iter_jsonl(path):
            candidate = dict(record)
            provenance = dict(candidate.get("provenance") or {})
            provenance["merge_source_path"] = str(path)
            provenance["merge_source_sha256"] = sha256_file(path)
            provenance["merge_source_candidate_id"] = candidate.get("candidate_id")
            provenance["merge_source_priority"] = source_index
            candidate["provenance"] = provenance
            video_id = str(candidate["video_id"])
            normalized = normalize_question(str(candidate.get("question") or ""))
            duplicate = None
            for existing in grouped[video_id]:
                ratio = SequenceMatcher(
                    None,
                    normalized,
                    normalize_question(str(existing.get("question") or "")),
                ).ratio()
                if ratio >= args.similarity_threshold:
                    duplicate = (existing, ratio)
                    break
            if duplicate:
                rejected_duplicates.append(
                    {
                        "video_id": video_id,
                        "candidate_id": candidate.get("candidate_id"),
                        "duplicate_of": duplicate[0].get("candidate_id"),
                        "similarity": duplicate[1],
                        "source_path": str(path),
                    }
                )
            else:
                grouped[video_id].append(candidate)

    if len(grouped) != args.expected_videos:
        raise ValueError(f"Expected {args.expected_videos} videos, found {len(grouped)}")
    merged: list[dict[str, Any]] = []
    shortages: dict[str, int] = {}
    for video_id in sorted(grouped):
        candidates = grouped[video_id]
        target_count = per_video_items.get(video_id, args.items_per_video)
        if len(candidates) < target_count:
            shortages[video_id] = len(candidates)
            continue
        for index, candidate in enumerate(candidates[:target_count], 1):
            output = dict(candidate)
            output["candidate_id"] = f"vmmfg_{video_id}_draft_{index:02d}"
            merged.append(output)
    if shortages:
        raise ValueError(f"Videos below candidate target: {shortages}")

    output_path = args.output.resolve()
    atomic_write_jsonl(output_path, merged)
    manifest = {
        "schema_version": "1.0",
        "run_type": "candidate_run_merge",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": [
            {"path": str(path), "sha256": sha256_file(path)} for path in input_paths
        ],
        "script_sha256": sha256_file(Path(__file__)),
        "parameters": {
            "expected_videos": args.expected_videos,
            "items_per_video": args.items_per_video,
            "per_video_items": dict(sorted(per_video_items.items())),
            "similarity_threshold": args.similarity_threshold,
        },
        "video_count": len(grouped),
        "candidate_count": len(merged),
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "rejected_duplicates": rejected_duplicates,
    }
    atomic_write_json(args.manifest.resolve(), manifest)
    print(
        json.dumps(
            {
                "videos": len(grouped),
                "candidates": len(merged),
                "duplicates": len(rejected_duplicates),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
