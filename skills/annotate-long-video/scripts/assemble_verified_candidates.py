#!/usr/bin/env python3
"""Assemble model-verified candidate runs into one hash-bound review pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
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


def parse_mapping(values: list[str], option: str) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for value in values:
        try:
            label, raw_path = value.split("=", 1)
        except ValueError as exc:
            raise ValueError(f"Invalid {option} value: {value!r}") from exc
        label = label.strip()
        if not label or label in output:
            raise ValueError(f"Invalid or duplicate label in {option}: {label!r}")
        output[label] = Path(raw_path).resolve()
    return output


def normalize_question(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Priority-ordered LABEL=CANDIDATES_JSONL entry",
    )
    parser.add_argument(
        "--artifact-root",
        action="append",
        required=True,
        help="LABEL=ARTIFACT_ROOT entry matching each input",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Exclude a source/video pair written as LABEL:VIDEO_ID",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-videos", type=int, default=30)
    parser.add_argument("--items-per-video", type=int, default=2)
    parser.add_argument("--similarity-threshold", type=float, default=0.85)
    args = parser.parse_args()

    input_paths = parse_mapping(args.input, "--input")
    artifact_roots = parse_mapping(args.artifact_root, "--artifact-root")
    if set(input_paths) != set(artifact_roots):
        raise ValueError("Input and artifact-root labels must match exactly")
    exclusions: set[tuple[str, str]] = set()
    for value in args.exclude:
        try:
            label, video_id = value.split(":", 1)
        except ValueError as exc:
            raise ValueError(f"Invalid --exclude value: {value!r}") from exc
        if label not in input_paths or not video_id:
            raise ValueError(f"Invalid --exclude value: {value!r}")
        exclusions.add((label, video_id))

    selection_path = args.selection.resolve()
    selection = {str(x["video_id"]): x for x in iter_jsonl(selection_path)}
    if len(selection) != args.expected_videos:
        raise ValueError(
            f"Expected {args.expected_videos} selected videos, found {len(selection)}"
        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    duplicate_questions: list[dict[str, Any]] = []
    source_verified_counts: Counter[str] = Counter()
    for priority, (label, path) in enumerate(input_paths.items()):
        if not path.is_file():
            raise FileNotFoundError(path)
        for source_index, record in enumerate(iter_jsonl(path), 1):
            if (record.get("verification") or {}).get("status") != "model_verified":
                continue
            video_id = str(record["video_id"])
            source_verified_counts[label] += 1
            if (label, video_id) in exclusions:
                continue
            normalized = normalize_question(str(record.get("question") or ""))
            duplicate = None
            for existing in grouped[video_id]:
                ratio = SequenceMatcher(None, normalized, existing["_normalized"]).ratio()
                if ratio >= args.similarity_threshold:
                    duplicate = (existing, ratio)
                    break
            if duplicate:
                duplicate_questions.append(
                    {
                        "video_id": video_id,
                        "source_label": label,
                        "source_candidate_id": record.get("candidate_id"),
                        "duplicate_of_source_label": duplicate[0]["_source_label"],
                        "duplicate_of_candidate_id": duplicate[0]["record"].get(
                            "candidate_id"
                        ),
                        "similarity": duplicate[1],
                    }
                )
                continue
            grouped[video_id].append(
                {
                    "record": record,
                    "_normalized": normalized,
                    "_source_label": label,
                    "_source_path": path,
                    "_source_priority": priority,
                    "_source_index": source_index,
                }
            )

    shortages = {
        video_id: len(grouped.get(video_id, []))
        for video_id in sorted(selection)
        if len(grouped.get(video_id, [])) < args.items_per_video
    }
    if shortages:
        raise ValueError(f"Videos below model-verified target: {shortages}")

    output_dir = args.output_dir.resolve()
    assembled: list[dict[str, Any]] = []
    selected_source_counts: Counter[str] = Counter()
    artifact_count = 0
    for video_id in sorted(selection):
        for index, wrapper in enumerate(grouped[video_id][: args.items_per_video], 1):
            record = wrapper["record"]
            label = wrapper["_source_label"]
            old_candidate_id = str(record["candidate_id"])
            new_candidate_id = f"vmmfg_{video_id}_assembled_{index:02d}"
            updated_evidence: list[dict[str, Any]] = []
            for evidence_index, evidence in enumerate(record["evidence"], 1):
                source_ref = Path(evidence["artifact_path"])
                source_path = (
                    source_ref
                    if source_ref.is_absolute()
                    else artifact_roots[label] / source_ref
                )
                if not source_path.is_file():
                    raise FileNotFoundError(source_path)
                digest = sha256_file(source_path)
                if digest != evidence.get("artifact_sha256"):
                    raise ValueError(f"Artifact hash mismatch: {source_path}")
                destination_ref = (
                    Path("artifacts")
                    / video_id
                    / new_candidate_id
                    / f"evidence_{evidence_index:02d}.jpg"
                )
                destination_path = output_dir / destination_ref
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                if destination_path.exists() and sha256_file(destination_path) != digest:
                    raise ValueError(f"Destination artifact collision: {destination_path}")
                if not destination_path.exists():
                    shutil.copy2(source_path, destination_path)
                updated_evidence.append(
                    {**evidence, "artifact_path": str(destination_ref)}
                )
                artifact_count += 1
            provenance = dict(record.get("provenance") or {})
            provenance["verified_pool_assembly"] = {
                "source_label": label,
                "source_candidate_id": old_candidate_id,
                "source_candidates_path": str(wrapper["_source_path"]),
                "source_candidates_sha256": sha256_file(wrapper["_source_path"]),
                "source_priority": wrapper["_source_priority"],
                "source_line_no": wrapper["_source_index"],
            }
            assembled.append(
                {
                    **record,
                    "candidate_id": new_candidate_id,
                    "evidence": updated_evidence,
                    "provenance": provenance,
                }
            )
            selected_source_counts[label] += 1

    output_path = output_dir / "model_verified_candidates.jsonl"
    atomic_write_jsonl(output_path, assembled)
    manifest = {
        "schema_version": "1.0",
        "run_type": "assemble_model_verified_candidates",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "inputs": [
            {
                "label": label,
                "path": str(path),
                "sha256": sha256_file(path),
                "artifact_root": str(artifact_roots[label]),
                "model_verified_count": source_verified_counts[label],
                "selected_count": selected_source_counts[label],
            }
            for label, path in input_paths.items()
        ],
        "exclusions": [
            {"source_label": label, "video_id": video_id}
            for label, video_id in sorted(exclusions)
        ],
        "parameters": {
            "expected_videos": args.expected_videos,
            "items_per_video": args.items_per_video,
            "similarity_threshold": args.similarity_threshold,
        },
        "script_sha256": sha256_file(Path(__file__)),
        "video_count": len(selection),
        "candidate_count": len(assembled),
        "artifact_count": artifact_count,
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "duplicate_questions": duplicate_questions,
    }
    atomic_write_json(output_dir / "assembly_run.json", manifest)
    print(
        json.dumps(
            {
                "videos": len(selection),
                "candidates": len(assembled),
                "artifacts": artifact_count,
                "duplicates": len(duplicate_questions),
                "selected_sources": dict(sorted(selected_source_counts.items())),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
