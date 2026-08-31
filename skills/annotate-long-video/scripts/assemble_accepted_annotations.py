#!/usr/bin/env python3
"""Assemble prioritized accepted runs into one exact, portable artifact root."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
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
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def normalize_question(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument(
        "--accepted-source",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("ANNOTATIONS", "ARTIFACT_ROOT"),
        help="Accepted JSONL and its artifact root; repeat in priority order",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--items-per-video", type=int, default=2)
    args = parser.parse_args()

    if args.items_per_video < 1:
        raise ValueError("--items-per-video must be positive")
    selection_path = args.selection.resolve()
    selection_records = list(iter_jsonl(selection_path))
    selection_ids = [str(record["video_id"]) for record in selection_records]
    selection_id_set = set(selection_ids)
    if len(selection_ids) != len(selection_id_set):
        raise ValueError("Selection contains duplicate video IDs")

    sources = [
        {
            "annotations_path": values[0].resolve(),
            "artifact_root": values[1].resolve(),
        }
        for values in args.accepted_source
    ]
    selected: dict[str, list[tuple[dict[str, Any], int]]] = defaultdict(list)
    seen_questions: set[str] = set()
    skipped: list[dict[str, Any]] = []
    chosen_by_source: Counter[int] = Counter()

    for source_index, source in enumerate(sources, 1):
        annotations_path = source["annotations_path"]
        for record in iter_jsonl(annotations_path):
            video_id = str(record.get("video_id") or "")
            source_id = str(record.get("annotation_id") or "")
            if video_id not in selection_id_set:
                raise ValueError(f"Accepted source contains unselected video {video_id!r}")
            if (record.get("verification") or {}).get("status") != "accepted":
                raise ValueError(f"Source record is not accepted: {source_id}")
            if len(selected[video_id]) >= args.items_per_video:
                skipped.append(
                    {"source_annotation_id": source_id, "reason": "video_quota_filled"}
                )
                continue
            normalized = normalize_question(record.get("question"))
            if normalized in seen_questions:
                skipped.append(
                    {"source_annotation_id": source_id, "reason": "duplicate_question"}
                )
                continue
            selected[video_id].append((record, source_index))
            seen_questions.add(normalized)
            chosen_by_source[source_index] += 1

    deficits = {
        video_id: args.items_per_video - len(selected[video_id])
        for video_id in selection_ids
        if len(selected[video_id]) != args.items_per_video
    }
    if deficits:
        raise ValueError(f"Could not fill exact per-video quota: {deficits}")

    output_dir = args.output_dir.resolve()
    assembled: list[dict[str, Any]] = []
    copied_artifacts = 0
    source_hashes = {
        index: sha256_file(source["annotations_path"])
        for index, source in enumerate(sources, 1)
    }
    for video_id in selection_ids:
        for item_index, (record, source_index) in enumerate(selected[video_id], 1):
            source = sources[source_index - 1]
            annotation_id = f"vmmfg_{video_id}_{item_index:02d}"
            evidence_output = []
            for evidence_index, evidence in enumerate(record["evidence"], 1):
                source_ref = Path(evidence["artifact_path"])
                source_path = (
                    source_ref
                    if source_ref.is_absolute()
                    else source["artifact_root"] / source_ref
                )
                expected_hash = str(evidence["artifact_sha256"])
                if not source_path.is_file():
                    raise FileNotFoundError(source_path)
                if sha256_file(source_path) != expected_hash:
                    raise ValueError(f"Artifact hash mismatch: {source_path}")
                destination_ref = (
                    Path("artifacts")
                    / video_id
                    / annotation_id
                    / f"evidence_{evidence_index:02d}{source_path.suffix.lower()}"
                )
                destination_path = output_dir / destination_ref
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, destination_path)
                if sha256_file(destination_path) != expected_hash:
                    raise ValueError(f"Copied artifact hash mismatch: {destination_path}")
                evidence_output.append(
                    {**evidence, "artifact_path": str(destination_ref)}
                )
                copied_artifacts += 1

            provenance = dict(record.get("provenance") or {})
            provenance["accepted_assembly"] = {
                "source_annotations_path": str(source["annotations_path"]),
                "source_annotations_sha256": source_hashes[source_index],
                "source_annotation_id": record.get("annotation_id"),
                "source_priority": source_index,
            }
            output = {
                **record,
                "schema_version": "1.0",
                "annotation_id": annotation_id,
                "evidence": evidence_output,
                "provenance": provenance,
            }
            output.pop("candidate_id", None)
            assembled.append(output)

    expected_count = len(selection_ids) * args.items_per_video
    if len(assembled) != expected_count:
        raise AssertionError(f"Expected {expected_count} records, assembled {len(assembled)}")
    annotations_path = output_dir / "accepted_annotations.jsonl"
    atomic_write_jsonl(annotations_path, assembled)
    manifest = {
        "schema_version": "1.0",
        "run_type": "accepted_annotation_assembly",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "script_sha256": sha256_file(Path(__file__)),
        "items_per_video": args.items_per_video,
        "video_count": len(selection_ids),
        "annotation_count": len(assembled),
        "artifact_count": copied_artifacts,
        "sources": [
            {
                "priority": index,
                "annotations_path": str(source["annotations_path"]),
                "annotations_sha256": source_hashes[index],
                "artifact_root": str(source["artifact_root"]),
                "chosen_count": chosen_by_source[index],
            }
            for index, source in enumerate(sources, 1)
        ],
        "skipped": skipped,
        "output_path": str(annotations_path),
        "output_sha256": sha256_file(annotations_path),
    }
    atomic_write_json(output_dir / "assembly_run.json", manifest)
    print(
        json.dumps(
            {
                "videos": len(selection_ids),
                "annotations": len(assembled),
                "artifacts": copied_artifacts,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
