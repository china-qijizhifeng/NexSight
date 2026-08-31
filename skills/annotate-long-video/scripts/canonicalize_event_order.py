#!/usr/bin/env python3
"""Canonicalize event-order answers to deterministic shuffled letter labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import string
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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


def canonicalize(record: dict[str, Any]) -> dict[str, Any]:
    if record.get("task_type") != "event_order":
        return record
    answer = record.get("answer") or {}
    values = answer.get("value")
    if answer.get("kind") != "ordered_list" or not isinstance(values, list):
        raise ValueError(f"Event-order item {record.get('candidate_id')} lacks ordered-list answer")
    if len(values) < 3 or len(values) > len(string.ascii_uppercase):
        raise ValueError(
            f"Event-order item {record.get('candidate_id')} has invalid event count {len(values)}"
        )
    descriptions = [str(value).strip().rstrip(".") for value in values]
    candidate_id = str(record["candidate_id"])
    seed = int(hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()[:16], 16)
    order = list(range(len(descriptions)))
    random.Random(seed).shuffle(order)
    if order == list(range(len(descriptions))):
        order = order[1:] + order[:1]
    labels = list(string.ascii_uppercase[: len(descriptions)])
    label_for_original = {
        original_index: labels[display_index]
        for display_index, original_index in enumerate(order)
    }
    display_lines = [
        f"{labels[display_index]}. {descriptions[original_index]}"
        for display_index, original_index in enumerate(order)
    ]
    question = (
        "In what order do these moments happen during the video?\n"
        + "\n".join(display_lines)
        + "\nAnswer with the labels only, separated by commas."
    )
    canonical_answer = {
        "kind": "ordered_list",
        "value": [label_for_original[index] for index in range(len(descriptions))],
        "unit": "labels",
        "tolerance": 0,
    }
    provenance = dict(record.get("provenance") or {})
    provenance["event_order_canonicalization"] = {
        "version": "natural-query-shuffled-labels-v2",
        "source_question_sha256": sha256_text(str(record.get("question") or "")),
        "source_answer_sha256": sha256_text(
            json.dumps(answer, ensure_ascii=False, sort_keys=True)
        ),
        "shuffle_seed_sha256": sha256_text(candidate_id),
        "display_original_indices": order,
    }
    return {
        **record,
        "question": question,
        "answer": canonical_answer,
        "provenance": provenance,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Skip malformed event-order candidates and record them in the manifest.",
    )
    parser.add_argument(
        "--rejected-output",
        type=Path,
        help="Optional JSONL file receiving skipped candidate IDs and errors.",
    )
    args = parser.parse_args()

    source_path = args.input.resolve()
    records = list(iter_jsonl(source_path))
    output_records: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for record in records:
        try:
            output_records.append(canonicalize(record))
        except ValueError as exc:
            if not args.skip_invalid:
                raise
            rejected.append(
                {
                    "candidate_id": record.get("candidate_id"),
                    "video_id": record.get("video_id"),
                    "error": str(exc),
                }
            )
    transformed = sum(x.get("task_type") == "event_order" for x in records)
    output_path = args.output.resolve()
    atomic_write_jsonl(output_path, output_records)
    manifest = {
        "schema_version": "1.0",
        "run_type": "event_order_canonicalization",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source_path),
        "source_sha256": sha256_file(source_path),
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "script_sha256": sha256_file(Path(__file__)),
        "record_count": len(records),
        "output_record_count": len(output_records),
        "rejected_record_count": len(rejected),
        "rejected_records": rejected,
        "transformed_event_order_count": transformed,
        "policy": "deterministic shuffled labels; chronological answer is label list",
        "skip_invalid": args.skip_invalid,
    }
    atomic_write_json(args.manifest.resolve(), manifest)
    if args.rejected_output:
        atomic_write_jsonl(args.rejected_output.resolve(), rejected)
    print(
        json.dumps(
            {
                "records": len(records),
                "output_records": len(output_records),
                "transformed": transformed,
                "rejected": len(rejected),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
