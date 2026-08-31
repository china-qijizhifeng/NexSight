#!/usr/bin/env python3
"""Record one auditable decision using only an answer-free review queue."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--verdict", choices=("supported", "reject"), required=True)
    parser.add_argument("--answer-kind", default="")
    parser.add_argument("--answer-value-json", default="null")
    parser.add_argument("--answer-unit-json", default="null")
    parser.add_argument("--reason-code", default="")
    parser.add_argument("--notes", default="")
    parser.add_argument("--reviewer-id", default="codex-gpt5-visual")
    parser.add_argument("--adjacent-negative-check", action="store_true")
    parser.add_argument("--long-video-requirement-valid", action="store_true")
    args = parser.parse_args()

    queue_path = args.queue.resolve()
    queue = list(iter_jsonl(queue_path))
    queue_by_id = {str(x["candidate_id"]): x for x in queue}
    if len(queue_by_id) != len(queue):
        raise ValueError("Queue contains duplicate candidate IDs")
    item = queue_by_id.get(args.candidate_id)
    if item is None:
        raise ValueError(f"Candidate is not in queue: {args.candidate_id}")
    if args.verdict == "supported":
        if not args.answer_kind:
            raise ValueError("Supported review requires --answer-kind")
        if not args.adjacent_negative_check:
            raise ValueError("Supported review requires --adjacent-negative-check")
        if not args.long_video_requirement_valid:
            raise ValueError(
                "Supported review requires --long-video-requirement-valid"
            )
    try:
        answer_value = json.loads(args.answer_value_json)
        answer_unit = json.loads(args.answer_unit_json)
    except json.JSONDecodeError as exc:
        raise ValueError("Answer value and unit must be valid JSON") from exc

    decision = {
        "candidate_id": args.candidate_id,
        "reviewer_type": "codex_visual",
        "reviewer_id": args.reviewer_id,
        "blind_review": True,
        "verdict": args.verdict,
        "reconstructed_answer": {
            "kind": args.answer_kind,
            "value": answer_value,
            "unit": answer_unit,
        },
        "artifact_sha256": [
            evidence["artifact_sha256"] for evidence in item["evidence"]
        ],
        "adjacent_negative_check": args.adjacent_negative_check,
        "long_video_requirement_valid": args.long_video_requirement_valid,
        "reason_code": args.reason_code,
        "notes": args.notes,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
    output_path = args.output.resolve()
    existing = (
        {str(x["candidate_id"]): x for x in iter_jsonl(output_path)}
        if output_path.exists()
        else {}
    )
    existing[args.candidate_id] = decision
    ordered = [
        existing[str(queue_item["candidate_id"])]
        for queue_item in queue
        if str(queue_item["candidate_id"]) in existing
    ]
    atomic_write_jsonl(output_path, ordered)
    print(
        json.dumps(
            {
                "candidate_id": args.candidate_id,
                "verdict": args.verdict,
                "recorded_decisions": len(ordered),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
