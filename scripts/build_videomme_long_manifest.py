#!/usr/bin/env python3
"""Build the portable Video-MME Long manifest from the checked-in full manifest."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "benchmarks" / "manifests" / "videomme_video_agent.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "benchmarks" / "manifests" / "videomme_long.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    selected: list[dict] = []
    with args.source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            metadata = record.get("metadata") or {}
            if metadata.get("duration") != "long":
                continue
            answer = str(record.get("answer", "")).upper().strip()
            if answer not in {"A", "B", "C", "D"}:
                raise ValueError(f"Invalid answer label at {args.source}:{line_number}: {answer!r}")
            record["answer_spec"] = {
                "kind": "choice",
                "labels": ["A", "B", "C", "D"],
                "value": answer,
            }
            selected.append(record)

    question_ids = {str(record.get("question_id")) for record in selected}
    videos = {str(record.get("video")) for record in selected}
    if len(selected) != 900 or len(question_ids) != 900 or len(videos) != 300:
        raise ValueError(
            "Video-MME Long invariant failed: "
            f"records={len(selected)} unique_questions={len(question_ids)} unique_videos={len(videos)}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(f"Wrote {len(selected)} questions across {len(videos)} videos to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
