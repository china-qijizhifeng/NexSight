#!/usr/bin/env python3
"""Build NexSight's portable LVBench manifest from the official metadata."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "benchmarks" / "sources" / "lvbench" / "video_info.meta.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "benchmarks" / "manifests" / "lvbench.jsonl"
EXPECTED_VIDEOS = 103
EXPECTED_QUESTIONS = 1549
CHOICE_LABELS = ["A", "B", "C", "D"]
QUESTION_TYPES = {
    "entity recognition",
    "event understanding",
    "key information retrieval",
    "reasoning",
    "summarization",
    "temporal grounding",
}


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield value


def build_records(source_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    video_ids: set[str] = set()
    question_ids: set[str] = set()

    for source in source_rows:
        video_id = str(source.get("key", "")).strip()
        if not video_id:
            raise ValueError("Every LVBench video must have a non-empty key")
        if video_id in video_ids:
            raise ValueError(f"Duplicate LVBench video key: {video_id}")
        video_ids.add(video_id)

        video_type = str(source.get("type", "")).strip()
        video_info = source.get("video_info")
        if not isinstance(video_info, dict):
            raise ValueError(f"Missing video_info for {video_id}")
        qa_items = source.get("qa")
        if not isinstance(qa_items, list) or not qa_items:
            raise ValueError(f"Missing qa list for {video_id}")

        for qa in qa_items:
            if not isinstance(qa, dict):
                raise ValueError(f"Invalid QA entry for {video_id}")
            question_id = str(qa.get("uid", "")).strip()
            if not question_id:
                raise ValueError(f"Missing QA uid for {video_id}")
            if question_id in question_ids:
                raise ValueError(f"Duplicate LVBench QA uid: {question_id}")
            question_ids.add(question_id)

            question = str(qa.get("question", "")).strip()
            answer = str(qa.get("answer", "")).upper().strip()
            question_types = qa.get("question_type")
            if not question:
                raise ValueError(f"Missing question text for uid={question_id}")
            if answer not in CHOICE_LABELS:
                raise ValueError(f"Invalid answer for uid={question_id}: {answer!r}")
            if not isinstance(question_types, list) or not question_types:
                raise ValueError(f"Missing question_type for uid={question_id}")
            normalized_types = [str(value).strip() for value in question_types]
            unknown_types = sorted(set(normalized_types) - QUESTION_TYPES)
            if unknown_types:
                raise ValueError(f"Unknown question_type for uid={question_id}: {unknown_types}")

            records.append(
                {
                    "schema_version": "nexsight-manifest-v1",
                    "benchmark": "lvbench",
                    "question_id": question_id,
                    # LVBench uses YouTube IDs. Keeping the value extensionless makes
                    # the manifest portable across official downloads stored as MP4,
                    # WebM, MKV, or another original container.
                    "video": video_id,
                    "type": "multiple_choice",
                    "question": question,
                    "answer": answer,
                    "answer_spec": {
                        "kind": "choice",
                        "labels": CHOICE_LABELS,
                        "value": answer,
                    },
                    "metadata": {
                        "source_video_id": video_id,
                        "video_type": video_type,
                        "question_types": normalized_types,
                        "time_reference": str(qa.get("time_reference", "")).strip(),
                        "duration_minutes": video_info.get("duration_minutes"),
                        "fps": video_info.get("fps"),
                        "resolution": video_info.get("resolution"),
                    },
                }
            )

    if len(video_ids) != EXPECTED_VIDEOS or len(records) != EXPECTED_QUESTIONS:
        raise ValueError(
            "LVBench invariant failed: "
            f"videos={len(video_ids)} questions={len(records)} "
            f"expected_videos={EXPECTED_VIDEOS} expected_questions={EXPECTED_QUESTIONS}"
        )
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_video_ids(path: Path) -> list[str]:
    video_ids: list[str] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        video_id = line.strip()
        if not video_id or video_id.startswith("#"):
            continue
        if video_id in seen:
            raise ValueError(f"Duplicate video ID at {path}:{line_number}: {video_id}")
        seen.add(video_id)
        video_ids.append(video_id)
    if not video_ids:
        raise ValueError(f"No video IDs found in {path}")
    return video_ids


def select_video_subset(records: list[dict[str, Any]], video_ids: list[str]) -> list[dict[str, Any]]:
    requested = set(video_ids)
    available = {str(record["video"]) for record in records}
    unknown = sorted(requested - available)
    if unknown:
        raise ValueError(f"Unknown LVBench video IDs: {unknown}")
    return [record for record in records if str(record["video"]) in requested]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--video-ids-file",
        type=Path,
        help="Optional newline-delimited allowlist used to build a reproducible video subset",
    )
    parser.add_argument("--expected-videos", type=int, help="Optional selected-video invariant")
    parser.add_argument("--expected-questions", type=int, help="Optional selected-question invariant")
    args = parser.parse_args()

    records = build_records(iter_jsonl(args.source.resolve()))
    if args.video_ids_file:
        records = select_video_subset(records, read_video_ids(args.video_ids_file.resolve()))
    videos = {str(record["video"]) for record in records}
    if args.expected_videos is not None and len(videos) != args.expected_videos:
        raise ValueError(f"Selected videos={len(videos)} expected={args.expected_videos}")
    if args.expected_questions is not None and len(records) != args.expected_questions:
        raise ValueError(f"Selected questions={len(records)} expected={args.expected_questions}")
    write_jsonl(args.output.resolve(), records)
    print(f"Wrote {len(records)} questions across {len(videos)} videos to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
