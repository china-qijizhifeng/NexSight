#!/usr/bin/env python3
"""Convert accepted long-video annotations into native-video QA SFT JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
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


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def answer_to_text(answer: dict[str, Any]) -> str:
    kind = answer.get("kind")
    value = answer.get("value")
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"Boolean answer has non-boolean value: {value!r}")
        return "yes" if value else "no"
    if kind == "ordered_list":
        if not isinstance(value, list):
            raise ValueError(f"Ordered-list answer has non-list value: {value!r}")
        def format_item(item: Any) -> str:
            if isinstance(item, list):
                return "\n".join(format_item(value) for value in item)
            return str(item)

        return ",".join(format_item(item) for item in value)
    if kind in {"timestamp", "duration"}:
        return f"{value}s"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--expected-videos", type=int, default=0)
    parser.add_argument("--items-per-video", type=int, default=0)
    args = parser.parse_args()

    selection_path = args.selection.resolve()
    annotations_path = args.annotations.resolve()
    output_path = args.output.resolve()
    manifest_path = (
        args.manifest.resolve()
        if args.manifest
        else output_path.with_name(output_path.name + ".manifest.json")
    )
    selection = {str(row["video_id"]): row for row in iter_jsonl(selection_path)}
    annotations = list(iter_jsonl(annotations_path))
    if args.expected_videos and len(selection) != args.expected_videos:
        raise ValueError(
            f"Expected {args.expected_videos} selected videos, found {len(selection)}"
        )

    per_video: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    for annotation in annotations:
        annotation_id = str(annotation.get("annotation_id") or "")
        video_id = str(annotation.get("video_id") or "")
        if not annotation_id or video_id not in selection:
            raise ValueError(f"Unknown or missing video for annotation {annotation_id!r}")
        if (annotation.get("verification") or {}).get("status") != "accepted":
            raise ValueError(f"Annotation is not accepted: {annotation_id}")
        source = selection[video_id]
        video_path = Path(str(source.get("video_path") or "")).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        if annotation.get("video_sha256") != source.get("video_sha256"):
            raise ValueError(f"Video hash provenance mismatch for {annotation_id}")
        answer_text = answer_to_text(annotation["answer"])
        records.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": str(video_path)},
                            {
                                "type": "text",
                                "text": (
                                    f"{annotation['question']}\n\n"
                                    "Return only the final answer inside "
                                    "<answer>...</answer>."
                                ),
                            },
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": f"<answer>{answer_text}</answer>",
                    },
                ],
                "metadata": {
                    "annotation_id": annotation_id,
                    "video_id": video_id,
                    "video_sha256": source["video_sha256"],
                    "task_type": annotation["task_type"],
                    "answer_kind": annotation["answer"]["kind"],
                    "source_annotations_sha256": sha256_file(annotations_path),
                },
            }
        )
        per_video[video_id] += 1

    if set(per_video) != set(selection):
        missing = sorted(set(selection) - set(per_video))
        extra = sorted(set(per_video) - set(selection))
        raise ValueError(f"Video coverage mismatch: missing={missing}, extra={extra}")
    if args.items_per_video:
        bad = {
            video_id: count
            for video_id, count in sorted(per_video.items())
            if count != args.items_per_video
        }
        if bad:
            raise ValueError(f"Unexpected per-video item counts: {bad}")

    atomic_write_jsonl(output_path, records)
    manifest = {
        "schema_version": "1.0",
        "run_type": "accepted_long_video_qa_sft",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "annotations_path": str(annotations_path),
        "annotations_sha256": sha256_file(annotations_path),
        "script_sha256": sha256_file(Path(__file__)),
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "records": len(records),
        "videos": len(per_video),
        "items_per_video": dict(sorted(per_video.items())),
        "task_counts": dict(sorted(Counter(x["task_type"] for x in annotations).items())),
        "media_type": "native_video",
        "assistant_format": "<answer>...</answer>",
    }
    atomic_write_json(manifest_path, manifest)
    print(json.dumps({"records": len(records), "videos": len(per_video)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
