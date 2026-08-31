#!/usr/bin/env python3
"""Build a portable evaluation bundle from validated accepted annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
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


def answer_to_text(answer: dict[str, Any]) -> str:
    value = answer.get("value")
    kind = answer.get("kind")
    if kind == "boolean":
        return "yes" if value else "no"
    if kind == "ordered_list":
        return json.dumps(value, ensure_ascii=False)
    if kind in {"timestamp", "duration"}:
        return f"{value}s"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-videos", type=int, default=30)
    parser.add_argument("--min-items-per-video", type=int, default=2)
    args = parser.parse_args()

    selection_path = args.selection.resolve()
    annotations_path = args.annotations.resolve()
    artifact_root = args.artifact_root.resolve()
    report_path = args.validation_report.resolve()
    output_dir = args.output_dir.resolve()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("stage") != "accepted" or report.get("valid") is not True:
        raise ValueError("Validation report is not a passing accepted-stage report")
    if report.get("annotations_sha256") != sha256_file(annotations_path):
        raise ValueError("Validation report does not match the annotation file hash")
    selection = {str(x["video_id"]): x for x in iter_jsonl(selection_path)}
    records = list(iter_jsonl(annotations_path))
    if any((x.get("verification") or {}).get("status") != "accepted" for x in records):
        raise ValueError("Annotation file contains non-accepted records")
    per_video = Counter(str(x["video_id"]) for x in records)
    if len(per_video) != args.expected_videos:
        raise ValueError(f"Expected {args.expected_videos} videos, found {len(per_video)}")
    short = {video_id: count for video_id, count in per_video.items() if count < args.min_items_per_video}
    if short:
        raise ValueError(f"Videos below minimum item count: {short}")

    bundle_annotations: list[dict[str, Any]] = []
    copied_artifacts: dict[str, str] = {}
    for record in records:
        updated_evidence: list[dict[str, Any]] = []
        for evidence in record["evidence"]:
            source_ref = Path(evidence["artifact_path"])
            source_path = source_ref if source_ref.is_absolute() else artifact_root / source_ref
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            if sha256_file(source_path) != evidence["artifact_sha256"]:
                raise ValueError(f"Artifact hash mismatch: {source_path}")
            destination_ref = Path("evidence") / str(record["video_id"]) / source_path.name
            destination_path = output_dir / destination_ref
            key = str(destination_ref)
            if key in copied_artifacts and copied_artifacts[key] != evidence["artifact_sha256"]:
                destination_ref = (
                    Path("evidence")
                    / str(record["video_id"])
                    / f"{record['annotation_id']}_{source_path.name}"
                )
                destination_path = output_dir / destination_ref
                key = str(destination_ref)
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            if not destination_path.exists():
                shutil.copy2(source_path, destination_path)
            copied_hash = sha256_file(destination_path)
            if copied_hash != evidence["artifact_sha256"]:
                raise ValueError(f"Copied artifact hash mismatch: {destination_path}")
            copied_artifacts[key] = copied_hash
            updated_evidence.append({**evidence, "artifact_path": str(destination_ref)})
        bundle_annotations.append({**record, "evidence": updated_evidence})

    annotations_output = output_dir / "annotations.jsonl"
    atomic_write_jsonl(annotations_output, bundle_annotations)
    eval_records = []
    for record in bundle_annotations:
        source = selection[str(record["video_id"])]
        eval_records.append(
            {
                "question_id": record["annotation_id"],
                "video": f"{source.get('youtube_id')}.mp4",
                "video_id": record["video_id"],
                "source": "videomme_finegrained_reannotation",
                "type": record["task_type"],
                "window": "total video",
                "question": record["question"],
                "answer": answer_to_text(record["answer"]),
                "answer_spec": record["answer"],
                "evidence": record["evidence"],
            }
        )
    eval_output = output_dir / "eval.jsonl"
    atomic_write_jsonl(eval_output, eval_records)
    source_manifest = []
    for video_id in sorted(per_video):
        source = selection[video_id]
        source_manifest.append(
            {
                "video_id": video_id,
                "youtube_id": source.get("youtube_id"),
                "video_sha256": source.get("video_sha256"),
                "video_size_bytes": source.get("video_size_bytes"),
                "duration_sec": source["probe"]["duration_sec"],
                "domain": source.get("domain"),
                "sub_category": source.get("sub_category"),
                "annotation_count": per_video[video_id],
            }
        )
    sources_output = output_dir / "sources.json"
    atomic_write_json(sources_output, source_manifest)
    manifest = {
        "schema_version": "1.0",
        "run_type": "finegrained_long_video_dataset_build",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_sha256": sha256_file(selection_path),
        "input_annotations_sha256": sha256_file(annotations_path),
        "validation_report_sha256": sha256_file(report_path),
        "script_sha256": sha256_file(Path(__file__)),
        "video_count": len(per_video),
        "annotation_count": len(records),
        "task_counts": dict(sorted(Counter(x["task_type"] for x in records).items())),
        "artifact_count": len(copied_artifacts),
        "files": {
            "annotations.jsonl": sha256_file(annotations_output),
            "eval.jsonl": sha256_file(eval_output),
            "sources.json": sha256_file(sources_output),
        },
        "source_video_redistribution": "not_included; resolve against upstream Video-MME terms",
    }
    atomic_write_json(output_dir / "build_manifest.json", manifest)
    print(
        json.dumps(
            {
                "videos": len(per_video),
                "annotations": len(records),
                "artifacts": len(copied_artifacts),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
