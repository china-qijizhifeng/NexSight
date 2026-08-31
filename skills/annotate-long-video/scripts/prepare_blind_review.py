#!/usr/bin/env python3
"""Prepare an answer-free, hash-bound queue for independent visual review."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    selection_path = args.selection.resolve()
    candidates_path = args.candidates.resolve()
    artifact_root = args.artifact_root.resolve()
    output_dir = args.output_dir.resolve()
    selection = {str(x["video_id"]): x for x in iter_jsonl(selection_path)}
    candidates = list(iter_jsonl(candidates_path))
    queue = []
    for candidate in candidates:
        if (candidate.get("verification") or {}).get("status") != "model_verified":
            continue
        video_id = str(candidate["video_id"])
        evidence = []
        for index, item in enumerate(candidate["evidence"], 1):
            path = Path(item["artifact_path"])
            if not path.is_absolute():
                path = artifact_root / path
            digest = sha256_file(path)
            if digest != item["artifact_sha256"]:
                raise ValueError(f"Artifact hash mismatch: {path}")
            evidence.append(
                {
                    "artifact_index": index,
                    "artifact_path": str(path),
                    "artifact_sha256": digest,
                    "claimed_start_sec": item.get(
                        "claimed_start_sec", item.get("start_sec")
                    ),
                    "claimed_end_sec": item.get(
                        "claimed_end_sec", item.get("end_sec")
                    ),
                    "extracted_start_sec": item.get("extracted_start_sec"),
                    "extracted_end_sec": item.get("extracted_end_sec"),
                }
            )
        queue.append(
            {
                "queue_version": "1.0",
                "candidate_id": candidate["candidate_id"],
                "video_id": video_id,
                "video_duration_sec": selection[video_id]["probe"]["duration_sec"],
                "task_type": candidate["task_type"],
                "question": candidate["question"],
                "evidence": evidence,
                "review_instruction": (
                    "Reconstruct the answer from the listed images only. Do not open "
                    "the candidate or model-review files before recording the decision."
                ),
            }
        )
    queue.sort(key=lambda x: (str(x["video_id"]), str(x["candidate_id"])))
    queue_path = output_dir / "blind_review_queue.jsonl"
    atomic_write_jsonl(queue_path, queue)
    template = [
        {
            "candidate_id": item["candidate_id"],
            "reviewer_type": "codex_visual",
            "reviewer_id": "",
            "blind_review": True,
            "verdict": "",
            "reconstructed_answer": {"kind": "", "value": None, "unit": None},
            "artifact_sha256": [
                evidence["artifact_sha256"] for evidence in item["evidence"]
            ],
            "adjacent_negative_check": False,
            "long_video_requirement_valid": False,
            "reason_code": "",
            "notes": "",
            "reviewed_at": "",
        }
        for item in queue
    ]
    template_path = output_dir / "blind_review_decisions.template.jsonl"
    atomic_write_jsonl(template_path, template)
    manifest = {
        "schema_version": "1.0",
        "run_type": "prepare_blind_visual_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_sha256": sha256_file(selection_path),
        "candidates_sha256": sha256_file(candidates_path),
        "script_sha256": sha256_file(Path(__file__)),
        "model_verified_input_count": len(queue),
        "queue_path": str(queue_path),
        "queue_sha256": sha256_file(queue_path),
        "template_path": str(template_path),
        "template_sha256": sha256_file(template_path),
        "answer_fields_in_queue": False,
        "model_review_fields_in_queue": False,
    }
    atomic_write_json(output_dir / "blind_review_run.json", manifest)
    print(json.dumps({"queue_items": len(queue), "answers_in_queue": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
