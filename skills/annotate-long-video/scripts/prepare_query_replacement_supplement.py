#!/usr/bin/env python3
"""Plan alternate-video jobs for replacement cells below candidate oversupply."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-jobs", type=Path, required=True)
    parser.add_argument("--admitted", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    jobs_path = args.primary_jobs.resolve()
    admitted_path = args.admitted.resolve()
    output_dir = args.output_dir.resolve()
    primary_jobs = list(iter_jsonl(jobs_path))
    admitted = list(iter_jsonl(admitted_path))
    used_counts = Counter(str(row["video_id"]) for row in admitted)
    used_capabilities: dict[str, set[str]] = defaultdict(set)
    for row in admitted:
        used_capabilities[str(row["video_id"])].add(str(row["primary_capability"]))

    supplements = []
    shortages = []
    for job in sorted(primary_jobs, key=lambda value: value["job_label"]):
        candidate_run_path = Path(job["output_dir"]) / "candidate_run.json"
        if not candidate_run_path.is_file():
            raise FileNotFoundError(candidate_run_path)
        candidate_run = json.loads(candidate_run_path.read_text(encoding="utf-8"))
        successful_calls = int(candidate_run.get("successful_videos", 0))
        target_calls = int(job["gap_count"])
        missing_calls = max(0, target_calls - successful_calls)
        if not missing_calls:
            continue

        selection = list(iter_jsonl(Path(job["selection"])))
        already_requested = {str(value) for value in job["video_ids"]}
        capability = str(job["primary_capability"])
        eligible = []
        for row in selection:
            video_id = str(row["video_id"])
            if video_id in already_requested:
                continue
            if used_counts[video_id] >= 3:
                continue
            if capability in used_capabilities[video_id]:
                continue
            eligible.append(video_id)
        eligible.sort(key=lambda video_id: (used_counts[video_id], video_id))
        chosen = eligible[:missing_calls]
        for video_id in chosen:
            used_counts[video_id] += 1
            used_capabilities[video_id].add(capability)
        if len(chosen) != missing_calls:
            shortages.append(
                {
                    "job_label": job["job_label"],
                    "required": missing_calls,
                    "available": len(chosen),
                }
            )
        if not chosen:
            continue
        label = f"{job['job_label']}__supplement_v1"
        supplements.append(
            {
                **job,
                "job_label": label,
                "gap_count": len(chosen),
                "gap_ids": [],
                "video_ids": chosen,
                "output_dir": str(output_dir / label),
                "run_id": f"v2-core270-naturalized-replacement-{label}",
                "supplements_job": job["job_label"],
                "primary_successful_video_calls": successful_calls,
                "primary_target_video_calls": target_calls,
            }
        )

    supplement_path = output_dir / "supplement_jobs.jsonl"
    atomic_write_jsonl(supplement_path, supplements)
    manifest = {
        "schema_version": "1.0",
        "run_type": "query_replacement_supplement_plan",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "primary_jobs": str(jobs_path),
        "primary_jobs_sha256": sha256_file(jobs_path),
        "admitted": str(admitted_path),
        "admitted_sha256": sha256_file(admitted_path),
        "supplement_job_count": len(supplements),
        "supplement_video_calls": sum(len(job["video_ids"]) for job in supplements),
        "expected_candidates": sum(
            len(job["video_ids"]) * int(job["questions_per_video"])
            for job in supplements
        ),
        "shortages": shortages,
        "supplement_jobs": str(supplement_path),
        "supplement_jobs_sha256": sha256_file(supplement_path),
    }
    atomic_write_json(output_dir / "supplement_plan.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 1 if shortages else 0


if __name__ == "__main__":
    raise SystemExit(main())
