#!/usr/bin/env python3
"""Merge partial round-two pilot candidates into a Query-only review queue."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--id-prefix", default="vmmr2p7")
    args = parser.parse_args()

    jobs_path = args.jobs.resolve()
    rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for job in iter_jsonl(jobs_path):
        candidate_path = Path(job["output_dir"]) / "candidates.jsonl"
        run_path = Path(job["output_dir"]) / "candidate_run.json"
        if not candidate_path.is_file() or not run_path.is_file():
            raise FileNotFoundError(f"Incomplete pilot job: {job['job_label']}")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        candidates = list(iter_jsonl(candidate_path))
        for index, row in enumerate(candidates, 1):
            source_id = str(row["candidate_id"])
            candidate_id = (
                f"{args.id_prefix}_{row['video_id']}_{job['primary_capability']}_{index:02d}"
            )
            if candidate_id in used_ids:
                raise ValueError(f"Duplicate pilot candidate ID: {candidate_id}")
            used_ids.add(candidate_id)
            rows.append(
                {
                    **row,
                    "candidate_id": candidate_id,
                    "annotation_id": candidate_id,
                    "content_domain": job["content_domain"],
                    "primary_capability": job["primary_capability"],
                    "replacement_generation": {
                        "round": 2,
                        "pilot": True,
                        "job_label": job["job_label"],
                        "source_candidate_id": source_id,
                        "candidate_path": str(candidate_path),
                        "candidate_sha256": sha256_file(candidate_path),
                    },
                }
            )
        sources.append(
            {
                "job_label": job["job_label"],
                "requested_videos": len(job["video_ids"]),
                "successful_videos": int(run.get("successful_videos", 0)),
                "failures": len(run.get("failures") or []),
                "candidate_count": len(candidates),
                "candidate_path": str(candidate_path),
                "candidate_sha256": sha256_file(candidate_path),
                "run_path": str(run_path),
                "run_sha256": sha256_file(run_path),
            }
        )

    rows.sort(key=lambda row: str(row["candidate_id"]))
    output_path = args.output.resolve()
    write_jsonl(output_path, rows)
    manifest = {
        "schema_version": "1.0",
        "run_type": "merge_round2_pilot_candidates",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "jobs": {"path": str(jobs_path), "sha256": sha256_file(jobs_path)},
        "candidate_count": len(rows),
        "domain_counts": dict(Counter(row["content_domain"] for row in rows)),
        "capability_counts": dict(Counter(row["primary_capability"] for row in rows)),
        "failed_video_calls": sum(source["failures"] for source in sources),
        "sources": sources,
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
    }
    manifest_path = args.manifest.resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"candidates": len(rows), "failures": manifest["failed_video_calls"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
