#!/usr/bin/env python3
"""Merge primary and supplemental replacement candidate runs by domain and cell."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DOMAIN_CODES = {
    "Artistic Performance": "artistic_performance",
    "Film & Television": "film_television",
    "Knowledge": "knowledge",
    "Life Record": "life_record",
    "Sports Competition": "sports_competition",
}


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
    parser.add_argument("--jobs", type=Path, action="append", required=True)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    job_paths = [path.resolve() for path in args.jobs]
    gaps_path = args.gaps.resolve()
    output_dir = args.output_dir.resolve()
    gaps = list(iter_jsonl(gaps_path))
    gap_counts = Counter(
        (row["content_domain"], row["primary_capability"]) for row in gaps
    )
    jobs = [job for path in job_paths for job in iter_jsonl(path)]
    candidates = []
    sources = []
    for job in jobs:
        candidate_path = Path(job["output_dir"]) / "candidates.jsonl"
        run_path = Path(job["output_dir"]) / "candidate_run.json"
        if not candidate_path.is_file() or not run_path.is_file():
            raise FileNotFoundError(f"Incomplete candidate job: {job['job_label']}")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if run.get("failures"):
            raise ValueError(f"Candidate job has failures: {job['job_label']}")
        job_candidates = list(iter_jsonl(candidate_path))
        for row in job_candidates:
            candidates.append(
                {
                    **row,
                    "content_domain": job["content_domain"],
                    "replacement_generation": {
                        "job_label": job["job_label"],
                        "supplements_job": job.get("supplements_job"),
                        "candidate_path": str(candidate_path),
                        "candidate_sha256": sha256_file(candidate_path),
                        "target_cell_gap_count": gap_counts[
                            (job["content_domain"], job["primary_capability"])
                        ],
                    },
                }
            )
        sources.append(
            {
                "job_label": job["job_label"],
                "content_domain": job["content_domain"],
                "primary_capability": job["primary_capability"],
                "candidate_path": str(candidate_path),
                "candidate_sha256": sha256_file(candidate_path),
                "candidate_count": len(job_candidates),
                "run_path": str(run_path),
                "run_sha256": sha256_file(run_path),
            }
        )

    ids = Counter(str(row["candidate_id"]) for row in candidates)
    duplicates = sorted(value for value, count in ids.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate replacement candidate IDs: {duplicates[:10]}")
    candidates.sort(key=lambda row: str(row["candidate_id"]))
    by_domain = {domain: [] for domain in DOMAIN_CODES}
    for row in candidates:
        by_domain[row["content_domain"]].append(row)
    cell_counts = Counter(
        (row["content_domain"], row["primary_capability"]) for row in candidates
    )
    shortages = {
        f"{domain}::{capability}": {
            "candidates": cell_counts[(domain, capability)],
            "gaps": count,
        }
        for (domain, capability), count in sorted(gap_counts.items())
        if cell_counts[(domain, capability)] < count
    }
    if shortages:
        raise ValueError(f"Replacement cell shortages: {shortages}")

    atomic_write_jsonl(output_dir / "replacement_candidates_merged.jsonl", candidates)
    domain_outputs = []
    for domain, code in DOMAIN_CODES.items():
        path = output_dir / "domains" / f"{code}.jsonl"
        atomic_write_jsonl(path, by_domain[domain])
        domain_outputs.append(
            {
                "content_domain": domain,
                "path": str(path),
                "sha256": sha256_file(path),
                "count": len(by_domain[domain]),
            }
        )
    manifest = {
        "schema_version": "1.0",
        "run_type": "merged_query_replacement_candidates",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "job_inputs": [
            {"path": str(path), "sha256": sha256_file(path)} for path in job_paths
        ],
        "gaps_path": str(gaps_path),
        "gaps_sha256": sha256_file(gaps_path),
        "gap_count": len(gaps),
        "candidate_count": len(candidates),
        "cell_counts": {
            f"{domain}::{capability}": count
            for (domain, capability), count in sorted(cell_counts.items())
        },
        "gap_counts": {
            f"{domain}::{capability}": count
            for (domain, capability), count in sorted(gap_counts.items())
        },
        "sources": sources,
        "domain_outputs": domain_outputs,
    }
    atomic_write_json(output_dir / "merge_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
