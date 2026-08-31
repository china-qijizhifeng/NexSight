#!/usr/bin/env python3
"""Prepare same-video-first generation jobs for rejected naturalization slots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DOMAIN_DIRS = {
    "Artistic Performance": "artistic_performance",
    "Film & Television": "film_television",
    "Knowledge": "knowledge",
    "Life Record": "life_record",
    "Sports Competition": "sports_competition",
}
TASK_FOCI = {
    "unlocalized_fact_retrieval": "unlocalized_fact_retrieval",
    "event_order": "event_order",
    "cross_window_count": "cross_window_count",
    "identity_tracking": "identity_tracking",
    "state_attribute_change": "state_attribute_change",
    "temporal_boundary": "temporal_boundary",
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
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--avoid-candidates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--questions-per-video", type=int, default=2)
    args = parser.parse_args()

    gaps_path = args.gaps.resolve()
    source_run = args.source_run.resolve()
    avoid_path = args.avoid_candidates.resolve()
    output_dir = args.output_dir.resolve()
    gaps = list(iter_jsonl(gaps_path))
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for gap in gaps:
        grouped[(gap["content_domain"], gap["primary_capability"])].append(gap)

    jobs = []
    for index, ((domain, capability), values) in enumerate(sorted(grouped.items()), 1):
        domain_dir = DOMAIN_DIRS[domain]
        task_focus = TASK_FOCI[capability]
        selection = source_run / "domains" / domain_dir / "selection.jsonl"
        summaries = (
            source_run
            / "domains"
            / domain_dir
            / "model_runs"
            / "sheet_summaries"
            / "summaries_compact.jsonl"
        )
        if not selection.is_file() or not summaries.is_file():
            raise FileNotFoundError(f"Missing source artifacts for {domain_dir}")
        video_ids = sorted({str(value["video_id"]) for value in values})
        label = f"{domain_dir}__{capability}"
        jobs.append(
            {
                "job_index": index,
                "job_label": label,
                "content_domain": domain,
                "primary_capability": capability,
                "task_focus": task_focus,
                "gap_count": len(values),
                "gap_ids": [value["annotation_id"] for value in values],
                "video_ids": video_ids,
                "selection": str(selection),
                "selection_sha256": sha256_file(selection),
                "summaries": str(summaries),
                "summaries_sha256": sha256_file(summaries),
                "avoid_candidates": str(avoid_path),
                "avoid_candidates_sha256": sha256_file(avoid_path),
                "output_dir": str(output_dir / label),
                "run_id": f"v2-core270-naturalized-replacement-{label}-v1",
                "questions_per_video": args.questions_per_video,
            }
        )

    jobs_path = output_dir / "replacement_jobs.jsonl"
    atomic_write_jsonl(jobs_path, jobs)
    manifest = {
        "schema_version": "1.0",
        "run_type": "query_replacement_job_plan",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gaps_path": str(gaps_path),
        "gaps_sha256": sha256_file(gaps_path),
        "source_run": str(source_run),
        "avoid_candidates": str(avoid_path),
        "job_count": len(jobs),
        "gap_count": len(gaps),
        "questions_per_video": args.questions_per_video,
        "jobs_path": str(jobs_path),
        "jobs_sha256": sha256_file(jobs_path),
    }
    atomic_write_json(output_dir / "replacement_plan.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
