#!/usr/bin/env python3
"""Plan small v7 replacement-generation pilots on videos with final quota capacity."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--admitted", type=Path, required=True)
    parser.add_argument("--selected-replacements", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--avoid-candidates", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-per-video", type=int, default=3)
    parser.add_argument("--large-gap-threshold", type=int, default=4)
    parser.add_argument("--large-gap-video-calls", type=int, default=2)
    parser.add_argument("--small-gap-video-calls", type=int, default=1)
    parser.add_argument("--questions-per-video", type=int, default=1)
    parser.add_argument(
        "--all-eligible",
        action="store_true",
        help="Generate speculatively on every currently eligible video for each gap cell",
    )
    parser.add_argument("--round-label", default="round2_pilot_v7")
    args = parser.parse_args()

    gaps_path = args.gaps.resolve()
    admitted_path = args.admitted.resolve()
    selected_path = args.selected_replacements.resolve()
    source_run = args.source_run.resolve()
    avoid_paths = [path.resolve() for path in args.avoid_candidates]
    output_dir = args.output_dir.resolve()
    gaps = list(iter_jsonl(gaps_path))
    committed = list(iter_jsonl(admitted_path)) + list(iter_jsonl(selected_path))
    prior_candidates = [row for path in avoid_paths for row in iter_jsonl(path)]
    used_counts = Counter(str(row["video_id"]) for row in committed)
    used_capabilities: dict[str, set[str]] = defaultdict(set)
    for row in committed:
        used_capabilities[str(row["video_id"])].add(str(row["primary_capability"]))
    prior_pairs = {
        (str(row["video_id"]), str(row["primary_capability"])) for row in prior_candidates
    }

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for gap in gaps:
        grouped[(str(gap["content_domain"]), str(gap["primary_capability"]))].append(gap)

    jobs: list[dict[str, Any]] = []
    shortages: list[dict[str, Any]] = []
    for index, ((domain, capability), cell_gaps) in enumerate(sorted(grouped.items()), 1):
        domain_dir = DOMAIN_DIRS[domain]
        selection_path = source_run / "domains" / domain_dir / "selection.jsonl"
        summaries_path = (
            source_run
            / "domains"
            / domain_dir
            / "model_runs"
            / "sheet_summaries"
            / "summaries_compact.jsonl"
        )
        selection = list(iter_jsonl(selection_path))
        eligible = [
            str(row["video_id"])
            for row in selection
            if used_counts[str(row["video_id"])] < args.max_per_video
            and capability not in used_capabilities[str(row["video_id"])]
        ]
        eligible.sort(
            key=lambda video_id: (
                (video_id, capability) in prior_pairs,
                used_counts[video_id],
                video_id,
            )
        )
        requested_calls = (
            len(eligible)
            if args.all_eligible
            else min(
                args.large_gap_video_calls
                if len(cell_gaps) >= args.large_gap_threshold
                else args.small_gap_video_calls,
                len(cell_gaps),
            )
        )
        chosen = eligible[:requested_calls]
        if not args.all_eligible:
            for video_id in chosen:
                used_counts[video_id] += 1
                used_capabilities[video_id].add(capability)
        if args.all_eligible and len(chosen) < len(cell_gaps):
            shortages.append(
                {
                    "content_domain": domain,
                    "primary_capability": capability,
                    "requested": len(cell_gaps),
                    "available": len(chosen),
                }
            )
        elif len(chosen) != requested_calls:
            shortages.append(
                {
                    "content_domain": domain,
                    "primary_capability": capability,
                    "requested": requested_calls,
                    "available": len(chosen),
                }
            )
        if not chosen:
            continue
        label = f"{domain_dir}__{capability}__{args.round_label}"
        jobs.append(
            {
                "job_index": index,
                "job_label": label,
                "content_domain": domain,
                "primary_capability": capability,
                "task_focus": capability,
                "gap_count": len(cell_gaps),
                "gap_ids": [row["annotation_id"] for row in cell_gaps],
                "video_ids": chosen,
                "selection": str(selection_path),
                "selection_sha256": sha256_file(selection_path),
                "summaries": str(summaries_path),
                "summaries_sha256": sha256_file(summaries_path),
                "avoid_candidates": [str(path) for path in avoid_paths],
                "avoid_candidates_sha256": [sha256_file(path) for path in avoid_paths],
                "output_dir": str(output_dir / label),
                "run_id": f"v2-core270-naturalized-{label}",
                "questions_per_video": args.questions_per_video,
            }
        )

    jobs_path = output_dir / "replacement_jobs.jsonl"
    write_jsonl(jobs_path, jobs)
    manifest = {
        "schema_version": "1.0",
        "run_type": "round2_v7_pilot_plan",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "remaining_gaps": len(gaps),
        "job_count": len(jobs),
        "video_calls": sum(len(job["video_ids"]) for job in jobs),
        "expected_candidates": sum(
            len(job["video_ids"]) * job["questions_per_video"] for job in jobs
        ),
        "questions_per_video": args.questions_per_video,
        "all_eligible": args.all_eligible,
        "round_label": args.round_label,
        "shortages": shortages,
        "jobs_path": str(jobs_path),
        "jobs_sha256": sha256_file(jobs_path),
        "inputs": {
            "gaps": {"path": str(gaps_path), "sha256": sha256_file(gaps_path)},
            "admitted": {"path": str(admitted_path), "sha256": sha256_file(admitted_path)},
            "selected_replacements": {
                "path": str(selected_path),
                "sha256": sha256_file(selected_path),
            },
            "avoid_candidates": [
                {"path": str(path), "sha256": sha256_file(path)} for path in avoid_paths
            ],
        },
    }
    write_json(output_dir / "replacement_plan.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 1 if shortages else 0


if __name__ == "__main__":
    raise SystemExit(main())
