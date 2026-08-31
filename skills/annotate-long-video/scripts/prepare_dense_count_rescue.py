#!/usr/bin/env python3
"""Prepare ambiguous count candidates for dense closed-scope evidence extraction."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from copy import deepcopy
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


def dense_intervals(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    values = (candidate.get("verification_plan") or {}).get("dense_intervals") or []
    intervals = []
    for value in values:
        if not isinstance(value, dict):
            continue
        start = float(value["start_sec"])
        end = float(value["end_sec"])
        if end <= start:
            continue
        intervals.append(
            {
                "start_sec": start,
                "end_sec": end,
                "purpose": str(value.get("purpose") or "Verify the complete count scope."),
            }
        )
    if not intervals:
        evidence = candidate.get("evidence") or []
        starts = [float(item["start_sec"]) for item in evidence]
        ends = [float(item["end_sec"]) for item in evidence]
        if starts and ends:
            intervals.append(
                {
                    "start_sec": min(starts),
                    "end_sec": max(ends),
                    "purpose": "Verify the complete scope between the first and last count anchor.",
                }
            )
    intervals.sort(key=lambda item: (item["start_sec"], item["end_sec"]))
    merged: list[dict[str, Any]] = []
    for interval in intervals:
        if not merged or interval["start_sec"] > merged[-1]["end_sec"]:
            merged.append(interval)
            continue
        merged[-1]["end_sec"] = max(merged[-1]["end_sec"], interval["end_sec"])
        if interval["purpose"] not in merged[-1]["purpose"]:
            merged[-1]["purpose"] += " " + interval["purpose"]
    return merged


def scope_duration(candidate: dict[str, Any]) -> float:
    return sum(
        interval["end_sec"] - interval["start_sec"]
        for interval in dense_intervals(candidate)
    )


def add_dense_chunks(
    candidate: dict[str, Any], chunk_sec: float, max_chunks: int
) -> dict[str, Any]:
    updated = deepcopy(candidate)
    original_id = str(candidate["candidate_id"])
    updated["candidate_id"] = original_id + "_dense1"
    intervals = dense_intervals(candidate)
    total_duration = sum(x["end_sec"] - x["start_sec"] for x in intervals)
    step = max(chunk_sec, total_duration / max_chunks) if total_duration else chunk_sec
    supplemental = []
    for interval_index, interval in enumerate(intervals, 1):
        duration = interval["end_sec"] - interval["start_sec"]
        count = max(1, math.ceil(duration / step))
        local_step = duration / count
        for chunk_index in range(count):
            start = interval["start_sec"] + chunk_index * local_step
            end = interval["end_sec"] if chunk_index + 1 == count else start + local_step
            supplemental.append(
                {
                    "start_sec": round(start, 3),
                    "end_sec": round(end, 3),
                    "role": "supporting",
                    "description": (
                        f"Dense closed-scope coverage {interval_index}.{chunk_index + 1}: "
                        f"{interval['purpose']}"
                    ),
                }
            )
    updated["evidence"] = deepcopy(candidate.get("evidence") or []) + supplemental
    updated["dense_count_rescue"] = {
        "source_candidate_id": original_id,
        "chunk_sec_requested": chunk_sec,
        "effective_chunk_sec": step,
        "supplemental_intervals": len(supplemental),
        "scope_duration_sec": total_duration,
        "rule_version": "dense-closed-scope-rescue-v1",
    }
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--blind-raw-root", type=Path, required=True)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--admitted", type=Path, required=True)
    parser.add_argument("--selected-replacements", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-per-video", type=int, default=3)
    parser.add_argument("--extra-per-domain", type=int, default=2)
    parser.add_argument("--chunk-sec", type=float, default=45.0)
    parser.add_argument("--max-chunks-per-candidate", type=int, default=24)
    args = parser.parse_args()

    queue_path = args.queue.resolve()
    raw_root = args.blind_raw_root.resolve()
    gaps_path = args.gaps.resolve()
    admitted_path = args.admitted.resolve()
    selected_path = args.selected_replacements.resolve()
    output_dir = args.output_dir.resolve()
    queue = {str(row["candidate_id"]): row for row in iter_jsonl(queue_path)}
    committed = list(iter_jsonl(admitted_path)) + list(iter_jsonl(selected_path))
    used_counts = Counter(str(row["video_id"]) for row in committed)
    used_capabilities = {
        (str(row["video_id"]), str(row["primary_capability"])) for row in committed
    }
    gap_counts = Counter(
        str(row["content_domain"])
        for row in iter_jsonl(gaps_path)
        if row.get("primary_capability") == "cross_window_count"
    )

    eligible: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw_path in sorted(raw_root.glob("*/raw/*.json")):
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        parsed = raw.get("parsed_response") or {}
        if parsed.get("evidence_verdict") != "ambiguous":
            continue
        candidate = queue.get(str(raw.get("candidate_id")))
        if not candidate or candidate.get("primary_capability") != "cross_window_count":
            continue
        video_id = str(candidate["video_id"])
        if used_counts[video_id] >= args.max_per_video:
            continue
        if (video_id, "cross_window_count") in used_capabilities:
            continue
        candidate = deepcopy(candidate)
        candidate["_scope_duration_sec"] = scope_duration(candidate)
        eligible[str(candidate["content_domain"])].append(candidate)

    selected_by_domain: dict[str, list[dict[str, Any]]] = {}
    outputs = {}
    for domain, candidates in sorted(eligible.items()):
        best_by_video: dict[str, dict[str, Any]] = {}
        for candidate in sorted(
            candidates,
            key=lambda row: (row["_scope_duration_sec"], str(row["candidate_id"])),
        ):
            best_by_video.setdefault(str(candidate["video_id"]), candidate)
        target = min(len(best_by_video), gap_counts[domain] + args.extra_per_domain)
        chosen = sorted(
            best_by_video.values(),
            key=lambda row: (row["_scope_duration_sec"], str(row["candidate_id"])),
        )[:target]
        prepared = []
        for candidate in chosen:
            candidate.pop("_scope_duration_sec", None)
            prepared.append(
                add_dense_chunks(candidate, args.chunk_sec, args.max_chunks_per_candidate)
            )
        slug = DOMAIN_DIRS[domain]
        path = output_dir / "domains" / f"{slug}.jsonl"
        write_jsonl(path, prepared)
        selected_by_domain[domain] = prepared
        outputs[domain] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "gap_count": gap_counts[domain],
            "eligible_candidates": len(candidates),
            "eligible_videos": len(best_by_video),
            "selected": len(prepared),
            "supplemental_intervals": sum(
                row["dense_count_rescue"]["supplemental_intervals"] for row in prepared
            ),
        }

    all_rows = [row for domain in sorted(selected_by_domain) for row in selected_by_domain[domain]]
    all_path = output_dir / "all.jsonl"
    write_jsonl(all_path, all_rows)
    manifest = {
        "schema_version": "1.0",
        "run_type": "prepare_dense_count_rescue",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rule_version": "dense-closed-scope-rescue-v1",
        "chunk_sec": args.chunk_sec,
        "max_chunks_per_candidate": args.max_chunks_per_candidate,
        "selected": len(all_rows),
        "outputs": outputs,
        "all": {"path": str(all_path), "sha256": sha256_file(all_path)},
        "inputs": {
            "queue": {"path": str(queue_path), "sha256": sha256_file(queue_path)},
            "gaps": {"path": str(gaps_path), "sha256": sha256_file(gaps_path)},
            "admitted": {"path": str(admitted_path), "sha256": sha256_file(admitted_path)},
            "selected_replacements": {
                "path": str(selected_path),
                "sha256": sha256_file(selected_path),
            },
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
