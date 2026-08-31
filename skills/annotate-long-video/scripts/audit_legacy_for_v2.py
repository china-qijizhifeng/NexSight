#!/usr/bin/env python3
"""Audit and select frozen legacy questions for V2 admission."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


VALID_DOMAINS = {
    "Artistic Performance",
    "Film & Television",
    "Knowledge",
    "Life Record",
    "Sports Competition",
}
TASK_TO_CAPABILITY = {
    "event_order": "event_order",
    "identity_tracking": "identity_tracking",
    "sparse_ocr": "unlocalized_fact_retrieval",
}
MAX_TOTAL = 24
MAX_PER_CELL = 3
OCR_PER_DOMAIN = 2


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


def clean_verification(row: dict[str, Any]) -> bool:
    verification = row.get("verification") or {}
    if verification.get("status") != "accepted":
        return False
    reviewers = verification.get("reviewers") or []
    return bool(reviewers) and all(
        reviewer.get("verdict") == "supported"
        and not reviewer.get("ambiguities")
        and not reviewer.get("missing_checks")
        and reviewer.get("long_video_requirement_valid") is True
        for reviewer in reviewers
    )


def rank_key(row: dict[str, Any]) -> tuple[float, int, int]:
    confidence = row.get("confidence")
    if isinstance(confidence, (int, float)):
        confidence_value = float(confidence)
    else:
        confidence_value = {"high": 1.0, "medium": 0.6, "low": 0.2}.get(
            str(confidence).lower(), 0.5
        )
    return (
        confidence_value,
        len(row.get("evidence") or []),
        -len(str(row.get("question") or "")),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    domains = {
        str(row["video_id"]): row.get("domain") for row in iter_jsonl(args.selection)
    }
    eligible: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    for row in iter_jsonl(args.annotations):
        video_id = str(row["video_id"])
        domain = domains.get(video_id)
        task_type = row.get("task_type")
        if domain not in VALID_DOMAINS:
            rejected["outside_v2_semantic_domains"] += 1
            continue
        if task_type not in TASK_TO_CAPABILITY:
            rejected["incompatible_capability_definition"] += 1
            continue
        if not clean_verification(row):
            rejected["verification_not_clean"] += 1
            continue
        eligible.append(
            {
                **row,
                "content_domain": domain,
                "primary_capability": TASK_TO_CAPABILITY[str(task_type)],
            }
        )

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        grouped[(row["content_domain"], row["primary_capability"])].append(row)
    for rows in grouped.values():
        rows.sort(key=rank_key, reverse=True)

    selected: list[dict[str, Any]] = []
    used_videos: set[str] = set()

    def take(domain: str, capability: str, limit: int) -> None:
        current = sum(
            row["content_domain"] == domain
            and row["primary_capability"] == capability
            for row in selected
        )
        for row in grouped[(domain, capability)]:
            if current >= min(limit, MAX_PER_CELL) or len(selected) >= MAX_TOTAL:
                break
            video_id = str(row["video_id"])
            if video_id in used_videos:
                continue
            selected.append(row)
            used_videos.add(video_id)
            current += 1

    for domain in sorted(VALID_DOMAINS):
        take(domain, "identity_tracking", MAX_PER_CELL)
    for domain in sorted(VALID_DOMAINS):
        take(domain, "unlocalized_fact_retrieval", OCR_PER_DOMAIN)
    while len(selected) < MAX_TOTAL:
        before = len(selected)
        for domain in sorted(VALID_DOMAINS):
            take(domain, "event_order", MAX_PER_CELL)
            if len(selected) >= MAX_TOTAL:
                break
        if len(selected) == before:
            break

    admitted: list[dict[str, Any]] = []
    for row in selected:
        admitted.append(
            {
                **row,
                "schema_version": "2.0-legacy-admission",
                "provenance": {
                    **(row.get("provenance") or {}),
                    "legacy_admission": {
                        "rewrite": False,
                        "source_annotation_id": row.get("annotation_id"),
                        "policy": "v2-core270-legacy-admission-v1",
                    },
                },
            }
        )
    atomic_write_jsonl(args.output, admitted)
    cell_counts = Counter(
        f"{row['content_domain']}/{row['primary_capability']}" for row in admitted
    )
    report = {
        "policy": "v2-core270-legacy-admission-v1",
        "legacy_rows": sum(1 for _ in iter_jsonl(args.annotations)),
        "eligible": len(eligible),
        "admitted": len(admitted),
        "unique_videos": len({str(row["video_id"]) for row in admitted}),
        "cell_counts": dict(sorted(cell_counts.items())),
        "task_types": dict(Counter(row["task_type"] for row in admitted)),
        "rejected_reasons": dict(sorted(rejected.items())),
        "constraints": {
            "maximum_total": MAX_TOTAL,
            "maximum_per_cell": MAX_PER_CELL,
            "maximum_per_video": 1,
            "rewrite": False,
        },
    }
    atomic_write_json(args.report, report)
    print(json.dumps({"admitted": len(admitted), "unique_videos": report["unique_videos"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
