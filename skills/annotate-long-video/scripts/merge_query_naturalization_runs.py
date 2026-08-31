#!/usr/bin/env python3
"""Merge domain query-audit runs and prepare rewrite and replacement queues."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DOMAIN_DIRS = (
    "artistic_performance",
    "film_television",
    "knowledge",
    "life_record",
    "sports_competition",
)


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
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    annotations_path = args.annotations.resolve()
    run_dir = args.run_dir.resolve()
    output_dir = args.output_dir.resolve()
    source_rows = list(iter_jsonl(annotations_path))
    source_by_id = {str(row["annotation_id"]): row for row in source_rows}
    if len(source_by_id) != len(source_rows):
        raise ValueError("Duplicate annotation IDs in source annotations")

    decisions: list[dict[str, Any]] = []
    run_manifests = []
    for directory in DOMAIN_DIRS:
        decisions_path = run_dir / directory / "decisions.jsonl"
        manifest_path = run_dir / directory / "run_manifest.json"
        if not decisions_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Incomplete domain run: {directory}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("failures"):
            raise ValueError(f"Domain run has failures: {directory}")
        run_manifests.append(
            {
                "directory": directory,
                "manifest_path": str(manifest_path),
                "manifest_sha256": sha256_file(manifest_path),
                "decision_sha256": sha256_file(decisions_path),
            }
        )
        decisions.extend(iter_jsonl(decisions_path))

    decision_by_id = {str(row["annotation_id"]): row for row in decisions}
    duplicates = len(decisions) - len(decision_by_id)
    missing = sorted(set(source_by_id) - set(decision_by_id))
    extra = sorted(set(decision_by_id) - set(source_by_id))
    if duplicates or missing or extra:
        raise ValueError(
            f"Decision coverage mismatch: duplicates={duplicates}, "
            f"missing={missing[:10]}, extra={extra[:10]}"
        )

    ordered_decisions = [decision_by_id[str(row["annotation_id"])] for row in source_rows]
    retained: list[dict[str, Any]] = []
    changed_review: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    created_at = datetime.now(timezone.utc).isoformat()
    for source in source_rows:
        annotation_id = str(source["annotation_id"])
        decision = decision_by_id[annotation_id]
        label = decision["decision"]
        if label == "UNRESOLVED":
            gaps.append(
                {
                    "annotation_id": annotation_id,
                    "video_id": str(source["video_id"]),
                    "content_domain": source["content_domain"],
                    "primary_capability": source["primary_capability"],
                    "complexity_band": source["complexity_band"],
                    "task_type": source["task_type"],
                    "original_question": source["question"],
                    "original_answer": source["answer"],
                    "reason_codes": decision.get("reason_codes") or [],
                    "notes": decision.get("notes"),
                }
            )
            continue

        updated = {
            **source,
            "candidate_id": source.get("candidate_id") or annotation_id,
            "question": decision["final_question"],
            "answer": decision["final_answer"],
            "task_type": decision["final_task_type"],
            "provenance": {
                **(source.get("provenance") or {}),
                "query_naturalization": {
                    "decision": label,
                    "original_question": source["question"],
                    "original_answer": source["answer"],
                    "original_task_type": source["task_type"],
                    "reason_codes": decision.get("reason_codes") or [],
                    "notes": decision.get("notes"),
                    "created_at": created_at,
                    "policy": "query-naturalization-standard.zh-CN-v1",
                },
            },
        }
        retained.append(updated)
        if label in {"QUERY_ONLY", "REDESIGN"}:
            changed_review.append(updated)

    atomic_write_jsonl(output_dir / "decisions_merged.jsonl", ordered_decisions)
    atomic_write_jsonl(output_dir / "retained_candidates.jsonl", retained)
    atomic_write_jsonl(output_dir / "changed_blind_review_queue.jsonl", changed_review)
    atomic_write_jsonl(output_dir / "replacement_gaps.jsonl", gaps)

    decision_counts = Counter(row["decision"] for row in ordered_decisions)
    gap_cells = Counter(
        (row["content_domain"], row["primary_capability"]) for row in gaps
    )
    gap_bands = Counter(row["complexity_band"] for row in gaps)
    summary_lines = [
        "# V2-Core-270 全量改题审计摘要",
        "",
        f"- 原始题数：`{len(source_rows)}`",
        f"- 保留候选：`{len(retained)}`",
        f"- 需重新盲验的改题：`{len(changed_review)}`",
        f"- 需要重新造题的缺口：`{len(gaps)}`",
        "",
        "## 判定分布",
        "",
        "| 判定 | 数量 |",
        "|---|---:|",
    ]
    for label in ("KEEP", "QUERY_ONLY", "REDESIGN", "UNRESOLVED"):
        summary_lines.append(f"| `{label}` | {decision_counts[label]} |")
    summary_lines.extend(
        [
            "",
            "## 缺口矩阵",
            "",
            "| Domain | 能力 | 缺口 |",
            "|---|---|---:|",
        ]
    )
    for (domain, capability), count in sorted(gap_cells.items()):
        summary_lines.append(f"| {domain} | `{capability}` | {count} |")
    summary_lines.extend(
        [
            "",
            "## 缺口难度",
            "",
            "| 难度 | 缺口 |",
            "|---|---:|",
        ]
    )
    for band in ("core", "challenging", "stress"):
        summary_lines.append(f"| `{band}` | {gap_bands[band]} |")
    (output_dir / "QUERY_NATURALIZATION_AUDIT_ZH.md").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )

    manifest = {
        "schema_version": "1.0",
        "run_type": "merged_query_naturalization_audit",
        "created_at": created_at,
        "source_annotations": str(annotations_path),
        "source_annotations_sha256": sha256_file(annotations_path),
        "domain_runs": run_manifests,
        "source_count": len(source_rows),
        "decision_counts": dict(decision_counts),
        "retained_count": len(retained),
        "changed_review_count": len(changed_review),
        "replacement_gap_count": len(gaps),
        "gap_cells": {
            f"{domain}::{capability}": count
            for (domain, capability), count in sorted(gap_cells.items())
        },
        "gap_bands": dict(gap_bands),
    }
    atomic_write_json(output_dir / "merge_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
