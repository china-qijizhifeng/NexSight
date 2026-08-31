#!/usr/bin/env python3
"""Apply query-only and blind-answer reviews to naturalized candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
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


def gap_record(
    row: dict[str, Any], stage: str, reason_codes: list[str], notes: str
) -> dict[str, Any]:
    return {
        "annotation_id": str(row["annotation_id"]),
        "video_id": str(row["video_id"]),
        "content_domain": row["content_domain"],
        "primary_capability": row["primary_capability"],
        "complexity_band": row["complexity_band"],
        "task_type": row["task_type"],
        "original_question": row["question"],
        "original_answer": row["answer"],
        "rejection_stage": stage,
        "reason_codes": reason_codes,
        "notes": notes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retained", type=Path, required=True)
    parser.add_argument("--initial-gaps", type=Path, required=True)
    parser.add_argument("--blind-verified", type=Path, required=True)
    parser.add_argument("--query-reviews", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    retained_path = args.retained.resolve()
    initial_gaps_path = args.initial_gaps.resolve()
    blind_path = args.blind_verified.resolve()
    query_reviews_path = args.query_reviews.resolve()
    output_dir = args.output_dir.resolve()
    retained = list(iter_jsonl(retained_path))
    initial_gaps = list(iter_jsonl(initial_gaps_path))
    blind_by_id = {
        str(row["candidate_id"]): row for row in iter_jsonl(blind_path)
    }
    query_by_id = {
        str(row["annotation_id"]): row for row in iter_jsonl(query_reviews_path)
    }

    admitted = []
    added_gaps = []
    for row in retained:
        annotation_id = str(row["annotation_id"])
        query_review = query_by_id.get(annotation_id)
        if query_review is None:
            added_gaps.append(
                gap_record(
                    row,
                    "query_only_review",
                    ["MISSING_QUERY_ONLY_REVIEW"],
                    "No query-only naturalness review was recorded.",
                )
            )
            continue
        if query_review.get("verdict") != "PASS":
            added_gaps.append(
                gap_record(
                    row,
                    "query_only_review",
                    list(query_review.get("reason_codes") or ["QUERY_ONLY_REJECT"]),
                    str(query_review.get("notes") or "Query-only review rejected the item."),
                )
            )
            continue

        naturalization = (row.get("provenance") or {}).get("query_naturalization") or {}
        changed = naturalization.get("decision") in {"QUERY_ONLY", "REDESIGN"}
        updated = row
        if changed:
            candidate_id = str(row.get("candidate_id") or annotation_id)
            blind = blind_by_id.get(candidate_id)
            if blind is None or (blind.get("verification") or {}).get("status") != "model_verified":
                verification = (blind or {}).get("verification") or {}
                reviewer = (verification.get("reviewers") or [{}])[0]
                reason_codes = ["BLIND_ANSWER_REVIEW_REJECT"]
                if reviewer.get("answer_matches") is False:
                    reason_codes.append("BLIND_ANSWER_MISMATCH")
                if reviewer.get("ambiguities"):
                    reason_codes.append("BLIND_EVIDENCE_AMBIGUOUS")
                if reviewer.get("long_video_requirement_valid") is False:
                    reason_codes.append("LONG_VIDEO_REQUIREMENT_INVALID")
                added_gaps.append(
                    gap_record(
                        row,
                        "blind_answer_review",
                        reason_codes,
                        str(verification.get("notes") or "Blind answer review rejected the item."),
                    )
                )
                continue
            original_reviewers = list((row.get("verification") or {}).get("reviewers") or [])
            new_reviewers = list((blind.get("verification") or {}).get("reviewers") or [])
            updated = {
                **blind,
                "verification": {
                    **(blind.get("verification") or {}),
                    "status": "model_verified",
                    "reviewers": original_reviewers + new_reviewers,
                },
            }

        updated = {
            **updated,
            "provenance": {
                **(updated.get("provenance") or {}),
                "query_only_review": {
                    **query_review,
                    "policy": "query-naturalization-standard.zh-CN-v1",
                },
            },
        }
        admitted.append(updated)

    gaps = initial_gaps + added_gaps
    ids = [str(row["annotation_id"]) for row in admitted + gaps]
    if len(ids) != len(set(ids)):
        raise ValueError("An annotation appears in both admission and gap outputs")
    atomic_write_jsonl(output_dir / "admitted_after_two_stage_review.jsonl", admitted)
    atomic_write_jsonl(output_dir / "replacement_gaps_all.jsonl", gaps)
    stage_counts = Counter(row.get("rejection_stage", "evidence_aware_edit") for row in gaps)
    cell_counts = Counter(
        (row["content_domain"], row["primary_capability"]) for row in gaps
    )
    manifest = {
        "schema_version": "1.0",
        "run_type": "apply_query_naturalization_reviews",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "retained": {"path": str(retained_path), "sha256": sha256_file(retained_path)},
            "initial_gaps": {
                "path": str(initial_gaps_path),
                "sha256": sha256_file(initial_gaps_path),
            },
            "blind_verified": {"path": str(blind_path), "sha256": sha256_file(blind_path)},
            "query_reviews": {
                "path": str(query_reviews_path),
                "sha256": sha256_file(query_reviews_path),
            },
        },
        "retained_input_count": len(retained),
        "admitted_count": len(admitted),
        "gap_count": len(gaps),
        "gap_stage_counts": dict(stage_counts),
        "gap_cells": {
            f"{domain}::{capability}": count
            for (domain, capability), count in sorted(cell_counts.items())
        },
    }
    atomic_write_json(output_dir / "review_application_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
