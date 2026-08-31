#!/usr/bin/env python3
"""Accept clean blind reconstructions when only draft-answer matching failed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


RULE_VERSION = "clean-blind-answer-reconciliation-v1"
ANSWER_KINDS = {
    "integer",
    "timestamp",
    "duration",
    "short_text",
    "ordered_list",
    "boolean",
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


def clean_blind_reconstruction(row: dict[str, Any]) -> tuple[bool, str]:
    verification = row.get("verification") or {}
    if verification.get("status") == "model_verified":
        return False, "already_verified"
    reviewers = verification.get("reviewers") or []
    if len(reviewers) != 1:
        return False, "reviewer_count"
    reviewer = reviewers[0]
    if reviewer.get("blind_review") is not True:
        return False, "not_blind"
    if reviewer.get("verdict") != "supported":
        return False, "not_supported"
    if reviewer.get("long_video_requirement_valid") is not True:
        return False, "long_video_invalid"
    if reviewer.get("ambiguities"):
        return False, "has_ambiguities"
    if reviewer.get("missing_checks"):
        return False, "has_missing_checks"
    reconstructed = reviewer.get("reconstructed_answer")
    if not isinstance(reconstructed, dict):
        return False, "missing_reconstruction"
    if reconstructed.get("kind") not in ANSWER_KINDS:
        return False, "invalid_answer_kind"
    if reconstructed.get("value") is None:
        return False, "missing_answer_value"
    raw_path = Path(str(reviewer.get("raw_review_path") or ""))
    if not raw_path.is_file():
        return False, "missing_raw_review"
    if reviewer.get("raw_review_sha256") != sha256_file(raw_path):
        return False, "raw_review_hash_mismatch"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    action = (raw.get("parsed_response") or {}).get("recommended_action")
    if action != "model_verified":
        return False, "reviewer_did_not_recommend_acceptance"
    return True, "clean_blind_reconstruction"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    rows = list(iter_jsonl(args.input.resolve()))
    reconciled = 0
    reasons: dict[str, int] = {}
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        accept, reason = clean_blind_reconstruction(row)
        reasons[reason] = reasons.get(reason, 0) + 1
        if not accept:
            output_rows.append(row)
            continue
        reviewer = row["verification"]["reviewers"][0]
        original_answer = row.get("answer")
        reconstructed = reviewer["reconstructed_answer"]
        row = {
            **row,
            "answer": reconstructed,
            "verification": {
                **row["verification"],
                "status": "model_verified",
                "answer_reconciliation": {
                    "rule_version": RULE_VERSION,
                    "reason": reason,
                    "original_draft_answer": original_answer,
                    "blind_reconstructed_answer": reconstructed,
                    "source_reviewer_id": reviewer.get("reviewer_id"),
                    "source_raw_review_sha256": reviewer.get("raw_review_sha256"),
                },
            },
        }
        output_rows.append(row)
        reconciled += 1

    atomic_write_jsonl(args.output, output_rows)
    report = {
        "rule_version": RULE_VERSION,
        "input": str(args.input.resolve()),
        "input_sha256": sha256_file(args.input.resolve()),
        "output": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output.resolve()),
        "rows": len(rows),
        "reconciled": reconciled,
        "reason_counts": dict(sorted(reasons.items())),
    }
    atomic_write_json(args.report, report)
    print(json.dumps({"rows": len(rows), "reconciled": reconciled}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
