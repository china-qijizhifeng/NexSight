#!/usr/bin/env python3
"""Create immutable assembly inputs for one audited final-item replacement."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admitted", type=Path, required=True)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--candidate-pool", type=Path, required=True)
    parser.add_argument("--target-id", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    admitted_path = args.admitted.resolve()
    selected_path = args.selected.resolve()
    gaps_path = args.gaps.resolve()
    pool_path = args.candidate_pool.resolve()
    output_dir = args.output_dir.resolve()
    admitted = list(iter_jsonl(admitted_path))
    selected = list(iter_jsonl(selected_path))
    gaps = list(iter_jsonl(gaps_path))
    pool = list(iter_jsonl(pool_path))

    target_matches = [
        row for row in admitted if str(row.get("annotation_id")) == args.target_id
    ]
    candidate_matches = [
        row for row in pool if str(row.get("candidate_id")) == args.candidate_id
    ]
    if len(target_matches) != 1:
        raise ValueError(f"Expected one admitted target, found {len(target_matches)}")
    if len(candidate_matches) != 1:
        raise ValueError(f"Expected one candidate, found {len(candidate_matches)}")
    if any(
        str((row.get("replacement_target") or {}).get("annotation_id")) == args.target_id
        for row in selected
    ):
        raise ValueError("Target already has a selected replacement")

    target = target_matches[0]
    candidate = candidate_matches[0]
    for field in ("content_domain", "primary_capability"):
        if candidate.get(field) != target.get(field):
            raise ValueError(
                f"{field} mismatch: {candidate.get(field)!r} != {target.get(field)!r}"
            )
    verification = candidate.get("verification") or {}
    if not any(
        review.get("blind_review") is True and review.get("verdict") == "supported"
        for review in verification.get("reviewers") or []
        if isinstance(review, dict)
    ):
        raise ValueError("Replacement candidate lacks a supporting blind review")
    query_review = (
        candidate.get("query_only_review")
        or (candidate.get("provenance") or {}).get("query_only_review")
        or {}
    )
    if query_review.get("verdict") != "PASS":
        raise ValueError("Replacement candidate lacks Query-only PASS")

    replacement = {
        **candidate,
        "replacement_target": {
            "annotation_id": args.target_id,
            "content_domain": target["content_domain"],
            "primary_capability": target["primary_capability"],
            "original_video_id": str(target["video_id"]),
        },
        "final_override": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "reason": args.reason,
            "replaces_video_id": str(target["video_id"]),
            "rule_version": "post-assembly-grounding-audit-v1",
        },
    }
    admitted_final = [
        row for row in admitted if str(row.get("annotation_id")) != args.target_id
    ]
    selected_final = selected + [replacement]
    gaps_final = gaps + [target]
    if len(admitted_final) + len(selected_final) != 270:
        raise ValueError("Override inputs do not total 270 items")

    outputs = {
        "admitted": output_dir / "admitted_annotations.jsonl",
        "selected": output_dir / "selected_replacements.jsonl",
        "gaps": output_dir / "replacement_gaps.jsonl",
    }
    write_jsonl(outputs["admitted"], admitted_final)
    write_jsonl(outputs["selected"], selected_final)
    write_jsonl(outputs["gaps"], gaps_final)
    manifest = {
        "schema_version": "1.0",
        "run_type": "post_assembly_grounding_override",
        "created_at": replacement["final_override"]["created_at"],
        "target_id": args.target_id,
        "candidate_id": args.candidate_id,
        "reason": args.reason,
        "counts": {
            "admitted": len(admitted_final),
            "selected": len(selected_final),
            "gaps": len(gaps_final),
        },
        "inputs": {
            "admitted": {"path": str(admitted_path), "sha256": sha256_file(admitted_path)},
            "selected": {"path": str(selected_path), "sha256": sha256_file(selected_path)},
            "gaps": {"path": str(gaps_path), "sha256": sha256_file(gaps_path)},
            "candidate_pool": {"path": str(pool_path), "sha256": sha256_file(pool_path)},
        },
        "outputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in outputs.items()
        },
    }
    write_json(output_dir / "override_manifest.json", manifest)
    print(
        json.dumps(
            {
                "admitted": len(admitted_final),
                "selected": len(selected_final),
                "target_id": args.target_id,
                "candidate_id": args.candidate_id,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
