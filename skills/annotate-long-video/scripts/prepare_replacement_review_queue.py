#!/usr/bin/env python3
"""Merge structurally valid replacement candidates into an SDK review queue."""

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
            if line.strip():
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
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--domain-output-dir", type=Path)
    args = parser.parse_args()

    evidence_root = args.evidence_root.resolve()
    domains = sorted(
        path.name
        for path in evidence_root.iterdir()
        if path.is_dir()
        and (path / "candidates_with_evidence.jsonl").is_file()
        and (path / "candidate_validation.json").is_file()
    )
    if not domains:
        raise ValueError(f"No validated domain directories under {evidence_root}")

    queue: list[dict[str, Any]] = []
    valid_by_domain: dict[str, list[dict[str, Any]]] = {}
    rejected: list[dict[str, Any]] = []
    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    for domain in domains:
        candidate_path = evidence_root / domain / "candidates_with_evidence.jsonl"
        report_path = evidence_root / domain / "candidate_validation.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        invalid_by_id = {
            str(item["item_id"]): [
                issue
                for issue in item.get("issues", [])
                if issue.get("level") == "error"
            ]
            for item in report.get("items", [])
            if any(issue.get("level") == "error" for issue in item.get("issues", []))
        }
        for row in iter_jsonl(candidate_path):
            candidate_id = str(row["candidate_id"])
            if candidate_id in seen:
                raise ValueError(f"Duplicate candidate_id: {candidate_id}")
            seen.add(candidate_id)
            if candidate_id in invalid_by_id:
                rejected.append(
                    {
                        "candidate_id": candidate_id,
                        "content_domain": domain,
                        "issues": invalid_by_id[candidate_id],
                    }
                )
                continue
            prepared = {**row, "annotation_id": candidate_id}
            queue.append(prepared)
            valid_by_domain.setdefault(domain, []).append(prepared)
        sources.append(
            {
                "domain": domain,
                "candidates": str(candidate_path),
                "candidates_sha256": sha256_file(candidate_path),
                "validation": str(report_path),
                "validation_sha256": sha256_file(report_path),
            }
        )

    queue.sort(key=lambda row: str(row["annotation_id"]))
    write_jsonl(args.output.resolve(), queue)
    domain_outputs = {}
    if args.domain_output_dir:
        domain_output_dir = args.domain_output_dir.resolve()
        for domain, rows in sorted(valid_by_domain.items()):
            rows.sort(key=lambda row: str(row["annotation_id"]))
            path = domain_output_dir / f"{domain}.jsonl"
            write_jsonl(path, rows)
            domain_outputs[domain] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "count": len(rows),
            }
    manifest = {
        "schema_version": "1.0",
        "run_type": "prepare_replacement_review_queue",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "valid_candidates": len(queue),
        "structural_rejections": len(rejected),
        "domain_counts": dict(Counter(row["content_domain"] for row in queue)),
        "capability_counts": dict(Counter(row["primary_capability"] for row in queue)),
        "structural_rejection_items": rejected,
        "domain_outputs": domain_outputs,
        "output": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output.resolve()),
    }
    args.manifest.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.manifest.resolve().write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"valid": len(queue), "rejected": len(rejected)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
