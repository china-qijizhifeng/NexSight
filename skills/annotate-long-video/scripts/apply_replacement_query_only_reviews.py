#!/usr/bin/env python3
"""Split Query-only PASS replacement candidates into per-domain blind-review inputs."""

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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    queue_path = args.queue.resolve()
    reviews_path = args.reviews.resolve()
    output_dir = args.output_dir.resolve()
    rows = list(iter_jsonl(queue_path))
    reviews = {str(row["annotation_id"]): row for row in iter_jsonl(reviews_path)}
    expected = {str(row["annotation_id"]) for row in rows}
    if set(reviews) != expected:
        missing = sorted(expected - set(reviews))
        extra = sorted(set(reviews) - expected)
        raise ValueError(f"Review coverage mismatch: missing={missing[:5]}, extra={extra[:5]}")

    by_domain: dict[str, list[dict[str, Any]]] = {}
    rejected: list[dict[str, Any]] = []
    for row in rows:
        annotation_id = str(row["annotation_id"])
        review = reviews[annotation_id]
        candidate = {key: value for key, value in row.items() if key != "annotation_id"}
        candidate["query_only_review"] = review
        if review["verdict"] == "PASS":
            by_domain.setdefault(str(row["content_domain"]), []).append(candidate)
        else:
            rejected.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "content_domain": candidate["content_domain"],
                    "primary_capability": candidate["primary_capability"],
                    "review": review,
                }
            )

    outputs: dict[str, dict[str, Any]] = {}
    for domain, candidates in sorted(by_domain.items()):
        path = output_dir / "domains" / f"{domain}.jsonl"
        candidates.sort(key=lambda row: str(row["candidate_id"]))
        write_jsonl(path, candidates)
        outputs[domain] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "count": len(candidates),
        }
    rejected_path = output_dir / "query_only_rejected.jsonl"
    write_jsonl(rejected_path, rejected)
    manifest = {
        "schema_version": "1.0",
        "run_type": "apply_replacement_query_only_reviews",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "queue": {"path": str(queue_path), "sha256": sha256_file(queue_path)},
        "reviews": {"path": str(reviews_path), "sha256": sha256_file(reviews_path)},
        "requested": len(rows),
        "pass": sum(value["count"] for value in outputs.values()),
        "reject": len(rejected),
        "domain_outputs": outputs,
        "pass_capability_counts": dict(
            Counter(
                row["primary_capability"]
                for candidates in by_domain.values()
                for row in candidates
            )
        ),
        "rejected_path": str(rejected_path),
        "rejected_sha256": sha256_file(rejected_path),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"pass": manifest["pass"], "reject": manifest["reject"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
