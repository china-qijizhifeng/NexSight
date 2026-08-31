#!/usr/bin/env python3
"""Filter candidate records by exact question SHA-256 with an audit manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--exclude-question-sha256", action="append", default=[])
    args = parser.parse_args()

    source_path = args.input.resolve()
    excluded = set(args.exclude_question_sha256)
    invalid_hashes = sorted(x for x in excluded if len(x) != 64)
    if invalid_hashes:
        raise ValueError(f"Invalid SHA-256 values: {invalid_hashes}")
    kept = []
    removed = []
    for record in iter_jsonl(source_path):
        question_hash = sha256_text(str(record.get("question") or ""))
        if question_hash in excluded:
            removed.append(
                {
                    "candidate_id": record.get("candidate_id"),
                    "video_id": record.get("video_id"),
                    "question_sha256": question_hash,
                }
            )
        else:
            kept.append(record)
    output_path = args.output.resolve()
    atomic_write_jsonl(output_path, kept)
    manifest = {
        "schema_version": "1.0",
        "run_type": "candidate_exact_hash_filter",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source_path),
        "source_sha256": sha256_file(source_path),
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "script_sha256": sha256_file(Path(__file__)),
        "excluded_question_sha256": sorted(excluded),
        "input_count": len(kept) + len(removed),
        "output_count": len(kept),
        "removed": removed,
    }
    atomic_write_json(args.manifest.resolve(), manifest)
    print(json.dumps({"kept": len(kept), "removed": len(removed)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
