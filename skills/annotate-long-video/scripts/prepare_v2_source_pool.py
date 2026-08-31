#!/usr/bin/env python3
"""Prepare per-domain long-video source pools excluding frozen benchmark videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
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


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--exclude-selection", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--domain", action="append", required=True)
    args = parser.parse_args()

    excluded: set[str] = set()
    for path in args.exclude_selection:
        excluded.update(str(row["video_id"]) for row in iter_jsonl(path))
    requested = set(args.domain)
    grouped: dict[str, list[dict[str, Any]]] = {domain: [] for domain in requested}
    video_ids: dict[str, set[str]] = {domain: set() for domain in requested}
    for row in iter_jsonl(args.input):
        metadata = row.get("metadata") or {}
        domain = str(metadata.get("domain") or "")
        video_id = str(metadata.get("video_id") or "")
        if metadata.get("duration") != "long" or domain not in requested or video_id in excluded:
            continue
        grouped[domain].append(row)
        video_ids[domain].add(video_id)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for domain in sorted(requested):
        path = args.output_dir / f"{slug(domain)}.jsonl"
        path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                for row in grouped[domain]
            ),
            encoding="utf-8",
        )
        outputs.append(
            {
                "domain": domain,
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "records": len(grouped[domain]),
                "videos": len(video_ids[domain]),
            }
        )
    manifest = {
        "schema_version": "1.0",
        "input": str(args.input.resolve()),
        "input_sha256": sha256_file(args.input),
        "excluded_video_count": len(excluded),
        "domains": outputs,
    }
    (args.output_dir / "source_pool_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({row["domain"]: row["videos"] for row in outputs}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
