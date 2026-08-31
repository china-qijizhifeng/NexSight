#!/usr/bin/env python3
"""Deterministically compact sheet observations before candidate aggregation."""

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


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def truncate(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def compact_observations(value: dict[str, Any]) -> dict[str, Any]:
    observations = []
    for item in (value.get("observations") or [])[:4]:
        if not isinstance(item, dict):
            continue
        attributes = [
            truncate(attribute, 160)
            for attribute in (item.get("entities_and_attributes") or [])[:2]
        ]
        visible_text = [
            truncate(text, 100) for text in (item.get("visible_text") or [])[:3]
        ]
        observations.append(
            {
                "timestamp_sec": item.get("timestamp_sec"),
                "visible_event": truncate(item.get("visible_event"), 260),
                "stable_attributes": attributes,
                "visible_text": visible_text,
                "confidence": item.get("confidence"),
            }
        )
    limitations = [
        truncate(item, 180) for item in (value.get("limitations") or [])[:2]
    ]
    return {"observations": observations, "limitations": limitations}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    source_path = args.input.resolve()
    output_path = args.output.resolve()
    records = list(iter_jsonl(source_path))
    compacted = []
    for record in records:
        if record.get("status") != "ok":
            raise ValueError(
                f"Cannot compact failed summary {record.get('video_id')}/"
                f"{record.get('sheet_index')}"
            )
        compacted.append(
            {
                "schema_version": "1.0-compact",
                "status": "ok",
                "run_id": record.get("run_id"),
                "video_id": record.get("video_id"),
                "sheet_index": record.get("sheet_index"),
                "image_path": record.get("image_path"),
                "image_sha256": record.get("image_sha256"),
                "timestamps_sec": record.get("timestamps_sec"),
                "prompt_sha256": record.get("prompt_sha256"),
                "request_sha256": record.get("request_sha256"),
                "model": record.get("model"),
                "reasoning_effort": record.get("reasoning_effort"),
                "observations": compact_observations(record.get("observations") or {}),
            }
        )
    compacted.sort(key=lambda x: (str(x["video_id"]), int(x["sheet_index"])))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for record in compacted:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temp, output_path)
    manifest = {
        "schema_version": "1.0",
        "run_type": "deterministic_summary_compaction",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source_path),
        "source_sha256": sha256_file(source_path),
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "script_sha256": sha256_file(Path(__file__)),
        "record_count": len(compacted),
        "policy": {
            "observations_per_sheet": 4,
            "stable_attributes_per_observation": 2,
            "visible_text_items_per_observation": 3,
            "limitations_per_sheet": 2,
            "character_limits": {
                "visible_event": 260,
                "stable_attribute": 160,
                "visible_text": 100,
                "limitation": 180
            }
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"records": len(compacted), "sha256": manifest["output_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
