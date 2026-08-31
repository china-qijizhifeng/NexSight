#!/usr/bin/env python3
"""Prepare rejected temporal-boundary candidates for dense local re-extraction."""

from __future__ import annotations

import argparse
import json
import os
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


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    durations = {
        str(row["video_id"]): float(row["probe"]["duration_sec"])
        for row in iter_jsonl(args.selection)
    }
    output: list[dict[str, Any]] = []
    for row in iter_jsonl(args.input):
        if (row.get("verification") or {}).get("status") == "model_verified":
            continue
        answer = row.get("answer") or {}
        if answer.get("kind") != "timestamp":
            continue
        try:
            center = float(answer["value"])
            tolerance = float(answer.get("tolerance") or 0)
        except (TypeError, ValueError):
            continue
        duration = durations[str(row["video_id"])]
        half_span = max(8.0, min(30.0, tolerance + 3.0))
        start = max(0.0, center - half_span)
        end = min(duration, center + half_span)
        output.append(
            {
                **row,
                "evidence": [
                    {
                        "start_sec": round(start, 3),
                        "end_sec": round(end, 3),
                        "description": (
                            "Dense local scan around the draft transition boundary; "
                            "locate the last source frame and first target frame."
                        ),
                    }
                ],
                "provenance": {
                    **(row.get("provenance") or {}),
                    "temporal_refinement": {
                        "version": "dense-local-boundary-v1",
                        "draft_center_sec": center,
                        "draft_tolerance_sec": tolerance,
                        "half_span_sec": half_span,
                    },
                },
            }
        )
    atomic_write_jsonl(args.output, output)
    print(json.dumps({"prepared": len(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
