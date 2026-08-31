#!/usr/bin/env python3
"""Export a reproducible query-review sample with evidence links."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DOMAINS = (
    "Artistic Performance",
    "Film & Television",
    "Knowledge",
    "Life Record",
    "Sports Competition",
)
CAPABILITIES = (
    "unlocalized_fact_retrieval",
    "event_order",
    "cross_window_count",
    "identity_tracking",
    "state_attribute_change",
    "temporal_boundary",
)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def format_time(seconds: Any) -> str:
    value = max(0.0, float(seconds))
    hours, remainder = divmod(int(value), 3600)
    minutes, whole_seconds = divmod(remainder, 60)
    milliseconds = int(round((value - int(value)) * 1000))
    if milliseconds == 1000:
        whole_seconds += 1
        milliseconds = 0
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="v2-query-review-30-v1")
    args = parser.parse_args()

    bundle = args.bundle_dir.resolve()
    output = args.output.resolve()
    rows = list(iter_jsonl(bundle / "accepted_annotations.jsonl"))
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[(row["content_domain"], row["primary_capability"])].append(row)

    rng = random.Random(args.seed)
    selected = []
    for domain in DOMAINS:
        for capability in CAPABILITIES:
            candidates = sorted(cells[(domain, capability)], key=lambda row: row["annotation_id"])
            if len(candidates) != 9:
                raise ValueError(f"Expected 9 rows for {domain}/{capability}, found {len(candidates)}")
            selected.append(rng.choice(candidates))

    lines = [
        "# V2-Core-270 Query Review Sample 30",
        "",
        f"- Sampling: one item per domain × capability cell",
        f"- Seed: `{args.seed}`",
        "- Answers are intentionally omitted for unbiased query-style review.",
        "- Evidence links point to the frozen `final_bundle_270` artifacts.",
        "",
    ]
    for index, row in enumerate(selected, 1):
        assembly = ((row.get("provenance") or {}).get("assembly") or {})
        lines.extend(
            [
                f"## {index}. {row['annotation_id']}",
                "",
                f"- Domain: `{row['content_domain']}`",
                f"- Capability: `{row['primary_capability']}`",
                f"- Complexity: `{row['complexity_band']}`",
                f"- Source: `{'legacy' if assembly.get('legacy') else 'new'}`",
                "",
                "**Query**",
                "",
                str(row["question"]),
                "",
                "**Evidence**",
                "",
            ]
        )
        for evidence_index, evidence in enumerate(row.get("evidence") or [], 1):
            start = evidence.get("claimed_start_sec", evidence.get("start_sec"))
            end = evidence.get("claimed_end_sec", evidence.get("end_sec"))
            artifact = bundle / str(evidence["artifact_path"])
            if not artifact.is_file():
                raise FileNotFoundError(artifact)
            relative = Path("..") / artifact.relative_to(bundle)
            lines.append(
                f"{evidence_index}. [{format_time(start)}–{format_time(end)}] "
                f"[{evidence['artifact_path']}]({relative.as_posix()})"
            )
        lines.append("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"samples": len(selected), "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
