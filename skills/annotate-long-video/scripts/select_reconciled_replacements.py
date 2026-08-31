#!/usr/bin/env python3
"""Select verified replacement candidates under benchmark cell and video constraints."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


Cell = tuple[str, str]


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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def quality(row: dict[str, Any]) -> tuple[int, int, str]:
    verification = row.get("verification") or {}
    direct = 0 if verification.get("answer_reconciliation") else 1
    confidence = {"high": 3, "medium": 2, "low": 1}.get(
        str(row.get("confidence") or "").lower(), 0
    )
    return direct, confidence, str(row["candidate_id"])


def add_edge(graph: dict[str, dict[str, int]], left: str, right: str, capacity: int) -> None:
    graph[left][right] = capacity
    graph[right].setdefault(left, 0)


def max_flow(
    cell_caps: dict[Cell, int],
    video_caps: dict[str, int],
    available_pairs: set[tuple[Cell, str]],
) -> set[tuple[Cell, str]]:
    source, sink = "source", "sink"
    graph: dict[str, dict[str, int]] = defaultdict(dict)
    cell_nodes = {cell: f"cell::{cell[0]}::{cell[1]}" for cell in cell_caps}
    video_nodes = {video: f"video::{video}" for video in video_caps}
    for cell, capacity in cell_caps.items():
        add_edge(graph, source, cell_nodes[cell], capacity)
    for cell, video in sorted(available_pairs):
        if cell in cell_nodes and video_caps.get(video, 0) > 0:
            add_edge(graph, cell_nodes[cell], video_nodes[video], 1)
    for video, capacity in video_caps.items():
        if capacity > 0:
            add_edge(graph, video_nodes[video], sink, capacity)

    while True:
        parent: dict[str, str | None] = {source: None}
        queue = deque([source])
        while queue and sink not in parent:
            node = queue.popleft()
            for neighbor in sorted(graph[node]):
                if graph[node][neighbor] > 0 and neighbor not in parent:
                    parent[neighbor] = node
                    queue.append(neighbor)
        if sink not in parent:
            break
        node = sink
        while parent[node] is not None:
            previous = parent[node]
            graph[previous][node] -= 1
            graph[node][previous] += 1
            node = previous

    selected: set[tuple[Cell, str]] = set()
    for cell, video in available_pairs:
        cell_node = cell_nodes.get(cell)
        video_node = video_nodes.get(video)
        if cell_node and video_node and graph[video_node].get(cell_node, 0) == 1:
            selected.add((cell, video))
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admitted", type=Path, required=True)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-per-video", type=int, default=3)
    args = parser.parse_args()

    admitted_path = args.admitted.resolve()
    gaps_path = args.gaps.resolve()
    candidate_paths = [path.resolve() for path in args.candidates]
    output_dir = args.output_dir.resolve()
    admitted = list(iter_jsonl(admitted_path))
    gaps = list(iter_jsonl(gaps_path))
    candidates = [row for path in candidate_paths for row in iter_jsonl(path)]
    verified = [
        row
        for row in candidates
        if (row.get("verification") or {}).get("status") == "model_verified"
    ]

    gap_rows: dict[Cell, list[dict[str, Any]]] = defaultdict(list)
    for row in gaps:
        gap_rows[(str(row["content_domain"]), str(row["primary_capability"]))].append(row)
    for rows in gap_rows.values():
        rows.sort(key=lambda row: str(row["annotation_id"]))
    cell_caps = {cell: len(rows) for cell, rows in gap_rows.items()}

    existing_counts = Counter(str(row["video_id"]) for row in admitted)
    existing_capabilities = {
        (str(row["video_id"]), str(row["primary_capability"])) for row in admitted
    }
    video_ids = {str(row["video_id"]) for row in verified} | set(existing_counts)
    video_caps = {
        video_id: max(0, args.max_per_video - existing_counts[video_id])
        for video_id in video_ids
    }

    candidates_by_pair: dict[tuple[Cell, str], list[dict[str, Any]]] = defaultdict(list)
    for row in verified:
        cell = (str(row["content_domain"]), str(row["primary_capability"]))
        video_id = str(row["video_id"])
        if cell not in cell_caps:
            continue
        if (video_id, cell[1]) in existing_capabilities:
            continue
        candidates_by_pair[(cell, video_id)].append(row)
    for rows in candidates_by_pair.values():
        rows.sort(key=quality, reverse=True)

    selected_pairs = max_flow(cell_caps, video_caps, set(candidates_by_pair))
    selected_candidates = [candidates_by_pair[pair][0] for pair in selected_pairs]
    selected_by_cell: dict[Cell, list[dict[str, Any]]] = defaultdict(list)
    for row in selected_candidates:
        selected_by_cell[(row["content_domain"], row["primary_capability"])].append(row)
    for rows in selected_by_cell.values():
        rows.sort(key=quality, reverse=True)

    mapped: list[dict[str, Any]] = []
    remaining_gaps: list[dict[str, Any]] = []
    for cell in sorted(gap_rows):
        replacements = selected_by_cell[cell]
        targets = gap_rows[cell]
        for candidate, target in zip(replacements, targets):
            mapped.append(
                {
                    **candidate,
                    "replacement_target": {
                        "annotation_id": target["annotation_id"],
                        "content_domain": target["content_domain"],
                        "primary_capability": target["primary_capability"],
                        "original_video_id": target["video_id"],
                    },
                }
            )
        remaining_gaps.extend(targets[len(replacements) :])

    selected_ids = {str(row["candidate_id"]) for row in selected_candidates}
    surplus = [row for row in verified if str(row["candidate_id"]) not in selected_ids]
    mapped.sort(key=lambda row: str(row["replacement_target"]["annotation_id"]))
    remaining_gaps.sort(key=lambda row: str(row["annotation_id"]))
    surplus.sort(key=lambda row: str(row["candidate_id"]))
    write_jsonl(output_dir / "selected_replacements.jsonl", mapped)
    write_jsonl(output_dir / "remaining_gaps.jsonl", remaining_gaps)
    write_jsonl(output_dir / "surplus_verified_candidates.jsonl", surplus)

    selected_video_counts = existing_counts.copy()
    for row in selected_candidates:
        selected_video_counts[str(row["video_id"])] += 1
    selected_video_caps = Counter(
        (str(row["video_id"]), str(row["primary_capability"]))
        for row in admitted + selected_candidates
    )
    duplicate_video_caps = [
        {"video_id": video, "capability": capability, "count": count}
        for (video, capability), count in selected_video_caps.items()
        if count > 1
    ]
    if max(selected_video_counts.values(), default=0) > args.max_per_video:
        raise ValueError("Selected rows exceed max-per-video constraint")
    if duplicate_video_caps:
        raise ValueError(f"Duplicate video capabilities: {duplicate_video_caps}")

    manifest = {
        "schema_version": "1.0",
        "run_type": "select_reconciled_replacements",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "max_per_video": args.max_per_video,
        "admitted": len(admitted),
        "requested_gaps": len(gaps),
        "verified_candidates": len(verified),
        "selected_replacements": len(mapped),
        "remaining_gaps": len(remaining_gaps),
        "surplus_verified_candidates": len(surplus),
        "maximum_items_per_video_after_selection": max(
            selected_video_counts.values(), default=0
        ),
        "remaining_by_domain": dict(
            Counter(row["content_domain"] for row in remaining_gaps)
        ),
        "remaining_by_capability": dict(
            Counter(row["primary_capability"] for row in remaining_gaps)
        ),
        "remaining_by_cell": [
            {
                "content_domain": domain,
                "primary_capability": capability,
                "count": count,
            }
            for (domain, capability), count in sorted(
                Counter(
                    (row["content_domain"], row["primary_capability"])
                    for row in remaining_gaps
                ).items()
            )
        ],
        "inputs": {
            "admitted": {"path": str(admitted_path), "sha256": sha256_file(admitted_path)},
            "gaps": {"path": str(gaps_path), "sha256": sha256_file(gaps_path)},
            "candidates": [
                {"path": str(path), "sha256": sha256_file(path)} for path in candidate_paths
            ],
        },
    }
    write_json(output_dir / "selection_manifest.json", manifest)
    print(
        json.dumps(
            {
                "selected": len(mapped),
                "remaining": len(remaining_gaps),
                "surplus": len(surplus),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
