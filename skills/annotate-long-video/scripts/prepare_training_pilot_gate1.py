#!/usr/bin/env python3
"""Freeze a domain-balanced, benchmark-disjoint training-pilot selection.

This is a Gate-1-only orchestrator. It performs no network model calls. It
discovers prior benchmark/training selections, excludes every selected video,
builds fresh per-domain source pools, delegates deterministic media probing and
fingerprinting to ``select_videomme_long.py``, and assembles one frozen global
selection plus an audit manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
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


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def run_checked(command: list[str]) -> None:
    subprocess.run(command, check=True)


def discover_prior_selections(annotations_root: Path, run_root: Path) -> list[Path]:
    paths = set(annotations_root.glob("**/selection.jsonl"))
    paths.update(annotations_root.glob("**/selection_final.jsonl"))
    return sorted(
        path.resolve()
        for path in paths
        if path.is_file() and not path.resolve().is_relative_to(run_root)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--annotations-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--quota", type=Path, required=True)
    parser.add_argument("--domain", action="append", required=True)
    parser.add_argument("--videos-per-domain", type=int, required=True)
    parser.add_argument("--seed", required=True)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    source_pool_script = script_dir / "prepare_v2_source_pool.py"
    selector_script = script_dir / "select_videomme_long.py"
    input_path = args.input.resolve()
    annotations_root = args.annotations_root.resolve()
    run_root = args.run_root.resolve()
    config_path = args.config.resolve()
    quota_path = args.quota.resolve()
    complete_marker = run_root / "GATE1_COMPLETE"
    if complete_marker.exists() or (run_root / "gate1_manifest.json").exists():
        raise FileExistsError(f"Gate 1 is already frozen: {run_root}")
    if args.videos_per_domain <= 0:
        raise ValueError("--videos-per-domain must be positive")

    domains = list(dict.fromkeys(args.domain))
    if len(domains) != len(args.domain):
        raise ValueError("Duplicate --domain values are not allowed")
    run_root.mkdir(parents=True, exist_ok=True)

    exclude_paths = discover_prior_selections(annotations_root, run_root)
    if not exclude_paths:
        raise ValueError("No prior selections were discovered; refusing an unsafe run")
    excluded_ids: set[str] = set()
    exclusion_records = []
    for path in exclude_paths:
        ids = {str(row["video_id"]) for row in iter_jsonl(path)}
        excluded_ids.update(ids)
        exclusion_records.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "video_count": len(ids),
            }
        )

    source_pool_dir = run_root / "source_pool"
    source_command = [
        sys.executable,
        str(source_pool_script),
        "--input",
        str(input_path),
        "--output-dir",
        str(source_pool_dir),
    ]
    for path in exclude_paths:
        source_command.extend(["--exclude-selection", str(path)])
    for domain in domains:
        source_command.extend(["--domain", domain])
    run_checked(source_command)

    selection_inputs = []
    for domain in domains:
        domain_slug = slug(domain)
        source_path = source_pool_dir / f"{domain_slug}.jsonl"
        domain_run = run_root / "domains" / domain_slug
        run_checked(
            [
                sys.executable,
                str(selector_script),
                "--input",
                str(source_path),
                "--output-dir",
                str(domain_run),
                "--count",
                str(args.videos_per_domain),
                "--seed",
                f"{args.seed}:{domain_slug}",
            ]
        )
        selection_inputs.append(domain_run / "selection.jsonl")

    combined = []
    seen: set[str] = set()
    for selection_path in selection_inputs:
        for row in iter_jsonl(selection_path):
            video_id = str(row["video_id"])
            if video_id in seen:
                raise ValueError(f"Duplicate selected video: {video_id}")
            if video_id in excluded_ids:
                raise ValueError(f"Selected video overlaps a prior selection: {video_id}")
            video_path = Path(str(row["video_path"]))
            if not video_path.is_file():
                raise FileNotFoundError(video_path)
            digest = str(row.get("video_sha256") or "")
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Missing video SHA-256 for {video_id}")
            item = dict(row)
            item["domain_selection_index"] = item.pop("selection_index")
            item["domain_selection_path"] = str(selection_path.resolve())
            combined.append(item)
            seen.add(video_id)

    combined.sort(
        key=lambda row: (
            domains.index(str(row["domain"])),
            str(row.get("sub_category") or ""),
            str(row.get("stable_rank") or ""),
        )
    )
    for index, row in enumerate(combined, 1):
        row["selection_index"] = index

    expected_total = len(domains) * args.videos_per_domain
    if len(combined) != expected_total:
        raise ValueError(f"Expected {expected_total} videos, found {len(combined)}")
    domain_counts = Counter(str(row["domain"]) for row in combined)
    expected_counts = {domain: args.videos_per_domain for domain in domains}
    if dict(domain_counts) != expected_counts:
        raise ValueError(f"Domain counts mismatch: {dict(domain_counts)}")

    selection_path = run_root / "selection.jsonl"
    atomic_write_jsonl(selection_path, combined)
    subcategories: dict[str, Counter[str]] = defaultdict(Counter)
    total_duration_sec = 0.0
    for row in combined:
        subcategories[str(row["domain"])][str(row.get("sub_category") or "")] += 1
        total_duration_sec += float((row.get("probe") or {}).get("duration_sec") or 0.0)

    manifest = {
        "schema_version": "1.0",
        "run_type": "sft_rl_training_pilot_gate1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "network_model_calls": 0,
        "run_root": str(run_root),
        "input": str(input_path),
        "input_sha256": sha256_file(input_path),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "quota": str(quota_path),
        "quota_sha256": sha256_file(quota_path),
        "seed": args.seed,
        "domains": domains,
        "videos_per_domain": args.videos_per_domain,
        "selected_videos": len(combined),
        "domain_counts": dict(domain_counts),
        "subcategory_counts": {
            domain: dict(sorted(counts.items()))
            for domain, counts in sorted(subcategories.items())
        },
        "total_duration_sec": round(total_duration_sec, 3),
        "selection": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "source_pool_manifest": str(source_pool_dir / "source_pool_manifest.json"),
        "source_pool_manifest_sha256": sha256_file(
            source_pool_dir / "source_pool_manifest.json"
        ),
        "prior_selection_files": exclusion_records,
        "excluded_unique_video_ids": len(excluded_ids),
        "overlap_with_prior_selections": 0,
        "domain_selection_files": [
            {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "run_manifest": str((path.parent / "selection_run.json").resolve()),
                "run_manifest_sha256": sha256_file(path.parent / "selection_run.json"),
            }
            for path in selection_inputs
        ],
    }
    atomic_write_json(run_root / "gate1_manifest.json", manifest)
    complete_marker.write_text("gate1 frozen; no network model calls\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "selected_videos": len(combined),
                "domain_counts": dict(domain_counts),
                "overlap": 0,
                "network_model_calls": 0,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
