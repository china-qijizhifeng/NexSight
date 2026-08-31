#!/usr/bin/env python3
"""Audit annotations against a domain-by-capability quota matrix."""

from __future__ import annotations

import argparse
import json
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


def add_issue(
    issues: list[dict[str, Any]], code: str, message: str, **details: Any
) -> None:
    issues.append({"code": code, "message": message, **details})


def evidence_hashes(record: dict[str, Any]) -> set[str]:
    return {
        str(item.get("artifact_sha256"))
        for item in record.get("evidence", [])
        if isinstance(item, dict) and item.get("artifact_sha256")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--quota", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    selection = {str(x["video_id"]): x for x in iter_jsonl(args.selection)}
    records = list(iter_jsonl(args.annotations))
    config = json.loads(args.quota.read_text(encoding="utf-8"))
    domains = config["domains"]
    capabilities = config["capabilities"]
    mapping = config["task_type_to_capability"]
    quota = config["quota"]
    constraints = config.get("constraints", {})

    issues: list[dict[str, Any]] = []
    actual = {domain: Counter() for domain in domains}
    per_video: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    answer_kinds: Counter[str] = Counter()
    used_subcategories: dict[str, set[str]] = defaultdict(set)
    used_video_ids: set[str] = set()

    for record in records:
        video_id = str(record.get("video_id") or "")
        source = selection.get(video_id)
        if source is None:
            add_issue(issues, "unknown_video", f"Video {video_id!r} is absent from selection")
            continue
        domain = source.get("domain")
        task_type = record.get("task_type")
        capability = mapping.get(task_type)
        if domain not in actual:
            add_issue(issues, "unknown_domain", f"Unknown domain {domain!r}", video_id=video_id)
            continue
        if capability not in capabilities:
            add_issue(
                issues,
                "unmapped_capability",
                f"Task type {task_type!r} has no configured capability",
                video_id=video_id,
            )
            continue
        actual[domain][capability] += 1
        per_video[video_id].append((record, capability))
        used_video_ids.add(video_id)
        answer_kinds[str((record.get("answer") or {}).get("kind"))] += 1
        used_subcategories[domain].add(str(source.get("sub_category") or ""))

    cells: list[dict[str, Any]] = []
    for domain in domains:
        if set(quota.get(domain, {})) != set(capabilities):
            add_issue(issues, "invalid_quota_row", f"Quota row for {domain!r} is incomplete")
        for capability in capabilities:
            target = int(quota.get(domain, {}).get(capability, 0))
            observed = actual[domain][capability]
            cells.append(
                {
                    "domain": domain,
                    "capability": capability,
                    "target": target,
                    "actual": observed,
                    "deficit": max(0, target - observed),
                    "excess": max(0, observed - target),
                }
            )

    expected_items = constraints.get("expected_items")
    if expected_items is not None and len(records) != expected_items:
        add_issue(
            issues,
            "item_count",
            f"Expected {expected_items} items, found {len(records)}",
        )
    expected_videos = constraints.get("expected_videos")
    if expected_videos is not None and len(per_video) != expected_videos:
        add_issue(
            issues,
            "video_count",
            f"Expected {expected_videos} videos, found {len(per_video)}",
        )

    max_items = int(constraints.get("max_items_per_video", 0))
    require_distinct = bool(constraints.get("distinct_capabilities_per_video"))
    max_jaccard = float(constraints.get("max_shared_evidence_jaccard", 1.0))
    pair_audits: list[dict[str, Any]] = []
    for video_id, items in sorted(per_video.items()):
        if max_items and len(items) > max_items:
            add_issue(
                issues,
                "items_per_video",
                f"Video {video_id} has {len(items)} items; maximum is {max_items}",
            )
        item_capabilities = [capability for _, capability in items]
        if require_distinct and len(set(item_capabilities)) != len(item_capabilities):
            add_issue(
                issues,
                "duplicate_video_capability",
                f"Video {video_id} repeats a capability",
                capabilities=item_capabilities,
            )
        for left_index, (left, _) in enumerate(items):
            for right, _ in items[left_index + 1 :]:
                left_hashes = evidence_hashes(left)
                right_hashes = evidence_hashes(right)
                union = left_hashes | right_hashes
                jaccard = len(left_hashes & right_hashes) / len(union) if union else 0.0
                pair = {
                    "video_id": video_id,
                    "left_id": left.get("annotation_id") or left.get("candidate_id"),
                    "right_id": right.get("annotation_id") or right.get("candidate_id"),
                    "shared_evidence": len(left_hashes & right_hashes),
                    "evidence_jaccard": round(jaccard, 6),
                }
                pair_audits.append(pair)
                if jaccard > max_jaccard:
                    add_issue(
                        issues,
                        "evidence_reuse",
                        f"Video {video_id} item pair has evidence Jaccard {jaccard:.3f}",
                        **pair,
                    )

    for kind, maximum in constraints.get("max_answer_kind_fraction", {}).items():
        fraction = answer_kinds[kind] / len(records) if records else 0.0
        if fraction > float(maximum):
            add_issue(
                issues,
                "answer_kind_fraction",
                f"Answer kind {kind!r} fraction {fraction:.3f} exceeds {maximum}",
            )

    for domain, minimum in constraints.get("min_subcategories_by_domain", {}).items():
        observed = len(used_subcategories[domain] - {""})
        if observed < int(minimum):
            add_issue(
                issues,
                "subcategory_coverage",
                f"Domain {domain!r} has {observed} subcategories; requires {minimum}",
            )

    required_metadata = constraints.get("required_selection_metadata", [])
    for video_id in sorted(used_video_ids):
        source = selection[video_id]
        for field in required_metadata:
            if not source.get(field):
                add_issue(
                    issues,
                    "missing_selection_metadata",
                    f"Video {video_id} is missing selection metadata {field!r}",
                    video_id=video_id,
                    field=field,
                )

    multilingual_videos = [
        selection[video_id]
        for video_id in used_video_ids
        if selection[video_id].get("domain") == "Multilingual"
    ]
    language_counts = Counter(
        str(source.get("language") or "") for source in multilingual_videos
    )
    language_counts.pop("", None)
    min_languages = constraints.get("multilingual_min_languages")
    if min_languages is not None and len(language_counts) < int(min_languages):
        add_issue(
            issues,
            "multilingual_language_coverage",
            f"Multilingual uses {len(language_counts)} languages; requires {min_languages}",
        )
    max_per_language = constraints.get("multilingual_max_videos_per_language")
    if max_per_language is not None:
        for language, count in sorted(language_counts.items()):
            if count > int(max_per_language):
                add_issue(
                    issues,
                    "multilingual_language_concentration",
                    f"Language {language!r} uses {count} videos; maximum is {max_per_language}",
                )

    report = {
        "schema_version": "1.0",
        "run_type": "quota_matrix_audit",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_id": config.get("benchmark_id"),
        "record_count": len(records),
        "video_count": len(per_video),
        "target_total": sum(cell["target"] for cell in cells),
        "actual_by_domain_capability": cells,
        "total_deficit": sum(cell["deficit"] for cell in cells),
        "total_excess": sum(cell["excess"] for cell in cells),
        "answer_kind_counts": dict(sorted(answer_kinds.items())),
        "multilingual_language_counts": dict(sorted(language_counts.items())),
        "pair_evidence_audits": pair_audits,
        "issues": issues,
        "valid": not issues and all(
            cell["actual"] == cell["target"] for cell in cells
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "records": len(records),
                "videos": len(per_video),
                "deficit": report["total_deficit"],
                "excess": report["total_excess"],
                "issues": len(issues),
                "valid": report["valid"],
            }
        )
    )
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
