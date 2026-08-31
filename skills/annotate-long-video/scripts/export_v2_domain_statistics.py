#!/usr/bin/env python3
"""Export plot-ready domain statistics for a frozen benchmark bundle."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


DOMAIN_ORDER = (
    "Artistic Performance",
    "Film & Television",
    "Knowledge",
    "Life Record",
    "Sports Competition",
)
CAPABILITY_ORDER = (
    "unlocalized_fact_retrieval",
    "event_order",
    "cross_window_count",
    "identity_tracking",
    "state_attribute_change",
    "temporal_boundary",
)
COMPLEXITY_ORDER = ("core", "challenging", "stress")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def evidence_span(row: dict[str, Any]) -> float:
    centers = []
    for item in row.get("evidence") or []:
        start = float(item.get("claimed_start_sec", item.get("start_sec", 0)))
        end = float(item.get("claimed_end_sec", item.get("end_sec", start)))
        centers.append((start + end) / 2)
    return max(centers) - min(centers) if len(centers) >= 2 else 0.0


def is_legacy(row: dict[str, Any]) -> bool:
    return bool(((row.get("provenance") or {}).get("assembly") or {}).get("legacy"))


def summary_row(domain: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    spans = [evidence_span(row) for row in rows]
    confidence_values = [
        float(row["confidence"])
        for row in rows
        if isinstance(row.get("confidence"), (int, float))
    ]
    evidence_count = sum(len(row.get("evidence") or []) for row in rows)
    legacy = sum(is_legacy(row) for row in rows)
    return {
        "domain": domain,
        "questions": len(rows),
        "question_share_pct": round(100 * len(rows) / 270, 2),
        "unique_videos": len({str(row["video_id"]) for row in rows}),
        "new_questions": len(rows) - legacy,
        "legacy_questions": legacy,
        "evidence_artifacts": evidence_count,
        "avg_evidence_per_question": round(evidence_count / len(rows), 3),
        "mean_evidence_span_sec": round(statistics.fmean(spans), 3),
        "median_evidence_span_sec": round(statistics.median(spans), 3),
        "mean_confidence": round(statistics.fmean(confidence_values), 4),
        "confidence_observations": len(confidence_values),
    }


def grouped_row(
    domain: str,
    capability: str,
    complexity: str | None,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    evidence_count = sum(len(row.get("evidence") or []) for row in rows)
    legacy = sum(is_legacy(row) for row in rows)
    result = {
        "domain": domain,
        "capability": capability,
        "questions": len(rows),
        "unique_videos": len({str(row["video_id"]) for row in rows}),
        "new_questions": len(rows) - legacy,
        "legacy_questions": legacy,
        "evidence_artifacts": evidence_count,
        "avg_evidence_per_question": round(evidence_count / len(rows), 3),
        "mean_evidence_span_sec": round(
            statistics.fmean(evidence_span(row) for row in rows), 3
        ),
    }
    if complexity is not None:
        result = {"domain": domain, "capability": capability, "complexity": complexity, **{k: v for k, v in result.items() if k not in {"domain", "capability"}}}
    return result


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> list[str]:
    return [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
        *("| " + " | ".join(str(row[field]) for field in fields) + " |" for row in rows),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    bundle = args.bundle_dir.resolve()
    output = args.output_dir.resolve()
    annotations = list(iter_jsonl(bundle / "accepted_annotations.jsonl"))
    selections = {
        str(row["video_id"]): row
        for row in iter_jsonl(bundle / "selection_final.jsonl")
    }
    if len(annotations) != 270:
        raise ValueError(f"Expected frozen 270-item bundle, found {len(annotations)}")

    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in annotations:
        by_domain[row["content_domain"]].append(row)
    domain_rows = [summary_row(domain, by_domain[domain]) for domain in DOMAIN_ORDER]
    domain_fields = list(domain_rows[0])

    capability_rows = []
    complexity_rows = []
    for domain in DOMAIN_ORDER:
        for capability in CAPABILITY_ORDER:
            cell = [
                row
                for row in by_domain[domain]
                if row["primary_capability"] == capability
            ]
            capability_rows.append(grouped_row(domain, capability, None, cell))
            for complexity in COMPLEXITY_ORDER:
                subset = [row for row in cell if row["complexity_band"] == complexity]
                complexity_rows.append(
                    grouped_row(domain, capability, complexity, subset)
                )

    answer_rows = []
    answer_kinds = sorted({row["answer"]["kind"] for row in annotations})
    for domain in DOMAIN_ORDER:
        counts = Counter(row["answer"]["kind"] for row in by_domain[domain])
        for kind in answer_kinds:
            answer_rows.append(
                {"domain": domain, "answer_kind": kind, "questions": counts[kind]}
            )

    subcategory_rows = []
    questions_per_video = Counter(str(row["video_id"]) for row in annotations)
    subcategory_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for video_id, selection in selections.items():
        subcategory_groups[
            (str(selection["domain"]), str(selection.get("sub_category") or "Unknown"))
        ].append(video_id)
    for (domain, subcategory), video_ids in sorted(subcategory_groups.items()):
        subcategory_rows.append(
            {
                "domain": domain,
                "sub_category": subcategory,
                "unique_videos": len(video_ids),
                "questions": sum(questions_per_video[video_id] for video_id in video_ids),
            }
        )

    write_csv(output / "domain_summary.csv", domain_rows, domain_fields)
    write_csv(
        output / "domain_capability.csv",
        capability_rows,
        list(capability_rows[0]),
    )
    write_csv(
        output / "domain_capability_complexity.csv",
        complexity_rows,
        list(complexity_rows[0]),
    )
    write_csv(output / "domain_answer_kind.csv", answer_rows, list(answer_rows[0]))
    write_csv(
        output / "domain_subcategory.csv",
        subcategory_rows,
        list(subcategory_rows[0]),
    )

    report = {
        "benchmark": "videomme_long_finegrained_v2_core270",
        "questions": len(annotations),
        "domains": domain_rows,
        "plot_tables": {
            "domain_summary": "domain_summary.csv",
            "domain_capability": "domain_capability.csv",
            "domain_capability_complexity": "domain_capability_complexity.csv",
            "domain_answer_kind": "domain_answer_kind.csv",
            "domain_subcategory": "domain_subcategory.csv",
        },
    }
    (output / "domain_statistics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    display_fields = [
        "domain",
        "questions",
        "unique_videos",
        "new_questions",
        "legacy_questions",
        "evidence_artifacts",
        "avg_evidence_per_question",
        "median_evidence_span_sec",
    ]
    lines = [
        "# V2-Core-270 Domain 统计表",
        "",
        *markdown_table(domain_rows, display_fields),
        "",
        "## 绘图数据",
        "",
        "- `domain_summary.csv`: domain 总览",
        "- `domain_capability.csv`: 5 × 6 domain-capability 长表",
        "- `domain_capability_complexity.csv`: 5 × 6 × 3 长表",
        "- `domain_answer_kind.csv`: 答案类型分布",
        "- `domain_subcategory.csv`: 子类别与视频覆盖",
        "",
    ]
    (output / "DOMAIN_STATISTICS_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"domains": len(domain_rows), "tables": 5, "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
