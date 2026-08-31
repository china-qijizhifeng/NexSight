#!/usr/bin/env python3
"""Audit person-reference burden and known grounding failures in V2 queries."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PERSON_RE = re.compile(
    r"\b(man|men|woman|women|person|people|athlete|player|performer|presenter|"
    r"speaker|historian|participant|adult|humanoid|footballer|crew member|member|"
    r"individual|he|she|his|her)\b",
    re.I,
)
DIMENSIONS = {
    "hair_face": re.compile(
        r"\b(hair|haired|blonde|brunette|bald|beard|bearded|mustache|moustache|"
        r"glasses|eyeglasses|face)\b",
        re.I,
    ),
    "clothing_color": re.compile(
        r"\b(wear|wearing|wore|shirt|top|jacket|suit|dress|jersey|sleeveless|"
        r"clad|costume|blazer|tie|cap|hood|red|blue|black|white|gray|grey|pink|"
        r"green|yellow|orange|purple|burgundy|magenta)\b",
        re.I,
    ),
    "spatial": re.compile(
        r"\b(left|right|beside|behind|front|center|near|side|above|below|across|"
        r"next to|steps)\b",
        re.I,
    ),
    "shot_scene": re.compile(
        r"\b(scene|shot|close-up|camera|stage|sofa|cockpit|interview|doorway|"
        r"group|track|court|studio)\b",
        re.I,
    ),
    "action_object": re.compile(
        r"\b(holding|holds|standing|stands|seated|sitting|raises|raised|facing|"
        r"looking|lying|walking|running|microphone|card|bottle|fork)\b",
        re.I,
    ),
}

# These are evidence-level findings, not heuristic style flags.
DEFINITE_FINDINGS = {
    "vmmv2_film_television_identity_05": (
        "unsupported_name",
        "Answer 'Cyborg' is not shown in the supplied visual evidence; it requires character knowledge.",
    ),
    "vmmv2_knowledge_identity_06": (
        "unsupported_name",
        "Answer 'Paula Scher' has no visible name label in any supplied evidence.",
    ),
    "vmmv2_knowledge_identity_09": (
        "contradicted_name",
        "Answer is 'Antoine Domit', but the visible lower-third reads 'ELIAS AL-KATTAR'.",
    ),
    "vmmv2_life_record_identity_06": (
        "unsupported_name",
        "Answer 'Vicram' has no visible name label in any supplied evidence.",
    ),
    "vmmv2_sports_competition_identity_08": (
        "partially_grounded_name",
        "Evidence visibly supports surname MAYER and FRANCE, but not the full name Kevin Mayer.",
    ),
    "vmmv2_artistic_performance_identity_07": (
        "underspecified_reference",
        "Query asks whether the person appears elsewhere without identifying the comparison appearance.",
    ),
    "vmmv2_sports_competition_identity_02": (
        "circular_reference",
        "The answer only restates that the same gray-shirted curly-haired man appeared earlier.",
    ),
    "vmmv2_sports_competition_identity_06": (
        "underspecified_reference",
        "Query asks whether the person appears elsewhere without identifying the comparison appearance.",
    ),
    "vmmv2_knowledge_identity_01": (
        "capability_mismatch",
        "The target is a labeled scientific region, not a person identity.",
    ),
    "vmmv2_life_record_identity_01": (
        "capability_mismatch",
        "The query asks for a tool beside a planter, not a person identity.",
    ),
    "vmmv2_sports_competition_identity_01": (
        "capability_mismatch",
        "The query matches team labels across graphics, not a person identity.",
    ),
}
FINDING_TRIGGERS = {
    "vmmv2_film_television_identity_05": r"\bCyborg\b",
    "vmmv2_knowledge_identity_06": r"\bPaula Scher\b",
    "vmmv2_knowledge_identity_09": r"\bAntoi?ne Domit\b",
    "vmmv2_life_record_identity_06": r"\bVicram\b",
    "vmmv2_sports_competition_identity_08": r"\bKevin Mayer\b",
    "vmmv2_artistic_performance_identity_07": r"\bappears elsewhere\b",
    "vmmv2_sports_competition_identity_02": r"\b(gray-shirted|curly-haired)\b",
    "vmmv2_sports_competition_identity_06": r"\bappears elsewhere\b",
}


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    bundle = args.bundle_dir.resolve()
    output = args.output_dir.resolve()
    annotations = list(iter_jsonl(bundle / "accepted_annotations.jsonl"))
    by_id = {row["annotation_id"]: row for row in annotations}
    active_findings = {}
    for item_id, finding in DEFINITE_FINDINGS.items():
        row = by_id.get(item_id)
        trigger = FINDING_TRIGGERS.get(item_id)
        if row is None or trigger is None:
            continue
        searchable = row["question"] + " " + json.dumps(row["answer"], ensure_ascii=False)
        if re.search(trigger, searchable, re.I):
            active_findings[item_id] = finding

    audit_rows = []
    for row in annotations:
        question = str(row["question"])
        if not PERSON_RE.search(question):
            continue
        dimensions = [name for name, pattern in DIMENSIONS.items() if pattern.search(question)]
        finding = active_findings.get(row["annotation_id"])
        audit_rows.append(
            {
                "annotation_id": row["annotation_id"],
                "domain": row["content_domain"],
                "capability": row["primary_capability"],
                "question": question.replace("\n", " "),
                "descriptor_dimension_count": len(dimensions),
                "descriptor_dimensions": "|".join(dimensions),
                "compound_reference_flag": len(dimensions) >= 3,
                "definite_finding": finding[0] if finding else "",
                "finding_detail": finding[1] if finding else "",
            }
        )
    write_csv(output / "person_reference_audit.csv", audit_rows)

    compound = [row for row in audit_rows if row["compound_reference_flag"]]
    findings = [
        {
            "annotation_id": item_id,
            "category": category,
            "detail": detail,
            "question": by_id[item_id]["question"],
            "answer": by_id[item_id]["answer"].get("value"),
        }
        for item_id, (category, detail) in active_findings.items()
    ]
    report = {
        "benchmark_items": len(annotations),
        "person_reference_queries": len(audit_rows),
        "compound_reference_queries": len(compound),
        "identity_tracking_items": sum(
            row["primary_capability"] == "identity_tracking" for row in annotations
        ),
        "identity_tracking_compound_references": sum(
            row["capability"] == "identity_tracking" for row in compound
        ),
        "definite_findings": findings,
        "person_queries_by_capability": dict(
            Counter(row["capability"] for row in audit_rows)
        ),
        "compound_queries_by_capability": dict(
            Counter(row["capability"] for row in compound)
        ),
        "method_note": (
            "Compound-reference flags are lexical screening signals and require human review; "
            "definite findings were checked against the supplied evidence descriptions."
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "person_reference_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# V2-Core-270 人物指代审计",
        "",
        "## 总览",
        "",
        f"- Benchmark 总题数：{report['benchmark_items']}",
        f"- 包含人物指代的 Query：{report['person_reference_queries']}",
        f"- 复合视觉指代筛查命中：{report['compound_reference_queries']}",
        f"- 身份跟踪题：{report['identity_tracking_items']}",
        f"- 身份跟踪题中复合视觉指代命中：{report['identity_tracking_compound_references']}",
        f"- 已确认问题：{len(findings)}",
        "",
        "> 复合视觉指代是自动筛查信号，不等同于题目错误；已确认问题则经过答案与 Evidence 描述核对。",
        "",
        "## 已确认问题",
        "",
        "| ID | 类型 | Query | 当前答案 | 结论 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in findings:
        question = str(item["question"]).replace("\n", " ").replace("|", "\\|")
        answer = json.dumps(item["answer"], ensure_ascii=False).replace("|", "\\|")
        lines.append(
            f"| `{item['annotation_id']}` | `{item['category']}` | {question} | {answer} | {item['detail']} |"
        )
    lines.extend(
        [
            "",
            "## 复合视觉指代待复核",
            "",
            "以下 Query 同时使用至少三类人物定位信息（外貌、服装/颜色、空间位置、镜头/场景、动作/物体）：",
            "",
        ]
    )
    for row in compound:
        lines.extend(
            [
                f"### {row['annotation_id']}",
                "",
                f"- Domain：`{row['domain']}`",
                f"- Capability：`{row['capability']}`",
                f"- 定位维度：`{row['descriptor_dimensions']}`",
                f"- Query：{row['question']}",
                "",
            ]
        )
    (output / "PERSON_REFERENCE_AUDIT_ZH.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps({"person_queries": len(audit_rows), "compound": len(compound), "definite_findings": len(findings)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
