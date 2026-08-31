#!/usr/bin/env python3
"""Apply an explicit, semantics-preserving query rewrite map to a frozen bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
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
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def normalized_question(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def comparison_markdown(
    rewrites: list[dict[str, Any]], by_id: dict[str, dict[str, Any]]
) -> str:
    capability_labels = {
        "unlocalized_fact_retrieval": "非定位事实检索",
        "event_order": "事件顺序",
        "cross_window_count": "跨窗口计数",
        "identity_tracking": "身份跟踪",
        "state_attribute_change": "状态与属性变化",
        "temporal_boundary": "时间边界",
    }
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rewrite in rewrites:
        capability = by_id[rewrite["annotation_id"]]["primary_capability"]
        grouped.setdefault(capability, []).append(rewrite)
    lines = [
        "# Query 轻量后处理 V1 前后对照",
        "",
        f"- 改写题数：{len(rewrites)}",
        "- 原则：只压缩标注员措辞、镜头语言和冗余限定，不改变信息目标。",
        "- 未修改：答案、证据、题型、内容域、难度、视频和题目 ID。",
        "- 当前状态：候选版本，待用户抽查后再决定是否替换正式 bundle。",
        "",
    ]
    for capability, items in grouped.items():
        lines.extend([f"## {capability_labels.get(capability, capability)}", ""])
        for rewrite in items:
            row = by_id[rewrite["annotation_id"]]
            lines.extend(
                [
                    f"### {rewrite['annotation_id']}",
                    "",
                    f"- Domain：{row['content_domain']}",
                    f"- 原 Query：{rewrite['before']}",
                    f"- 轻量改写：{rewrite['after']}",
                    f"- 理由：{rewrite['reason']}",
                    "",
                ]
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--rewrites", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    annotations_path = args.annotations.resolve()
    eval_path = args.eval.resolve()
    rewrites_path = args.rewrites.resolve()
    evidence_root = args.evidence_root.resolve()
    output_dir = args.output_dir.resolve()
    rows = list(iter_jsonl(annotations_path))
    eval_rows = list(iter_jsonl(eval_path))
    rewrites = json.loads(rewrites_path.read_text(encoding="utf-8"))
    if not isinstance(rewrites, list):
        raise ValueError("Rewrite map must be a JSON array")

    by_id = {str(row["annotation_id"]): row for row in rows}
    eval_by_id = {str(row["question_id"]): row for row in eval_rows}
    rewrite_ids = [str(item.get("annotation_id")) for item in rewrites]
    if len(set(rewrite_ids)) != len(rewrite_ids):
        raise ValueError("Rewrite map contains duplicate annotation IDs")
    unknown = sorted(set(rewrite_ids) - set(by_id))
    if unknown:
        raise ValueError(f"Unknown rewrite IDs: {unknown}")

    created_at = datetime.now(timezone.utc).isoformat()
    rewritten_rows: list[dict[str, Any]] = []
    rewritten_eval: list[dict[str, Any]] = []
    rewrites_by_id = {str(item["annotation_id"]): item for item in rewrites}
    for row in rows:
        item_id = str(row["annotation_id"])
        rewrite = rewrites_by_id.get(item_id)
        updated = dict(row)
        if rewrite:
            before = str(rewrite.get("before") or "")
            after = str(rewrite.get("after") or "")
            if row["question"] != before:
                raise ValueError(f"Frozen question mismatch for {item_id}")
            if len(after.strip()) < 12 or after.strip() == before.strip():
                raise ValueError(f"Invalid or unchanged rewrite for {item_id}")
            provenance = dict(row.get("provenance") or {})
            provenance["query_light_postprocess"] = {
                "before": before,
                "after": after,
                "reason": str(rewrite.get("reason") or ""),
                "created_at": created_at,
                "policy": "query-light-postprocess-v1",
                "status": "candidate_pending_user_review",
            }
            updated["question"] = after
            updated["provenance"] = provenance
        rewritten_rows.append(updated)

        eval_row = dict(eval_by_id[item_id])
        if rewrite:
            if eval_row.get("question") != rewrite["before"]:
                raise ValueError(f"Eval question mismatch for {item_id}")
            eval_row["question"] = rewrite["after"]
        rewritten_eval.append(eval_row)

    question_counts = Counter(normalized_question(row["question"]) for row in rewritten_rows)
    duplicate_questions = [
        question for question, count in question_counts.items() if count > 1
    ]
    if duplicate_questions:
        raise ValueError(f"Rewrites create duplicate questions: {duplicate_questions}")

    immutable_fields = (
        "annotation_id",
        "video_id",
        "video_sha256",
        "content_domain",
        "primary_capability",
        "task_type",
        "complexity_band",
        "answer",
        "evidence",
        "long_video_requirement",
    )
    invariant_errors = []
    for original, updated in zip(rows, rewritten_rows):
        for field in immutable_fields:
            if original.get(field) != updated.get(field):
                invariant_errors.append(f"{original['annotation_id']} changed {field}")
    for row in rewritten_rows:
        for evidence in row.get("evidence") or []:
            reference = Path(str(evidence["artifact_path"]))
            path = reference if reference.is_absolute() else evidence_root / reference
            if not path.is_file():
                invariant_errors.append(
                    f"{row['annotation_id']} missing {evidence['artifact_path']}"
                )
            elif sha256_file(path) != evidence.get("artifact_sha256"):
                invariant_errors.append(
                    f"{row['annotation_id']} hash mismatch {evidence['artifact_path']}"
                )
    if invariant_errors:
        raise ValueError(f"Invariant validation failed: {invariant_errors[:10]}")

    annotations_output = output_dir / "annotations.query_light_v1.jsonl"
    eval_output = output_dir / "eval.query_light_v1.jsonl"
    report_output = output_dir / "query_light_validation.json"
    comparison_output = output_dir / "QUERY_LIGHT_POSTPROCESS_COMPARISON_ZH.md"
    write_jsonl(annotations_output, rewritten_rows)
    write_jsonl(eval_output, rewritten_eval)
    comparison_output.parent.mkdir(parents=True, exist_ok=True)
    comparison_output.write_text(
        comparison_markdown(rewrites, by_id), encoding="utf-8"
    )
    per_capability = Counter(
        by_id[item_id]["primary_capability"] for item_id in rewrite_ids
    )
    report = {
        "schema_version": "1.0",
        "run_type": "query_light_postprocess",
        "created_at": created_at,
        "valid": True,
        "release_candidate": False,
        "status": "candidate_pending_user_review",
        "record_count": len(rewritten_rows),
        "eval_count": len(rewritten_eval),
        "rewrite_count": len(rewrites),
        "unchanged_count": len(rows) - len(rewrites),
        "invariant_error_count": 0,
        "per_capability_rewrites": dict(sorted(per_capability.items())),
        "source": {
            "annotations": {
                "path": str(annotations_path),
                "sha256": sha256_file(annotations_path),
            },
            "eval": {"path": str(eval_path), "sha256": sha256_file(eval_path)},
            "rewrites": {
                "path": str(rewrites_path),
                "sha256": sha256_file(rewrites_path),
            },
            "evidence_root": str(evidence_root),
        },
        "outputs": {
            "annotations": {
                "path": str(annotations_output),
                "sha256": sha256_file(annotations_output),
            },
            "eval": {"path": str(eval_output), "sha256": sha256_file(eval_output)},
            "comparison": {
                "path": str(comparison_output),
                "sha256": sha256_file(comparison_output),
            },
        },
    }
    write_json(report_output, report)
    write_json(
        output_dir / "query_light_manifest.json",
        {
            **report,
            "validation": {
                "path": str(report_output),
                "sha256": sha256_file(report_output),
            },
        },
    )
    print(
        json.dumps(
            {
                "valid": True,
                "records": len(rewritten_rows),
                "rewritten": len(rewrites),
                "unchanged": len(rows) - len(rewrites),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
