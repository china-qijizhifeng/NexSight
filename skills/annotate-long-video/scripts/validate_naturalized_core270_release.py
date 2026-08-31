#!/usr/bin/env python3
"""Validate the frozen naturalized Core-270 release and document policy deviations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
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
COMPLEXITIES = ("core", "challenging", "stress")
ANSWER_KINDS = {
    "integer",
    "timestamp",
    "duration",
    "short_text",
    "ordered_list",
    "boolean",
}
LONG_KINDS = {
    "unlocalized_search",
    "cross_window_aggregation",
    "long_gap_identity",
    "multi_event_order",
    "distant_state_comparison",
}
EVIDENCE_ROLES = {
    "supporting",
    "counted_event",
    "identity_anchor",
    "boundary_before",
    "boundary_after",
    "state_before",
    "state_after",
}
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def normalize_text(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def timestamp_values(value: Any) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)]
    text = str(value).strip()
    try:
        return [float(text)]
    except ValueError:
        pass
    output = []
    for hours, minutes, seconds in re.findall(
        r"(?<!\d)(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)", text
    ):
        output.append(
            float(hours or 0) * 3600 + float(minutes) * 60 + float(seconds)
        )
    return output


def answers_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    kind = expected.get("kind")
    expected_value = expected.get("value")
    actual_value = actual.get("value")
    if kind == "integer":
        try:
            return int(actual_value) == int(expected_value)
        except (TypeError, ValueError):
            return False
    if kind in {"timestamp", "duration"}:
        expected_seconds = timestamp_values(expected_value)
        actual_seconds = timestamp_values(actual_value)
        if not expected_seconds or not actual_seconds:
            return False
        tolerance = float(expected.get("tolerance") or 0)
        return abs(expected_seconds[0] - actual_seconds[0]) <= tolerance
    if kind == "boolean":
        return isinstance(actual_value, bool) and actual_value is expected_value
    if kind == "ordered_list":
        if not isinstance(expected_value, list) or not isinstance(actual_value, list):
            return False
        return [normalize_text(item) for item in expected_value] == [
            normalize_text(item) for item in actual_value
        ]
    return normalize_text(expected_value) == normalize_text(actual_value)


def add_error(errors: list[dict[str, str]], item_id: str, code: str, message: str) -> None:
    errors.append({"item_id": item_id, "code": code, "message": message})


def add_deviation(
    deviations: dict[str, list[str]], item_id: str, code: str
) -> None:
    deviations[code].append(item_id)


def clean_blind_review(review: dict[str, Any]) -> bool:
    return (
        review.get("blind_review") is True
        and review.get("verdict") == "supported"
        and review.get("long_video_requirement_valid") is not False
        and not (review.get("ambiguities") or [])
        and not (review.get("missing_checks") or [])
    )


def validate_reviews(
    row: dict[str, Any],
    artifact_root: Path,
    errors: list[dict[str, str]],
    deviations: dict[str, list[str]],
) -> tuple[int, bool]:
    item_id = str(row["annotation_id"])
    verification = row.get("verification") or {}
    if verification.get("status") != "accepted":
        add_error(errors, item_id, "not_accepted", "Verification status is not accepted")
    reviews = [
        review
        for review in verification.get("reviewers") or []
        if isinstance(review, dict) and clean_blind_review(review)
    ]
    if not reviews:
        add_error(errors, item_id, "no_clean_blind_review", "No clean supporting blind review")
        return 0, False

    reconciliation = verification.get("answer_reconciliation") or {}
    answer_confirmed = any(review.get("answer_matches") is True for review in reviews)
    if not answer_confirmed:
        answer_confirmed = any(
            answers_match(row["answer"], review.get("reconstructed_answer") or {})
            and (
                review.get("answer_matches") is not False
                or reconciliation.get("source_raw_review_sha256")
                == review.get("raw_review_sha256")
            )
            for review in reviews
        )
    if not answer_confirmed:
        add_error(
            errors,
            item_id,
            "blind_answer_not_confirmed",
            "Clean review does not confirm the frozen answer or its reconciliation",
        )

    has_final_visual = any(
        review.get("reviewer_type") in {"human", "codex_visual"} for review in reviews
    )
    if not has_final_visual:
        add_deviation(deviations, item_id, "model_only_blind_review")

    archived_count = 0
    for review in reviews:
        reference = review.get("raw_review_path")
        expected = str(review.get("raw_review_sha256") or "")
        if not reference:
            continue
        path = Path(str(reference))
        if path.is_absolute():
            add_error(errors, item_id, "absolute_review_path", str(reference))
            continue
        path = artifact_root / path
        if not path.is_file():
            add_error(errors, item_id, "missing_review_artifact", str(reference))
            continue
        archived_count += 1
        if not HASH_RE.fullmatch(expected) or sha256_file(path) != expected:
            add_error(errors, item_id, "review_hash_mismatch", str(reference))
    return archived_count, has_final_visual


def validate_record(
    row: dict[str, Any],
    selection: dict[str, dict[str, Any]],
    artifact_root: Path,
    errors: list[dict[str, str]],
    deviations: dict[str, list[str]],
) -> tuple[int, int, bool]:
    item_id = str(row.get("annotation_id") or "")
    video_id = str(row.get("video_id") or "")
    source = selection.get(video_id)
    if source is None:
        add_error(errors, item_id, "unknown_video", video_id)
        return 0, 0, False
    if row.get("video_sha256") != source.get("video_sha256"):
        add_error(errors, item_id, "video_hash_mismatch", video_id)
    if not HASH_RE.fullmatch(str(row.get("video_sha256") or "")):
        add_error(errors, item_id, "invalid_video_hash", video_id)

    question = row.get("question")
    if not isinstance(question, str) or len(question.strip()) < 12:
        add_error(errors, item_id, "invalid_question", "Question is missing or too short")
    answer = row.get("answer")
    if not isinstance(answer, dict) or answer.get("kind") not in ANSWER_KINDS:
        add_error(errors, item_id, "invalid_answer", "Unsupported or missing answer")
        answer = {}
    elif "value" not in answer:
        add_error(errors, item_id, "missing_answer_value", "Answer has no value")
    if answer.get("kind") == "integer" and not isinstance(answer.get("value"), int):
        add_error(errors, item_id, "answer_type", "Integer answer is not an integer")
    if answer.get("kind") == "ordered_list" and not isinstance(answer.get("value"), list):
        add_error(errors, item_id, "answer_type", "Ordered answer is not a list")
    if answer.get("kind") in {"timestamp", "duration"}:
        if not timestamp_values(answer.get("value")):
            add_error(errors, item_id, "temporal_value", "Temporal answer cannot be parsed")
        elif answer.get("unit") not in {"seconds", "second", "sec", "s"}:
            add_deviation(deviations, item_id, "canonical_timestamp_text")

    long_requirement = row.get("long_video_requirement") or {}
    if long_requirement.get("kind") not in LONG_KINDS:
        add_error(errors, item_id, "invalid_long_requirement", str(long_requirement))
    if len(str(long_requirement.get("justification") or "").strip()) < 20:
        add_error(errors, item_id, "weak_long_justification", "Justification is too short")

    evidence = row.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        add_error(errors, item_id, "missing_evidence", "Evidence list is empty")
        evidence = []
    roles: list[Any] = []
    centers: list[float] = []
    artifact_count = 0
    duration = float(source["probe"]["duration_sec"])
    for index, item in enumerate(evidence, 1):
        role = item.get("role")
        roles.append(role)
        if role not in EVIDENCE_ROLES and not (
            row.get("task_type") == "temporal_boundary" and role is None
        ):
            add_error(errors, item_id, "invalid_evidence_role", f"Evidence {index}: {role}")
        try:
            start = float(item["start_sec"])
            end = float(item["end_sec"])
        except (KeyError, TypeError, ValueError):
            add_error(errors, item_id, "invalid_evidence_time", f"Evidence {index}")
            continue
        if start < 0 or end < start or end > duration + 0.1:
            add_error(
                errors,
                item_id,
                "evidence_out_of_bounds",
                f"Evidence {index}: {start}-{end} outside 0-{duration}",
            )
        centers.append((start + end) / 2)
        if len(str(item.get("description") or "").strip()) < 8:
            add_error(errors, item_id, "missing_evidence_description", f"Evidence {index}")
        reference = Path(str(item.get("artifact_path") or ""))
        expected = str(item.get("artifact_sha256") or "")
        if reference.is_absolute() or ".." in reference.parts:
            add_error(errors, item_id, "nonportable_artifact_path", str(reference))
            continue
        path = artifact_root / reference
        if not path.is_file():
            add_error(errors, item_id, "missing_artifact", str(reference))
            continue
        artifact_count += 1
        if not HASH_RE.fullmatch(expected) or sha256_file(path) != expected:
            add_error(errors, item_id, "artifact_hash_mismatch", str(reference))

    task_type = row.get("task_type")
    if task_type == "temporal_boundary":
        if not {"boundary_before", "boundary_after"}.issubset(roles):
            has_dense_transition = any(
                len(item.get("sampled_frames") or []) >= 2 for item in evidence
            )
            if has_dense_transition:
                add_deviation(deviations, item_id, "dense_composite_boundary")
            else:
                add_error(
                    errors,
                    item_id,
                    "boundary_not_reconstructable",
                    "No before/after roles or dense transition sheet",
                )
    if task_type == "cross_window_count" and answer.get("kind") == "integer":
        counted = roles.count("counted_event")
        if counted != answer.get("value"):
            add_deviation(deviations, item_id, "count_unit_role_mismatch")
    if task_type == "event_order":
        values = answer.get("value")
        if not isinstance(values, list) or len(values) < 3 or len(values) != len(evidence):
            if isinstance(values, list) and len(values) >= 3 and len(evidence) >= 3:
                add_deviation(deviations, item_id, "order_evidence_cardinality_mismatch")
            else:
                add_error(
                    errors,
                    item_id,
                    "invalid_event_order",
                    "Event order needs at least three answer stages and evidence sheets",
                )
    if task_type == "identity_tracking" and roles.count("identity_anchor") < 2:
        add_error(errors, item_id, "identity_evidence", "Fewer than two identity anchors")
    if task_type in {"state_change", "attribute_change"}:
        if not {"state_before", "state_after"}.issubset(roles):
            add_error(errors, item_id, "state_evidence", "Missing state before/after roles")

    if len(centers) >= 2:
        span = max(centers) - min(centers)
        threshold = min(120.0, duration * 0.1)
        if span < threshold:
            add_deviation(deviations, item_id, "short_evidence_span")
    elif long_requirement.get("kind") != "unlocalized_search":
        add_error(errors, item_id, "single_interval_long_claim", "Only one evidence interval")

    review_count, has_final_visual = validate_reviews(
        row, artifact_root, errors, deviations
    )
    return artifact_count, review_count, has_final_visual


def statistics_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 长视频细粒度 Benchmark V2-Core-270 统计",
        "",
        f"- 总题数：{report['record_count']}",
        f"- 覆盖视频：{report['video_count']}",
        f"- 证据图：{report['artifact_count']}",
        f"- 已归档盲审记录：{report['review_artifact_count']}",
        f"- 发布审计：{'通过' if report['valid'] else '未通过'}",
        "",
        "## 内容域",
        "",
    ]
    lines.extend(f"- {key}: {value}" for key, value in report["per_domain"].items())
    lines.extend(["", "## 核心能力", ""])
    lines.extend(f"- {key}: {value}" for key, value in report["per_capability"].items())
    lines.extend(["", "## 难度层级", ""])
    lines.extend(f"- {key}: {value}" for key, value in report["per_complexity"].items())
    lines.extend(["", "## 30 个内容域 × 能力单元", "", "| 内容域 | 能力 | 题数 |", "|---|---|---:|"])
    for domain in DOMAINS:
        for capability in CAPABILITIES:
            lines.append(f"| {domain} | {capability} | {report['cell_counts'][domain + '/' + capability]} |")
    lines.extend(["", "## 验收与兼容审计", ""])
    lines.append(f"- Query-only PASS：{report['query_only_pass_count']}")
    lines.append(f"- 含人工/Codex visual 终审：{report['final_visual_review_count']}")
    lines.append(f"- 仅模型盲视觉审核：{report['model_only_review_count']}")
    for code, count in report["deviation_counts"].items():
        lines.append(f"- {code}: {count}")
    lines.extend([
        "",
        "> 说明：发布审计保留了密集复合证据窗口，并逐项校验盲审答案、证据文件、原始盲审 JSON 与 SHA-256。"
        "通用 Skill 的严格 schema 结果单独保存在 strict_skill_validation.json，没有被覆盖或伪装为通过。",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--strict-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, required=True)
    args = parser.parse_args()

    selection_path = args.selection.resolve()
    annotations_path = args.annotations.resolve()
    eval_path = args.eval.resolve()
    artifact_root = args.artifact_root.resolve()
    strict_report_path = args.strict_report.resolve()
    rows = list(iter_jsonl(annotations_path))
    eval_rows = list(iter_jsonl(eval_path))
    selection_rows = list(iter_jsonl(selection_path))
    selection = {str(row["video_id"]): row for row in selection_rows}
    errors: list[dict[str, str]] = []
    deviations: dict[str, list[str]] = defaultdict(list)

    ids = Counter(str(row.get("annotation_id") or "") for row in rows)
    questions = Counter(normalize_text(row.get("question")) for row in rows)
    video_counts = Counter(str(row.get("video_id")) for row in rows)
    video_capabilities = Counter(
        (str(row.get("video_id")), str(row.get("primary_capability"))) for row in rows
    )
    domain_counts = Counter(str(row.get("content_domain")) for row in rows)
    capability_counts = Counter(str(row.get("primary_capability")) for row in rows)
    complexity_counts = Counter(str(row.get("complexity_band")) for row in rows)
    cell_counts = Counter(
        (str(row.get("content_domain")), str(row.get("primary_capability"))) for row in rows
    )

    if len(rows) != 270:
        add_error(errors, "__dataset__", "record_count", f"Found {len(rows)}, expected 270")
    if len(selection) != 111 or set(selection) != set(video_counts):
        add_error(errors, "__dataset__", "selection_coverage", "Selection must exactly cover 111 used videos")
    if any(count != 1 for count in ids.values()):
        add_error(errors, "__dataset__", "duplicate_id", "Annotation IDs are not unique")
    if any(count != 1 for count in questions.values()):
        add_error(errors, "__dataset__", "duplicate_question", "Questions are not unique")
    if max(video_counts.values(), default=0) > 3:
        add_error(errors, "__dataset__", "video_cap", "A video has more than three questions")
    if any(count > 1 for count in video_capabilities.values()):
        add_error(errors, "__dataset__", "video_capability_duplicate", "A video repeats a capability")
    for domain in DOMAINS:
        if domain_counts[domain] != 54:
            add_error(errors, "__dataset__", "domain_quota", f"{domain}: {domain_counts[domain]}")
        for capability in CAPABILITIES:
            if cell_counts[(domain, capability)] != 9:
                add_error(
                    errors,
                    "__dataset__",
                    "cell_quota",
                    f"{domain}/{capability}: {cell_counts[(domain, capability)]}",
                )
    for capability in CAPABILITIES:
        if capability_counts[capability] != 45:
            add_error(
                errors,
                "__dataset__",
                "capability_quota",
                f"{capability}: {capability_counts[capability]}",
            )
    for complexity in COMPLEXITIES:
        if complexity_counts[complexity] != 90:
            add_error(
                errors,
                "__dataset__",
                "complexity_quota",
                f"{complexity}: {complexity_counts[complexity]}",
            )

    artifact_count = 0
    review_artifact_count = 0
    final_visual_review_count = 0
    for row in rows:
        evidence_total, review_total, final_visual = validate_record(
            row, selection, artifact_root, errors, deviations
        )
        artifact_count += evidence_total
        review_artifact_count += review_total
        final_visual_review_count += int(final_visual)

    eval_by_id = {str(row.get("question_id")): row for row in eval_rows}
    if len(eval_rows) != 270 or set(eval_by_id) != set(ids):
        add_error(errors, "__dataset__", "eval_coverage", "Eval IDs do not exactly match annotations")
    else:
        for row in rows:
            eval_row = eval_by_id[row["annotation_id"]]
            for key, expected in (
                ("video_id", str(row["video_id"])),
                ("question", row["question"]),
                ("answer_spec", row["answer"]),
                ("evidence", row["evidence"]),
            ):
                actual = eval_row.get(key)
                if key == "video_id":
                    actual = str(actual)
                if actual != expected:
                    add_error(
                        errors,
                        row["annotation_id"],
                        "eval_mismatch",
                        f"Field {key} differs",
                    )

    query_only_pass_count = sum(
        any(
            (review or {}).get("verdict") == "PASS"
            for review in (
                (row.get("provenance") or {}).get("query_only_review"),
                row.get("query_only_review"),
                row.get("query_only_review_reuse"),
            )
        )
        for row in rows
    )
    strict_report = json.loads(strict_report_path.read_text(encoding="utf-8"))
    deviation_ids = {
        code: sorted(set(item_ids)) for code, item_ids in sorted(deviations.items())
    }
    report = {
        "schema_version": "1.0",
        "run_type": "naturalized_core270_release_validation",
        "release_policy": "v2-model-blind-dense-composite-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "valid": not errors,
        "error_count": len(errors),
        "errors": errors,
        "strict_skill_compatible": bool(strict_report.get("valid")),
        "strict_skill_report": {
            "path": os.path.relpath(strict_report_path, artifact_root),
            "sha256": sha256_file(strict_report_path),
            "error_count": strict_report.get("error_count"),
        },
        "record_count": len(rows),
        "video_count": len(video_counts),
        "maximum_items_per_video": max(video_counts.values(), default=0),
        "artifact_count": artifact_count,
        "review_artifact_count": review_artifact_count,
        "query_only_pass_count": query_only_pass_count,
        "final_visual_review_count": final_visual_review_count,
        "model_only_review_count": len(rows) - final_visual_review_count,
        "per_domain": dict(sorted(domain_counts.items())),
        "per_capability": dict(sorted(capability_counts.items())),
        "per_complexity": dict(sorted(complexity_counts.items())),
        "cell_counts": {
            f"{domain}/{capability}": cell_counts[(domain, capability)]
            for domain in DOMAINS
            for capability in CAPABILITIES
        },
        "deviation_counts": {
            code: len(item_ids) for code, item_ids in deviation_ids.items()
        },
        "deviation_item_ids": deviation_ids,
        "files": {
            "accepted_annotations.jsonl": sha256_file(annotations_path),
            "eval.jsonl": sha256_file(eval_path),
            "selection_final.jsonl": sha256_file(selection_path),
        },
    }
    atomic_write_json(args.report.resolve(), report)
    args.statistics.resolve().write_text(
        statistics_markdown(report), encoding="utf-8"
    )
    release_manifest = {
        "schema_version": "1.0",
        "run_type": "naturalized_core270_release",
        "created_at": report["created_at"],
        "valid": report["valid"],
        "release_policy": report["release_policy"],
        "counts": {
            "annotations": report["record_count"],
            "videos": report["video_count"],
            "evidence_artifacts": report["artifact_count"],
            "review_artifacts": report["review_artifact_count"],
        },
        "files": {
            name: sha256_file(artifact_root / name)
            for name in (
                "accepted_annotations.jsonl",
                "eval.jsonl",
                "selection_final.jsonl",
                "assembly_manifest.json",
                "assembly_validation.json",
                "accepted_validation.json",
                "strict_skill_validation.json",
                "release_validation.json",
                "BENCHMARK_270_QUESTION_STATISTICS_ZH.md",
                "person_reference_audit/person_reference_audit.json",
                "person_reference_audit/person_reference_audit.csv",
                "person_reference_audit/PERSON_REFERENCE_AUDIT_ZH.md",
            )
        },
    }
    atomic_write_json(artifact_root / "release_manifest.json", release_manifest)
    print(
        json.dumps(
            {
                "valid": report["valid"],
                "errors": report["error_count"],
                "records": report["record_count"],
                "videos": report["video_count"],
                "evidence_artifacts": report["artifact_count"],
                "review_artifacts": report["review_artifact_count"],
                "strict_skill_compatible": report["strict_skill_compatible"],
            }
        )
    )
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
