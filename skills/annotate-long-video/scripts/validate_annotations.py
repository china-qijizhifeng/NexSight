#!/usr/bin/env python3
"""Validate fine-grained long-video annotations and their evidence artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

TASK_TYPES = {
    "unlocalized_fact_retrieval",
    "cross_window_count",
    "temporal_boundary",
    "identity_tracking",
    "event_order",
    "state_change",
    "attribute_change",
    "sparse_ocr",
    "spatial_relation",
}
ANSWER_KINDS = {
    "integer",
    "timestamp",
    "duration",
    "short_text",
    "ordered_list",
    "boolean",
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
LONG_KINDS = {
    "unlocalized_search",
    "cross_window_aggregation",
    "long_gap_identity",
    "multi_event_order",
    "distant_state_comparison",
}
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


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
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            value["_line_no"] = line_no
            yield value


def normalize_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def answer_signature(answer: dict[str, Any]) -> str:
    return json.dumps(answer.get("value"), ensure_ascii=False, sort_keys=True)


def add_issue(
    issues: list[dict[str, Any]],
    level: str,
    code: str,
    message: str,
) -> None:
    issues.append({"level": level, "code": code, "message": message})


def validate_record(
    record: dict[str, Any],
    selection: dict[str, dict[str, Any]],
    artifact_root: Path,
    stage: str,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    item_id = str(record.get("annotation_id") or record.get("candidate_id") or "")
    video_id = str(record.get("video_id") or "")
    if not item_id:
        add_issue(issues, "error", "missing_id", "Missing annotation_id or candidate_id")
    source = selection.get(video_id)
    if source is None:
        add_issue(issues, "error", "unknown_video", f"Video {video_id!r} is not selected")
        return issues
    duration = float(source["probe"]["duration_sec"])
    if record.get("video_sha256") != source.get("video_sha256"):
        add_issue(issues, "error", "video_hash_mismatch", "Video SHA-256 differs from selection")
    if not HASH_RE.fullmatch(str(record.get("video_sha256") or "")):
        add_issue(issues, "error", "invalid_video_hash", "Video SHA-256 is not 64 lowercase hex")

    task_type = record.get("task_type")
    if task_type not in TASK_TYPES:
        add_issue(issues, "error", "invalid_task_type", f"Unknown task_type {task_type!r}")
    question = record.get("question")
    if not isinstance(question, str) or len(question.strip()) < 12:
        add_issue(issues, "error", "invalid_question", "Question is missing or too short")
    elif task_type != "event_order" and ("Options:" in question or re.search(r"\bA\.", question)):
        add_issue(issues, "error", "multiple_choice", "Question must be open-ended")
    if isinstance(question, str):
        normalized = normalize_text(question)
        for original in source.get("original_questions", []):
            original_question = str(original.get("question") or "")
            ratio = SequenceMatcher(
                None, normalized, normalize_text(original_question)
            ).ratio()
            if ratio >= 0.72:
                add_issue(
                    issues,
                    "error",
                    "source_duplicate",
                    f"Question similarity {ratio:.3f} to source {original.get('question_id')}",
                )

    answer = record.get("answer")
    if not isinstance(answer, dict):
        add_issue(issues, "error", "invalid_answer", "Answer must be an object")
    else:
        kind = answer.get("kind")
        if kind not in ANSWER_KINDS:
            add_issue(issues, "error", "invalid_answer_kind", f"Unknown answer kind {kind!r}")
        if "value" not in answer:
            add_issue(issues, "error", "missing_answer_value", "Answer has no value")
        if kind == "integer" and not isinstance(answer.get("value"), int):
            add_issue(issues, "error", "answer_type", "Integer answer value must be an integer")
        if kind == "ordered_list" and not isinstance(answer.get("value"), list):
            add_issue(issues, "error", "answer_type", "Ordered-list answer must be a list")
        if kind == "boolean" and not isinstance(answer.get("value"), bool):
            add_issue(issues, "error", "answer_type", "Boolean answer must be true or false")
        tolerance = answer.get("tolerance", 0)
        if not isinstance(tolerance, (int, float)) or tolerance < 0:
            add_issue(issues, "error", "invalid_tolerance", "Tolerance must be non-negative")
        if kind in {"timestamp", "duration"} and answer.get("unit") not in {
            "seconds",
            "second",
            "sec",
            "s",
        }:
            add_issue(issues, "error", "temporal_unit", "Temporal answers must use seconds")

    evidence = record.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        add_issue(issues, "error", "missing_evidence", "Evidence list is empty")
        evidence = []
    roles: list[str] = []
    centers: list[float] = []
    for index, item in enumerate(evidence, 1):
        if not isinstance(item, dict):
            add_issue(issues, "error", "invalid_evidence", f"Evidence {index} is not an object")
            continue
        role = item.get("role")
        roles.append(str(role))
        if role not in EVIDENCE_ROLES:
            add_issue(issues, "error", "invalid_evidence_role", f"Evidence {index} role {role!r}")
        try:
            start = float(item.get("start_sec"))
            end = float(item.get("end_sec"))
        except (TypeError, ValueError):
            add_issue(issues, "error", "invalid_evidence_time", f"Evidence {index} time is invalid")
            continue
        if start < 0 or end < start or end > duration:
            add_issue(
                issues,
                "error",
                "evidence_out_of_bounds",
                f"Evidence {index} interval {start}-{end} outside 0-{duration}",
            )
        centers.append((start + end) / 2)
        description = item.get("description")
        if not isinstance(description, str) or len(description.strip()) < 8:
            add_issue(
                issues, "error", "missing_evidence_description", f"Evidence {index} description"
            )
        artifact_ref = item.get("artifact_path")
        artifact_hash = str(item.get("artifact_sha256") or "")
        if not isinstance(artifact_ref, str) or not artifact_ref:
            add_issue(issues, "error", "missing_artifact", f"Evidence {index} has no artifact")
        else:
            artifact_path = Path(artifact_ref)
            if not artifact_path.is_absolute():
                artifact_path = artifact_root / artifact_path
            if not artifact_path.is_file():
                add_issue(
                    issues, "error", "missing_artifact", f"Artifact does not exist: {artifact_ref}"
                )
            elif sha256_file(artifact_path) != artifact_hash:
                add_issue(
                    issues, "error", "artifact_hash_mismatch", f"Artifact hash mismatch: {artifact_ref}"
                )
        if not HASH_RE.fullmatch(artifact_hash):
            add_issue(
                issues, "error", "invalid_artifact_hash", f"Evidence {index} artifact hash"
            )

    if task_type == "cross_window_count":
        counted = roles.count("counted_event")
        if isinstance(answer, dict) and answer.get("kind") == "integer":
            if counted != answer.get("value"):
                add_issue(
                    issues,
                    "error",
                    "count_reconstruction",
                    f"Answer is {answer.get('value')} but counted_event evidence is {counted}",
                )
    if task_type == "unlocalized_fact_retrieval":
        if not isinstance(long_requirement := record.get("long_video_requirement"), dict) or long_requirement.get("kind") != "unlocalized_search":
            add_issue(
                issues,
                "error",
                "retrieval_long_requirement",
                "Unlocalized fact retrieval requires unlocalized_search",
            )
    if task_type == "temporal_boundary":
        if not {"boundary_before", "boundary_after"}.issubset(roles):
            add_issue(
                issues,
                "error",
                "boundary_evidence",
                "Temporal boundary requires boundary_before and boundary_after",
            )
    if task_type == "identity_tracking" and roles.count("identity_anchor") < 2:
        add_issue(
            issues, "error", "identity_evidence", "Identity tracking requires two anchors"
        )
    if task_type in {"state_change", "attribute_change"}:
        if not {"state_before", "state_after"}.issubset(roles):
            add_issue(
                issues,
                "error",
                "state_evidence",
                "State/attribute change requires state_before and state_after",
            )
    if task_type == "event_order" and len(evidence) < 3:
        add_issue(issues, "error", "order_evidence", "Event order requires three events")
    if task_type == "event_order" and isinstance(answer, dict):
        ordered_values = answer.get("value")
        if (
            not isinstance(ordered_values, list)
            or len(ordered_values) < 3
            or len(ordered_values) != len(evidence)
        ):
            add_issue(
                issues,
                "error",
                "order_cardinality",
                "Event-order answer must contain at least three labels and match evidence count",
            )

    long_requirement = record.get("long_video_requirement")
    if not isinstance(long_requirement, dict):
        add_issue(issues, "error", "missing_long_requirement", "Missing long-video requirement")
    else:
        if long_requirement.get("kind") not in LONG_KINDS:
            add_issue(
                issues,
                "error",
                "invalid_long_requirement",
                f"Unknown long requirement {long_requirement.get('kind')!r}",
            )
        justification = long_requirement.get("justification")
        if not isinstance(justification, str) or len(justification.strip()) < 20:
            add_issue(
                issues, "error", "weak_long_justification", "Long-video justification is too short"
            )
    if len(centers) >= 2:
        span = max(centers) - min(centers)
        threshold = min(120.0, duration * 0.1)
        if span < threshold:
            level = "error" if stage == "accepted" else "warning"
            add_issue(
                issues,
                level,
                "weak_temporal_span",
                f"Evidence span {span:.1f}s is below threshold {threshold:.1f}s",
            )
    elif long_requirement and long_requirement.get("kind") != "unlocalized_search":
        add_issue(
            issues,
            "error",
            "single_interval_long_claim",
            "Cross-window long-video claim has fewer than two evidence intervals",
        )

    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        add_issue(issues, "error", "missing_provenance", "Missing provenance")
    else:
        for field in ("candidate_run_id", "candidate_model", "prompt_sha256", "request_sha256"):
            if not provenance.get(field):
                add_issue(issues, "error", "missing_provenance_field", f"Missing {field}")

    if stage == "accepted":
        verification = record.get("verification")
        if not isinstance(verification, dict) or verification.get("status") != "accepted":
            add_issue(issues, "error", "not_accepted", "Verification status is not accepted")
        else:
            reviewers = verification.get("reviewers")
            if not isinstance(reviewers, list) or not reviewers:
                add_issue(issues, "error", "missing_reviewer", "No verification reviewer")
            elif not any(
                x.get("reviewer_type") in {"human", "codex_visual"}
                and x.get("blind_review") is True
                and x.get("verdict") == "supported"
                for x in reviewers
                if isinstance(x, dict)
            ):
                add_issue(
                    issues,
                    "error",
                    "no_blind_visual_review",
                    "Accepted item lacks a supporting blind visual review",
                )
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--stage", choices=("candidate", "accepted"), default="candidate")
    parser.add_argument("--expected-videos", type=int, default=0)
    parser.add_argument("--min-items-per-video", type=int, default=0)
    args = parser.parse_args()

    selection_path = args.selection.resolve()
    annotations_path = args.annotations.resolve()
    artifact_root = args.artifact_root.resolve()
    selection = {str(x["video_id"]): x for x in iter_jsonl(selection_path)}
    records = list(iter_jsonl(annotations_path))

    ids = Counter(
        str(x.get("annotation_id") or x.get("candidate_id") or "") for x in records
    )
    normalized_questions = Counter(
        normalize_text(str(x.get("question") or "")) for x in records
    )
    item_reports: list[dict[str, Any]] = []
    per_video = Counter()
    task_counts = Counter()
    for record in records:
        item_id = str(record.get("annotation_id") or record.get("candidate_id") or "")
        video_id = str(record.get("video_id") or "")
        per_video[video_id] += 1
        task_counts[str(record.get("task_type"))] += 1
        issues = validate_record(record, selection, artifact_root, args.stage)
        if ids[item_id] > 1:
            add_issue(issues, "error", "duplicate_id", f"ID occurs {ids[item_id]} times")
        normalized = normalize_text(str(record.get("question") or ""))
        if normalized and normalized_questions[normalized] > 1:
            add_issue(
                issues,
                "error",
                "duplicate_question",
                f"Normalized question occurs {normalized_questions[normalized]} times",
            )
        item_reports.append(
            {
                "item_id": item_id,
                "video_id": video_id,
                "line_no": record.get("_line_no"),
                "answer_signature": answer_signature(record.get("answer") or {}),
                "issues": issues,
            }
        )

    dataset_issues: list[dict[str, Any]] = []
    if args.expected_videos and len(per_video) != args.expected_videos:
        add_issue(
            dataset_issues,
            "error",
            "video_coverage",
            f"Expected {args.expected_videos} videos, found {len(per_video)}",
        )
    if args.min_items_per_video:
        for video_id in sorted(selection):
            if per_video[video_id] < args.min_items_per_video:
                add_issue(
                    dataset_issues,
                    "error",
                    "items_per_video",
                    f"Video {video_id} has {per_video[video_id]} items; "
                    f"requires {args.min_items_per_video}",
                )
    error_count = sum(
        issue["level"] == "error"
        for report in item_reports
        for issue in report["issues"]
    ) + sum(x["level"] == "error" for x in dataset_issues)
    warning_count = sum(
        issue["level"] == "warning"
        for report in item_reports
        for issue in report["issues"]
    ) + sum(x["level"] == "warning" for x in dataset_issues)
    report = {
        "schema_version": "1.0",
        "run_type": "annotation_validation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stage": args.stage,
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "annotations_path": str(annotations_path),
        "annotations_sha256": sha256_file(annotations_path),
        "artifact_root": str(artifact_root),
        "record_count": len(records),
        "video_count": len(per_video),
        "per_video": dict(sorted(per_video.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "error_count": error_count,
        "warning_count": warning_count,
        "valid": error_count == 0,
        "dataset_issues": dataset_issues,
        "items": item_reports,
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
                "errors": error_count,
                "warnings": warning_count,
                "valid": error_count == 0,
            }
        )
    )
    return 1 if error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
