#!/usr/bin/env python3
"""Mix admitted legacy items into V2-Core-270 and freeze a portable bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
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
DOMAIN_CODES = {
    "Artistic Performance": "artistic_performance",
    "Film & Television": "film_television",
    "Knowledge": "knowledge",
    "Life Record": "life_record",
    "Sports Competition": "sports_competition",
}
CAPABILITY_CODES = {
    "unlocalized_fact_retrieval": "fact",
    "event_order": "order",
    "cross_window_count": "count",
    "identity_tracking": "identity",
    "state_attribute_change": "state",
    "temporal_boundary": "boundary",
}
TARGET_PER_CELL = 9
MAX_PER_VIDEO = 3


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected object at {path}:{line_no}")
                yield value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_question(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def evidence_intervals(row: dict[str, Any]) -> list[tuple[float, float]]:
    result = []
    for item in row.get("evidence") or []:
        try:
            start = float(item.get("claimed_start_sec", item.get("start_sec")))
            end = float(item.get("claimed_end_sec", item.get("end_sec")))
        except (TypeError, ValueError):
            continue
        result.append((min(start, end), max(start, end)))
    return result


def difficulty_score(row: dict[str, Any]) -> float:
    intervals = evidence_intervals(row)
    if not intervals:
        return 0.0
    span = max(end for _, end in intervals) - min(start for start, _ in intervals)
    return math.log1p(max(0.0, span)) + 0.7 * len(intervals)


def quality_score(row: dict[str, Any]) -> float:
    assembly = (row.get("provenance") or {}).get("assembly") or {}
    return float(assembly.get("quality_score", 0.0))


def load_selections(paths: list[Path]) -> dict[str, dict[str, Any]]:
    selections: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in iter_jsonl(path):
            video_id = str(row["video_id"])
            previous = selections.get(video_id)
            if previous and previous.get("video_sha256") != row.get("video_sha256"):
                raise ValueError(f"Conflicting selection metadata for video {video_id}")
            selections[video_id] = row
    return selections


def build_new_artifact_index(run_root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for path in run_root.glob("domains/**/artifacts/**/*.jpg"):
        marker = path.parts.index("artifacts")
        index[Path(*path.parts[marker:]).as_posix()].append(path)
    return index


def locate_artifact(
    row: dict[str, Any],
    evidence: dict[str, Any],
    new_index: dict[str, list[Path]],
    legacy_artifact_root: Path,
) -> Path:
    relative = str(evidence["artifact_path"])
    if ((row.get("provenance") or {}).get("assembly") or {}).get("legacy"):
        candidates = [legacy_artifact_root / relative]
    else:
        candidates = new_index.get(relative, [])
    expected = str(evidence.get("artifact_sha256") or "")
    matching = [path for path in candidates if path.is_file() and sha256_file(path) == expected]
    if not matching:
        raise FileNotFoundError(
            f"No artifact matching {relative} ({expected})"
        )
    return sorted(matching)[0]


def archive_artifacts(
    rows: list[dict[str, Any]],
    output_dir: Path,
    new_index: dict[str, list[Path]],
    legacy_artifact_root: Path,
) -> None:
    for row in rows:
        for index, evidence in enumerate(row.get("evidence") or [], 1):
            source = locate_artifact(row, evidence, new_index, legacy_artifact_root)
            relative = Path("artifacts") / str(row["video_id"]) / row["annotation_id"] / f"evidence_{index:02d}.jpg"
            destination = output_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists() or sha256_file(destination) != sha256_file(source):
                temporary = destination.with_suffix(".jpg.tmp")
                shutil.copy2(source, temporary)
                os.replace(temporary, destination)
            evidence["artifact_path"] = relative.as_posix()
            evidence["artifact_sha256"] = sha256_file(destination)


def final_rows(new_rows: list[dict[str, Any]], legacy_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    new_by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    old_by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in new_rows:
        new_by_cell[(row["content_domain"], row["primary_capability"])].append(row)
    for row in legacy_rows:
        old_by_cell[(row["content_domain"], row["primary_capability"])].append(row)

    mixed: list[dict[str, Any]] = []
    for domain in DOMAINS:
        for capability in CAPABILITIES:
            cell = (domain, capability)
            admitted = old_by_cell[cell]
            keep_count = TARGET_PER_CELL - len(admitted)
            fresh = sorted(new_by_cell[cell], key=quality_score, reverse=True)[:keep_count]
            if keep_count < 0 or len(fresh) != keep_count:
                raise ValueError(f"Cannot fill {domain}/{capability}")
            prepared: list[dict[str, Any]] = []
            for row in fresh:
                prepared.append(
                    {
                        **row,
                        "schema_version": "2.0",
                        "provenance": {
                            **(row.get("provenance") or {}),
                            "assembly": {
                                **((row.get("provenance") or {}).get("assembly") or {}),
                                "legacy": False,
                                "release_policy": "v2-core270-final-v1",
                            },
                        },
                    }
                )
            for row in admitted:
                source_id = row["annotation_id"]
                prepared.append(
                    {
                        **row,
                        "schema_version": "2.0",
                        "provenance": {
                            **(row.get("provenance") or {}),
                            "assembly": {
                                "legacy": True,
                                "source_annotation_id": source_id,
                                "rewrite": False,
                                "release_policy": "v2-core270-final-v1",
                            },
                        },
                    }
                )
            prepared.sort(key=difficulty_score)
            bands = ["core"] * 3 + ["challenging"] * 3 + ["stress"] * 3
            for index, (row, band) in enumerate(zip(prepared, bands), 1):
                row["annotation_id"] = (
                    f"vmmv2_{DOMAIN_CODES[domain]}_{CAPABILITY_CODES[capability]}_{index:02d}"
                )
                row["complexity_band"] = band
                mixed.append(row)
    return sorted(mixed, key=lambda row: row["annotation_id"])


def validate(
    rows: list[dict[str, Any]],
    selections: dict[str, dict[str, Any]],
    output_dir: Path,
    legacy_source: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    errors: list[str] = []
    cell_counts = Counter((row["content_domain"], row["primary_capability"]) for row in rows)
    band_counts = Counter(row["complexity_band"] for row in rows)
    video_counts = Counter(str(row["video_id"]) for row in rows)
    ids = Counter(str(row["annotation_id"]) for row in rows)
    questions = Counter(normalized_question(row["question"]) for row in rows)
    legacy_count = 0
    artifact_count = 0

    if len(rows) != 270:
        errors.append(f"Expected 270 rows, found {len(rows)}")
    for domain in DOMAINS:
        for capability in CAPABILITIES:
            count = cell_counts[(domain, capability)]
            if count != TARGET_PER_CELL:
                errors.append(f"Cell {domain}/{capability} has {count}, expected 9")
            bands = Counter(
                row["complexity_band"]
                for row in rows
                if row["content_domain"] == domain and row["primary_capability"] == capability
            )
            if bands != {"core": 3, "challenging": 3, "stress": 3}:
                errors.append(f"Cell {domain}/{capability} complexity is {dict(bands)}")
    if any(count != 1 for count in ids.values()):
        errors.append("Annotation IDs are not unique")
    if any(count != 1 for count in questions.values()):
        errors.append("Normalized questions are not unique")
    if video_counts and max(video_counts.values()) > MAX_PER_VIDEO:
        errors.append(f"Maximum per-video count is {max(video_counts.values())}, expected <= 3")

    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        video_id = str(row["video_id"])
        by_video[video_id].append(row)
        selection = selections.get(video_id)
        if selection is None:
            errors.append(f"Missing selection for video {video_id}")
            continue
        if row.get("video_sha256") != selection.get("video_sha256"):
            errors.append(f"Video hash mismatch for {row['annotation_id']}")
        verification = row.get("verification") or {}
        reviewers = verification.get("reviewers") or []
        if verification.get("status") not in {"accepted", "model_verified"}:
            errors.append(f"Unaccepted verification status for {row['annotation_id']}")
        if not reviewers or not all(
            reviewer.get("blind_review") is True and reviewer.get("verdict") == "supported"
            for reviewer in reviewers
        ):
            errors.append(f"Missing supported blind evidence review for {row['annotation_id']}")
        assembly = (row.get("provenance") or {}).get("assembly") or {}
        if assembly.get("legacy"):
            legacy_count += 1
            source_id = assembly.get("source_annotation_id")
            source = legacy_source.get(str(source_id))
            if source is None or source.get("question") != row.get("question"):
                errors.append(f"Legacy query changed or source missing for {row['annotation_id']}")
        duration = float(selection["probe"]["duration_sec"])
        for evidence in row.get("evidence") or []:
            artifact_count += 1
            path = output_dir / evidence["artifact_path"]
            if not path.is_file():
                errors.append(f"Missing artifact {evidence['artifact_path']}")
            elif sha256_file(path) != evidence.get("artifact_sha256"):
                errors.append(f"Artifact hash mismatch {evidence['artifact_path']}")
            try:
                start = float(evidence["start_sec"])
                end = float(evidence["end_sec"])
                if start < 0 or end < start or end > duration + 0.1:
                    errors.append(f"Evidence out of bounds for {row['annotation_id']}")
            except (KeyError, TypeError, ValueError):
                errors.append(f"Invalid evidence interval for {row['annotation_id']}")

    for video_id, video_rows in by_video.items():
        for left_index, left in enumerate(video_rows):
            for right in video_rows[left_index + 1 :]:
                if any(
                    max(a, c) <= min(b, d)
                    for a, b in evidence_intervals(left)
                    for c, d in evidence_intervals(right)
                ):
                    errors.append(
                        f"Evidence overlap in video {video_id}: {left['annotation_id']} / {right['annotation_id']}"
                    )

    report = {
        "schema_version": "2.0",
        "benchmark": "videomme_long_finegrained_v2_core270",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "valid": not errors,
        "error_count": len(errors),
        "errors": errors,
        "record_count": len(rows),
        "legacy_count": legacy_count,
        "new_count": len(rows) - legacy_count,
        "artifact_count": artifact_count,
        "video_count": len(video_counts),
        "maximum_items_per_video": max(video_counts.values(), default=0),
        "per_domain": dict(sorted(Counter(row["content_domain"] for row in rows).items())),
        "per_capability": dict(sorted(Counter(row["primary_capability"] for row in rows).items())),
        "per_complexity": dict(sorted(band_counts.items())),
        "cell_counts": {
            f"{domain}/{capability}": cell_counts[(domain, capability)]
            for domain in DOMAINS
            for capability in CAPABILITIES
        },
        "release_gates": {
            "skill_evidence_verification": True,
            "query_only_required": False,
            "query_only_role": "post_freeze_baseline",
        },
    }
    return report


def statistics_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Video-MME 长视频细粒度 Benchmark V2-Core-270 统计",
        "",
        f"- 总题数：{report['record_count']}",
        f"- 新题：{report['new_count']}",
        f"- V1/V1.5 准入旧题：{report['legacy_count']}（query 未改写）",
        f"- 覆盖视频：{report['video_count']}",
        f"- 单视频最多题数：{report['maximum_items_per_video']}",
        "- Query-only：不作为发布准入；benchmark 冻结后作为 baseline 单独运行",
        "",
        "## 内容域",
        "",
    ]
    lines.extend(f"- {key}: {value}" for key, value in report["per_domain"].items())
    lines.extend(["", "## 核心能力", ""])
    lines.extend(f"- {key}: {value}" for key, value in report["per_capability"].items())
    lines.extend(["", "## 难度层级", ""])
    lines.extend(f"- {key}: {value}" for key, value in report["per_complexity"].items())
    lines.extend(["", "## 30 个配额单元", ""])
    lines.extend(f"- {key}: {value}" for key, value in report["cell_counts"].items())
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--legacy-artifact-root", type=Path, required=True)
    parser.add_argument("--legacy-selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    output_dir = args.output_dir.resolve()
    new_rows = list(iter_jsonl(run_root / "provisional_bundle_270" / "accepted_annotations.provisional.jsonl"))
    legacy_rows = list(iter_jsonl(run_root / "legacy_admission" / "admitted_legacy.jsonl"))
    legacy_source = {str(row["annotation_id"]): row for row in legacy_rows}
    rows = final_rows(new_rows, legacy_rows)

    selection_paths = [args.legacy_selection.resolve()] + sorted(
        run_root.glob("domains/*/selection.jsonl")
    )
    all_selections = load_selections(selection_paths)
    used_selections = [all_selections[str(row["video_id"])] for row in rows]
    used_selections = list({str(row["video_id"]): row for row in used_selections}.values())
    used_selections.sort(key=lambda row: (str(row.get("domain")), str(row["video_id"])))

    archive_artifacts(
        rows,
        output_dir,
        build_new_artifact_index(run_root),
        args.legacy_artifact_root.resolve(),
    )
    report = validate(rows, all_selections, output_dir, legacy_source)
    if not report["valid"]:
        write_json(output_dir / "accepted_validation.json", report)
        raise RuntimeError(f"Final validation failed with {report['error_count']} errors")

    eval_rows = [
        {
            "question_id": row["annotation_id"],
            "video_id": str(row["video_id"]),
            "video": Path(all_selections[str(row["video_id"])]["video_path"]).name,
            "question": row["question"],
            "answer": json.dumps(row["answer"].get("value"), ensure_ascii=False),
            "answer_spec": row["answer"],
            "type": row["primary_capability"],
            "source": "videomme_long_finegrained_v2_core270",
            "window": "total video",
            "evidence": row.get("evidence") or [],
        }
        for row in rows
    ]
    write_jsonl(output_dir / "accepted_annotations.jsonl", rows)
    write_jsonl(output_dir / "eval.jsonl", eval_rows)
    write_jsonl(output_dir / "selection_final.jsonl", used_selections)
    write_json(output_dir / "accepted_validation.json", report)
    (output_dir / "BENCHMARK_270_QUESTION_STATISTICS_ZH.md").write_text(
        statistics_markdown(report), encoding="utf-8"
    )
    release_files = (
        "accepted_annotations.jsonl",
        "eval.jsonl",
        "selection_final.jsonl",
        "accepted_validation.json",
        "BENCHMARK_270_QUESTION_STATISTICS_ZH.md",
    )
    write_json(
        output_dir / "release_manifest.json",
        {
            "schema_version": "1.0",
            "benchmark": "videomme_long_finegrained_v2_core270",
            "release_status": "frozen",
            "items": 270,
            "new_items": report["new_count"],
            "legacy_items": report["legacy_count"],
            "legacy_query_rewrite": False,
            "query_only_required_for_release": False,
            "query_only_role": "post_freeze_baseline",
            "files": {
                name: {"sha256": sha256_file(output_dir / name)}
                for name in release_files
            },
        },
    )
    print(json.dumps({"valid": True, "items": len(rows), "legacy": report["legacy_count"], "videos": report["video_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
