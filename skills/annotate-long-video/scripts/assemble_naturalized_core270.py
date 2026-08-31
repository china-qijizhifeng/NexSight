#!/usr/bin/env python3
"""Freeze admitted and replacement-selected annotations into one portable bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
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


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def answer_to_text(answer: dict[str, Any]) -> str:
    value = answer.get("value")
    kind = answer.get("kind")
    if kind == "boolean":
        return "yes" if value else "no"
    if kind == "ordered_list":
        return json.dumps(value, ensure_ascii=False)
    if kind in {"timestamp", "duration"} and isinstance(value, (int, float)):
        return f"{value}s"
    return str(value)


def normalized_question(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def resolve_artifact(
    evidence: dict[str, Any], roots: list[Path]
) -> tuple[Path, str]:
    reference = Path(str(evidence["artifact_path"]))
    expected = str(evidence["artifact_sha256"])
    candidates = [reference] if reference.is_absolute() else [root / reference for root in roots]
    existing = [path for path in candidates if path.is_file()]
    for path in existing:
        if sha256_file(path) == expected:
            return path, expected
    if existing:
        raise ValueError(f"No artifact candidate matches SHA for {reference}: {existing}")
    raise FileNotFoundError(f"Artifact not found for {reference} under {roots}")


def copy_evidence(
    row: dict[str, Any], roots: list[Path], output_dir: Path
) -> list[dict[str, Any]]:
    annotation_id = str(row["annotation_id"])
    video_id = str(row["video_id"])
    output: list[dict[str, Any]] = []
    for index, evidence in enumerate(row.get("evidence") or [], 1):
        source, expected = resolve_artifact(evidence, roots)
        suffix = source.suffix.lower() or ".jpg"
        relative = (
            Path("artifacts")
            / video_id
            / annotation_id
            / f"evidence_{index:02d}{suffix}"
        )
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file() or sha256_file(destination) != expected:
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            shutil.copy2(source, temporary)
            os.replace(temporary, destination)
        if sha256_file(destination) != expected:
            raise ValueError(f"Copied artifact hash mismatch: {destination}")
        output.append({**evidence, "artifact_path": str(relative)})
    if not output:
        raise ValueError(f"Annotation has no evidence: {annotation_id}")
    return output


def archive_review_artifacts(
    verification: dict[str, Any], annotation_id: str, output_dir: Path
) -> tuple[dict[str, Any], int]:
    archived = dict(verification)
    reviewers: list[dict[str, Any]] = []
    review_count = 0
    for index, source_reviewer in enumerate(verification.get("reviewers") or [], 1):
        reviewer = dict(source_reviewer)
        reference = reviewer.get("raw_review_path")
        expected = str(reviewer.get("raw_review_sha256") or "")
        if reference:
            source = Path(str(reference))
            if not source.is_file():
                raise FileNotFoundError(f"Review artifact not found: {source}")
            if expected and sha256_file(source) != expected:
                raise ValueError(f"Review artifact hash mismatch: {source}")
            relative = Path("reviews") / annotation_id / f"review_{index:02d}.json"
            destination = output_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            source_hash = sha256_file(source)
            if not destination.is_file() or sha256_file(destination) != source_hash:
                temporary = destination.with_suffix(destination.suffix + ".tmp")
                shutil.copy2(source, temporary)
                os.replace(temporary, destination)
            reviewer["raw_review_path"] = relative.as_posix()
            reviewer["raw_review_sha256"] = source_hash
            review_count += 1
        reviewers.append(reviewer)
    archived["reviewers"] = reviewers
    return archived, review_count


def prune_unreferenced_artifacts(rows: list[dict[str, Any]], output_dir: Path) -> int:
    expected = set()
    for row in rows:
        expected.update(
            str(item["artifact_path"]) for item in row.get("evidence") or []
        )
        expected.update(
            str(review["raw_review_path"])
            for review in (row.get("verification") or {}).get("reviewers") or []
            if review.get("raw_review_path")
        )
    removed = 0
    for directory_name in ("artifacts", "reviews"):
        root = output_dir / directory_name
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.relative_to(output_dir).as_posix() not in expected:
                path.unlink()
                removed += 1
        for path in sorted(root.rglob("*"), reverse=True):
            if path.is_dir():
                try:
                    path.rmdir()
                except OSError:
                    pass
    return removed


def accepted_verification(value: Any, accepted_at: str) -> dict[str, Any]:
    verification = dict(value or {})
    previous_status = verification.get("status")
    verification["status"] = "accepted"
    verification["acceptance"] = {
        "accepted_at": accepted_at,
        "basis": "query-only PASS plus clean blind evidence review or admitted clean review",
        "pre_acceptance_status": previous_status,
        "rule_version": "naturalized-core270-final-assembly-v1",
    }
    return verification


def validate_matrix(rows: list[dict[str, Any]]) -> dict[str, Any]:
    issues: list[str] = []
    annotation_ids = [str(row["annotation_id"]) for row in rows]
    if len(rows) != 270:
        issues.append(f"expected 270 rows, found {len(rows)}")
    if len(set(annotation_ids)) != len(annotation_ids):
        issues.append("duplicate annotation IDs")
    questions = [normalized_question(row.get("question")) for row in rows]
    if len(set(questions)) != len(questions):
        issues.append("duplicate normalized questions")

    domain_counts = Counter(str(row["content_domain"]) for row in rows)
    capability_counts = Counter(str(row["primary_capability"]) for row in rows)
    cell_counts = Counter(
        (str(row["content_domain"]), str(row["primary_capability"])) for row in rows
    )
    video_counts = Counter(str(row["video_id"]) for row in rows)
    video_capabilities = Counter(
        (str(row["video_id"]), str(row["primary_capability"])) for row in rows
    )
    for domain in DOMAINS:
        if domain_counts[domain] != 54:
            issues.append(f"domain {domain} has {domain_counts[domain]}, expected 54")
    for capability in CAPABILITIES:
        if capability_counts[capability] != 45:
            issues.append(
                f"capability {capability} has {capability_counts[capability]}, expected 45"
            )
    for domain in DOMAINS:
        for capability in CAPABILITIES:
            if cell_counts[(domain, capability)] != 9:
                issues.append(
                    f"cell {domain}/{capability} has {cell_counts[(domain, capability)]}, expected 9"
                )
    if max(video_counts.values(), default=0) > 3:
        issues.append("a video has more than three questions")
    duplicate_video_capabilities = [
        {"video_id": video_id, "capability": capability, "count": count}
        for (video_id, capability), count in video_capabilities.items()
        if count > 1
    ]
    if duplicate_video_capabilities:
        issues.append("duplicate capability on the same video")
    return {
        "valid": not issues,
        "issues": issues,
        "record_count": len(rows),
        "video_count": len(video_counts),
        "maximum_items_per_video": max(video_counts.values(), default=0),
        "per_video_item_count_distribution": dict(sorted(Counter(video_counts.values()).items())),
        "per_domain": dict(sorted(domain_counts.items())),
        "per_capability": dict(sorted(capability_counts.items())),
        "per_complexity": dict(
            sorted(Counter(str(row["complexity_band"]) for row in rows).items())
        ),
        "cell_counts": {
            f"{domain}/{capability}": cell_counts[(domain, capability)]
            for domain in DOMAINS
            for capability in CAPABILITIES
        },
        "duplicate_video_capabilities": duplicate_video_capabilities,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admitted", type=Path, required=True)
    parser.add_argument("--admitted-artifact-root", type=Path, required=True)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--selection", type=Path, action="append", required=True)
    parser.add_argument(
        "--candidate-source",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("ANNOTATIONS", "ARTIFACT_ROOT"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    admitted_path = args.admitted.resolve()
    admitted_artifact_root = args.admitted_artifact_root.resolve()
    selected_path = args.selected.resolve()
    gaps_path = args.gaps.resolve()
    output_dir = args.output_dir.resolve()
    accepted_at = datetime.now(timezone.utc).isoformat()

    gaps = {str(row["annotation_id"]): row for row in iter_jsonl(gaps_path)}
    selections: dict[str, dict[str, Any]] = {}
    selection_paths = [path.resolve() for path in args.selection]
    for path in selection_paths:
        for row in iter_jsonl(path):
            video_id = str(row["video_id"])
            if video_id in selections and selections[video_id] != row:
                raise ValueError(f"Conflicting selection rows for video {video_id}")
            selections[video_id] = row

    candidate_roots: dict[str, list[Path]] = {}
    source_paths: dict[str, list[str]] = {}
    candidate_sources = [
        (values[0].resolve(), values[1].resolve()) for values in args.candidate_source
    ]
    for annotations_path, artifact_root in candidate_sources:
        for row in iter_jsonl(annotations_path):
            candidate_id = str(row["candidate_id"])
            candidate_roots.setdefault(candidate_id, []).append(artifact_root)
            source_paths.setdefault(candidate_id, []).append(str(annotations_path))

    admitted = list(iter_jsonl(admitted_path))
    selected = list(iter_jsonl(selected_path))
    rows: list[dict[str, Any]] = []
    review_artifact_count = 0
    for row in admitted:
        updated = {
            **row,
            "verification": accepted_verification(row.get("verification"), accepted_at),
        }
        updated["verification"], archived_count = archive_review_artifacts(
            updated["verification"], str(updated["annotation_id"]), output_dir
        )
        review_artifact_count += archived_count
        updated["evidence"] = copy_evidence(
            updated, [admitted_artifact_root], output_dir
        )
        rows.append(updated)

    for row in selected:
        target = row.get("replacement_target") or {}
        annotation_id = str(target.get("annotation_id") or "")
        if annotation_id not in gaps:
            raise ValueError(f"Unknown replacement target: {annotation_id}")
        candidate_id = str(row["candidate_id"])
        roots = candidate_roots.get(candidate_id) or []
        if not roots:
            raise ValueError(f"No candidate artifact source for {candidate_id}")
        gap = gaps[annotation_id]
        provenance = dict(row.get("provenance") or {})
        provenance["final_assembly"] = {
            "replacement_target": target,
            "source_candidate_id": candidate_id,
            "source_candidate_files": source_paths[candidate_id],
            "assembled_at": accepted_at,
            "rule_version": "naturalized-core270-final-assembly-v1",
        }
        updated = {
            **row,
            "annotation_id": annotation_id,
            "content_domain": gap["content_domain"],
            "primary_capability": gap["primary_capability"],
            "task_type": gap["task_type"],
            "complexity_band": gap["complexity_band"],
            "provenance": provenance,
            "verification": accepted_verification(row.get("verification"), accepted_at),
        }
        updated.pop("replacement_target", None)
        updated["verification"], archived_count = archive_review_artifacts(
            updated["verification"], annotation_id, output_dir
        )
        review_artifact_count += archived_count
        updated["evidence"] = copy_evidence(updated, roots, output_dir)
        rows.append(updated)

    rows.sort(key=lambda row: str(row["annotation_id"]))
    pruned_artifact_count = prune_unreferenced_artifacts(rows, output_dir)
    report = validate_matrix(rows)
    if not report["valid"]:
        atomic_write_json(output_dir / "assembly_validation.json", report)
        raise ValueError(f"Final matrix validation failed: {report['issues']}")

    used_video_ids = {str(row["video_id"]) for row in rows}
    missing_selections = sorted(used_video_ids - set(selections))
    if missing_selections:
        raise ValueError(f"Missing selection rows: {missing_selections}")
    selection_rows = [selections[video_id] for video_id in used_video_ids]
    selection_rows.sort(key=lambda row: (str(row.get("domain")), str(row["video_id"])))
    eval_rows = []
    for row in rows:
        source = selections[str(row["video_id"])]
        eval_rows.append(
            {
                "question_id": row["annotation_id"],
                "video_id": str(row["video_id"]),
                "video": Path(source["video_path"]).name,
                "question": row["question"],
                "answer": answer_to_text(row["answer"]),
                "answer_spec": row["answer"],
                "type": row["primary_capability"],
                "source": "videomme_long_finegrained_v2_core270_naturalized",
                "window": "total video",
                "evidence": row.get("evidence") or [],
            }
        )

    annotations_output = output_dir / "accepted_annotations.jsonl"
    eval_output = output_dir / "eval.jsonl"
    selection_output = output_dir / "selection_final.jsonl"
    atomic_write_jsonl(annotations_output, rows)
    atomic_write_jsonl(eval_output, eval_rows)
    atomic_write_jsonl(selection_output, selection_rows)
    atomic_write_json(output_dir / "assembly_validation.json", report)
    manifest = {
        "schema_version": "1.0",
        "run_type": "naturalized_core270_final_assembly",
        "created_at": accepted_at,
        "admitted_count": len(admitted),
        "replacement_count": len(selected),
        "annotation_count": len(rows),
        "video_count": len(selection_rows),
        "artifact_count": sum(len(row.get("evidence") or []) for row in rows),
        "review_artifact_count": review_artifact_count,
        "pruned_artifact_count": pruned_artifact_count,
        "inputs": {
            "admitted": {"path": str(admitted_path), "sha256": sha256_file(admitted_path)},
            "selected": {"path": str(selected_path), "sha256": sha256_file(selected_path)},
            "gaps": {"path": str(gaps_path), "sha256": sha256_file(gaps_path)},
            "admitted_artifact_root": str(admitted_artifact_root),
            "selections": [
                {"path": str(path), "sha256": sha256_file(path)} for path in selection_paths
            ],
            "candidate_sources": [
                {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "artifact_root": str(root),
                }
                for path, root in candidate_sources
            ],
        },
        "files": {
            "accepted_annotations.jsonl": sha256_file(annotations_output),
            "eval.jsonl": sha256_file(eval_output),
            "selection_final.jsonl": sha256_file(selection_output),
            "assembly_validation.json": sha256_file(output_dir / "assembly_validation.json"),
        },
    }
    atomic_write_json(output_dir / "assembly_manifest.json", manifest)
    print(
        json.dumps(
            {
                "valid": True,
                "annotations": len(rows),
                "videos": len(selection_rows),
                "artifacts": manifest["artifact_count"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
