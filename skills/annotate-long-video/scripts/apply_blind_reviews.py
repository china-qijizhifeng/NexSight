#!/usr/bin/env python3
"""Apply auditable blind visual-review decisions to model-verified candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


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
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temp, path)


def normalize_text(value: Any) -> str:
    text = " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))
    return re.sub(r"^(a|an|the) ", "", text)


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
        try:
            tolerance = float(expected.get("tolerance") or 0)
            return abs(float(actual_value) - float(expected_value)) <= tolerance
        except (TypeError, ValueError):
            return False
    if kind == "boolean":
        return isinstance(actual_value, bool) and actual_value is expected_value
    if kind == "ordered_list":
        if not isinstance(expected_value, list) or not isinstance(actual_value, list):
            return False
        return [normalize_text(x) for x in expected_value] == [
            normalize_text(x) for x in actual_value
        ]
    return normalize_text(expected_value) == normalize_text(actual_value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    candidates_path = args.candidates.resolve()
    decisions_path = args.decisions.resolve()
    artifact_root = args.artifact_root.resolve()
    output_dir = args.output_dir.resolve()
    candidates = {
        str(x["candidate_id"]): x for x in iter_jsonl(candidates_path)
    }
    decisions: dict[str, dict[str, Any]] = {}
    for decision in iter_jsonl(decisions_path):
        candidate_id = str(decision.get("candidate_id") or "")
        if candidate_id in decisions:
            raise ValueError(f"Duplicate decision for {candidate_id}")
        decisions[candidate_id] = decision
    unknown = sorted(set(decisions) - set(candidates))
    if unknown:
        raise ValueError(f"Decisions reference unknown candidates: {unknown}")

    accepted_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for candidate_id, candidate in sorted(candidates.items()):
        decision = decisions.get(candidate_id)
        if decision is None:
            continue
        try:
            if decision.get("reviewer_type") not in {"human", "codex_visual"}:
                raise ValueError("Reviewer type must be human or codex_visual")
            if decision.get("blind_review") is not True:
                raise ValueError("Decision must declare blind_review=true")
            if decision.get("verdict") not in {"supported", "reject"}:
                raise ValueError("Verdict must be supported or reject")
            expected_hashes = [x["artifact_sha256"] for x in candidate["evidence"]]
            if decision.get("artifact_sha256") != expected_hashes:
                raise ValueError("Decision artifact hashes do not match candidate evidence")
            for evidence in candidate["evidence"]:
                path = Path(evidence["artifact_path"])
                if not path.is_absolute():
                    path = artifact_root / path
                if sha256_file(path) != evidence["artifact_sha256"]:
                    raise ValueError(f"Evidence artifact hash mismatch: {path}")
            if decision["verdict"] == "reject":
                rejected.append(
                    {
                        "candidate_id": candidate_id,
                        "video_id": candidate["video_id"],
                        "reason_code": decision.get("reason_code", "ambiguous_answer"),
                        "notes": decision.get("notes", ""),
                        "decision": decision,
                    }
                )
                continue
            if (candidate.get("verification") or {}).get("status") != "model_verified":
                raise ValueError("Supported visual review requires prior model_verified status")
            reconstructed = decision.get("reconstructed_answer")
            if not isinstance(reconstructed, dict):
                raise ValueError("Supported decision must include reconstructed_answer")
            if not answers_match(candidate["answer"], reconstructed):
                raise ValueError("Blind reconstructed answer does not match draft answer")
            review = {
                "reviewer_type": decision["reviewer_type"],
                "reviewer_id": decision.get("reviewer_id", "unspecified"),
                "blind_review": True,
                "verdict": "supported",
                "reconstructed_answer": reconstructed,
                "artifact_sha256": expected_hashes,
                "adjacent_negative_check": decision.get("adjacent_negative_check"),
                "long_video_requirement_valid": decision.get(
                    "long_video_requirement_valid"
                ),
                "notes": decision.get("notes", ""),
                "reviewed_at": decision.get("reviewed_at")
                or datetime.now(timezone.utc).isoformat(),
            }
            if review["adjacent_negative_check"] is not True:
                raise ValueError("Supported decision must pass adjacent_negative_check")
            if review["long_video_requirement_valid"] is not True:
                raise ValueError("Supported decision must validate long-video requirement")
            previous = candidate.get("verification") or {}
            accepted_by_video[str(candidate["video_id"])].append(
                {
                    **candidate,
                    "verification": {
                        "status": "accepted",
                        "reviewers": list(previous.get("reviewers") or []) + [review],
                        "notes": decision.get("notes", ""),
                    },
                }
            )
        except Exception as exc:
            errors.append(
                {
                    "candidate_id": candidate_id,
                    "video_id": candidate.get("video_id"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    accepted: list[dict[str, Any]] = []
    for video_id in sorted(accepted_by_video):
        values = sorted(accepted_by_video[video_id], key=lambda x: x["candidate_id"])
        for index, value in enumerate(values, 1):
            output = dict(value)
            output["schema_version"] = "1.0"
            output["annotation_id"] = f"vmmfg_{video_id}_{index:02d}"
            output.pop("candidate_id", None)
            accepted.append(output)
    accepted_path = output_dir / "accepted_annotations.jsonl"
    rejected_path = output_dir / "rejected_reviews.jsonl"
    atomic_write_jsonl(accepted_path, accepted)
    atomic_write_jsonl(rejected_path, rejected)
    manifest = {
        "schema_version": "1.0",
        "run_type": "apply_blind_visual_reviews",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "candidates_path": str(candidates_path),
        "candidates_sha256": sha256_file(candidates_path),
        "decisions_path": str(decisions_path),
        "decisions_sha256": sha256_file(decisions_path),
        "script_sha256": sha256_file(Path(__file__)),
        "decision_count": len(decisions),
        "accepted_count": len(accepted),
        "accepted_video_count": len(accepted_by_video),
        "rejected_count": len(rejected),
        "error_count": len(errors),
        "accepted_path": str(accepted_path),
        "accepted_sha256": sha256_file(accepted_path),
        "rejected_path": str(rejected_path),
        "rejected_sha256": sha256_file(rejected_path),
        "errors": errors,
    }
    atomic_write_json(output_dir / "review_run.json", manifest)
    print(
        json.dumps(
            {
                "decisions": len(decisions),
                "accepted": len(accepted),
                "videos": len(accepted_by_video),
                "rejected": len(rejected),
                "errors": len(errors),
            }
        )
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
