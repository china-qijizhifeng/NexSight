#!/usr/bin/env python3
"""Assemble a quota-balanced provisional V2-Core-270 bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


DOMAINS = {
    "artistic_performance": "Artistic Performance",
    "film_television": "Film & Television",
    "knowledge": "Knowledge",
    "life_record": "Life Record",
    "sports_competition": "Sports Competition",
}
CAPABILITIES = (
    "unlocalized_fact_retrieval",
    "event_order",
    "cross_window_count",
    "identity_tracking",
    "state_attribute_change",
    "temporal_boundary",
)
TARGET_PER_CELL = 9
MAX_PER_VIDEO = 3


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


def normalized_question(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def evidence_intervals(row: dict[str, Any]) -> list[tuple[float, float]]:
    output = []
    for item in row.get("evidence") or []:
        try:
            start = float(item.get("claimed_start_sec", item.get("start_sec")))
            end = float(item.get("claimed_end_sec", item.get("end_sec")))
        except (TypeError, ValueError):
            continue
        output.append((min(start, end), max(start, end)))
    return output


def overlaps(left: list[tuple[float, float]], right: list[tuple[float, float]]) -> bool:
    return any(max(a, c) <= min(b, d) for a, b in left for c, d in right)


def confidence_score(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return {"high": 1.0, "medium": 0.6, "low": 0.2}.get(str(value).lower(), 0.5)


def quality_score(row: dict[str, Any], source_tag: str) -> float:
    verification = row.get("verification") or {}
    reconciled = bool(verification.get("answer_reconciliation"))
    score = 4.0 if not reconciled else 3.2
    score += confidence_score(row.get("confidence"))
    score += min(1.0, len(row.get("evidence") or []) / 5)
    if source_tag == "temporal_prompt_v2" or source_tag.startswith("scoped_count_"):
        score += 0.4
    question = str(row.get("question") or "")
    if re.search(r"\b(evidence|window|widely separated|timestamped)\b", question, re.I):
        score -= 2.0
    return score


def difficulty_score(row: dict[str, Any]) -> float:
    intervals = evidence_intervals(row)
    if not intervals:
        return 0.0
    span = max(end for _, end in intervals) - min(start for start, _ in intervals)
    return math.log1p(max(0.0, span)) + 0.7 * len(intervals)


def source_paths(domain_root: Path, capability: str) -> list[tuple[str, Path]]:
    paths = [
        (
            "base",
            domain_root
            / "model_runs"
            / f"verification_{capability}"
            / "reconciled_candidates.jsonl",
        )
    ]
    if capability == "temporal_boundary":
        paths.append(
            (
                "temporal_prompt_v2",
                domain_root
                / "temporal_refinement"
                / "verification_prompt_v2"
                / "reconciled_candidates.jsonl",
            )
        )
    if capability == "cross_window_count":
        for count_path in sorted(
            domain_root.glob(
                "scoped_count_*/verification/reconciled_candidates.jsonl"
            )
        ):
            paths.append((count_path.parents[1].name, count_path))
    return paths


def load_pool(run_root: Path) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[str, str]]:
    pool: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    video_names: dict[str, str] = {}
    for slug, domain in DOMAINS.items():
        domain_root = run_root / "domains" / slug
        for selection in iter_jsonl(domain_root / "selection.jsonl"):
            video_names[str(selection["video_id"])] = Path(selection["video_path"]).name
        for capability in CAPABILITIES:
            seen_questions: set[str] = set()
            for source_tag, path in source_paths(domain_root, capability):
                if not path.is_file():
                    continue
                for row in iter_jsonl(path):
                    if (row.get("verification") or {}).get("status") != "model_verified":
                        continue
                    question_key = normalized_question(row.get("question"))
                    if not question_key or question_key in seen_questions:
                        continue
                    seen_questions.add(question_key)
                    pool[(domain, capability)].append(
                        {
                            **row,
                            "_assembly": {
                                "source_tag": source_tag,
                                "source_path": str(path.resolve()),
                                "source_candidate_id": row.get("candidate_id"),
                                "quality_score": quality_score(row, source_tag),
                            },
                        }
                    )
    return pool, video_names


def select_domain(
    domain: str,
    pool: dict[tuple[str, str], list[dict[str, Any]]],
    seed: str,
) -> list[dict[str, Any]]:
    capabilities = sorted(
        CAPABILITIES,
        key=lambda capability: len(
            {str(row["video_id"]) for row in pool[(domain, capability)]}
        ),
    )
    best: list[dict[str, Any]] = []
    for attempt in range(500):
        rng = random.Random(f"{seed}:{domain}:{attempt}")
        selected: list[dict[str, Any]] = []
        video_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        failed = False
        for capability in capabilities:
            candidates = list(pool[(domain, capability)])
            candidates.sort(
                key=lambda row: (
                    row["_assembly"]["quality_score"] + rng.uniform(-0.8, 0.8),
                    difficulty_score(row),
                ),
                reverse=True,
            )
            cell: list[dict[str, Any]] = []
            for row in candidates:
                video_id = str(row["video_id"])
                existing = video_rows[video_id]
                if len(existing) >= MAX_PER_VIDEO:
                    continue
                if any(x["primary_capability"] == capability for x in existing):
                    continue
                intervals = evidence_intervals(row)
                if any(overlaps(intervals, evidence_intervals(x)) for x in existing):
                    continue
                cell.append(row)
                existing.append(row)
                if len(cell) == TARGET_PER_CELL:
                    break
            selected.extend(cell)
            if len(cell) != TARGET_PER_CELL:
                failed = True
                break
        if len(selected) > len(best):
            best = selected
        if not failed and len(selected) == len(CAPABILITIES) * TARGET_PER_CELL:
            return selected
    counts = Counter(row["primary_capability"] for row in best)
    raise RuntimeError(f"Could not satisfy strict quota for {domain}: {dict(counts)}")


def answer_text(answer: dict[str, Any]) -> str:
    return json.dumps(answer.get("value"), ensure_ascii=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", default="v2-core270-provisional-assembly-v1")
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    output_dir = args.output_dir.resolve()
    pool, video_names = load_pool(run_root)
    capacity = {
        f"{domain}/{capability}": len(pool[(domain, capability)])
        for domain in DOMAINS.values()
        for capability in CAPABILITIES
    }
    selected: list[dict[str, Any]] = []
    for domain in DOMAINS.values():
        selected.extend(select_domain(domain, pool, args.seed))

    capability_codes = {
        "unlocalized_fact_retrieval": "fact",
        "event_order": "order",
        "cross_window_count": "count",
        "identity_tracking": "identity",
        "state_attribute_change": "state",
        "temporal_boundary": "boundary",
    }
    domain_codes = {value: key for key, value in DOMAINS.items()}
    final_rows: list[dict[str, Any]] = []
    for domain in DOMAINS.values():
        for capability in CAPABILITIES:
            cell = [
                row
                for row in selected
                if row["primary_capability"] == capability
                and any(
                    row in pool[(domain, capability)]
                    for _ in [0]
                )
            ]
            cell.sort(key=difficulty_score)
            if len(cell) != TARGET_PER_CELL:
                raise RuntimeError(f"Internal cell error: {domain}/{capability}={len(cell)}")
            bands = ["core"] * 3 + ["challenging"] * 3 + ["stress"] * 3
            for index, (row, band) in enumerate(zip(cell, bands), 1):
                assembly = row.pop("_assembly")
                annotation_id = (
                    f"vmmv2_{domain_codes[domain]}_{capability_codes[capability]}_{index:02d}"
                )
                final_rows.append(
                    {
                        **row,
                        "schema_version": "2.0-provisional",
                        "annotation_id": annotation_id,
                        "content_domain": domain,
                        "complexity_band": band,
                        "provenance": {
                            **(row.get("provenance") or {}),
                            "assembly": {
                                **assembly,
                                "assembly_seed": args.seed,
                                "legacy": False,
                            },
                        },
                    }
                )

    final_rows.sort(key=lambda row: row["annotation_id"])
    if len(final_rows) != 270:
        raise RuntimeError(f"Expected 270 rows, got {len(final_rows)}")
    atomic_write_jsonl(output_dir / "accepted_annotations.provisional.jsonl", final_rows)
    eval_rows = [
        {
            "question_id": row["annotation_id"],
            "video_id": str(row["video_id"]),
            "video": video_names[str(row["video_id"])],
            "question": row["question"],
            "answer": answer_text(row["answer"]),
            "answer_spec": row["answer"],
            "type": row["primary_capability"],
            "source": "videomme_long_finegrained_v2_core270_provisional",
            "window": "total video",
            "evidence": row.get("evidence") or [],
        }
        for row in final_rows
    ]
    atomic_write_jsonl(output_dir / "eval.provisional.jsonl", eval_rows)
    report = {
        "status": "provisional_all_new",
        "items": len(final_rows),
        "capacity": capacity,
        "per_domain": dict(Counter(row["content_domain"] for row in final_rows)),
        "per_capability": dict(
            Counter(row["primary_capability"] for row in final_rows)
        ),
        "per_complexity": dict(Counter(row["complexity_band"] for row in final_rows)),
        "per_video": dict(Counter(str(row["video_id"]) for row in final_rows)),
        "maximum_items_per_video": max(
            Counter(str(row["video_id"]) for row in final_rows).values()
        ),
        "seed": args.seed,
    }
    atomic_write_json(output_dir / "assembly_report.provisional.json", report)
    print(json.dumps({"items": len(final_rows), "output_dir": str(output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
