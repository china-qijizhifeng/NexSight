"""Deterministically score Video-MME multiple-choice predictions."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from nexsight.answer_grading import extract_choice_label


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield value


def _bucket_summary(counts: dict[str, list[int]]) -> dict[str, dict[str, int | float]]:
    return {
        key: {
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total else 0.0,
        }
        for key, (correct, total) in sorted(counts.items())
    }


def score_predictions(
    manifest: Iterable[dict[str, Any]],
    predictions: Iterable[dict[str, Any]],
    *,
    prediction_field: str = "pred_answer",
) -> dict[str, Any]:
    """Join latest predictions by question id and compute official-style accuracy slices."""

    records = list(manifest)
    record_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        question_id = str(record.get("question_id", "")).strip()
        if not question_id:
            raise ValueError("Every Video-MME record must have a non-empty question_id")
        if question_id in record_by_id:
            raise ValueError(f"Duplicate manifest question_id: {question_id}")
        record_by_id[question_id] = record

    latest: dict[str, dict[str, Any]] = {}
    for prediction in predictions:
        question_id = str(prediction.get("question_id", "")).strip()
        if question_id:
            latest[question_id] = prediction

    breakdowns: dict[str, dict[str, list[int]]] = {
        "duration": defaultdict(lambda: [0, 0]),
        "domain": defaultdict(lambda: [0, 0]),
        "sub_category": defaultdict(lambda: [0, 0]),
        "task_type": defaultdict(lambda: [0, 0]),
    }
    correct = 0
    completed = 0
    invalid = 0
    missing_question_ids: list[str] = []

    for record in records:
        question_id = str(record["question_id"])
        prediction = latest.get(question_id)
        predicted_label = None
        if prediction is None:
            missing_question_ids.append(question_id)
        elif prediction.get("status") not in {None, "ok"}:
            completed += 1
        else:
            completed += 1
            predicted_label = extract_choice_label(prediction.get(prediction_field))
            if predicted_label is None:
                invalid += 1

        expected_label = str(record.get("answer", "")).upper().strip()
        is_correct = predicted_label == expected_label
        correct += int(is_correct)

        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        dimensions = {
            "duration": str(metadata.get("duration", "unknown")),
            "domain": str(metadata.get("domain", "unknown")),
            "sub_category": str(metadata.get("sub_category", "unknown")),
            "task_type": str(record.get("type", "unknown")),
        }
        for dimension, key in dimensions.items():
            breakdowns[dimension][key][0] += int(is_correct)
            breakdowns[dimension][key][1] += 1

    total = len(records)
    unknown_prediction_ids = sorted(set(latest) - set(record_by_id))
    return {
        "schema_version": "videomme-score-v1",
        "benchmark": "Video-MME",
        "total": total,
        "completed": completed,
        "missing": len(missing_question_ids),
        "invalid": invalid,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "by_duration": _bucket_summary(breakdowns["duration"]),
        "by_domain": _bucket_summary(breakdowns["domain"]),
        "by_sub_category": _bucket_summary(breakdowns["sub_category"]),
        "by_task_type": _bucket_summary(breakdowns["task_type"]),
        "missing_question_ids": missing_question_ids,
        "unknown_prediction_ids": unknown_prediction_ids,
        "grading": {
            "prediction_field": prediction_field,
            "method": "deterministic_choice_label",
            "llm_judge": False,
            "denominator_includes_missing": True,
            "latest_prediction_wins": True,
        },
    }


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Video-MME JSONL manifest")
    parser.add_argument("--predictions", type=Path, required=True, help="NexSight predictions JSONL")
    parser.add_argument("--summary-out", type=Path, help="Optional JSON output path")
    parser.add_argument("--prediction-field", default="pred_answer")
    args = parser.parse_args()

    summary = score_predictions(
        iter_jsonl(args.data.resolve()),
        iter_jsonl(args.predictions.resolve()),
        prediction_field=args.prediction_field,
    )
    if args.summary_out:
        atomic_write_json(args.summary_out.resolve(), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["missing"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
