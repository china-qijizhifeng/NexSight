"""Deterministically score LVBench predictions with official capability slices."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from nexsight.answer_grading import extract_choice_label


OFFICIAL_CATEGORY_NAMES = {
    "key information retrieval": "KIR",
    "event understanding": "EU",
    "summarization": "Sum",
    "entity recognition": "ER",
    "reasoning": "Rea",
    "temporal grounding": "TG",
}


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


def _question_types(record: dict[str, Any]) -> list[str]:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    value = metadata.get("question_types")
    if isinstance(value, list):
        result = [str(item).strip() for item in value if str(item).strip()]
        if result:
            return result
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return ["unknown"]


def _video_type(record: dict[str, Any]) -> str:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return str(metadata.get("video_type", "unknown"))


def score_predictions(
    manifest: Iterable[dict[str, Any]],
    predictions: Iterable[dict[str, Any]],
    *,
    prediction_field: str = "pred_answer",
) -> dict[str, Any]:
    """Score latest predictions by official LVBench uid.

    ``accuracy`` is the strict NexSight metric over all manifest questions.
    ``official_accuracy`` matches LVBench's upstream ``compute_accuracy``
    denominator over submitted predictions. They are identical for a complete
    run, while the strict metric prevents partial runs from looking inflated.
    """

    records = list(manifest)
    record_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        question_id = str(record.get("question_id", "")).strip()
        if not question_id:
            raise ValueError("Every LVBench record must have a non-empty question_id")
        if question_id in record_by_id:
            raise ValueError(f"Duplicate manifest question_id: {question_id}")
        record_by_id[question_id] = record

    latest: dict[str, dict[str, Any]] = {}
    for prediction in predictions:
        question_id = str(prediction.get("question_id", "")).strip()
        if question_id:
            latest[question_id] = prediction

    strict_question_types: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    strict_video_types: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    official_question_types: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    official_video_types: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    correct = 0
    completed = 0
    submitted = 0
    invalid = 0
    errors = 0
    missing_question_ids: list[str] = []
    error_question_ids: list[str] = []

    for record in records:
        question_id = str(record["question_id"])
        prediction = latest.get(question_id)
        submitted_prediction = prediction is not None and prediction.get("status") in {None, "ok"}
        predicted_label = None
        if prediction is None:
            missing_question_ids.append(question_id)
        else:
            completed += 1
            if prediction.get("status") not in {None, "ok"}:
                errors += 1
                error_question_ids.append(question_id)
            else:
                submitted += 1
                predicted_label = extract_choice_label(prediction.get(prediction_field))
                if predicted_label is None:
                    invalid += 1

        expected_label = str(record.get("answer", "")).upper().strip()
        is_correct = predicted_label == expected_label
        correct += int(is_correct)
        question_types = _question_types(record)
        video_type = _video_type(record)

        for question_type in question_types:
            strict_question_types[question_type][0] += int(is_correct)
            strict_question_types[question_type][1] += 1
            if submitted_prediction:
                official_question_types[question_type][0] += int(is_correct)
                official_question_types[question_type][1] += 1
        strict_video_types[video_type][0] += int(is_correct)
        strict_video_types[video_type][1] += 1
        if submitted_prediction:
            official_video_types[video_type][0] += int(is_correct)
            official_video_types[video_type][1] += 1

    total = len(records)
    unknown_prediction_ids = sorted(set(latest) - set(record_by_id))
    return {
        "schema_version": "lvbench-score-v1",
        "benchmark": "LVBench",
        "total": total,
        "completed": completed,
        "submitted": submitted,
        "missing": len(missing_question_ids),
        "errors": errors,
        "invalid": invalid,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "official_accuracy": correct / submitted if submitted else 0.0,
        "by_question_type": _bucket_summary(strict_question_types),
        "by_video_type": _bucket_summary(strict_video_types),
        "official_by_question_type": _bucket_summary(official_question_types),
        "official_by_video_type": _bucket_summary(official_video_types),
        "missing_question_ids": missing_question_ids,
        "error_question_ids": error_question_ids,
        "unknown_prediction_ids": unknown_prediction_ids,
        "grading": {
            "prediction_field": prediction_field,
            "method": "deterministic_choice_label",
            "llm_judge": False,
            "latest_prediction_wins": True,
            "strict_denominator_includes_missing_and_errors": True,
            "official_denominator": "submitted_predictions",
            "multi_label_question_types": True,
        },
    }


def leaderboard_result(summary: dict[str, Any]) -> dict[str, float]:
    """Build the result.json payload expected by the official leaderboard."""

    categories = summary.get("official_by_question_type") or {}
    result = {
        short_name: float((categories.get(long_name) or {}).get("accuracy", 0.0))
        for long_name, short_name in OFFICIAL_CATEGORY_NAMES.items()
    }
    result["Overall"] = float(summary.get("official_accuracy", 0.0))
    return result


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="LVBench JSONL manifest")
    parser.add_argument("--predictions", type=Path, required=True, help="NexSight predictions JSONL")
    parser.add_argument("--summary-out", type=Path, help="Optional full JSON summary")
    parser.add_argument("--leaderboard-out", type=Path, help="Optional official result.json payload")
    parser.add_argument("--prediction-field", default="pred_answer")
    args = parser.parse_args()

    summary = score_predictions(
        iter_jsonl(args.data.resolve()),
        iter_jsonl(args.predictions.resolve()),
        prediction_field=args.prediction_field,
    )
    if args.summary_out:
        atomic_write_json(args.summary_out.resolve(), summary)
    if args.leaderboard_out:
        atomic_write_json(args.leaderboard_out.resolve(), leaderboard_result(summary))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["missing"] == 0 and summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
