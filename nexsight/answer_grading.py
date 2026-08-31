#!/usr/bin/env python3
"""Shared deterministic grading for fine-grained video benchmark answers.

Both direct and agent evaluations must use :func:`answer_spec_judge` as their
primary metric. The grader tolerates harmless natural-language formatting
while remaining type-aware and deterministic.
"""

from __future__ import annotations

import re
from typing import Any


ALNUM_CN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")
TIME_UNIT_RE = re.compile(r"(秒|sec(?:ond)?s?|\bs\b|分钟|min(?:ute)?s?)", re.IGNORECASE)
TIME_HINT_RE = re.compile(r"(用秒数作答|什么时刻|何时|timestamp|回答时间|首次出现|首次离开|首次驶出)", re.IGNORECASE)


def normalize_alnum_cn(text: str) -> str:
    """Normalize casing, whitespace, and punctuation without fuzzy matching."""

    return "".join(ALNUM_CN_RE.findall(text or "")).lower()


def flatten_answer_values(value: Any) -> list[Any]:
    """Flatten nested answer lists while preserving canonical order."""

    if isinstance(value, list):
        flattened: list[Any] = []
        for item in value:
            flattened.extend(flatten_answer_values(item))
        return flattened
    return [value]


def effective_answer_spec(record: dict[str, Any]) -> dict[str, Any]:
    """Return a typed answer spec, falling back to the legacy plain answer."""

    answer_spec = record.get("answer_spec")
    if isinstance(answer_spec, dict) and "value" in answer_spec:
        return answer_spec
    return {"kind": "text", "value": record.get("answer")}


def answer_spec_judge(answer_spec: dict[str, Any], prediction: str | None) -> dict[str, Any]:
    """Grade one prediction using the benchmark's typed answer specification."""

    kind = answer_spec.get("kind")
    expected = answer_spec.get("value")
    predicted = (prediction or "").strip()
    if not predicted:
        return {"correct": False, "reason": "预测答案为空", "confidence": 1.0}

    if kind == "ordered_list" and isinstance(expected, list):
        flattened = flatten_answer_values(expected)
        unit = answer_spec.get("unit")
        if unit == "labels":
            actual = re.findall(r"(?<![A-Z])[A-Z](?![A-Z])", predicted.upper())
            correct = actual == [str(item).upper() for item in flattened]
            return {
                "correct": correct,
                "reason": "answer_spec：标签及顺序严格匹配" if correct else "answer_spec：标签或顺序不匹配",
                "confidence": 1.0,
            }
        if flattened and all(isinstance(item, int) and not isinstance(item, bool) for item in flattened):
            actual = [int(value) for value in re.findall(r"-?\d+", predicted)]
            correct = actual == flattened
            return {
                "correct": correct,
                "reason": "answer_spec：计数列表严格匹配" if correct else "answer_spec：计数列表不匹配",
                "confidence": 1.0,
            }

        normalized_prediction = normalize_alnum_cn(predicted)
        cursor = 0
        for item in flattened:
            token = normalize_alnum_cn(str(item))
            if not token:
                return {"correct": False, "reason": "answer_spec：标准答案含空文本项", "confidence": 1.0}
            position = normalized_prediction.find(token, cursor)
            if position < 0:
                return {"correct": False, "reason": "answer_spec：缺少或错序的文本项", "confidence": 1.0}
            cursor = position + len(token)
        return {"correct": True, "reason": "answer_spec：全部文本项按序出现", "confidence": 1.0}

    if kind == "integer" and isinstance(expected, int) and not isinstance(expected, bool):
        numbers = re.findall(r"-?\d+", predicted)
        correct = len(numbers) == 1 and int(numbers[0]) == expected
        return {"correct": correct, "reason": "answer_spec：整数严格匹配", "confidence": 1.0}

    if kind in {"timestamp", "duration"}:
        match = re.search(r"-?\d+(?:\.\d+)?", predicted)
        try:
            number = float(match.group(0)) if match else None
            tolerance = float(answer_spec.get("tolerance") or 0)
            correct = number is not None and abs(number - float(expected)) <= tolerance
        except (TypeError, ValueError):
            correct = False
        return {"correct": correct, "reason": "answer_spec：时间数值按容差匹配", "confidence": 1.0}

    if kind == "boolean" and isinstance(expected, bool):
        normalized = predicted.lower().strip()
        actual = normalized in {"yes", "true", "是"}
        valid = normalized in {"yes", "true", "是", "no", "false", "否"}
        return {"correct": valid and actual is expected, "reason": "answer_spec：布尔值严格匹配", "confidence": 1.0}

    correct = normalize_alnum_cn(str(expected)) == normalize_alnum_cn(predicted)
    return {
        "correct": correct,
        "reason": "answer_spec：文本归一化严格匹配" if correct else "answer_spec：文本不匹配",
        "confidence": 1.0,
    }


def extract_first_number(text: str) -> float | None:
    """Extract the first signed integer or decimal from an answer."""

    if not text:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def apply_post_judge_rules(
    *,
    question: str,
    question_type: str,
    ground_truth: str,
    prediction: str | None,
    judge_result: dict[str, Any],
    time_tolerance_sec: float = 0.0,
) -> dict[str, Any]:
    """Apply the same deterministic formatting/time tolerance to every runner."""

    if judge_result.get("correct", False) or not prediction:
        return judge_result

    ground_truth_text = (ground_truth or "").strip()
    predicted_text = (prediction or "").strip()
    if (
        normalize_alnum_cn(ground_truth_text)
        and normalize_alnum_cn(ground_truth_text) == normalize_alnum_cn(predicted_text)
    ):
        return {"correct": True, "reason": "后处理：归一化文本匹配", "confidence": 0.9}

    tolerance = max(0.0, float(time_tolerance_sec))
    if tolerance > 0:
        is_time_question = bool(
            TIME_UNIT_RE.search(ground_truth_text)
            or TIME_UNIT_RE.search(predicted_text)
            or TIME_HINT_RE.search(question or "")
        )
        if is_time_question and (question_type == "tracking" or "时刻" in (question or "")):
            expected_number = extract_first_number(ground_truth_text)
            predicted_number = extract_first_number(predicted_text)
            if (
                expected_number is not None
                and predicted_number is not None
                and abs(expected_number - predicted_number) <= tolerance
            ):
                return {
                    "correct": True,
                    "reason": f"后处理：时间边界容差匹配(±{tolerance:g}s)",
                    "confidence": 0.75,
                }

    return judge_result


def judge_answer_spec_prediction(
    *,
    answer_spec: dict[str, Any],
    question: str,
    question_type: str,
    ground_truth: str,
    prediction: str | None,
    time_tolerance_sec: float = 0.0,
) -> dict[str, Any]:
    """Run the complete canonical deterministic grading path."""

    result = answer_spec_judge(answer_spec, prediction)
    return apply_post_judge_rules(
        question=question,
        question_type=question_type,
        ground_truth=ground_truth,
        prediction=prediction,
        judge_result=result,
        time_tolerance_sec=time_tolerance_sec,
    )
