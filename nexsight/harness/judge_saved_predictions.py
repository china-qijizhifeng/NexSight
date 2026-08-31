#!/usr/bin/env python3
"""Judge saved benchmark predictions without rerunning model inference."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from openai import OpenAI


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_prompt(record: dict[str, Any]) -> str:
    return f"""You are grading a fine-grained long-video benchmark answer.

Question:
{record.get('question', '')}

Reference answer:
{record.get('ground_truth', '')}

Predicted answer:
{record.get('pred_answer')}

Rules:
1. For event-order questions, every label and its order must exactly match. Ignore only harmless formatting differences such as brackets, quotes, and spaces.
2. For OCR or identity questions, allow capitalization, punctuation, spacing, and semantically equivalent formatting, but all required entities/text must be present in the required order.
3. A missing, null, empty, or non-answer prediction is incorrect.
4. Do not infer an answer from the model's explanation; judge only the predicted answer shown above.

Return JSON only:
{{"correct": true, "reason": "brief reason", "confidence": 0.0}}"""


def parse_judge(content: str) -> dict[str, Any]:
    match = JSON_RE.search(content.strip())
    if not match:
        raise ValueError(f"judge returned no JSON object: {content[:300]!r}")
    payload = json.loads(match.group(0))
    if not isinstance(payload.get("correct"), bool):
        raise ValueError(f"judge returned invalid correct field: {payload!r}")
    return {
        "correct": payload["correct"],
        "reason": str(payload.get("reason", "")),
        "confidence": float(payload.get("confidence", 0.0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    records = read_jsonl(args.input)
    client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=args.timeout, max_retries=2)

    def judge_one(record: dict[str, Any]) -> dict[str, Any]:
        judged = dict(record)
        judged["original_correct"] = bool(record.get("correct", False))
        if record.get("pred_answer") is None or not str(record.get("pred_answer", "")).strip():
            judged.update(
                {
                    "correct": False,
                    "judge_reason": "Missing prediction",
                    "judge_confidence": 1.0,
                    "judge_status": "deterministic_missing",
                }
            )
            return judged
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": build_prompt(record)}],
                temperature=0.0,
                max_tokens=500,
            )
            content = response.choices[0].message.content or ""
            result = parse_judge(content)
            judged.update(
                {
                    "correct": result["correct"],
                    "judge_reason": result["reason"],
                    "judge_confidence": result["confidence"],
                    "judge_status": "ok",
                }
            )
        except Exception as exc:
            judged.update(
                {
                    "correct": False,
                    "judge_reason": f"Judge error: {type(exc).__name__}: {exc}",
                    "judge_confidence": 0.0,
                    "judge_status": "error",
                }
            )
        return judged

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.threads)) as executor:
        judged_records = list(executor.map(judge_one, records))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in judged_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    by_type: dict[str, dict[str, int | float]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in judged_records:
        grouped[str(record.get("type", "unknown"))].append(record)
    for name, items in sorted(grouped.items()):
        correct = sum(bool(item.get("correct")) for item in items)
        by_type[name] = {"total": len(items), "correct": correct, "accuracy": correct / len(items)}

    correct = sum(bool(record.get("correct")) for record in judged_records)
    errors = sum(record.get("judge_status") == "error" for record in judged_records)
    summary = {
        "model": args.model,
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "total": len(judged_records),
        "correct": correct,
        "accuracy": correct / len(judged_records) if judged_records else 0.0,
        "judge_errors": errors,
        "by_type": by_type,
    }
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
