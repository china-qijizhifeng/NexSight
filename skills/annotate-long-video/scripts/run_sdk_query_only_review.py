#!/usr/bin/env python3
"""Run an answer-free, evidence-free naturalness review over benchmark queries."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from openai import OpenAI


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("SDK response is not a JSON object")
    return value


def message_text(message: Any) -> tuple[str, str]:
    content = getattr(message, "content", "") or ""
    if isinstance(content, list):
        content = "\n".join(
            str(item.get("text", "")) for item in content if isinstance(item, dict)
        )
    reasoning = getattr(message, "reasoning_content", "") or ""
    return str(content), str(reasoning)


def build_prompt(batch: list[dict[str, Any]], standard: str) -> str:
    visible = [
        {
            "annotation_id": row["annotation_id"],
            "content_domain": row.get("content_domain"),
            "primary_capability": row.get("primary_capability"),
            "question": row.get("question"),
        }
        for row in batch
    ]
    return f"""Perform a strict query-only naturalness review for a long-video benchmark.

You receive only final English queries plus their broad domain and target capability.
You do not receive answers, evidence, timestamps, retrieval plans, or videos. Judge
whether each query reads like a plausible viewer information need rather than an
annotator who already knows every target frame. Do not reject a query merely because
it is difficult or because you cannot answer it without the video.

Reject queries that expose an evidence route, enumerate arbitrary scenes, identify
people with compound appearance fingerprints, track an unnamed background person for
no meaningful reason, count an invented collection, order unrelated snapshots, or ask
about a trivial camera/blocking change. Accept concise navigation questions and
meaningful cross-event questions even when they require long-video search.

Return JSON only:
{{
  "reviews": [
    {{
      "annotation_id": "exact input ID",
      "verdict": "PASS|REJECT",
      "reason_codes": ["short_machine_readable_code"],
      "notes": "one concise explanation"
    }}
  ]
}}

Return exactly one review for every input item and preserve input IDs.

Queries:
{json.dumps(visible, ensure_ascii=False, indent=2)}

Binding policy:
{standard}
"""


def normalize_reviews(
    payload: dict[str, Any], batch: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    values = payload.get("reviews")
    if not isinstance(values, list):
        raise ValueError("Response has no reviews list")
    expected = [str(row["annotation_id"]) for row in batch]
    output = []
    for value in values:
        if not isinstance(value, dict):
            continue
        annotation_id = str(value.get("annotation_id") or "")
        verdict = str(value.get("verdict") or "").upper()
        if annotation_id not in expected or verdict not in {"PASS", "REJECT"}:
            continue
        reason_codes = value.get("reason_codes") or []
        if not isinstance(reason_codes, list):
            reason_codes = [str(reason_codes)]
        output.append(
            {
                "annotation_id": annotation_id,
                "verdict": verdict,
                "reason_codes": [str(code) for code in reason_codes],
                "notes": str(value.get("notes") or "").strip(),
            }
        )
    by_id = {value["annotation_id"]: value for value in output}
    if len(by_id) != len(expected) or set(by_id) != set(expected):
        raise ValueError("Response does not cover every batch item exactly once")
    return [by_id[annotation_id] for annotation_id in expected]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=os.getenv("ANNOTATION_MODEL", ""))
    parser.add_argument("--base-url", default=os.getenv("ANNOTATION_BASE_URL", ""))
    parser.add_argument("--api-key-env", default="ANNOTATION_API_KEY")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    api_key = os.getenv(args.api_key_env, "")
    if not api_key or not args.base_url or not args.model:
        raise ValueError("Model, base URL, and API key environment variable are required")
    annotations_path = args.annotations.resolve()
    standard_path = args.standard.resolve()
    output_dir = args.output_dir.resolve()
    rows = list(iter_jsonl(annotations_path))
    standard = standard_path.read_text(encoding="utf-8")
    size = max(1, args.batch_size)
    batches = [rows[start : start + size] for start in range(0, len(rows), size)]
    client = OpenAI(
        api_key=api_key,
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=2,
    )

    def review_batch(index_and_batch: tuple[int, list[dict[str, Any]]]) -> dict[str, Any]:
        index, batch = index_and_batch
        batch_id = f"batch_{index:04d}"
        raw_path = output_dir / "raw" / f"{batch_id}.json"
        if args.resume and raw_path.is_file():
            cached = json.loads(raw_path.read_text(encoding="utf-8"))
            if cached.get("status") == "ok":
                return cached
        prompt = build_prompt(batch, standard)
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
            )
            content, reasoning = message_text(response.choices[0].message)
            parsed = parse_json_object(content or reasoning)
            reviews = normalize_reviews(parsed, batch)
            result = {
                "status": "ok",
                "batch_id": batch_id,
                "annotation_ids": [row["annotation_id"] for row in batch],
                "prompt_sha256": sha256_text(prompt),
                "content": content,
                "reasoning_content": reasoning,
                "reviews": reviews,
                "response_id": getattr(response, "id", None),
                "response_model": getattr(response, "model", None),
                "usage": (
                    getattr(response, "usage", None).model_dump()
                    if getattr(response, "usage", None)
                    else None
                ),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            result = {
                "status": "error",
                "batch_id": batch_id,
                "annotation_ids": [row["annotation_id"] for row in batch],
                "error_type": type(exc).__name__,
                "error": str(exc),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        atomic_write_json(raw_path, result)
        return result

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.threads)) as executor:
        futures = {
            executor.submit(review_batch, value): value[0]
            for value in enumerate(batches, 1)
        }
        for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            results.append(result)
            verdicts = (
                dict(Counter(x["verdict"] for x in result["reviews"]))
                if result.get("status") == "ok"
                else {"error": len(result.get("annotation_ids") or [])}
            )
            print(
                f"[{completed:03d}/{len(futures):03d}] {result['batch_id']}: {verdicts}",
                flush=True,
            )

    results.sort(key=lambda value: value["batch_id"])
    reviews = [
        review
        for result in results
        if result.get("status") == "ok"
        for review in result["reviews"]
    ]
    failures = [result for result in results if result.get("status") != "ok"]
    atomic_write_jsonl(output_dir / "reviews.jsonl", reviews)
    manifest = {
        "schema_version": "1.0",
        "run_type": "query_only_naturalness_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "annotations_path": str(annotations_path),
        "annotations_sha256": sha256_file(annotations_path),
        "standard_path": str(standard_path),
        "standard_sha256": sha256_file(standard_path),
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort,
        "batch_size": size,
        "threads": args.threads,
        "requested": len(rows),
        "completed": len(reviews),
        "verdict_counts": dict(Counter(row["verdict"] for row in reviews)),
        "failures": [
            {
                "batch_id": result["batch_id"],
                "annotation_ids": result.get("annotation_ids"),
                "error_type": result.get("error_type"),
                "error": result.get("error"),
            }
            for result in failures
        ],
    }
    atomic_write_json(output_dir / "run_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
