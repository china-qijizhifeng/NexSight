#!/usr/bin/env python3
"""Run an independent SDK-based visual review over answer-free queues."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        "".join(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n" for value in values),
        encoding="utf-8",
    )
    os.replace(temp, path)


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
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
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    return str(content), reasoning


def image_data_url(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_prompt(item: dict[str, Any]) -> str:
    return f"""You are an independent final blind visual reviewer for a long-video QA benchmark.

You receive only the question and timestamped evidence contact sheets below. The
draft answer, candidate record, and previous model review are hidden and must not
be inferred from any external file.

Task type: {item.get('task_type')}
Video ID: {item.get('video_id')}
Question:
{item.get('question', '')}

Review the attached evidence images in artifact order. For an event_order task,
read every contact sheet row-major and reconstruct the chronological order of the
labels from the visible moments. Do not use outside knowledge. Mark supported only
when every event is visually identifiable, the order is unambiguous, the separated
evidence is sufficient, and no adjacent/intervening check reveals a contradiction.
Otherwise mark reject. A conservative reject is preferred to guessing.

Return JSON only, with this schema:
{{
  "verdict": "supported|reject",
  "reconstructed_answer": {{"kind": "ordered_list", "value": ["A", "B"], "unit": "labels"}},
  "adjacent_negative_check": true,
  "long_video_requirement_valid": true,
  "reason_code": "brief_machine_readable_reason",
  "notes": "brief evidence-based explanation"
}}

For reject, reconstructed_answer may be an empty list. Never report an answer
that is not directly reconstructed from the attached images.
"""


def normalize_answer(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [part.strip() for part in value.replace("->", ",").split(",") if part.strip()]
    return []


def parse_decision(payload: dict[str, Any]) -> dict[str, Any]:
    verdict = str(payload.get("verdict", "reject")).strip().lower()
    if verdict not in {"supported", "reject"}:
        verdict = "reject"
    answer = payload.get("reconstructed_answer") or {}
    if not isinstance(answer, dict):
        answer = {}
    return {
        "verdict": verdict,
        "reconstructed_answer": {
            "kind": str(answer.get("kind") or "ordered_list"),
            "value": normalize_answer(answer.get("value")),
            "unit": answer.get("unit", "labels"),
        },
        "adjacent_negative_check": bool(payload.get("adjacent_negative_check", False)),
        "long_video_requirement_valid": bool(payload.get("long_video_requirement_valid", False)),
        "reason_code": str(payload.get("reason_code", "")),
        "notes": str(payload.get("notes", "")),
    }


def parse_queue_args(values: list[str]) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for value in values:
        label, path = value.split("=", 1)
        if not label or label in output:
            raise ValueError(f"Invalid or duplicate queue label: {label!r}")
        output[label] = Path(path).resolve()
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", action="append", required=True, help="LABEL=answer-free queue JSONL")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    queues = parse_queue_args(args.queue)
    output_root = args.output_dir.resolve()
    client = OpenAI(api_key=args.api_key or os.environ.get("ANNOTATION_API_KEY", ""), base_url=args.base_url, timeout=args.timeout, max_retries=2)
    jobs: list[tuple[str, dict[str, Any]]] = []
    for label, path in queues.items():
        for item in read_jsonl(path):
            jobs.append((label, item))

    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume:
        for label in queues:
            decisions_path = output_root / label / "decisions.jsonl"
            if decisions_path.is_file():
                for decision in read_jsonl(decisions_path):
                    existing[(label, str(decision["candidate_id"]))] = decision

    def review_one(job: tuple[str, dict[str, Any]]) -> dict[str, Any]:
        label, item = job
        candidate_id = str(item["candidate_id"])
        cached = existing.get((label, candidate_id))
        if cached is not None:
            return {"label": label, "candidate_id": candidate_id, "status": "cached", "decision": cached}

        content_blocks: list[dict[str, Any]] = [{"type": "text", "text": build_prompt(item)}]
        artifact_hashes = []
        for evidence in item["evidence"]:
            path = Path(evidence["artifact_path"])
            digest = sha256_bytes(path.read_bytes())
            if digest != evidence["artifact_sha256"]:
                raise ValueError(f"Evidence hash mismatch: {path}")
            artifact_hashes.append(digest)
            content_blocks.append(
                {
                    "type": "text",
                    "text": f"Evidence artifact {evidence['artifact_index']} (chronological attachment order):",
                }
            )
            content_blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url(path), "detail": "high"},
                }
            )

        request_meta = {
            "candidate_id": candidate_id,
            "label": label,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "prompt": build_prompt(item),
            "artifact_sha256": artifact_hashes,
        }
        request_sha = sha256_text(json.dumps(request_meta, ensure_ascii=False, sort_keys=True))
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": content_blocks}],
                temperature=0.0,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
            )
            message = response.choices[0].message
            content, reasoning = message_text(message)
            parsed = parse_decision(parse_json_object(content or reasoning))
            decision = {
                "candidate_id": candidate_id,
                "reviewer_type": "codex_visual",
                "reviewer_id": f"{args.model}-sdk-blind",
                "blind_review": True,
                "verdict": parsed["verdict"],
                "reconstructed_answer": parsed["reconstructed_answer"],
                "artifact_sha256": artifact_hashes,
                "adjacent_negative_check": parsed["adjacent_negative_check"],
                "long_video_requirement_valid": parsed["long_video_requirement_valid"],
                "reason_code": parsed["reason_code"],
                "notes": parsed["notes"],
                "reviewed_at": datetime.now(timezone.utc).isoformat(),
            }
            raw = {
                "candidate_id": candidate_id,
                "label": label,
                "request_sha256": request_sha,
                "prompt_sha256": sha256_text(request_meta["prompt"]),
                "artifact_sha256": artifact_hashes,
                "response_id": getattr(response, "id", None),
                "response_model": getattr(response, "model", None),
                "content": content,
                "reasoning_content": reasoning,
                "parsed": parsed,
                "usage": getattr(response, "usage", None).model_dump() if getattr(response, "usage", None) else None,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            atomic_write_json(output_root / label / "raw" / f"{candidate_id}.json", raw)
            return {"label": label, "candidate_id": candidate_id, "status": "ok", "decision": decision}
        except Exception as exc:
            atomic_write_json(
                output_root / label / "raw" / f"{candidate_id}.json",
                {
                    "candidate_id": candidate_id,
                    "label": label,
                    "request_sha256": request_sha,
                    "artifact_sha256": artifact_hashes,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            return {"label": label, "candidate_id": candidate_id, "status": "error", "error": str(exc)}

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.threads)) as executor:
        futures = [executor.submit(review_one, job) for job in jobs]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(f"[{index:02d}/{len(futures):02d}] {result['label']}/{result['candidate_id']}: {result['status']}", flush=True)

    for label in queues:
        decisions = [
            result["decision"]
            for result in results
            if result["label"] == label and "decision" in result
        ]
        by_id = {str(value["candidate_id"]): value for value in decisions}
        ordered = [by_id[str(item["candidate_id"])] for item in read_jsonl(queues[label]) if str(item["candidate_id"]) in by_id]
        atomic_write_jsonl(output_root / label / "decisions.jsonl", ordered)
        atomic_write_json(
            output_root / label / "review_summary.json",
            {
                "queue": str(queues[label]),
                "decisions": len(ordered),
                "supported": sum(x["verdict"] == "supported" for x in ordered),
                "rejected": sum(x["verdict"] == "reject" for x in ordered),
                "missing_or_error": sum(x["candidate_id"] not in by_id for x in read_jsonl(queues[label])),
            },
        )

    manifest = {
        "schema_version": "1.0",
        "run_type": "sdk_blind_visual_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort,
        "threads": args.threads,
        "queue_counts": {label: len(read_jsonl(path)) for label, path in queues.items()},
        "successful_decisions": sum(result.get("status") in {"ok", "cached"} for result in results),
        "errors": sum(result.get("status") == "error" for result in results),
        "output_dir": str(output_root),
    }
    atomic_write_json(output_root / "review_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 1 if manifest["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
