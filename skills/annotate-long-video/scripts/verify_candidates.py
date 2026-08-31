#!/usr/bin/env python3
"""Blindly reconstruct candidate answers from dense evidence sheets."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

PROMPT_VERSION = "blind-dense-evidence-verification-v2"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


def response_content(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError(f"Response has no choices: {payload.get('error') or payload}")
    choice = choices[0]
    content = (choice.get("message") or {}).get("content")
    if isinstance(content, list):
        content = "\n".join(
            str(item.get("text", "")) for item in content if isinstance(item, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Response has no text content")
    return content, {
        "response_id": payload.get("id"),
        "response_model": payload.get("model"),
        "finish_reason": choice.get("finish_reason"),
        "usage": payload.get("usage"),
    }


def normalize_text(value: Any) -> str:
    text = " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))
    return re.sub(r"^(a|an|the) ", "", text)


def timestamp_values(value: Any) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)]
    text = str(value).strip()
    try:
        return [float(text)]
    except ValueError:
        pass
    output: list[float] = []
    for hours, minutes, seconds in re.findall(
        r"(?<!\d)(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)", text
    ):
        output.append(
            float(hours or 0) * 3600 + float(minutes) * 60 + float(seconds)
        )
    return output


def answers_match(expected: dict[str, Any], reconstructed: dict[str, Any]) -> bool:
    kind = expected.get("kind")
    expected_value = expected.get("value")
    actual_value = reconstructed.get("value")
    if kind == "integer":
        try:
            return int(actual_value) == int(expected_value)
        except (TypeError, ValueError):
            return False
    if kind in {"timestamp", "duration"}:
        try:
            tolerance = float(expected.get("tolerance") or 0)
            expected_seconds = float(expected_value)
            actual_seconds = timestamp_values(actual_value)
            return bool(actual_seconds) and (
                min(actual_seconds) - tolerance
                <= expected_seconds
                <= max(actual_seconds) + tolerance
            )
        except (TypeError, ValueError):
            return False
    if kind == "boolean":
        return isinstance(actual_value, bool) and actual_value is expected_value
    if kind == "ordered_list":
        if not isinstance(expected_value, list) or not isinstance(actual_value, list):
            return False
        return [normalize_text(x) for x in actual_value] == [
            normalize_text(x) for x in expected_value
        ]
    return normalize_text(actual_value) == normalize_text(expected_value)


def render_prompt(candidate: dict[str, Any], duration: float) -> str:
    evidence_windows = [
        {
            "artifact_index": index,
            "claimed_start_sec": item.get("claimed_start_sec", item.get("start_sec")),
            "claimed_end_sec": item.get("claimed_end_sec", item.get("end_sec")),
            "extracted_start_sec": item.get("extracted_start_sec"),
            "extracted_end_sec": item.get("extracted_end_sec"),
            "artifact_sha256": item.get("artifact_sha256"),
        }
        for index, item in enumerate(candidate["evidence"], 1)
    ]
    return f"""Perform a BLIND visual verification of a proposed long-video question.

You are not given the draft answer or its rationale. Reconstruct the answer only
from the timestamped dense evidence sheets attached after this prompt.

Video duration: {duration} seconds
Task type: {candidate["task_type"]}
Question: {candidate["question"]}
Evidence windows in attachment order:
{json.dumps(evidence_windows, ensure_ascii=False)}

Each attachment is a chronological contact sheet. Read cells row-major. A black
strip above each cell gives HH:MM:SS. Determine whether the attached evidence is
sufficient, contradictory, or ambiguous. For counts, reject if the supplied
windows cannot establish exhaustiveness. For identity, require stable matching
attributes. For event order, independently identify every named event. For OCR,
transcribe only clearly readable text.

For timestamp questions phrased with "around", "approximately", or equivalent
wording, second-level localization is sufficient. Do not report missing
sub-second/frame-level precision as an ambiguity or missing check. An answer in
numeric seconds and the equivalent HH:MM:SS timestamp represent the same answer.

An otherwise unlocalized event or transition that must be found within a long
video satisfies the long-video requirement even when its final verification uses
one short contiguous window. Separated evidence windows are not mandatory for
unlocalized temporal localization.

Return one JSON object:
{{
  "reconstructed_answer": {{
    "kind": "integer|timestamp|duration|short_text|ordered_list|boolean",
    "value": "JSON scalar or list",
    "unit": "unit or null"
  }},
  "evidence_verdict": "supported|contradicted|ambiguous",
  "visual_findings": [
    {{
      "artifact_index": 1,
      "visible_fact": "fact seen without using a supplied answer",
      "confidence": 0.0
    }}
  ],
  "long_video_requirement_valid": true,
  "long_video_reason": "whether separated/unlocalized evidence is essential",
  "ambiguities": [],
  "missing_checks": [],
  "recommended_action": "model_verified|reject"
}}
"""


def image_data_url(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def verify_one(
    candidate: dict[str, Any],
    duration: float,
    artifact_root: Path,
    raw_dir: Path,
    api_key: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
    run_id: str,
    timeout: int,
    retries: int,
    resume: bool,
) -> dict[str, Any]:
    candidate_id = str(candidate["candidate_id"])
    raw_path = raw_dir / f"{candidate_id}.json"
    if resume and raw_path.exists():
        existing = json.loads(raw_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            return existing
    artifact_paths = []
    artifact_hashes = []
    for evidence in candidate["evidence"]:
        path = Path(evidence["artifact_path"])
        if not path.is_absolute():
            path = artifact_root / path
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        if digest != evidence["artifact_sha256"]:
            raise ValueError(f"Evidence hash mismatch: {path}")
        artifact_paths.append(path)
        artifact_hashes.append(digest)
    prompt = render_prompt(candidate, duration)
    prompt_sha256 = sha256_text(prompt)
    request_sha256 = sha256_text(
        json.dumps(
            {
                "prompt_sha256": prompt_sha256,
                "artifact_sha256": artifact_hashes,
                "model": model,
                "reasoning_effort": reasoning_effort,
                "prompt_version": PROMPT_VERSION,
            },
            sort_keys=True,
        )
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend(
        {
            "type": "image_url",
            "image_url": {"url": image_data_url(path), "detail": "high"},
        }
        for path in artifact_paths
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "reasoning_effort": reasoning_effort,
        "max_completion_tokens": 1000,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    url = base_url.rstrip("/") + "/chat/completions"
    last_error: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
            response_text, response_metadata = response_content(response.json())
            parsed = parse_json_object(response_text)
            reconstructed = parsed.get("reconstructed_answer") or {}
            match = answers_match(candidate["answer"], reconstructed)
            verdict = parsed.get("evidence_verdict")
            model_verified = (
                verdict == "supported"
                and match
                and parsed.get("long_video_requirement_valid") is True
                and not parsed.get("ambiguities")
                and parsed.get("recommended_action") == "model_verified"
            )
            result = {
                "schema_version": "1.0",
                "status": "ok",
                "run_id": run_id,
                "candidate_id": candidate_id,
                "video_id": candidate["video_id"],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "attempt": attempt,
                "rendered_prompt": prompt,
                "prompt_sha256": prompt_sha256,
                "request_sha256": request_sha256,
                "artifact_sha256": artifact_hashes,
                "model": model,
                "reasoning_effort": reasoning_effort,
                "response": response_metadata,
                "response_text": response_text,
                "parsed_response": parsed,
                "draft_answer_match": match,
                "model_verified": model_verified,
            }
            atomic_write_json(raw_path, result)
            return result
        except Exception as exc:
            last_error = exc
            if attempt <= retries:
                time.sleep(min(20, attempt * 3))
    result = {
        "schema_version": "1.0",
        "status": "error",
        "run_id": run_id,
        "candidate_id": candidate_id,
        "video_id": candidate["video_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt_sha256": prompt_sha256,
        "request_sha256": request_sha256,
        "error_type": type(last_error).__name__,
        "error": str(last_error),
    }
    atomic_write_json(raw_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", default=os.getenv("ANNOTATION_MODEL", ""))
    parser.add_argument("--base-url", default=os.getenv("ANNOTATION_BASE_URL", ""))
    parser.add_argument("--api-key-env", default="ANNOTATION_API_KEY")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    api_key = os.getenv(args.api_key_env, "")
    if not api_key or not args.base_url or not args.model:
        raise ValueError("Model, base URL, and API key environment variable are required")
    selection_path = args.selection.resolve()
    candidates_path = args.candidates.resolve()
    artifact_root = args.artifact_root.resolve()
    output_dir = args.output_dir.resolve()
    raw_dir = output_dir / "raw"
    selection = {str(x["video_id"]): x for x in iter_jsonl(selection_path)}
    candidates = list(iter_jsonl(candidates_path))
    if args.limit:
        candidates = candidates[: args.limit]

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.threads)) as executor:
        futures = {
            executor.submit(
                verify_one,
                candidate,
                float(selection[str(candidate["video_id"])]["probe"]["duration_sec"]),
                artifact_root,
                raw_dir,
                api_key,
                args.base_url,
                args.model,
                args.reasoning_effort,
                args.run_id,
                args.timeout,
                args.retries,
                args.resume,
            ): candidate["candidate_id"]
            for candidate in candidates
        }
        for completed, future in enumerate(as_completed(futures), 1):
            candidate_id = futures[future]
            result = future.result()
            results.append(result)
            print(
                f"[{completed:03d}/{len(futures):03d}] {candidate_id}: "
                f"{result['status']}/verified={result.get('model_verified')}",
                flush=True,
            )

    by_id = {x["candidate_id"]: x for x in results}
    verified_candidates = []
    for candidate in candidates:
        result = by_id[candidate["candidate_id"]]
        raw_path = raw_dir / f"{candidate['candidate_id']}.json"
        review = {
            "reviewer_type": "model",
            "reviewer_id": args.model,
            "blind_review": True,
            "verdict": (
                "supported"
                if result.get("model_verified")
                else (result.get("parsed_response") or {}).get("evidence_verdict", "error")
            ),
            "reconstructed_answer": (result.get("parsed_response") or {}).get(
                "reconstructed_answer"
            ),
            "answer_matches": result.get("draft_answer_match", False),
            "long_video_requirement_valid": (result.get("parsed_response") or {}).get(
                "long_video_requirement_valid"
            ),
            "ambiguities": (result.get("parsed_response") or {}).get("ambiguities", []),
            "missing_checks": (result.get("parsed_response") or {}).get(
                "missing_checks", []
            ),
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": result.get("prompt_sha256"),
            "request_sha256": result.get("request_sha256"),
            "raw_review_path": str(raw_path),
            "raw_review_sha256": sha256_file(raw_path),
            "reviewed_at": result.get("created_at"),
        }
        verified_candidates.append(
            {
                **candidate,
                "verification": {
                    "status": (
                        "model_verified" if result.get("model_verified") else "rejected"
                    ),
                    "reviewers": [review],
                    "notes": (result.get("parsed_response") or {}).get(
                        "long_video_reason", result.get("error", "")
                    ),
                },
            }
        )
    output_path = output_dir / "verified_candidates.jsonl"
    atomic_write_jsonl(output_path, verified_candidates)
    failures = [x for x in results if x["status"] != "ok"]
    verified_count = sum(bool(x.get("model_verified")) for x in results)
    manifest = {
        "schema_version": "1.0",
        "run_type": "blind_dense_evidence_verification",
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_sha256": sha256_file(selection_path),
        "candidates_sha256": sha256_file(candidates_path),
        "model": args.model,
        "api_type": "openai_compatible_chat_completions",
        "reasoning_effort": args.reasoning_effort,
        "prompt_version": PROMPT_VERSION,
        "script_sha256": sha256_file(Path(__file__)),
        "requested_candidates": len(candidates),
        "successful_reviews": len(results) - len(failures),
        "model_verified_candidates": verified_count,
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "failures": [
            {"candidate_id": x["candidate_id"], "error": x.get("error")}
            for x in failures
        ],
    }
    atomic_write_json(output_dir / "verification_run.json", manifest)
    print(
        json.dumps(
            {
                "candidates": len(candidates),
                "successful_reviews": manifest["successful_reviews"],
                "model_verified": verified_count,
                "failures": len(failures),
            }
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
