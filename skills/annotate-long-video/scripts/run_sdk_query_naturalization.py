#!/usr/bin/env python3
"""Audit and naturalize benchmark queries with evidence-aware SDK calls."""

from __future__ import annotations

import argparse
import base64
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


DECISIONS = {"KEEP", "QUERY_ONLY", "REDESIGN", "UNRESOLVED"}
CAPABILITY_TASK_TYPES = {
    "unlocalized_fact_retrieval": {"unlocalized_fact_retrieval", "sparse_ocr"},
    "event_order": {"event_order"},
    "cross_window_count": {"cross_window_count"},
    "identity_tracking": {"identity_tracking"},
    "state_attribute_change": {"state_change", "attribute_change"},
    "temporal_boundary": {"temporal_boundary"},
}
ANSWER_KINDS = {
    "integer",
    "timestamp",
    "duration",
    "short_text",
    "ordered_list",
    "boolean",
}


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    return str(content), reasoning


def image_data_url(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def compact_evidence(item: dict[str, Any]) -> list[dict[str, Any]]:
    output = []
    for index, evidence in enumerate(item.get("evidence") or [], 1):
        output.append(
            {
                "index": index,
                "start_sec": evidence.get("start_sec"),
                "end_sec": evidence.get("end_sec"),
                "role": evidence.get("role"),
                "description": evidence.get("description"),
            }
        )
    return output


def build_prompt(item: dict[str, Any], standard: str) -> str:
    evidence = json.dumps(compact_evidence(item), ensure_ascii=False, indent=2)
    answer = json.dumps(item.get("answer"), ensure_ascii=False, indent=2)
    return f"""You are the evidence-aware senior editor for a fine-grained long-video benchmark.

The attached images are the accepted timestamped evidence contact sheets. Audit the
CURRENT QUESTION as a real information need, not merely as grammatical English.
Use only visible video evidence and the supplied record. Never use face recognition,
outside knowledge, titles, metadata, or assumptions not grounded inside the video.

Frozen allocation:
- annotation_id: {item.get('annotation_id')}
- content_domain: {item.get('content_domain')}
- primary_capability: {item.get('primary_capability')}
- current task_type: {item.get('task_type')}
- complexity_band: {item.get('complexity_band')}

CURRENT QUESTION:
{item.get('question', '')}

CURRENT ANSWER:
{answer}

EVIDENCE METADATA IN ATTACHMENT ORDER:
{evidence}

Binding editorial rules:
1. A final query has one semantic anchor and one clear, plausible viewer need.
2. The query states what the viewer wants to know. Detailed evidence-window search
   routes belong in hidden metadata, not in the query.
3. Prefer a video-grounded name, number, team, stable role, or meaningful event role.
   Use at most one simple visual cue when necessary. Reject compound appearance
   fingerprints and circular identity descriptions.
4. A person's name is allowed only when the full name is visibly written, spoken, or
   established by the supplied evidence. A surname alone cannot justify a full name.
5. Event-order questions need at least three semantically related narrative, process,
   match, or action events. Random snapshots are not an event chain.
6. Counts need a natural pre-existing unit a viewer might care about. Do not enumerate
   every evidence window or invent a de-duplication rule to recover the old answer.
7. Identity tracking must connect meaningful roles, actions, or states. Tracking an
   unnamed background person's seat, side, clothing, or location for its own sake is
   not a valid need.
8. State change must matter to the story, task, match, operation, content, or functional
   appearance. Ordinary blocking, posture, camera layout, or seat movement is invalid.
9. Boundary questions should locate the start or end of a nameable segment or event,
   without reproducing both adjacent frame compositions.
10. Preserve the frozen primary capability. Do not rescue an invalid item by silently
    turning it into an easier capability or a single-frame recognition question.
11. Keep the final benchmark query in natural English. Do not mention annotations,
    evidence, windows, retrieval, grading, or output-format instructions.

Decision contract:
- KEEP: the current question, answer, task type, and evidence contract are already
  natural and correct. final_question must equal the current question exactly.
- QUERY_ONLY: revise only wording. The current answer object and task type must remain
  exactly valid and directly answer the final question.
- REDESIGN: the same evidence supports a more meaningful question in the same primary
  capability, but the answer object and/or compatible task subtype must change. Do not
  use REDESIGN when the evidence does not independently establish the new answer.
- UNRESOLVED: neither a query-only edit nor an evidence-supported redesign can produce
  a natural, valuable item in the same capability. This item must be replaced.

Calibration examples:
- Matching an unnamed man between two arbitrary chair shots is UNRESOLVED when there is
  no role, action, or story consequence.
- Asking where an unnamed guest moved on a sofa is UNRESOLVED when the movement has no
  program or narrative meaning.
- "What word does the video use to characterize the Ronaldo performance shown next?"
  is a natural wording for a visibly grounded editorial label.
- "Around what time does the refrigerator segment begin?" is preferable to listing the
  container, refrigerator, surrounding objects, and both boundary compositions.

Return JSON only:
{{
  "decision": "KEEP|QUERY_ONLY|REDESIGN|UNRESOLVED",
  "final_question": "final English question, or null for UNRESOLVED",
  "final_answer": {{"kind": "integer|timestamp|duration|short_text|ordered_list|boolean", "value": "JSON value", "unit": null, "tolerance": 0}},
  "final_task_type": "compatible task type, or null for UNRESOLVED",
  "naturalness_pass": true,
  "answer_directly_responsive": true,
  "evidence_fully_supports_answer": true,
  "video_grounded_references": true,
  "long_video_requirement_valid": true,
  "reason_codes": ["short_machine_readable_code"],
  "notes": "brief concrete justification"
}}

For KEEP and QUERY_ONLY, copy CURRENT ANSWER exactly into final_answer and keep the
current task_type. For UNRESOLVED, use null for final_question, final_answer, and
final_task_type, and set any failed checks to false.

The full Chinese policy follows and is binding when it is stricter:

{standard}
"""


def normalize_answer(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("final_answer must be an object")
    kind = str(value.get("kind") or "")
    if kind not in ANSWER_KINDS:
        raise ValueError(f"Invalid answer kind: {kind!r}")
    if "value" not in value:
        raise ValueError("final_answer has no value")
    tolerance = value.get("tolerance", 0)
    if not isinstance(tolerance, (int, float)) or tolerance < 0:
        raise ValueError("Invalid answer tolerance")
    return {
        "kind": kind,
        "value": value["value"],
        "unit": value.get("unit"),
        "tolerance": tolerance,
    }


def normalize_decision(payload: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    decision = str(payload.get("decision") or "").strip().upper()
    if decision not in DECISIONS:
        raise ValueError(f"Invalid decision: {decision!r}")
    reason_codes = payload.get("reason_codes") or []
    if not isinstance(reason_codes, list):
        reason_codes = [str(reason_codes)]

    if decision == "UNRESOLVED":
        final_question = None
        final_answer = None
        final_task_type = None
    else:
        final_question = str(payload.get("final_question") or "").strip()
        if len(final_question) < 12:
            raise ValueError("final_question is missing or too short")
        final_answer = normalize_answer(payload.get("final_answer"))
        final_task_type = str(payload.get("final_task_type") or "").strip()
        capability = str(item.get("primary_capability"))
        if final_task_type not in CAPABILITY_TASK_TYPES.get(capability, set()):
            raise ValueError(
                f"Task type {final_task_type!r} is incompatible with {capability!r}"
            )
        if decision in {"KEEP", "QUERY_ONLY"}:
            if final_answer != normalize_answer(item.get("answer")):
                raise ValueError(f"{decision} changed the answer")
            if final_task_type != item.get("task_type"):
                raise ValueError(f"{decision} changed the task type")
        if decision == "KEEP" and final_question != str(item.get("question", "")).strip():
            raise ValueError("KEEP changed the question")

    return {
        "annotation_id": str(item["annotation_id"]),
        "video_id": str(item["video_id"]),
        "content_domain": item.get("content_domain"),
        "primary_capability": item.get("primary_capability"),
        "complexity_band": item.get("complexity_band"),
        "decision": decision,
        "original_question": item.get("question"),
        "final_question": final_question,
        "original_answer": item.get("answer"),
        "final_answer": final_answer,
        "original_task_type": item.get("task_type"),
        "final_task_type": final_task_type,
        "naturalness_pass": bool(payload.get("naturalness_pass", False)),
        "answer_directly_responsive": bool(
            payload.get("answer_directly_responsive", False)
        ),
        "evidence_fully_supports_answer": bool(
            payload.get("evidence_fully_supports_answer", False)
        ),
        "video_grounded_references": bool(
            payload.get("video_grounded_references", False)
        ),
        "long_video_requirement_valid": bool(
            payload.get("long_video_requirement_valid", False)
        ),
        "reason_codes": [str(value) for value in reason_codes],
        "notes": str(payload.get("notes") or "").strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--content-domain", default="")
    parser.add_argument("--annotation-ids", default="")
    parser.add_argument("--model", default=os.getenv("ANNOTATION_MODEL", ""))
    parser.add_argument("--base-url", default=os.getenv("ANNOTATION_BASE_URL", ""))
    parser.add_argument("--api-key-env", default="ANNOTATION_API_KEY")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    api_key = os.getenv(args.api_key_env, "")
    if not api_key or not args.base_url or not args.model:
        raise ValueError("Model, base URL, and API key environment variable are required")

    annotations_path = args.annotations.resolve()
    artifact_root = args.artifact_root.resolve()
    standard_path = args.standard.resolve()
    output_dir = args.output_dir.resolve()
    standard = standard_path.read_text(encoding="utf-8")
    items = list(iter_jsonl(annotations_path))
    if args.content_domain:
        items = [x for x in items if x.get("content_domain") == args.content_domain]
    if args.annotation_ids:
        allowed = {x.strip() for x in args.annotation_ids.split(",") if x.strip()}
        items = [x for x in items if str(x.get("annotation_id")) in allowed]
    if args.limit:
        items = items[: args.limit]

    raw_dir = output_dir / "raw"
    client = OpenAI(
        api_key=api_key,
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=2,
    )

    def audit_one(item: dict[str, Any]) -> dict[str, Any]:
        annotation_id = str(item["annotation_id"])
        raw_path = raw_dir / f"{annotation_id}.json"
        if args.resume and raw_path.is_file():
            cached = json.loads(raw_path.read_text(encoding="utf-8"))
            if cached.get("status") == "ok" and isinstance(cached.get("decision"), dict):
                return cached

        prompt = build_prompt(item, standard)
        content_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        artifact_hashes = []
        for index, evidence in enumerate(item.get("evidence") or [], 1):
            artifact_path = Path(str(evidence["artifact_path"]))
            if not artifact_path.is_absolute():
                artifact_path = artifact_root / artifact_path
            image_bytes = artifact_path.read_bytes()
            digest = sha256_bytes(image_bytes)
            expected = str(evidence.get("artifact_sha256") or "")
            if digest != expected:
                raise ValueError(f"Evidence hash mismatch: {artifact_path}")
            artifact_hashes.append(digest)
            content_blocks.extend(
                [
                    {
                        "type": "text",
                        "text": f"Evidence artifact {index} (timestamp metadata above):",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url(artifact_path), "detail": "high"},
                    },
                ]
            )

        request_meta = {
            "annotation_id": annotation_id,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "prompt_sha256": sha256_text(prompt),
            "artifact_sha256": artifact_hashes,
            "policy_sha256": sha256_text(standard),
            "run_type": "evidence_aware_query_naturalization_v1",
        }
        request_sha256 = sha256_text(
            json.dumps(request_meta, ensure_ascii=False, sort_keys=True)
        )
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
            parsed = parse_json_object(content or reasoning)
            decision = normalize_decision(parsed, item)
            result = {
                "status": "ok",
                "annotation_id": annotation_id,
                "request_sha256": request_sha256,
                "prompt_sha256": request_meta["prompt_sha256"],
                "artifact_sha256": artifact_hashes,
                "response_id": getattr(response, "id", None),
                "response_model": getattr(response, "model", None),
                "content": content,
                "reasoning_content": reasoning,
                "parsed_response": parsed,
                "decision": decision,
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
                "annotation_id": annotation_id,
                "request_sha256": request_sha256,
                "prompt_sha256": request_meta["prompt_sha256"],
                "artifact_sha256": artifact_hashes,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        atomic_write_json(raw_path, result)
        return result

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.threads)) as executor:
        futures = {executor.submit(audit_one, item): item for item in items}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            item = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "status": "error",
                    "annotation_id": str(item["annotation_id"]),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            results.append(result)
            label = (
                result.get("decision", {}).get("decision")
                if result.get("status") == "ok"
                else "error"
            )
            print(
                f"[{index:03d}/{len(futures):03d}] {result['annotation_id']}: {label}",
                flush=True,
            )

    by_id = {result["annotation_id"]: result for result in results}
    ordered_results = [by_id[str(item["annotation_id"])] for item in items]
    decisions = [
        result["decision"] for result in ordered_results if result.get("status") == "ok"
    ]
    atomic_write_jsonl(output_dir / "decisions.jsonl", decisions)
    failures = [
        {
            "annotation_id": result["annotation_id"],
            "error_type": result.get("error_type"),
            "error": result.get("error"),
        }
        for result in ordered_results
        if result.get("status") != "ok"
    ]
    manifest = {
        "schema_version": "1.0",
        "run_type": "evidence_aware_query_naturalization",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "annotations_path": str(annotations_path),
        "annotations_sha256": sha256_file(annotations_path),
        "artifact_root": str(artifact_root),
        "standard_path": str(standard_path),
        "standard_sha256": sha256_file(standard_path),
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort,
        "threads": args.threads,
        "content_domain": args.content_domain or None,
        "requested": len(items),
        "completed": len(decisions),
        "decision_counts": dict(Counter(x["decision"] for x in decisions)),
        "failures": failures,
        "output_dir": str(output_dir),
    }
    atomic_write_json(output_dir / "run_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
