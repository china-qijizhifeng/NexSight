#!/usr/bin/env python3
"""Generate fine-grained QA candidates from cached storyboard observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

PROMPT_VERSION = "finegrained-natural-query-candidates-v9-count-specialized"
TASK_TYPES = {
    "unlocalized_fact_retrieval",
    "cross_window_count",
    "temporal_boundary",
    "identity_tracking",
    "event_order",
    "state_change",
    "attribute_change",
    "sparse_ocr",
    "spatial_relation",
}
TASK_FOCI = TASK_TYPES | {"state_attribute_change"}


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


def render_prompt(
    record: dict[str, Any],
    summaries: list[dict[str, Any]],
    question_count: int,
    task_focus: str,
    avoid_questions: list[str],
) -> str:
    observations = [
        {
            "sheet_index": item["sheet_index"],
            "timestamps_sec": item["timestamps_sec"],
            "observations": item["observations"],
            "image_sha256": item["image_sha256"],
        }
        for item in summaries
    ]
    focus_instructions = ""
    if task_focus == "event_order":
        focus_instructions = """
Task focus (binding):
- Create only event_order candidates.
- Each candidate must contain at least three visually distinct events that are
  recognizable without audio or outside knowledge.
- The events must form one meaningful narrative, process, match, performance, or
  action chain. Never sort unrelated snapshots merely because their timestamps differ.
- Every event must share one stable semantic subject: the same named or role-grounded
  person, team, object, procedure, storyline, or goal. Reject the candidate when the
  only connection is that the moments occur in the same video.
- Write the visible question as a natural development or process question, such as
  what steps a person took, how a demonstration progressed, or what happened between
  a meaningful start and outcome. Never present a shuffled scene list, letter labels,
  or an instruction to sort snapshots.
- Use exactly one evidence interval for each ordered event. List the evidence
  intervals in the same chronological order as the answer events.
- Set answer.kind to ordered_list and answer.value to the chronological list of
  concise semantic event descriptions. The answer may be a short sequence of steps,
  but the question must remain ordinary viewer language rather than an output-format
  exercise.
- Set long_video_requirement.kind to multi_event_order.
- Do not reuse more than one named moment from any existing question listed
  below. Prefer different source sheets and substantially different events.
"""
    elif task_focus == "unlocalized_fact_retrieval":
        focus_instructions = """
Task focus (binding):
- Create only unlocalized_fact_retrieval candidates.
- Ask for one precise visual fact whose temporal location is not supplied.
- The target must be brief or sparse enough that searching the long video is essential.
- The fact may be text or non-text; use evidence_modality to declare which.
- Set long_video_requirement.kind to unlocalized_search.
"""
    elif task_focus == "cross_window_count":
        focus_instructions = """
Task focus (binding):
- Create only cross_window_count candidates with one integer aggregate answer.
- This is a candidate-discovery stage. Sparse cached observations need to show every
  proposed counted occurrence, but they do not need to prove absence between samples;
  put the complete closed-scope interval in verification_plan.dense_intervals so the
  later dense-evidence and blind-review stages can reject missed or duplicate events.
  Do not reject solely because the cached storyboard is sparse.
- Count repeated occurrences of one meaningful, visually recognizable event or unit
  within a naturally closed process: for example attempts before a visible outcome,
  people taking the same turn in a round, completed demonstrations in a segment,
  goals in a named match phase, or visits before a visible transition. A visible start,
  end, outcome, chapter, round, day, stage, or task transition must close the scope.
- The question must sound like an ordinary viewer question about the activity or
  story. Do not list shots, timestamps, clothing fingerprints, or independent scene
  descriptions, and do not ask for separate per-scene counts or a sum of local totals.
- The answer value must equal the number of counted_event evidence entries. Include
  one counted_event interval for every proposed occurrence, with at least two
  temporally separated occurrences. Never encode a multi-object headcount from one
  frame as a single counted_event.
- Define retrieval_plan.counted_unit, retrieval_plan.scope_rule, and
  retrieval_plan.deduplication_rule explicitly. Replays, recaps, repeated camera views,
  and the same person or action shown across a cut count only once.
- Use cross_window_aggregation for long_video_requirement.kind. The dense verification
  plan must cover the complete scope from its visible start marker through its end or
  outcome and must name the negative checks needed to detect missed occurrences.
- Do not ask an unbounded whole-video total. Do not count unique words, outfits, poses,
  or unrelated people and objects assembled from isolated snapshots.
"""
    elif task_focus == "identity_tracking":
        focus_instructions = """
Task focus (binding):
- Create only identity_tracking candidates requiring at least two distant anchors.
- Ask a natural identity-resolution question from one target scene; do not reveal where
  the other identifying evidence occurs.
- The identity link must reveal a meaningful role, action, or state; matching an unnamed
  background person's seat, side, location, or clothing for its own sake is invalid.
- Prefer an on-screen name, number, team, stable role, or event role. Include stable
  attributes and explicit similar-entity distractor checks only in retrieval metadata.
"""
    elif task_focus == "state_attribute_change":
        focus_instructions = """
Task focus (binding):
- Create one state_change and one attribute_change candidate when two are requested.
- Each requires state_before and state_after evidence plus an intervening negative check.
- Both states must describe the same entity and the same attribute. Two cards or scenes
  that merely share one person while pairing that person with different people or text
  do not constitute a state or attribute change unless the video explicitly presents
  an actual replacement or role transition.
- Ask about a change meaningful to the story, task, match, operation, content, or
  functional appearance. Ordinary blocking, posture, camera layout, or seat movement
  is invalid.
"""
    elif task_focus == "temporal_boundary":
        focus_instructions = """
Task focus (binding):
- Create only temporal_boundary candidates with timestamp or duration answers.
- Include adjacent boundary_before and boundary_after evidence and predeclare tolerance.
- The target boundary must first be found through long-video search.
- Locate the start or end of a nameable segment or event. Do not define the boundary by
  exhaustively listing the compositions of two adjacent frames.
"""
    elif task_focus:
        focus_instructions = f"""
Task focus (binding): create only {task_focus} candidates.
"""
    return f"""Draft NEW fine-grained long-video visual QA candidates from cached visual observations.

The observations below were independently extracted from six chronological
storyboard sheets containing 72 timestamped samples across a {record["probe"]["duration_sec"]}-second
Video-MME video. They are sparse and may omit events between samples. Treat every
limitation as binding.

Video metadata:
- video_id: {record["video_id"]}
- domain: {record["domain"]}
- sub_category: {record["sub_category"]}
- original question types used only for selection: {json.dumps([x["type"] for x in record["original_questions"]])}

Cached visual observations:
{json.dumps(observations, ensure_ascii=False)}

Existing accepted questions to avoid (questions only):
{json.dumps(avoid_questions, ensure_ascii=False)}

{focus_instructions}

Create up to {question_count} open-ended candidates. Return fewer candidates, including
zero, when the observations do not support that many natural and defensible questions;
never invent a quota-filling candidate. Each returned candidate must have an objective
answer and require unlocalized long-video search or comparison across separated
windows. Prefer event order, distant state or attribute change, sparse OCR, and
defensible identity continuity. Avoid synopsis, genre, topic, outside knowledge,
audio-only facts, and single-frame recognition.

Natural-query contract (binding):
- Write what a real viewer would ask to retrieve, identify, compare, count, order,
  or locate information in the video.
- Use one primary semantic anchor and ask one clear information need.
- Give only the minimum semantic anchor needed to identify the target uniquely.
- Never mention annotation mechanics such as "widely separated scenes", "evidence
  windows", elapsed gap lengths, storyboard sheets, or where a second supporting
  window can be found.
- Do not combine unrelated facts merely because they occur far apart.
- Store detailed locating cues only in retrieval_plan, never in the question.
- Never ask the viewer to answer with labels, comma-separated tokens, a table, or any
  other annotation-oriented output format.
- A person's name is allowed only when the full name is visibly established by the
  cached observations. Never infer a name from face recognition or outside knowledge.
- Do not use compound appearance fingerprints. Prefer a grounded name, number, team,
  stable role, or meaningful event role; use at most one simple visual cue if needed.
- If the requested capability cannot support a plausible viewer need in this video,
  mark annotatability as reject instead of fabricating a quota-filling question.

For cross_window_count, propose only a visibly closed scope and mark it for complete
dense verification; the candidate is not ground truth until that later check passes.
For other task types, do not claim an exhaustive count from sparse observations. Do
not ask a first/last-occurrence question unless the proposed verification plan
explicitly checks the adjacent boundary and all earlier/later overview samples.
Evidence descriptions must be visible facts. Every evidence timestamp must occur in
the cached observations.

Return one JSON object:
{{
  "annotatability": "good|limited|reject",
  "annotatability_reason": "brief evidence-based reason",
  "candidates": [
    {{
      "task_type": "unlocalized_fact_retrieval|event_order|state_change|attribute_change|identity_tracking|sparse_ocr|spatial_relation|temporal_boundary|cross_window_count",
      "evidence_modality": ["object|action|person|state|spatial|visual_text"],
      "question": "self-contained question",
      "answer": {{
        "kind": "integer|timestamp|duration|short_text|ordered_list|boolean",
        "value": "JSON scalar or list",
        "unit": "unit or null",
        "tolerance": 0
      }},
      "evidence": [
        {{
          "start_sec": 0.0,
          "end_sec": 10.0,
          "role": "supporting|counted_event|identity_anchor|boundary_before|boundary_after|state_before|state_after",
          "description": "specific visible fact",
          "source_sheet_index": 1,
          "source_image_sha256": "hash from cached observation"
        }}
      ],
      "long_video_requirement": {{
        "kind": "unlocalized_search|cross_window_aggregation|long_gap_identity|multi_event_order|distant_state_comparison",
        "justification": "why a pre-localized short clip is insufficient"
      }},
      "confidence": 0.0,
      "verification_plan": {{
        "dense_intervals": [{{"start_sec": 0.0, "end_sec": 10.0, "purpose": "visible claim to verify"}}],
        "negative_checks": ["specific adjacent or intervening check"]
      }},
      "retrieval_plan": {{
        "counted_unit": "required for cross_window_count; otherwise empty",
        "scope_rule": "required closed-scope rule for cross_window_count; otherwise empty",
        "deduplication_rule": "required for cross_window_count; otherwise empty",
        "target_cues": ["natural semantic cues for internal retrieval only"],
        "supporting_cues": ["hidden cross-window cues"],
        "distractor_checks": ["specific similar scenes or entities to exclude"]
      }}
    }}
  ]
}}
"""


def normalize_candidates(
    parsed: dict[str, Any],
    record: dict[str, Any],
    provenance: dict[str, Any],
    expected_count: int,
    task_focus: str,
) -> list[dict[str, Any]]:
    values = parsed.get("candidates")
    if not isinstance(values, list):
        raise ValueError("Response is missing candidates list")
    output: list[dict[str, Any]] = []
    for index, value in enumerate(values, 1):
        if not isinstance(value, dict) or value.get("task_type") not in TASK_TYPES:
            continue
        if task_focus == "state_attribute_change" and value.get("task_type") not in {
            "state_change",
            "attribute_change",
        }:
            continue
        if task_focus and task_focus != "state_attribute_change" and value.get("task_type") != task_focus:
            continue
        if task_focus == "event_order":
            answer = value.get("answer") or {}
            ordered_events = answer.get("value")
            evidence = value.get("evidence")
            requirement = value.get("long_video_requirement") or {}
            if (
                answer.get("kind") != "ordered_list"
                or not isinstance(ordered_events, list)
                or len(ordered_events) < 3
                or len({str(event).strip() for event in ordered_events})
                != len(ordered_events)
                or not isinstance(evidence, list)
                or len(evidence) != len(ordered_events)
                or requirement.get("kind") != "multi_event_order"
            ):
                continue
            try:
                evidence_starts = [float(item["start_sec"]) for item in evidence]
            except (KeyError, TypeError, ValueError):
                continue
            if evidence_starts != sorted(evidence_starts):
                continue
        if task_focus == "cross_window_count":
            answer = value.get("answer") or {}
            evidence = value.get("evidence")
            requirement = value.get("long_video_requirement") or {}
            retrieval_plan = value.get("retrieval_plan") or {}
            answer_value = answer.get("value")
            if (
                answer.get("kind") != "integer"
                or isinstance(answer_value, bool)
                or not isinstance(answer_value, int)
                or answer_value < 2
                or not isinstance(evidence, list)
                or requirement.get("kind") != "cross_window_aggregation"
                or not all(
                    isinstance(retrieval_plan.get(field), str)
                    and retrieval_plan[field].strip()
                    for field in ("counted_unit", "scope_rule", "deduplication_rule")
                )
            ):
                continue
            counted = [
                item
                for item in evidence
                if isinstance(item, dict) and item.get("role") == "counted_event"
            ]
            if len(counted) != answer_value:
                continue
            try:
                counted_windows = {
                    (float(item["start_sec"]), float(item["end_sec"]))
                    for item in counted
                }
            except (KeyError, TypeError, ValueError):
                continue
            if len(counted_windows) != answer_value:
                continue
        capability = (
            "state_attribute_change"
            if value.get("task_type") in {"state_change", "attribute_change"}
            else value.get("task_type")
        )
        candidate_suffix = task_focus or str(value.get("task_type"))
        output.append(
            {
                "schema_version": "1.0-draft",
                "candidate_id": f"vmmfg_{record['video_id']}_draft_{candidate_suffix}_{index:02d}",
                "video_id": record["video_id"],
                "video_sha256": record["video_sha256"],
                "task_type": value.get("task_type"),
                "primary_capability": capability,
                "evidence_modality": value.get("evidence_modality") or [],
                "question": value.get("question"),
                "answer": value.get("answer"),
                "evidence": value.get("evidence"),
                "long_video_requirement": value.get("long_video_requirement"),
                "confidence": value.get("confidence"),
                "verification_plan": value.get("verification_plan"),
                "retrieval_plan": value.get("retrieval_plan"),
                "screening": {
                    "annotatability": parsed.get("annotatability"),
                    "reason": parsed.get("annotatability_reason"),
                },
                "provenance": provenance,
            }
        )
    if len(output) > expected_count:
        raise ValueError(f"Expected at most {expected_count} valid candidates, got {len(output)}")
    return output


def generate_one(
    record: dict[str, Any],
    summaries: list[dict[str, Any]],
    raw_dir: Path,
    api_key: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
    question_count: int,
    task_focus: str,
    avoid_questions: list[str],
    run_id: str,
    summary_file_sha256: str,
    timeout: int,
    retries: int,
    resume: bool,
) -> dict[str, Any]:
    video_id = str(record["video_id"])
    raw_path = raw_dir / f"{video_id}.json"
    if resume and raw_path.exists():
        existing = json.loads(raw_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            return existing
    if len(summaries) != 6 or any(x.get("status") != "ok" for x in summaries):
        raise ValueError(f"Video {video_id} does not have six successful sheet summaries")
    prompt = render_prompt(
        record, summaries, question_count, task_focus, avoid_questions
    )
    prompt_sha256 = sha256_text(prompt)
    source_request_hashes = [x["request_sha256"] for x in summaries]
    request_sha256 = sha256_text(
        json.dumps(
            {
                "prompt_sha256": prompt_sha256,
                "source_request_sha256": source_request_hashes,
                "model": model,
                "reasoning_effort": reasoning_effort,
                "prompt_version": PROMPT_VERSION,
                "task_focus": task_focus,
            },
            sort_keys=True,
        )
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": reasoning_effort,
        "max_completion_tokens": 2600,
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
            provenance = {
                "candidate_run_id": run_id,
                "candidate_model": model,
                "reasoning_effort": reasoning_effort,
                "prompt_version": PROMPT_VERSION,
                "task_focus": task_focus or None,
                "prompt_sha256": prompt_sha256,
                "request_sha256": request_sha256,
                "sheet_summaries_sha256": summary_file_sha256,
                "source_sheet_request_sha256": source_request_hashes,
                "raw_candidate_path": str(raw_path),
            }
            candidates = normalize_candidates(
                parsed, record, provenance, question_count, task_focus
            )
            result = {
                "schema_version": "1.0",
                "status": "ok",
                "video_id": video_id,
                "attempt": attempt,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "rendered_prompt": prompt,
                "prompt_sha256": prompt_sha256,
                "request_sha256": request_sha256,
                "source_sheet_request_sha256": source_request_hashes,
                "response": response_metadata,
                "response_text": response_text,
                "parsed_response": parsed,
                "candidates": candidates,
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
        "video_id": video_id,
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
    parser.add_argument("--summaries", type=Path, required=True)
    parser.add_argument(
        "--avoid-candidates",
        type=Path,
        action="append",
        default=[],
        help="JSONL whose question fields must not be reused",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--questions-per-video", type=int, default=4)
    parser.add_argument(
        "--task-focus",
        choices=sorted(TASK_FOCI),
        default="",
        help="Require every generated candidate to use this task type",
    )
    parser.add_argument("--model", default=os.getenv("ANNOTATION_MODEL", ""))
    parser.add_argument("--base-url", default=os.getenv("ANNOTATION_BASE_URL", ""))
    parser.add_argument("--api-key-env", default="ANNOTATION_API_KEY")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--video-ids", default="", help="Comma-separated video IDs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    api_key = os.getenv(args.api_key_env, "")
    if not api_key or not args.base_url or not args.model:
        raise ValueError("Model, base URL, and API key environment variable are required")
    selection_path = args.selection.resolve()
    summaries_path = args.summaries.resolve()
    output_dir = args.output_dir.resolve()
    raw_dir = output_dir / "raw"
    records = list(iter_jsonl(selection_path))
    if args.video_ids:
        allowed_video_ids = {x.strip() for x in args.video_ids.split(",") if x.strip()}
        records = [x for x in records if str(x["video_id"]) in allowed_video_ids]
    if args.limit:
        records = records[: args.limit]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for summary in iter_jsonl(summaries_path):
        grouped[str(summary["video_id"])].append(summary)
    for values in grouped.values():
        values.sort(key=lambda x: int(x["sheet_index"]))
    avoid_paths = [path.resolve() for path in args.avoid_candidates]
    avoid_grouped: dict[str, list[str]] = defaultdict(list)
    for avoid_path in avoid_paths:
        for candidate in iter_jsonl(avoid_path):
            question = candidate.get("question")
            if isinstance(question, str) and question.strip():
                avoid_grouped[str(candidate["video_id"])].append(question)
    summaries_sha256 = sha256_file(summaries_path)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.threads)) as executor:
        futures = {
            executor.submit(
                generate_one,
                record,
                grouped[str(record["video_id"])],
                raw_dir,
                api_key,
                args.base_url,
                args.model,
                args.reasoning_effort,
                args.questions_per_video,
                args.task_focus,
                avoid_grouped[str(record["video_id"])],
                args.run_id,
                summaries_sha256,
                args.timeout,
                args.retries,
                args.resume,
            ): str(record["video_id"])
            for record in records
        }
        for completed, future in enumerate(as_completed(futures), 1):
            video_id = futures[future]
            result = future.result()
            results.append(result)
            print(
                f"[{completed:02d}/{len(futures):02d}] {video_id}: {result['status']}",
                flush=True,
            )

    results.sort(key=lambda x: str(x["video_id"]))
    candidates = [
        candidate
        for result in results
        if result["status"] == "ok"
        for candidate in result["candidates"]
    ]
    candidates_path = output_dir / "candidates.jsonl"
    atomic_write_jsonl(candidates_path, candidates)
    failures = [
        {"video_id": x["video_id"], "error": x.get("error")}
        for x in results
        if x["status"] != "ok"
    ]
    manifest = {
        "schema_version": "1.0",
        "run_type": "candidates_from_sheet_summaries",
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "summaries_path": str(summaries_path),
        "summaries_sha256": summaries_sha256,
        "avoid_candidates": [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in avoid_paths
        ],
        "model": args.model,
        "api_type": "openai_compatible_chat_completions",
        "reasoning_effort": args.reasoning_effort,
        "prompt_version": PROMPT_VERSION,
        "script_sha256": sha256_file(Path(__file__)),
        "requested_videos": len(records),
        "successful_videos": len(results) - len(failures),
        "questions_per_video": args.questions_per_video,
        "task_focus": args.task_focus or None,
        "candidate_count": len(candidates),
        "candidates_path": str(candidates_path),
        "candidates_sha256": sha256_file(candidates_path),
        "failures": failures,
    }
    atomic_write_json(output_dir / "candidate_run.json", manifest)
    print(
        json.dumps(
            {
                "videos": len(records),
                "successful": manifest["successful_videos"],
                "candidates": len(candidates),
                "failures": len(failures),
            }
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
