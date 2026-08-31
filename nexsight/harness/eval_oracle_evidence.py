#!/usr/bin/env python3
"""Evaluate whether annotated video evidence closes the Direct/Agent gap.

This evaluator is intentionally diagnostic rather than a new benchmark score.
It gives every sample the same uniformly sampled global frames, then adds either
the annotated evidence frames (``oracle``) or a deterministic, frame-count-
matched temporal shift of those frames (``random``).  Evidence can be delivered
as ordinary additional images or as a replay of the model-facing ``watch_clip``
conversation shape.

Ground-truth answers, evidence descriptions, and the fact that an interval is
annotated as correct are never included in the model request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2

from nexsight.answer_grading import effective_answer_spec, judge_answer_spec_prediction
from .eval_direct_uniform_frames import (
    FRAME_SYSTEM_PROMPT,
    append_jsonl,
    atomic_write_json,
    build_frame_images,
    build_request_audit,
    extract_answer,
    image_data_uri,
    iter_jsonl,
    parse_prediction,
    post_completion,
    resolve_video_path,
    response_text,
    score_prediction,
    sha256_file,
    sha256_text,
)


ORACLE_SYSTEM_PROMPT = FRAME_SYSTEM_PROMPT + """
Some later images may be observations returned by a video inspection tool.
Treat them as visual evidence from the same video. Do not assume that every
observation is relevant; answer only when the visible evidence supports it."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_ocr_record(record: dict[str, Any]) -> bool:
    task_type = str(record.get("type", "")).casefold()
    modalities = " ".join(str(x) for x in record.get("evidence_modality", [])).casefold()
    return "ocr" in task_type or "ocr" in modalities


def select_records(
    records: list[dict[str, Any]],
    *,
    sample_size: int,
    sample_seed: str,
    exclude_ocr: bool,
) -> list[dict[str, Any]]:
    candidates = [r for r in records if not (exclude_ocr and is_ocr_record(r))]
    # Stable hash ordering makes every arm use exactly the same question set.
    candidates.sort(
        key=lambda r: hashlib.sha256(
            f"{sample_seed}:{r.get('question_id')}".encode("utf-8")
        ).hexdigest()
    )
    return candidates[:sample_size] if sample_size > 0 else candidates


def evidence_timestamps(record: dict[str, Any], max_frames: int) -> list[float]:
    values: list[float] = []
    for evidence in record.get("evidence") or []:
        sampled = evidence.get("sampled_frames") or []
        for item in sampled:
            value = item.get("actual_sec", item.get("requested_sec"))
            if value is not None:
                values.append(float(value))
        if not sampled:
            start = evidence.get("extracted_start_sec", evidence.get("start_sec"))
            end = evidence.get("extracted_end_sec", evidence.get("end_sec"))
            if start is not None and end is not None:
                start_f, end_f = float(start), float(end)
                if end_f < start_f:
                    start_f, end_f = end_f, start_f
                values.extend([start_f, (start_f + end_f) / 2.0, end_f])
    values = sorted(set(round(max(0.0, value), 3) for value in values))
    if not values:
        raise ValueError(f"No evidence timestamps for {record.get('question_id')}")
    if max_frames <= 0 or len(values) <= max_frames:
        return values
    if max_frames == 1:
        return [values[len(values) // 2]]
    indices = [round(i * (len(values) - 1) / (max_frames - 1)) for i in range(max_frames)]
    return [values[index] for index in indices]


def shifted_random_timestamps(
    timestamps: list[float], duration_sec: float, question_id: str
) -> list[float]:
    if duration_sec <= 0:
        raise ValueError("Video duration must be positive")
    digest = hashlib.sha256(f"random-evidence-v1:{question_id}".encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / float(2**64)
    # Use a large cyclic shift, keeping the within-evidence temporal structure.
    shift = duration_sec * (0.25 + 0.5 * fraction)
    return [round((value + shift) % duration_sec, 3) for value in timestamps]


def extract_timestamp_images(
    video_path: Path,
    timestamps: list[float],
    output_dir: Path,
    jpeg_quality: int,
) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    stat = video_path.stat()
    config = {
        "video_path": str(video_path.resolve()),
        "video_size": stat.st_size,
        "video_mtime_ns": stat.st_mtime_ns,
        "timestamps_sec": timestamps,
        "jpeg_quality": jpeg_quality,
    }
    if manifest_path.is_file():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = [Path(x["path"]) for x in cached.get("images", [])]
        if cached.get("config") == config and paths and all(path.is_file() for path in paths):
            return cached

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Invalid metadata for {video_path}")
    images: list[dict[str, Any]] = []
    try:
        for index, requested_sec in enumerate(timestamps, 1):
            requested_frame = min(total_frames - 1, max(0, round(requested_sec * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, requested_frame)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to decode {video_path} at {requested_sec:.3f}s")
            actual_frame = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            frame_path = output_dir / f"frame_{index:03d}.jpg"
            temp_path = output_dir / f"frame_{index:03d}.tmp.jpg"
            if not cv2.imwrite(str(temp_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                raise RuntimeError(f"Failed to write {temp_path}")
            os.replace(temp_path, frame_path)
            images.append(
                {
                    "path": str(frame_path.resolve()),
                    "frame_number": index,
                    "requested_sec": round(requested_sec, 3),
                    "timestamp_sec": round(actual_frame / fps, 3),
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                }
            )
    finally:
        cap.release()
    manifest = {
        "schema_version": "oracle-evidence-frames-v1",
        "created_at": utc_now(),
        "config": config,
        "video_metadata": {
            "fps": fps,
            "total_frames": total_frames,
            "duration_sec": (total_frames - 1) / fps,
        },
        "images": images,
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def question_text(record: dict[str, Any], global_count: int, evidence_count: int) -> str:
    answer_spec = effective_answer_spec(record)
    if answer_spec.get("kind") == "ordered_list":
        format_instruction = 'Return a valid JSON array inside <answer>...</answer>.'
    else:
        format_instruction = "Return only the concise answer inside <answer>...</answer>."
    return f"""The first {global_count} images uniformly sample the full video in chronological order.

Question:
{str(record.get('question', '')).strip()}

{format_instruction}
Do not provide an explanation outside the answer tags."""


def build_messages(
    record: dict[str, Any],
    global_manifest: dict[str, Any],
    evidence_manifest: dict[str, Any],
    *,
    delivery: str,
    image_detail: str,
) -> list[dict[str, Any]]:
    global_images = global_manifest["images"]
    evidence_images = evidence_manifest["images"]
    initial_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": question_text(record, len(global_images), len(evidence_images)),
        }
    ]
    initial_content.extend(
        {
            "type": "image_url",
            "image_url": {"url": image_data_uri(Path(item["path"])), "detail": image_detail},
        }
        for item in global_images
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": ORACLE_SYSTEM_PROMPT},
        {"role": "user", "content": initial_content},
    ]
    evidence_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Video inspection returned {len(evidence_images)} chronological frames. "
                "Use their visible content as additional evidence."
            ),
        }
    ]
    evidence_content.extend(
        {
            "type": "image_url",
            "image_url": {"url": image_data_uri(Path(item["path"])), "detail": image_detail},
        }
        for item in evidence_images
    )
    if delivery == "images":
        messages[1]["content"].extend(evidence_content)
    elif delivery == "tool":
        call_id = f"oracle_watch_{record.get('question_id')}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "watch_clip",
                                # Deliberately hide annotated timestamps from model context.
                                "arguments": json.dumps({"video_path": str(record.get("video", ""))}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(
                        {"status": "ok", "frames": len(evidence_images)}, ensure_ascii=False
                    ),
                },
                {"role": "user", "content": evidence_content},
            ]
        )
    else:
        raise ValueError(f"Unsupported delivery: {delivery}")
    return messages


def build_audit(
    *,
    qid: str,
    run_id: str,
    payload: dict[str, Any],
    global_manifest: dict[str, Any],
    evidence_manifest: dict[str, Any],
    evidence_mode: str,
    delivery: str,
    image_detail: str,
) -> dict[str, Any]:
    visuals: list[dict[str, Any]] = []
    for source, manifest in (("global", global_manifest), (evidence_mode, evidence_manifest)):
        for item in manifest["images"]:
            path = Path(item["path"])
            visuals.append(
                {
                    "source": source,
                    "path": str(path.resolve()),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                    "timestamp_sec": item.get("timestamp_sec"),
                    "detail": image_detail,
                }
            )
    request_without_bytes = {
        "model": payload.get("model"),
        "reasoning_effort": payload.get("reasoning_effort"),
        "delivery": delivery,
        "evidence_mode": evidence_mode,
        "visuals": visuals,
    }
    request_sha256 = sha256_text(json.dumps(request_without_bytes, ensure_ascii=False, sort_keys=True))
    return {
        "schema_version": "oracle-evidence-request-audit-v1",
        "created_at": utc_now(),
        "question_id": qid,
        "run_id": run_id,
        "request_audit_id": f"{qid}-{time.time_ns()}-{threading.get_ident()}",
        "request_sha256": request_sha256,
        "request": request_without_bytes,
        "visuals": visuals,
        "base64_omitted": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--videos-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", ""))
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("LLM_API_KEY", ""))
    parser.add_argument("--evidence-mode", choices=("oracle", "random"), required=True)
    parser.add_argument("--delivery", choices=("images", "tool"), required=True)
    parser.add_argument("--global-frames", type=int, default=64)
    parser.add_argument("--evidence-frames", type=int, default=32)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--sample-seed", default="oracle-diagnostic-v1")
    parser.add_argument("--exclude-ocr", action="store_true")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--max-completion-tokens", type=int, default=81920)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--frame-jpeg-quality", type=int, default=95)
    parser.add_argument("--image-detail", choices=("low", "high"), default="high")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not args.model or not args.base_url or not args.api_key:
        raise RuntimeError("model, base-url, and api-key are required")
    all_records = list(iter_jsonl(args.data.resolve()))
    records = select_records(
        all_records,
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
        exclude_ocr=args.exclude_ocr,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = args.out_dir / "preds.jsonl"
    raw_path = args.out_dir / "raw.jsonl"
    requests_path = args.out_dir / "requests.jsonl"
    attempts_path = args.out_dir / "http_attempts.jsonl"
    subset_path = args.out_dir / "subset.jsonl"
    subset_path.write_text(
        "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in records),
        encoding="utf-8",
    )
    config = {
        "schema_version": "oracle-evidence-run-config-v1",
        "created_at": utc_now(),
        "model": args.model,
        "base_url": args.base_url,
        "data": str(args.data.resolve()),
        "videos_root": str(args.videos_root.resolve()),
        "evidence_mode": args.evidence_mode,
        "delivery": args.delivery,
        "global_frames": args.global_frames,
        "evidence_frames": args.evidence_frames,
        "sample_size": len(records),
        "sample_seed": args.sample_seed,
        "exclude_ocr": args.exclude_ocr,
        "threads": args.threads,
        "reasoning_effort": args.reasoning_effort,
        "max_completion_tokens": args.max_completion_tokens,
        "timeout": args.timeout,
        "retries": args.retries,
        "api_key_saved": False,
    }
    atomic_write_json(args.out_dir / "run_config.json", config)

    completed: set[str] = set()
    if args.resume and preds_path.is_file():
        for item in iter_jsonl(preds_path):
            if item.get("status") == "ok":
                completed.add(str(item.get("question_id")))
    todo = [r for r in records if str(r.get("question_id")) not in completed]
    print(f"Processing {len(todo)} of {len(records)} samples with threads={args.threads}", flush=True)

    run_id = f"run-{time.time_ns()}"
    output_lock = threading.Lock()
    video_locks_guard = threading.Lock()
    video_locks: dict[str, threading.Lock] = {}
    global_root = args.out_dir / "global_frames"
    evidence_root = args.out_dir / f"{args.evidence_mode}_frames"

    def process(record: dict[str, Any]) -> dict[str, Any]:
        qid = str(record.get("question_id"))
        started = time.monotonic()
        audit: dict[str, Any] | None = None
        try:
            video_path = resolve_video_path(args.videos_root.resolve(), str(record.get("video", "")))
            if not video_path.is_file():
                raise FileNotFoundError(video_path)
            with video_locks_guard:
                video_lock = video_locks.setdefault(str(video_path), threading.Lock())
            with video_lock:
                global_manifest = build_frame_images(
                    video_path,
                    global_root,
                    args.global_frames,
                    args.frame_jpeg_quality,
                    0,
                    0,
                )
                timestamps = evidence_timestamps(record, args.evidence_frames)
                duration = float(global_manifest["video_metadata"]["duration_sec"])
                if args.evidence_mode == "random":
                    timestamps = shifted_random_timestamps(timestamps, duration, qid)
                evidence_manifest = extract_timestamp_images(
                    video_path,
                    timestamps,
                    evidence_root / qid,
                    args.frame_jpeg_quality,
                )
            messages = build_messages(
                record,
                global_manifest,
                evidence_manifest,
                delivery=args.delivery,
                image_detail=args.image_detail,
            )
            payload: dict[str, Any] = {
                "model": args.model,
                "messages": messages,
                "reasoning_effort": args.reasoning_effort,
                "max_completion_tokens": args.max_completion_tokens,
            }
            audit = build_audit(
                qid=qid,
                run_id=run_id,
                payload=payload,
                global_manifest=global_manifest,
                evidence_manifest=evidence_manifest,
                evidence_mode=args.evidence_mode,
                delivery=args.delivery,
                image_detail=args.image_detail,
            )
            append_jsonl(requests_path, audit, output_lock)

            def record_attempt(value: dict[str, Any]) -> None:
                append_jsonl(
                    attempts_path,
                    {
                        "question_id": qid,
                        "run_id": run_id,
                        "request_audit_id": audit["request_audit_id"],
                        **value,
                    },
                    output_lock,
                )

            response, attempts = post_completion(
                args.base_url,
                args.api_key,
                payload,
                args.timeout,
                args.retries,
                record_attempt,
            )
            text, reasoning, metadata = response_text(response)
            answer = extract_answer(text)
            answer_spec = effective_answer_spec(record)
            parsed = parse_prediction(answer, answer_spec)
            score = score_prediction(parsed, answer_spec)
            judgment = judge_answer_spec_prediction(
                answer_spec=answer_spec,
                question=str(record.get("question", "")),
                question_type=str(record.get("type", "")),
                ground_truth=str(record.get("answer", "")),
                prediction=answer,
            )
            append_jsonl(
                raw_path,
                {
                    "question_id": qid,
                    "run_id": run_id,
                    "content": text,
                    "reasoning_content": reasoning,
                    "response": metadata,
                },
                output_lock,
            )
            return {
                "status": "ok",
                "question_id": qid,
                "run_id": run_id,
                "video": record.get("video"),
                "type": record.get("type"),
                "question": record.get("question"),
                "ground_truth": record.get("answer"),
                "answer_spec": answer_spec,
                "pred_answer": answer,
                "parsed_prediction": parsed,
                "correct": bool(judgment["correct"]),
                "judge_reason": str(judgment["reason"]),
                "judge_confidence": float(judgment["confidence"]),
                "exact_correct": score["exact"],
                "normalized_correct": score["normalized"],
                "attempts": attempts,
                "elapsed_sec": round(time.monotonic() - started, 3),
                "response": metadata,
                "evidence_mode": args.evidence_mode,
                "delivery": args.delivery,
                "global_frames": args.global_frames,
                "evidence_frames": len(evidence_manifest["images"]),
                "evidence_manifest": str((evidence_root / qid / "manifest.json").resolve()),
                "request_audit_id": audit["request_audit_id"],
                "request_sha256": audit["request_sha256"],
            }
        except Exception as exc:
            return {
                "status": "error",
                "question_id": qid,
                "run_id": run_id,
                "correct": False,
                "normalized_correct": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_sec": round(time.monotonic() - started, 3),
                "request_audit_id": audit.get("request_audit_id") if audit else None,
            }

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = {pool.submit(process, record): record for record in todo}
        for future in as_completed(futures):
            result = future.result()
            append_jsonl(preds_path, result, output_lock)
            print(
                f"[{result['status']}] {result['question_id']} correct={result.get('correct')} "
                f"elapsed={result.get('elapsed_sec')}s",
                flush=True,
            )

    latest: dict[str, dict[str, Any]] = {}
    for item in iter_jsonl(preds_path):
        latest[str(item.get("question_id"))] = item
    selected = [latest[str(r.get("question_id"))] for r in records if str(r.get("question_id")) in latest]
    ok = sum(item.get("status") == "ok" for item in selected)
    correct = sum(bool(item.get("correct")) for item in selected if item.get("status") == "ok")
    summary = {
        **config,
        "schema_version": "oracle-evidence-summary-v1",
        "updated_at": utc_now(),
        "expected_total": len(records),
        "completed_total": len(selected),
        "ok_total": ok,
        "errors": len(selected) - ok,
        "correct": correct,
        "accuracy_expected": correct / len(records) if records else 0.0,
        "accuracy_ok": correct / ok if ok else 0.0,
        "artifacts": {
            "predictions": str(preds_path.resolve()),
            "responses": str(raw_path.resolve()),
            "requests": str(requests_path.resolve()),
            "subset": str(subset_path.resolve()),
        },
    }
    atomic_write_json(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if len(selected) == len(records) and ok == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
