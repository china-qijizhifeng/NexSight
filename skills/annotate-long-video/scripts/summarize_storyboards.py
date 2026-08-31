#!/usr/bin/env python3
"""Summarize each timestamped storyboard sheet with a cached multimodal call."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

PROMPT_VERSION = "storyboard-sheet-observations-v1"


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
    record: dict[str, Any], sheet_index: int, timestamps: list[float]
) -> str:
    return f"""Inspect one chronological storyboard sheet from a long Video-MME video.

Video id: {record["video_id"]}
Domain: {record["domain"]}
Sub-category: {record["sub_category"]}
Full duration: {record["probe"]["duration_sec"]} seconds
Sheet index: {sheet_index}
The 12 cells are row-major and correspond to these exact timestamps:
{json.dumps(timestamps)}

Record only concrete visual observations. Describe people or objects with stable,
fine-grained attributes that could support identity tracking or state comparison.
Read visible text only when legible. Do not infer dialogue, intent, names, genre,
or facts outside the image. Sparse sampling cannot prove that an event never
happened between cells.

Return one JSON object:
{{
  "sheet_index": {sheet_index},
  "observations": [
    {{
      "timestamp_sec": 0.0,
      "visible_event": "specific visible action or state",
      "entities_and_attributes": ["stable observable details"],
      "visible_text": ["only clearly legible text"],
      "confidence": 0.0
    }}
  ],
  "within_sheet_changes": [
    {{
      "from_sec": 0.0,
      "to_sec": 0.0,
      "change": "observable transition or comparison",
      "confidence": 0.0
    }}
  ],
  "limitations": ["ambiguity, occlusion, unreadable text, or sampling issue"]
}}

Use only timestamps from the supplied list. Select the four most informative cells and include
exactly four observations unless the sheet is genuinely static or unreadable.
"""


def summarize_one(
    task: dict[str, Any],
    output_root: Path,
    api_key: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
    run_id: str,
    timeout: int,
    retries: int,
    resume: bool,
) -> dict[str, Any]:
    record = task["record"]
    artifact = task["artifact"]
    sheet_index = task["sheet_index"]
    video_id = str(record["video_id"])
    output_path = output_root / video_id / f"sheet_{sheet_index:02d}.json"
    if resume and output_path.exists():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            return existing
    image_path = Path(artifact["path"])
    timestamps = [round(float(x["requested_sec"]), 3) for x in artifact["frames"]]
    prompt = render_prompt(record, sheet_index, timestamps)
    image_sha256 = sha256_file(image_path)
    prompt_sha256 = sha256_text(prompt)
    request_sha256 = sha256_text(
        json.dumps(
            {
                "prompt_sha256": prompt_sha256,
                "image_sha256": image_sha256,
                "model": model,
                "reasoning_effort": reasoning_effort,
                "prompt_version": PROMPT_VERSION,
            },
            sort_keys=True,
        )
    )
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
        "reasoning_effort": reasoning_effort,
        "max_completion_tokens": 768,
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
            result = {
                "schema_version": "1.0",
                "status": "ok",
                "run_id": run_id,
                "video_id": video_id,
                "sheet_index": sheet_index,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "image_path": str(image_path),
                "image_sha256": image_sha256,
                "timestamps_sec": timestamps,
                "rendered_prompt": prompt,
                "prompt_sha256": prompt_sha256,
                "request_sha256": request_sha256,
                "model": model,
                "reasoning_effort": reasoning_effort,
                "response": response_metadata,
                "response_text": response_text,
                "observations": parsed,
            }
            atomic_write_json(output_path, result)
            return result
        except Exception as exc:
            last_error = exc
            if attempt <= retries:
                time.sleep(min(20, attempt * 3))
    result = {
        "schema_version": "1.0",
        "status": "error",
        "run_id": run_id,
        "video_id": video_id,
        "sheet_index": sheet_index,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "image_path": str(image_path),
        "image_sha256": image_sha256,
        "prompt_sha256": prompt_sha256,
        "request_sha256": request_sha256,
        "error_type": type(last_error).__name__,
        "error": str(last_error),
    }
    atomic_write_json(output_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--storyboard-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", default=os.getenv("ANNOTATION_MODEL", ""))
    parser.add_argument("--base-url", default=os.getenv("ANNOTATION_BASE_URL", ""))
    parser.add_argument("--api-key-env", default="ANNOTATION_API_KEY")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit-videos", type=int, default=0)
    parser.add_argument("--limit-sheets", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    api_key = os.getenv(args.api_key_env, "")
    if not api_key or not args.base_url or not args.model:
        raise ValueError("Model, base URL, and API key environment variable are required")
    selection_path = args.selection.resolve()
    storyboard_root = args.storyboard_root.resolve()
    output_dir = args.output_dir.resolve()
    raw_root = output_dir / "raw"
    records = list(iter_jsonl(selection_path))
    if args.limit_videos:
        records = records[: args.limit_videos]

    tasks: list[dict[str, Any]] = []
    for record in records:
        index_path = storyboard_root / str(record["video_id"]) / "index.json"
        storyboard_index = json.loads(index_path.read_text(encoding="utf-8"))
        for sheet_index, artifact in enumerate(storyboard_index["artifacts"], 1):
            tasks.append(
                {
                    "record": record,
                    "artifact": artifact,
                    "sheet_index": sheet_index,
                }
            )
    if args.limit_sheets:
        tasks = tasks[: args.limit_sheets]

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.threads)) as executor:
        futures = {
            executor.submit(
                summarize_one,
                task,
                raw_root,
                api_key,
                args.base_url,
                args.model,
                args.reasoning_effort,
                args.run_id,
                args.timeout,
                args.retries,
                args.resume,
            ): (task["record"]["video_id"], task["sheet_index"])
            for task in tasks
        }
        for completed, future in enumerate(as_completed(futures), 1):
            video_id, sheet_index = futures[future]
            result = future.result()
            results.append(result)
            print(
                f"[{completed:03d}/{len(futures):03d}] {video_id}/sheet-{sheet_index:02d}: {result['status']}",
                flush=True,
            )

    results.sort(key=lambda x: (str(x["video_id"]), int(x["sheet_index"])))
    summaries_path = output_dir / "summaries.jsonl"
    atomic_write_jsonl(summaries_path, results)
    failures = [
        {
            "video_id": x["video_id"],
            "sheet_index": x["sheet_index"],
            "error": x.get("error"),
        }
        for x in results
        if x["status"] != "ok"
    ]
    manifest = {
        "schema_version": "1.0",
        "run_type": "storyboard_sheet_summaries",
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "storyboard_root": str(storyboard_root),
        "model": args.model,
        "api_type": "openai_compatible_chat_completions",
        "reasoning_effort": args.reasoning_effort,
        "prompt_version": PROMPT_VERSION,
        "script_sha256": sha256_file(Path(__file__)),
        "requested_sheets": len(tasks),
        "successful_sheets": len(results) - len(failures),
        "summaries_path": str(summaries_path),
        "summaries_sha256": sha256_file(summaries_path),
        "failures": failures,
    }
    atomic_write_json(output_dir / "summary_run.json", manifest)
    print(
        json.dumps(
            {
                "sheets": len(tasks),
                "successful": manifest["successful_sheets"],
                "failures": len(failures),
            }
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
