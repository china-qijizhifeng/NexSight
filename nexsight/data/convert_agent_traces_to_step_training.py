#!/usr/bin/env python3
"""Convert successful video-agent traces to WebHarbor-style step training data.

Each main-agent LLM call becomes one JSONL record. Historical assistant turns
are masked with ``use_loss: false`` and the current assistant action remains
unmasked. Images embedded in Responses API trace inputs are decoded to files
and referenced with ``{"type": "image", "image": ABSOLUTE_PATH}`` blocks.

The trace JSONL contains records as large as multiple gigabytes. This module
therefore scans records and extracts individual LLM span objects incrementally
instead of loading a complete trace line into memory.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


_QID_RE = re.compile(rb'^\{"question_id"\s*:\s*"([^"]+)"')
_ROOT_ID_RE = re.compile(rb'"trace_dump"\s*:\s*\[\{"id"\s*:\s*"([^"]+)"')
_LLM_OBJECT_RE = re.compile(
    rb'\{"id"\s*:\s*"[^"]+"\s*,\s*"name"\s*:\s*"[^"]+"\s*,\s*"type"\s*:\s*"LLM"'
)
_ANSWER_RE = re.compile(r"<answer>.*?</answer>", re.IGNORECASE | re.DOTALL)
_TOOL_ERROR_RE = re.compile(
    r"(?:"
    r'[\"\']?success[\"\']?\s*[:=]\s*false|'
    r'[\"\']status[\"\']\s*:\s*[\"\'](?:error|timeout)[\"\']|'
    r"sse response timed out|error in agent execution|maximum iteration limit reached|"
    r"no response content or tool calls|\[error:|please upload (?:an? )?image|请上传图片"
    r")",
    re.IGNORECASE,
)


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(_json_text(item) for item in value)
    if isinstance(value, dict):
        return " ".join(_json_text(item) for item in value.values())
    if value is None:
        return ""
    return str(value)


def raw_record_has_tool_error(record: dict[str, Any]) -> bool:
    """Return whether a serialized agent history contains an explicit failure."""
    for message in record.get("agent_history") or []:
        for block in message.get("content") or []:
            if block.get("type") != "tool_result":
                continue
            if _TOOL_ERROR_RE.search(_json_text(block.get("content"))):
                return True
    return False


def raw_record_has_final_answer(record: dict[str, Any]) -> bool:
    history = record.get("agent_history") or []
    if not history or history[-1].get("role") != "assistant":
        return False
    return bool(_ANSWER_RE.search(_json_text(history[-1].get("content"))))


def load_selected_raw_records(
    path: Path,
    *,
    include_incorrect: bool,
    reject_tool_errors: bool,
    require_final_answer: bool,
    requested_qids: set[str],
    limit: int | None,
) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            qid = str(record.get("question_id") or "")
            if not qid:
                continue
            if requested_qids and qid not in requested_qids:
                continue
            if not include_incorrect and not record.get("correct", False):
                continue
            if reject_tool_errors and raw_record_has_tool_error(record):
                continue
            if require_final_answer and not raw_record_has_final_answer(record):
                continue
            selected[qid] = record
            if limit is not None and len(selected) >= limit:
                break
    return selected


class LLMObjectExtractor:
    """Incrementally extract serialized LLM span objects from a trace record."""

    _SEARCH_TAIL = 1024

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.capturing = False
        self.scan_pos = 0
        self.depth = 0
        self.in_string = False
        self.escaped = False

    def _reset_capture(self) -> None:
        self.capturing = False
        self.scan_pos = 0
        self.depth = 0
        self.in_string = False
        self.escaped = False

    def feed(self, data: bytes) -> Iterator[dict[str, Any]]:
        self.buffer.extend(data)
        while True:
            if not self.capturing:
                match = _LLM_OBJECT_RE.search(self.buffer)
                if match is None:
                    if len(self.buffer) > self._SEARCH_TAIL:
                        del self.buffer[: -self._SEARCH_TAIL]
                    return
                if match.start() > 0:
                    del self.buffer[: match.start()]
                self.capturing = True
                self.scan_pos = 0

            end = self._find_object_end()
            if end is None:
                return

            payload = bytes(self.buffer[:end])
            del self.buffer[:end]
            self._reset_capture()
            try:
                span = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to decode extracted LLM span: {exc}") from exc
            if span.get("type") == "LLM":
                yield span

    def _find_object_end(self) -> int | None:
        index = self.scan_pos
        while index < len(self.buffer):
            byte = self.buffer[index]
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                elif byte == 0x5C:  # backslash
                    self.escaped = True
                elif byte == 0x22:  # quote
                    self.in_string = False
            elif byte == 0x22:
                self.in_string = True
            elif byte == 0x7B:  # {
                self.depth += 1
            elif byte == 0x7D:  # }
                self.depth -= 1
                if self.depth == 0:
                    self.scan_pos = index + 1
                    return index + 1
            index += 1
        self.scan_pos = index
        return None


@dataclass(frozen=True)
class TraceSpan:
    question_id: str
    span: dict[str, Any]


def iter_selected_main_llm_spans(
    path: Path,
    selected_qids: set[str],
    *,
    chunk_size: int = 8 * 1024 * 1024,
) -> Iterator[TraceSpan]:
    """Yield direct child LLM spans for selected main-agent trace records."""
    current_qid: str | None = None
    current_root_id: str | None = None
    extractor: LLMObjectExtractor | None = None
    at_record_start = True
    record_initialized = False
    record_header = bytearray()

    def consume(data: bytes) -> Iterator[TraceSpan]:
        nonlocal current_qid, current_root_id, extractor, record_initialized
        if not record_initialized:
            record_header.extend(data)
            qid_match = _QID_RE.search(record_header[:4096])
            if qid_match is not None:
                current_qid = qid_match.group(1).decode("utf-8")
            if current_qid is not None and current_qid not in selected_qids:
                record_initialized = True
                record_header.clear()
                return
            root_match = _ROOT_ID_RE.search(record_header[:65536])
            if root_match is not None:
                current_root_id = root_match.group(1).decode("utf-8")
            if current_qid is None or current_root_id is None:
                if len(record_header) > 65536:
                    raise ValueError(f"Could not parse trace record header in {path}")
                return
            extractor = LLMObjectExtractor()
            record_initialized = True
            data = bytes(record_header)
            record_header.clear()

        if extractor is None or current_qid is None or current_root_id is None:
            return
        for span in extractor.feed(data):
            if span.get("parent_id") == current_root_id:
                yield TraceSpan(current_qid, span)

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            parts = chunk.split(b"\n")
            last_index = len(parts) - 1
            for index, part in enumerate(parts):
                if at_record_start:
                    if not part and index < last_index:
                        continue
                    at_record_start = False
                yield from consume(part)
                if index < last_index:
                    if extractor is not None and extractor.capturing:
                        raise ValueError(
                            f"Unterminated LLM span in {path}, question_id={current_qid}"
                        )
                    current_qid = None
                    current_root_id = None
                    extractor = None
                    record_initialized = False
                    record_header.clear()
                    at_record_start = True


class ImageStore:
    def __init__(self, root: Path, *, skip_images: bool = False) -> None:
        self.root = root.resolve()
        self.skip_images = skip_images
        self.unique_images = 0
        self.reused_images = 0
        self.bytes_written = 0
        if not skip_images:
            self.root.mkdir(parents=True, exist_ok=True)

    def materialize(self, value: str) -> str | None:
        if self.skip_images:
            return None
        if not value.startswith("data:"):
            path = Path(value)
            if path.exists():
                return str(path.resolve())
            raise ValueError(f"Image reference is neither a data URL nor an existing file: {value[:120]}")

        header, separator, encoded = value.partition(",")
        if not separator or ";base64" not in header:
            raise ValueError(f"Unsupported image data URL: {header[:120]}")
        mime = header[5:].split(";", 1)[0].lower()
        extension = {
            "image/jpeg": ".jpg",
            "image/jpg": ".jpg",
            "image/png": ".png",
            "image/webp": ".webp",
        }.get(mime, ".bin")
        try:
            payload = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Invalid base64 image in trace") from exc
        digest = hashlib.sha256(payload).hexdigest()
        destination = self.root / digest[:2] / f"{digest}{extension}"
        if destination.exists():
            self.reused_images += 1
            return str(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(payload)
        os.replace(temporary, destination)
        self.unique_images += 1
        self.bytes_written += len(payload)
        return str(destination)


def _content_blocks(content: Any, image_store: ImageStore) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        if content is None:
            return []
        return [{"type": "text", "text": json.dumps(content, ensure_ascii=False)}]

    blocks: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            blocks.append({"type": "text", "text": str(block)})
            continue
        block_type = block.get("type")
        if block_type in {"input_text", "output_text", "text"}:
            text = block.get("text")
            if isinstance(text, str) and text:
                blocks.append({"type": "text", "text": text})
        elif block_type in {"input_image", "image", "image_url"}:
            image_value = block.get("image_url") or block.get("image")
            if isinstance(image_value, dict):
                image_value = image_value.get("url")
            if isinstance(image_value, str):
                path = image_store.materialize(image_value)
                if path is not None:
                    blocks.append({"type": "image", "image": path})
        else:
            blocks.append({"type": "text", "text": json.dumps(block, ensure_ascii=False)})
    return blocks


def _format_content(blocks: list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    if not blocks:
        return ""
    if all(block.get("type") == "text" for block in blocks):
        return "\n".join(str(block.get("text") or "") for block in blocks)
    return blocks


def _reasoning_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("summary", "content"):
        value = item.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
        elif isinstance(value, list):
            for block in value:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
    return "\n".join(parts)


def _function_arguments(value: Any) -> Any:
    if not isinstance(value, str):
        return value if value is not None else {}
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _response_items_to_messages(
    items: Any,
    image_store: ImageStore,
) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    messages: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None

    def ensure_pending() -> dict[str, Any]:
        nonlocal pending
        if pending is None:
            pending = {
                "content_blocks": [],
                "reasoning": [],
                "encrypted": [],
                "tool_calls": [],
            }
        return pending

    def flush_pending() -> None:
        nonlocal pending
        if pending is None:
            return
        message: dict[str, Any] = {
            "role": "assistant",
            "content": _format_content(pending["content_blocks"]),
        }
        reasoning = "\n".join(part for part in pending["reasoning"] if part)
        encrypted = "\n".join(part for part in pending["encrypted"] if part)
        if reasoning:
            message["reasoning_content"] = reasoning
        if encrypted:
            message["encrypted_content"] = encrypted
        if pending["tool_calls"]:
            message["tool_calls"] = pending["tool_calls"]
        messages.append(message)
        pending = None

    for item in items:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "reasoning":
            target = ensure_pending()
            reasoning = _reasoning_text(item)
            if reasoning:
                target["reasoning"].append(reasoning)
            encrypted = item.get("encrypted_content")
            if isinstance(encrypted, str) and encrypted:
                target["encrypted"].append(encrypted)
        elif item_type in {"function_call", "custom_tool_call"}:
            target = ensure_pending()
            target["tool_calls"].append(
                {
                    "id": item.get("call_id") or item.get("id") or "",
                    "type": "function",
                    "function": {
                        "name": item.get("name") or "",
                        "arguments": _function_arguments(item.get("arguments")),
                    },
                }
            )
        elif item_type in {"function_call_output", "custom_tool_call_output"}:
            flush_pending()
            blocks = _content_blocks(item.get("output"), image_store)
            messages.append(
                {
                    "role": "tool",
                    "content": _format_content(blocks),
                    "tool_call_id": item.get("call_id") or item.get("id") or "",
                }
            )
        elif item_type == "message":
            role = item.get("role") or "user"
            blocks = _content_blocks(item.get("content"), image_store)
            if role == "assistant":
                ensure_pending()["content_blocks"].extend(blocks)
            else:
                flush_pending()
                messages.append({"role": role, "content": _format_content(blocks)})
        else:
            ensure_pending()["content_blocks"].append(
                {"type": "text", "text": json.dumps(item, ensure_ascii=False)}
            )
    flush_pending()
    return messages


def _normalize_tools(tools: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    if not isinstance(tools, list):
        return normalized
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        if isinstance(tool.get("function"), dict):
            normalized.append(tool)
            continue
        function = {
            key: tool[key]
            for key in ("name", "description", "parameters")
            if key in tool
        }
        normalized.append({"type": "function", "function": function})
    return normalized


def build_step_record(
    span: dict[str, Any],
    image_store: ImageStore,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if span.get("error"):
        return None
    inputs = span.get("inputs") or {}
    outputs = span.get("outputs") or {}
    output_items = outputs.get("output")
    current_messages = _response_items_to_messages(output_items, image_store)
    current_assistant_indexes = [
        index for index, message in enumerate(current_messages) if message.get("role") == "assistant"
    ]
    if not current_assistant_indexes:
        return None

    history = _response_items_to_messages(inputs.get("input"), image_store)
    instructions = inputs.get("instructions")
    messages: list[dict[str, Any]] = []
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})
    messages.extend(history)
    for message in messages:
        if message.get("role") == "assistant":
            message["use_loss"] = False

    for index in current_assistant_indexes[:-1]:
        current_messages[index]["use_loss"] = False
    current_messages[current_assistant_indexes[-1]].pop("use_loss", None)
    messages.extend(current_messages)

    record = {
        "messages": messages,
        "tools": _normalize_tools(inputs.get("tools")),
    }
    target = current_messages[current_assistant_indexes[-1]]
    target_kind = "tool_call" if target.get("tool_calls") else "answer"
    metadata = {
        "model": inputs.get("model"),
        "target_kind": target_kind,
        "target_tool_names": [
            call.get("function", {}).get("name") for call in target.get("tool_calls") or []
        ],
    }
    validate_step_record(record)
    return record, metadata


def validate_step_record(record: dict[str, Any]) -> None:
    if set(record) != {"messages", "tools"}:
        raise ValueError("Training record must contain exactly messages and tools")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Training record has no messages")
    assistant_indexes = [
        index for index, message in enumerate(messages) if message.get("role") == "assistant"
    ]
    if not assistant_indexes:
        raise ValueError("Training record has no assistant target")
    last_assistant = assistant_indexes[-1]
    if messages[last_assistant].get("use_loss") is False:
        raise ValueError("Final assistant target is loss-masked")
    for index in assistant_indexes[:-1]:
        if messages[index].get("use_loss") is not False:
            raise ValueError("Historical assistant message is not loss-masked")
    if last_assistant != len(messages) - 1:
        raise ValueError("Training target must be the final message")


def _temporary_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        action="append",
        type=Path,
        required=True,
        help="Result directory containing raw.jsonl and traces.jsonl; repeat as needed.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output step-training JSONL.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        help="Decoded image directory (default: <output stem>_images next to output).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Provenance manifest path (default: <output>.manifest.jsonl).",
    )
    parser.add_argument(
        "--include-incorrect",
        action="store_true",
        help="Include raw records not marked correct. By default only correct traces are converted.",
    )
    parser.add_argument(
        "--reject-tool-errors",
        action="store_true",
        help="Additionally reject histories containing explicit timeout/tool-error markers.",
    )
    parser.add_argument(
        "--require-final-answer",
        action="store_true",
        help="Require the raw history to end with an assistant message containing <answer> tags.",
    )
    parser.add_argument("--qid", action="append", default=[], help="Convert only this QID; repeatable.")
    parser.add_argument("--limit-traces", type=int, help="Maximum selected trajectories per run.")
    parser.add_argument(
        "--max-steps-per-trace",
        type=int,
        help="Maximum main-agent LLM steps emitted per selected trajectory (for smoke tests).",
    )
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="Do not decode image payloads. Intended only for schema/debugging checks.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output/manifest.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output = args.output.resolve()
    images_dir = (
        args.images_dir.resolve()
        if args.images_dir
        else output.with_name(output.stem + "_images")
    )
    manifest = (
        args.manifest.resolve()
        if args.manifest
        else output.with_name(output.name + ".manifest.jsonl")
    )
    if not args.overwrite:
        existing = [str(path) for path in (output, manifest) if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing files: {existing}")

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    output_tmp = _temporary_path(output)
    manifest_tmp = _temporary_path(manifest)
    for temporary in (output_tmp, manifest_tmp):
        if temporary.exists():
            temporary.unlink()

    image_store = ImageStore(images_dir, skip_images=args.skip_images)
    requested_qids = set(args.qid)
    stats: dict[str, Any] = {
        "runs": {},
        "records_written": 0,
        "selected_trajectories": 0,
        "converted_trajectories": 0,
        "skipped_llm_spans": 0,
    }

    try:
        with output_tmp.open("w", encoding="utf-8") as output_handle, manifest_tmp.open(
            "w", encoding="utf-8"
        ) as manifest_handle:
            for run_dir_arg in args.run_dir:
                run_dir = run_dir_arg.resolve()
                raw_path = run_dir / "raw.jsonl"
                trace_path = run_dir / "traces.jsonl"
                if not raw_path.is_file() or not trace_path.is_file():
                    raise FileNotFoundError(
                        f"Run directory must contain raw.jsonl and traces.jsonl: {run_dir}"
                    )
                selected = load_selected_raw_records(
                    raw_path,
                    include_incorrect=args.include_incorrect,
                    reject_tool_errors=args.reject_tool_errors,
                    require_final_answer=args.require_final_answer,
                    requested_qids=requested_qids,
                    limit=args.limit_traces,
                )
                stats["selected_trajectories"] += len(selected)
                run_stats = {
                    "selected": len(selected),
                    "converted": 0,
                    "records": 0,
                    "missing_trace_qids": [],
                }
                stats["runs"][run_dir.name] = run_stats
                seen_qids: set[str] = set()
                step_counts: dict[str, int] = {}

                for trace_span in iter_selected_main_llm_spans(trace_path, set(selected)):
                    qid = trace_span.question_id
                    step_index = step_counts.get(qid, 0)
                    step_counts[qid] = step_index + 1
                    if (
                        args.max_steps_per_trace is not None
                        and step_index >= args.max_steps_per_trace
                    ):
                        continue
                    built = build_step_record(trace_span.span, image_store)
                    if built is None:
                        stats["skipped_llm_spans"] += 1
                        continue
                    record, target_metadata = built
                    output_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    manifest_record = {
                        "record_index": stats["records_written"],
                        "source_run": run_dir.name,
                        "source_raw": str(raw_path),
                        "source_trace": str(trace_path),
                        "question_id": qid,
                        "question_type": selected[qid].get("type"),
                        "ground_truth": selected[qid].get("ground_truth"),
                        "prediction": selected[qid].get("pred_answer"),
                        "correct": selected[qid].get("correct"),
                        "step_index": step_index,
                        "span_id": trace_span.span.get("id"),
                        **target_metadata,
                    }
                    manifest_handle.write(json.dumps(manifest_record, ensure_ascii=False) + "\n")
                    stats["records_written"] += 1
                    run_stats["records"] += 1
                    seen_qids.add(qid)

                run_stats["converted"] = len(seen_qids)
                run_stats["missing_trace_qids"] = sorted(set(selected) - seen_qids)
                stats["converted_trajectories"] += len(seen_qids)

        os.replace(output_tmp, output)
        os.replace(manifest_tmp, manifest)
    except Exception:
        for temporary in (output_tmp, manifest_tmp):
            if temporary.exists():
                temporary.unlink()
        raise

    stats["output"] = str(output)
    stats["manifest"] = str(manifest)
    stats["images_dir"] = None if args.skip_images else str(images_dir)
    stats["unique_images"] = image_store.unique_images
    stats["reused_images"] = image_store.reused_images
    stats["image_bytes_written"] = image_store.bytes_written
    summary_path = output.with_name(output.name + ".summary.json")
    summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
