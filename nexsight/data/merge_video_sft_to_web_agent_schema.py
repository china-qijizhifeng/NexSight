#!/usr/bin/env python3
"""Merge video QA and agentic step SFT into the WebHarbor training schema.

The output JSONL intentionally contains only the top-level ``tools`` and
``messages`` fields used by qwen35_vl_web_agent.jsonl. Source metadata is
written to a separate line-aligned manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield line_number, record


def media_references(messages: list[dict[str, Any]]) -> Iterator[tuple[str, str]]:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type in {"image", "image_url", "video"}:
                reference = block.get("image") or block.get("image_url") or block.get("video")
                if isinstance(reference, str):
                    yield str(block_type), reference


def validate_record(record: dict[str, Any], label: str) -> tuple[int, Counter[str], set[str]]:
    if list(record) != ["tools", "messages"]:
        raise ValueError(f"{label}: top-level fields must be exactly ['tools', 'messages']")
    if not isinstance(record["tools"], list):
        raise ValueError(f"{label}: tools must be a list")
    messages = record["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{label}: messages must be a non-empty list")

    valid_roles = {"system", "user", "assistant", "tool"}
    trainable_assistants = 0
    media_counts: Counter[str] = Counter()
    media_paths: set[str] = set()
    seen_tool_calls: set[str] = set()

    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"{label}: messages[{message_index}] is not an object")
        role = message.get("role")
        if role not in valid_roles:
            raise ValueError(f"{label}: messages[{message_index}] has invalid role {role!r}")
        content = message.get("content")
        if content is None and not (role == "assistant" and message.get("tool_calls")):
            raise ValueError(f"{label}: messages[{message_index}] has no content")
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError(f"{label}: messages[{message_index}].content has invalid type")

        if role == "assistant":
            if message.get("use_loss") is not False:
                trainable_assistants += 1
            for tool_call in message.get("tool_calls") or []:
                if not isinstance(tool_call, dict):
                    raise ValueError(f"{label}: messages[{message_index}] has a non-object tool call")
                call_id = tool_call.get("id")
                function = tool_call.get("function")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError(f"{label}: messages[{message_index}] has a tool call without an id")
                if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                    raise ValueError(f"{label}: messages[{message_index}] has an invalid function call")
                arguments = function.get("arguments")
                if not isinstance(arguments, (dict, str)):
                    raise ValueError(f"{label}: tool call {call_id} arguments must be dict or JSON string")
                if isinstance(arguments, str):
                    try:
                        json.loads(arguments)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{label}: tool call {call_id} arguments are invalid JSON") from exc
                seen_tool_calls.add(call_id)
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in seen_tool_calls:
                raise ValueError(f"{label}: tool result references unknown call id {call_id!r}")

        for media_type, reference in media_references([message]):
            media_counts[media_type] += 1
            if not reference.startswith(("http://", "https://", "data:")):
                media_paths.add(reference)

    if trainable_assistants != 1:
        raise ValueError(f"{label}: expected exactly one trainable assistant, got {trainable_assistants}")
    return trainable_assistants, media_counts, media_paths


def normalized_record(source: dict[str, Any], *, qa: bool) -> dict[str, Any]:
    messages = source.get("messages")
    if not isinstance(messages, list):
        raise ValueError("source record has no messages list")
    tools = [] if qa else source.get("tools")
    if not isinstance(tools, list):
        raise ValueError("source agentic record has no tools list")
    return {"tools": tools, "messages": messages}


def load_agentic_manifest(path: Path) -> list[dict[str, Any]]:
    rows = [record for _, record in iter_jsonl(path)]
    for expected_index, record in enumerate(rows):
        if record.get("record_index") != expected_index:
            raise ValueError(
                f"Agentic manifest record_index mismatch at row {expected_index + 1}: "
                f"got {record.get('record_index')!r}"
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--agentic", type=Path, required=True)
    parser.add_argument("--agentic-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument(
        "--schema-reference",
        type=Path,
        required=True,
        help="Reference JSONL whose schema should be matched",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_paths = [args.qa, args.agentic, args.agentic_manifest, args.schema_reference]
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (args.output, args.manifest, args.summary):
        path.parent.mkdir(parents=True, exist_ok=True)

    agentic_provenance = load_agentic_manifest(args.agentic_manifest)
    output_tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    manifest_tmp = args.manifest.with_suffix(args.manifest.suffix + ".tmp")
    summary_tmp = args.summary.with_suffix(args.summary.suffix + ".tmp")

    counts: Counter[str] = Counter()
    media_counts: Counter[str] = Counter()
    unique_media: dict[str, set[str]] = {"image": set(), "image_url": set(), "video": set()}
    output_index = 0

    try:
        with output_tmp.open("w", encoding="utf-8") as output_handle, manifest_tmp.open(
            "w", encoding="utf-8"
        ) as manifest_handle:
            for source_kind, source_path, is_qa in (
                ("video_qa", args.qa, True),
                ("agentic_step", args.agentic, False),
            ):
                for source_line, source in iter_jsonl(source_path):
                    record = normalized_record(source, qa=is_qa)
                    _, row_media_counts, row_media_paths = validate_record(
                        record, f"{source_path}:{source_line}"
                    )
                    media_counts.update(row_media_counts)
                    for media_type, reference in media_references(record["messages"]):
                        unique_media.setdefault(media_type, set()).add(reference)

                    provenance: dict[str, Any] = {
                        "record_index": output_index,
                        "source_kind": source_kind,
                        "source_path": str(source_path.resolve()),
                        "source_line": source_line,
                        "media_paths": sorted(row_media_paths),
                    }
                    if is_qa:
                        provenance["source_metadata"] = source.get("metadata", {})
                    else:
                        manifest_index = source_line - 1
                        if manifest_index >= len(agentic_provenance):
                            raise ValueError(f"Missing agentic provenance for source line {source_line}")
                        provenance["source_manifest"] = agentic_provenance[manifest_index]

                    output_handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    manifest_handle.write(
                        json.dumps(provenance, ensure_ascii=False, separators=(",", ":")) + "\n"
                    )
                    counts[source_kind] += 1
                    output_index += 1

        if counts["agentic_step"] != len(agentic_provenance):
            raise ValueError(
                f"Agentic data/manifest length mismatch: {counts['agentic_step']} vs {len(agentic_provenance)}"
            )

        missing_media = sorted(
            reference
            for paths in unique_media.values()
            for reference in paths
            if not reference.startswith(("http://", "https://", "data:")) and not os.path.exists(reference)
        )
        if missing_media:
            raise ValueError(f"Found {len(missing_media)} missing media files; first: {missing_media[0]}")

        os.replace(output_tmp, args.output)
        os.replace(manifest_tmp, args.manifest)

        summary = {
            "schema": {
                "reference_path": str(args.schema_reference.resolve()),
                "reference_sha256": sha256_file(args.schema_reference),
                "top_level_fields": ["tools", "messages"],
                "loss_mask_rule": "historical assistant messages use use_loss=false; the sole target omits use_loss",
            },
            "inputs": {
                "video_qa": {
                    "path": str(args.qa.resolve()),
                    "sha256": sha256_file(args.qa),
                    "records": counts["video_qa"],
                },
                "agentic_step": {
                    "path": str(args.agentic.resolve()),
                    "sha256": sha256_file(args.agentic),
                    "records": counts["agentic_step"],
                },
                "agentic_manifest": {
                    "path": str(args.agentic_manifest.resolve()),
                    "sha256": sha256_file(args.agentic_manifest),
                    "records": len(agentic_provenance),
                },
            },
            "output": {
                "path": str(args.output.resolve()),
                "sha256": sha256_file(args.output),
                "bytes": args.output.stat().st_size,
                "records": output_index,
            },
            "manifest": {
                "path": str(args.manifest.resolve()),
                "sha256": sha256_file(args.manifest),
                "bytes": args.manifest.stat().st_size,
                "records": output_index,
            },
            "media": {
                "references": dict(sorted(media_counts.items())),
                "unique_references": {
                    media_type: len(paths) for media_type, paths in sorted(unique_media.items())
                },
                "missing": 0,
            },
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        summary_tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(summary_tmp, args.summary)
    finally:
        for temporary_path in (output_tmp, manifest_tmp, summary_tmp):
            temporary_path.unlink(missing_ok=True)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
