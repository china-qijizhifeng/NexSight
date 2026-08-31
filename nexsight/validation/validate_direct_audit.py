#!/usr/bin/env python3
"""Validate direct benchmark query/response audit artifacts."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path


def iter_jsonl(path: Path):
    if not path.is_file():
        return iter(())
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                yield line_no, json.loads(line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wire_payload_sha256(item: dict) -> str:
    request = item["request"]
    user_content = []
    for content in request["messages"][1]["content"]:
        if content.get("type") == "text":
            user_content.append(content)
            continue
        path = Path(content["path"])
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        user_content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{encoded}",
                    "detail": content["detail"],
                },
            }
        )
    payload = {
        "model": request["model"],
        "messages": [request["messages"][0], {"role": "user", "content": user_content}],
        "max_completion_tokens": request["max_completion_tokens"],
    }
    if request.get("reasoning_effort"):
        payload["reasoning_effort"] = request["reasoning_effort"]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--verify-images", action="store_true")
    args = parser.parse_args()
    result_dir = args.result_dir.resolve()

    requests = {}
    errors = []
    for line_no, item in iter_jsonl(result_dir / "requests.jsonl"):
        audit_id = item.get("request_audit_id")
        if not audit_id:
            errors.append(f"requests.jsonl:{line_no}: missing request_audit_id")
            continue
        requests[audit_id] = item
        if args.verify_images:
            for visual in item.get("visuals", []):
                path = Path(visual["path"])
                if not path.is_file():
                    errors.append(f"{audit_id}: missing visual {path}")
                elif sha256_file(path) != visual.get("sha256"):
                    errors.append(f"{audit_id}: visual hash mismatch {path}")
            if wire_payload_sha256(item) != item.get("wire_payload_sha256"):
                errors.append(f"{audit_id}: reconstructed wire payload hash mismatch")

    linked = set()
    for filename in ("http_attempts.jsonl", "raw.jsonl", "preds.jsonl"):
        for line_no, item in iter_jsonl(result_dir / filename):
            audit_id = item.get("request_audit_id")
            if not audit_id:
                continue
            if audit_id not in requests:
                errors.append(f"{filename}:{line_no}: unknown request_audit_id {audit_id}")
            linked.add(audit_id)

    historical = 0
    for _, item in iter_jsonl(result_dir / "historical_responses.jsonl"):
        historical += 1
        if item.get("request_audit_id") not in requests:
            errors.append(f"historical response has unknown request_audit_id {item.get('request_audit_id')}")

    report = {
        "result_dir": str(result_dir),
        "requests": len(requests),
        "linked_request_ids": len(linked),
        "historical_responses": historical,
        "errors": errors,
        "valid": not errors,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
