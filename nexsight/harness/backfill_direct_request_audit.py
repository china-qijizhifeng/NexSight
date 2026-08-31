#!/usr/bin/env python3
"""Backfill reconstructable request/response audit records for direct evaluations."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any


def iter_jsonl(path: Path):
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def load_evaluator(path: Path):
    spec = importlib.util.spec_from_file_location("direct_evaluator", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load evaluator: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--max-completion-tokens", type=int, default=8192)
    parser.add_argument(
        "--evaluator",
        type=Path,
        default=Path(__file__).with_name("eval_direct_uniform_frames.py"),
    )
    args = parser.parse_args()

    result_dir = args.result_dir.resolve()
    config_path = result_dir / "summary.json"
    if not config_path.is_file():
        config_path = result_dir / "run_config.json"
    summary = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    model = args.model or summary.get("model")
    if not model:
        raise ValueError("--model is required when summary.json and run_config.json are absent")
    evaluator = load_evaluator(args.evaluator.resolve())
    latest_predictions = {}
    for item in iter_jsonl(result_dir / "preds.jsonl"):
        latest_predictions[str(item.get("question_id"))] = item
    latest_responses = {}
    for item in iter_jsonl(result_dir / "raw.jsonl"):
        latest_responses[str(item.get("question_id"))] = item

    requests_path = result_dir / "requests.jsonl"
    historical_path = result_dir / "historical_responses.jsonl"
    existing = {str(item.get("question_id")) for item in iter_jsonl(requests_path)}
    written = 0
    for question_id, prediction in latest_predictions.items():
        if prediction.get("status") != "ok" or question_id in existing:
            continue
        manifest = json.loads(Path(prediction["visual_manifest"]).read_text(encoding="utf-8"))
        input_mode = prediction.get("sampling", {}).get("input_mode", "frames")
        record = {
            "question_id": question_id,
            "question": prediction.get("question"),
            "answer_spec": prediction.get("answer_spec"),
        }
        payload = evaluator.build_payload(
            record,
            manifest,
            model,
            summary.get("reasoning_effort", args.reasoning_effort),
            int(summary.get("max_completion_tokens", args.max_completion_tokens)),
            input_mode,
        )
        audit = evaluator.build_request_audit(
            question_id,
            payload,
            manifest,
            input_mode,
            "historical-backfill",
        )
        audit["backfilled"] = True
        audit["backfilled_at"] = evaluator.utc_now()
        append_jsonl(requests_path, audit)
        append_jsonl(
            historical_path,
            {
                "schema_version": "direct-historical-response-v1",
                "backfilled_at": evaluator.utc_now(),
                "question_id": question_id,
                "request_audit_id": audit["request_audit_id"],
                "request_sha256": audit["request_sha256"],
                "raw_http_response_available": False,
                "response": latest_responses.get(question_id, {}),
                "prediction": prediction,
            },
        )
        written += 1
    print(json.dumps({"result_dir": str(result_dir), "written": written}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
