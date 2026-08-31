#!/usr/bin/env python3
"""Validate that ledger ablation pairs differ only by the ledger treatment."""

from __future__ import annotations

import copy
import difflib
import hashlib
from pathlib import Path
import sys

import yaml

from nexsight.paths import CONFIG_ROOT


ROOT = CONFIG_ROOT / "agents"
LEDGER_TOOLS = {"ledger_add", "ledger_read"}
LEDGER_MIDDLEWARE = "nexsight.ledger_reset_middleware:LedgerResetMiddleware"
PAIRS = {
    "deepseek-v4": (
        "video_understanding_agent_deepseek_v4_finegrained_alltools_ocr_noledger_ablation_v2_xhigh.yaml",
        "video_understanding_agent_deepseek_v4_finegrained_alltools_ocr_ledger_ablation_v2_xhigh.yaml",
    ),
    "gpt-5.6": (
        "video_understanding_agent_gpt56_finegrained_alltools_ocr_noledger_ablation_v2_xhigh.yaml",
        "video_understanding_agent_gpt56_finegrained_alltools_ocr_ledger_ablation_v2_xhigh.yaml",
    ),
}


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise AssertionError(f"{path.name}: expected a YAML mapping")
    return config


def tool_names(config: dict) -> list[str]:
    return [tool["name"] for tool in config.get("tools", [])]


def middleware_names(config: dict) -> list[str]:
    return [middleware["import"] for middleware in config.get("middlewares", [])]


def without_ledger_treatment(config: dict) -> dict:
    normalized = copy.deepcopy(config)
    normalized["tools"] = [
        tool for tool in normalized.get("tools", []) if tool.get("name") not in LEDGER_TOOLS
    ]
    normalized["middlewares"] = [
        middleware
        for middleware in normalized.get("middlewares", [])
        if middleware.get("import") != LEDGER_MIDDLEWARE
    ]
    return normalized


def formatted_diff(off: dict, on: dict) -> str:
    off_text = yaml.safe_dump(off, sort_keys=False).splitlines(keepends=True)
    on_text = yaml.safe_dump(on, sort_keys=False).splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(off_text, on_text, fromfile="ledger-off", tofile="ledger-on")
    )


def validate_pair(label: str, off_name: str, on_name: str) -> str:
    off_path = ROOT / off_name
    on_path = ROOT / on_name
    off = load_config(off_path)
    on = load_config(on_path)

    off_prompt_ref = off.get("system_prompt")
    on_prompt_ref = on.get("system_prompt")
    if off_prompt_ref != on_prompt_ref:
        raise AssertionError(
            f"{label}: system_prompt references differ: {off_prompt_ref!r} != {on_prompt_ref!r}"
        )

    off_prompt_path = (off_path.parent / off_prompt_ref).resolve()
    on_prompt_path = (on_path.parent / on_prompt_ref).resolve()
    if off_prompt_path != on_prompt_path:
        raise AssertionError(f"{label}: system_prompt paths do not resolve to the same file")
    prompt_bytes = off_prompt_path.read_bytes()
    prompt_sha256 = hashlib.sha256(prompt_bytes).hexdigest()

    required_prompt_phrases = (
        "If both `ledger_add` and `ledger_read` are present",
        "If either tool is absent",
        "never invent or call unavailable tools",
    )
    prompt_text = prompt_bytes.decode("utf-8")
    for phrase in required_prompt_phrases:
        if phrase not in prompt_text:
            raise AssertionError(f"{label}: shared prompt is missing conditional ledger text: {phrase!r}")

    off_tools = tool_names(off)
    on_tools = tool_names(on)
    if LEDGER_TOOLS.intersection(off_tools):
        raise AssertionError(f"{label}: ledger-off unexpectedly exposes ledger tools: {off_tools}")
    if not LEDGER_TOOLS.issubset(on_tools):
        raise AssertionError(f"{label}: ledger-on is missing ledger tools: {on_tools}")

    off_middlewares = middleware_names(off)
    on_middlewares = middleware_names(on)
    if LEDGER_MIDDLEWARE in off_middlewares:
        raise AssertionError(f"{label}: ledger-off unexpectedly has ledger reset middleware")
    if LEDGER_MIDDLEWARE not in on_middlewares:
        raise AssertionError(f"{label}: ledger-on is missing ledger reset middleware")

    normalized_off = without_ledger_treatment(off)
    normalized_on = without_ledger_treatment(on)
    if normalized_off != normalized_on:
        raise AssertionError(
            f"{label}: configs differ beyond ledger tools/reset middleware:\n"
            f"{formatted_diff(normalized_off, normalized_on)}"
        )

    return f"{label}: OK prompt_sha256={prompt_sha256}"


def main() -> int:
    try:
        results = [validate_pair(label, *paths) for label, paths in PAIRS.items()]
    except (AssertionError, FileNotFoundError, KeyError, TypeError, UnicodeDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("\n".join(results))
    print("All ledger ablation pairs differ only by ledger tools and reset middleware.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
