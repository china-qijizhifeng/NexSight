#!/usr/bin/env python3
"""Strict preflight checks for the direct-first all-tools video agent."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


from nexsight.paths import CONFIG_ROOT

AGENT_CONFIG_ROOT = CONFIG_ROOT / "agents"
PROMPT_ROOT = CONFIG_ROOT / "prompts"

LEDGER_TOOLS = {"ledger_add", "ledger_read"}
REQUIRED_DIRECT_TOOLS = {
    "get_video_metadata",
    "glance_video",
    "watch_clip",
    "save_frame",
    "file_read",
    "grep",
    "ls",
}
OPTIONAL_SUPPORT_TOOLS = {
    "file_write",
    "file_edit",
    "glob",
    "multiedit",
    "bash",
    "web_search",
    "web_read",
}
OCR_TOOLS = {"run_ocr_model", "run_video_ocr_timeline"}
FULL_EXPERT_TOOLS = OCR_TOOLS | {
    "run_object_detect_model",
    "run_video_object_detect_timeline",
    "run_reid_match_model",
    "run_reid_search_model",
    "run_depth_estimation_model",
    "run_optical_flow_model",
}
OCR_MODELS = {"ocr"}
FULL_EXPERT_MODELS = {
    "ocr",
    "dino",
    "dino_processor",
    "reid",
    "reid_transform",
    "depth",
    "depth_processor",
    "raft",
}
CANONICAL_SUBAGENT_TOOL = "sub-agent-think_with_image_agent"


def _health_url(mcp_url: str) -> str:
    parts = urlsplit(mcp_url)
    path = parts.path.rstrip("/")
    for suffix in ("/sse", "/mcp"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunsplit((parts.scheme, parts.netloc, f"{path}/health", "", ""))


def _add_no_proxy_host(url: str) -> None:
    host = urlsplit(url).hostname
    if not host:
        return
    for key in ("NO_PROXY", "no_proxy"):
        entries = [
            item.strip()
            for item in os.environ.get(key, "").split(",")
            if item.strip()
        ]
        if host not in entries:
            entries.append(host)
        os.environ[key] = ",".join(entries)


def _get_json(url: str, timeout: float) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    # Cluster-local MCP endpoints must bypass the environment HTTP proxy. The
    # proxy can return a misleading 502 even while the Pod IP is healthy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            value = json.load(response)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"health request failed for {url}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"health endpoint returned {type(value).__name__}, expected object")
    return value


def _check_local_config(config_path: Path, *, allow_no_ledger: bool = False) -> dict:
    from nexau.archs.main_sub.config.config import AgentConfig
    from nexau.archs.main_sub.sub_agent_naming import build_sub_agent_tool_name

    config = AgentConfig.from_yaml(config_path)
    local_names = {tool.name for tool in config.tools}
    ledger_names = local_names & LEDGER_TOOLS
    if ledger_names and ledger_names != LEDGER_TOOLS:
        raise RuntimeError(f"incomplete ledger tools: {sorted(ledger_names)}")
    required_local_tools = REQUIRED_DIRECT_TOOLS if allow_no_ledger else REQUIRED_DIRECT_TOOLS | LEDGER_TOOLS
    missing = sorted(required_local_tools - local_names)
    if missing:
        raise RuntimeError(f"missing direct tools: {missing}")
    unbound = sorted(tool.name for tool in config.tools if tool.implementation is None)
    if unbound:
        raise RuntimeError(f"direct tools have no implementation: {unbound}")

    subagents = set((config.sub_agents or {}).keys())
    if "think_with_image_agent" not in subagents:
        raise RuntimeError("think_with_image_agent is not configured")
    canonical_name = build_sub_agent_tool_name("think_with_image_agent")
    if canonical_name != CANONICAL_SUBAGENT_TOOL:
        raise RuntimeError(f"unexpected canonical sub-agent name: {canonical_name}")

    prompt_path = PROMPT_ROOT / "system-prompt.finegrained-alltools.md"
    if CANONICAL_SUBAGENT_TOOL not in prompt_path.read_text(encoding="utf-8"):
        raise RuntimeError("system prompt does not name the canonical sub-agent tool")
    return {
        "direct_tool_count": len(local_names),
        "direct_tools": sorted(local_names),
        "optional_support_tools": sorted(local_names & OPTIONAL_SUPPORT_TOOLS),
        "ledger_enabled": ledger_names == LEDGER_TOOLS,
        "subagent_tool": canonical_name,
    }


def _check_ledger_isolation() -> dict:
    from nexsight.ledger_tools import clear_ledger, ledger_add, ledger_read

    class State:
        def __init__(self, question_id: str) -> None:
            self.question_id = question_id
            self.agent_id = "preflight"

        def get_context_value(self, key: str, default=None):
            return self.question_id if key == "question_id" else default

    with tempfile.TemporaryDirectory(prefix="nva-ledger-preflight-") as ledger_dir:
        previous = os.environ.get("AGENT_LEDGER_DIR")
        os.environ["AGENT_LEDGER_DIR"] = ledger_dir
        try:
            first, second = State("first"), State("second")
            ledger_add("1s", "first-only", agent_state=first)
            ledger_add("2s", "second-only", agent_state=second)
            first_value = json.loads(ledger_read(agent_state=first))
            second_value = json.loads(ledger_read(agent_state=second))
            if first_value["total_entries"] != 1 or "second-only" in first_value["ledger"]:
                raise RuntimeError("first ledger is not isolated")
            if second_value["total_entries"] != 1 or "first-only" in second_value["ledger"]:
                raise RuntimeError("second ledger is not isolated")
            clear_ledger(first)
            if json.loads(ledger_read(agent_state=second))["total_entries"] != 1:
                raise RuntimeError("clearing one ledger affected another")
        finally:
            if previous is None:
                os.environ.pop("AGENT_LEDGER_DIR", None)
            else:
                os.environ["AGENT_LEDGER_DIR"] = previous
    return {"isolated": True}


def _discover_mcp_tools(mcp_url: str, timeout: int) -> dict[str, object]:
    from nexau.archs.tool.builtin.mcp_client import sync_initialize_mcp_tools

    tools = sync_initialize_mcp_tools(
        [
            {
                "name": "vision_expert_models_preflight",
                "type": "http",
                "url": mcp_url,
                "headers": {
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                },
                "timeout": timeout,
                "disable_parallel": True,
            }
        ]
    )
    return {tool.name: tool for tool in tools}


def _parse_mcp_result(value: object) -> dict:
    if not isinstance(value, dict):
        raise RuntimeError(f"MCP call returned {type(value).__name__}, expected object")
    raw = value.get("result")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"MCP result is not JSON: {raw[:200]}") from exc
        if isinstance(parsed, dict):
            return parsed
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=AGENT_CONFIG_ROOT / "video_understanding_agent_qwen35b_a3b_finegrained_alltools.yaml",
    )
    parser.add_argument("--mcp-url", default=os.environ.get("VISION_MCP_URL", ""))
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--require-full-experts", action="store_true")
    parser.add_argument(
        "--allow-no-ledger",
        action="store_true",
        help="Allow configs that intentionally rely on harness evidence state instead of ledger tools",
    )
    parser.add_argument("--smoke-ocr", type=Path)
    args = parser.parse_args()

    if not args.mcp_url:
        raise RuntimeError("VISION_MCP_URL or --mcp-url is required")
    # Config parsing needs these non-secret runtime values even though the
    # preflight never calls the main LLM.
    os.environ.setdefault("LLM_BASE_URL", "http://127.0.0.1/v1")
    os.environ.setdefault("LLM_API_KEY", "preflight-not-used")
    os.environ.setdefault("LLM_MODEL", "qwen3.5-35b-a3b")
    os.environ.setdefault("LLM_TEMPERATURE", "0.1")
    os.environ["VISION_MCP_URL"] = args.mcp_url
    _add_no_proxy_host(args.mcp_url)

    report: dict[str, object] = {
        "config": str(args.config.resolve()),
        "mcp_url": args.mcp_url,
        "profile": "full_experts" if args.require_full_experts else "direct_plus_ocr",
    }
    report["local"] = _check_local_config(
        args.config.resolve(),
        allow_no_ledger=args.allow_no_ledger,
    )
    if report["local"]["ledger_enabled"]:
        report["ledger"] = _check_ledger_isolation()
    else:
        report["ledger"] = {
            "enabled": False,
            "skipped": "config uses harness-managed evidence state",
        }

    health_url = _health_url(args.mcp_url)
    health = _get_json(health_url, args.timeout)
    loaded_models = set(health.get("models_loaded") or [])
    required_models = FULL_EXPERT_MODELS if args.require_full_experts else OCR_MODELS
    missing_models = sorted(required_models - loaded_models)
    if missing_models:
        raise RuntimeError(f"MCP health is missing required models {missing_models}: {health}")
    report["mcp_health"] = {"url": health_url, "payload": health}

    mcp_tools = _discover_mcp_tools(args.mcp_url, args.timeout)
    required_tools = FULL_EXPERT_TOOLS if args.require_full_experts else OCR_TOOLS
    missing_tools = sorted(required_tools - set(mcp_tools))
    if missing_tools:
        raise RuntimeError(f"MCP tools/list is missing required tools: {missing_tools}")
    report["mcp_tools"] = sorted(mcp_tools)

    if args.smoke_ocr:
        image_path = args.smoke_ocr.resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        result = _parse_mcp_result(mcp_tools["run_ocr_model"].execute(image_path=str(image_path)))
        if result.get("success") is not True:
            raise RuntimeError(f"OCR smoke test failed: {result}")
        if not isinstance(result.get("count"), int) or result["count"] <= 0:
            raise RuntimeError(f"OCR smoke test recognized no text: {result}")
        report["ocr_smoke"] = {
            "success": True,
            "engine": result.get("engine"),
            "count": result.get("count"),
        }

    report["ok"] = True
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
