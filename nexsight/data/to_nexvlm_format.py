#!/usr/bin/env python3
"""Convert video-agent result traces (*_raw.jsonl) into the OpenAI-style
message format expected by NexVLM training pipelines.

Our format (Anthropic-style content blocks):
    {question_id, type, ground_truth, pred_answer, correct, judge_reason,
     agent_history: [ {role, content:[{type:text|tool_use|tool_result|image, ...}]} ]}

Reference app expects (OpenAI-style):
    {messages: [ {role, content:str|list, tool_calls:[{id,type,function:{name,arguments}}],
                  reasoning_content:str} ]}

Usage:
    python to_nexvlm_format.py results/decay_adaptive_fixed_full_v3_raw.jsonl
    python to_nexvlm_format.py results/*_raw.jsonl --outdir results/nexvlm
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path
from typing import Any

# Absolute-path image references (avoids the 'n/gpfs/...' false hits from stray \n):
# the (?<!\w) guard ensures the '/' is not glued to a preceding word char.
_IMG_RE = re.compile(r"(?<!\w)(/[\w./一-鿿\-]+\.(?:png|jpg|jpeg|webp))", re.IGNORECASE)


def find_existing_images(*texts: str) -> list[str]:
    """Extract absolute image paths from text and keep only those on disk."""
    out: list[str] = []
    seen: set[str] = set()
    for t in texts:
        if not isinstance(t, str):
            continue
        for m in _IMG_RE.findall(t):
            if m in seen:
                continue
            seen.add(m)
            if os.path.exists(m):
                out.append(m)
    return out


def blocks(msg: dict[str, Any]) -> list[dict[str, Any]]:
    c = msg.get("content")
    if isinstance(c, list):
        return c
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    return []


def stringify_tool_result(content: Any) -> str:
    """Flatten an Anthropic tool_result payload into text (image blocks -> marker)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for x in content:
            if isinstance(x, dict):
                if x.get("type") == "image":
                    parts.append("[image]")
                elif isinstance(x.get("text"), str):
                    parts.append(x["text"])
                elif isinstance(x.get("content"), str):
                    parts.append(x["content"])
                else:
                    parts.append(json.dumps(x, ensure_ascii=False))
            else:
                parts.append(str(x))
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False)


def convert_message(msg: dict[str, Any]) -> dict[str, Any]:
    role = msg.get("role", "unknown")
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tool_result_texts: list[str] = []
    img_search: list[str] = []  # texts to scan for on-disk image paths
    n_images = 0

    for b in blocks(msg):
        t = b.get("type")
        if t == "text":
            if isinstance(b.get("text"), str):
                text_parts.append(b["text"])
                img_search.append(b["text"])
        elif t == "tool_use":
            inp = b.get("input", {})
            tool_calls.append(
                {
                    "id": b.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": b.get("name", "?"),
                        "arguments": json.dumps(inp, ensure_ascii=False),
                    },
                }
            )
            # scan tool args (save_frame output_path, run_ocr_model image_path, ...)
            if isinstance(inp, dict):
                for v in inp.values():
                    if isinstance(v, str):
                        img_search.append(v)
        elif t == "tool_result":
            body = stringify_tool_result(b.get("content"))
            tool_result_texts.append(body)
            img_search.append(body)
        elif t == "image":
            n_images += 1

    # restore images that are still on disk, as blocks the ref app understands
    existing = find_existing_images(*img_search)
    image_blocks = [{"type": "image", "image": p} for p in existing]

    out: dict[str, Any] = {"role": role}

    if role == "tool":
        body = "\n".join(tool_result_texts) or "\n".join(text_parts)
        content: list[dict[str, Any]] = [{"type": "text", "text": body}] if body else []
        content.extend(image_blocks)
        out["content"] = content if content else ""
        for b in blocks(msg):
            if b.get("type") == "tool_result" and b.get("tool_use_id"):
                out["tool_call_id"] = b["tool_use_id"]
                break
    else:
        text = "\n".join(text_parts)
        if n_images:
            text = (text + f"\n[{n_images} frame image(s) shown to model — bytes stripped]").strip()
        content = [{"type": "text", "text": text}] if text else []
        content.extend(image_blocks)
        # keep plain string when there is nothing but text (cleaner render)
        if content and not image_blocks:
            out["content"] = text
        else:
            out["content"] = content if content else ""
        if tool_calls:
            out["tool_calls"] = tool_calls

    return out


def convert_record(rec: dict[str, Any]) -> dict[str, Any]:
    history = rec.get("agent_history", [])
    messages = [convert_message(m) for m in history if isinstance(m, dict)]

    # Prepend a synthetic banner message so the benchmark verdict is visible in
    # the Messages tab (the ref app has no dedicated field for it).
    verdict = "✓ CORRECT" if str(rec.get("correct")).lower() == "true" else "✗ WRONG"
    banner = (
        f"### [{verdict}] {rec.get('question_id')} · type={rec.get('type')}\n"
        f"- **Ground Truth:** {rec.get('ground_truth')}\n"
        f"- **Prediction:** {rec.get('pred_answer')}\n"
        f"- **Judge:** {rec.get('judge_reason')}"
    )
    messages.insert(0, {"role": "system", "content": banner})

    return {
        # keep original metadata at top level (visible in the Raw JSON tab)
        "question_id": rec.get("question_id"),
        "type": rec.get("type"),
        "ground_truth": rec.get("ground_truth"),
        "pred_answer": rec.get("pred_answer"),
        "correct": rec.get("correct"),
        "judge_reason": rec.get("judge_reason"),
        "messages": messages,
        "tools": [],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="*_raw.jsonl files (globs ok)")
    ap.add_argument("--outdir", default="results/nexvlm", help="output directory")
    args = ap.parse_args()

    paths: list[Path] = []
    for pat in args.inputs:
        paths.extend(Path(p) for p in glob.glob(pat))
    paths = [p for p in paths if p.exists()]
    if not paths:
        print("no input files matched")
        return

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for src in paths:
        n = 0
        out_path = outdir / (src.stem.replace("_raw", "") + ".nexvlm.jsonl")
        with open(src, encoding="utf-8") as f, open(out_path, "w", encoding="utf-8") as g:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                g.write(json.dumps(convert_record(rec), ensure_ascii=False) + "\n")
                n += 1
        print(f"{src.name}  ->  {out_path}   ({n} records)")


if __name__ == "__main__":
    main()
