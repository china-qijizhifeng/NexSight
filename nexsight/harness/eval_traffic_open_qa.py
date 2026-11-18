#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Traffic Video Understanding Open-QA Benchmark Evaluation Script

This script evaluates video understanding agents on open-ended traffic questions.
- 主 Agent 使用 Agent.from_yaml() 和 gemini_client（与 eval_traffic.py 相同）
- Judge LLM 使用 OpenAI 兼容接口评判答案正确性

Usage:
    # 基本用法（主 Agent 使用 Gemini API）
    uv run nexsight-eval \
        --config configs/agents/video_understanding_agent.yaml \
        --data benchmarks/manifests/video_agent_test_bench.jsonl \
        --videos_root /path/to/videos/ \
        --resume \
        --use_gemini \
        --use_category_prompt \
        --judge_model gpt-5 \
        --judge_api_key $JUDGE_API_KEY \
        --judge_base_url https://your-openai-compatible-endpoint/v1 \
        --threads 8
"""
import argparse
import json
import re
import traceback
import logging
import os
import contextlib
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from nexau import Agent
from nexau.core.messages import (
    ImageBlock, Message, TextBlock,
    ToolUseBlock, ToolResultBlock, ReasoningBlock
)
from nexsight.utils import parallel
from nexsight.answer_grading import answer_spec_judge, apply_post_judge_rules
from nexsight.gemini_client import create_gemini_client_provider
from nexsight.paths import CONFIG_ROOT, runtime_root
from nexsight.trace_artifacts import (
    build_evidence_index,
    classify_trace_quality,
    sanitize_trace_payload,
)


# 提取 <answer>...</answer> 标签中的内容
ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


def _json_default(obj: Any) -> Any:
    """Best-effort JSON fallback for tracer dumps (may contain custom objects)."""
    if obj is None:
        return None
    # Common patterns (pydantic / dataclasses / OpenAI objects)
    for attr in ("model_dump", "dict", "to_dict"):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        try:
            return {k: v for k, v in d.items() if not str(k).startswith("_")}
        except Exception:
            pass
    # Last resort: string representation.
    try:
        return str(obj)
    except Exception:
        return repr(obj)


# 针对不同题型的专业 System Prompt
CATEGORY_SYSTEM_PROMPTS = {
    "Congestion Determination": """
""",

    "Traffic Violation Determination": """
""",

    "tracking": """
## 追踪任务专业指导
从目标出现开始追踪，到目标消失结束追踪。

当题目是“通过车牌文本定位/追踪车辆”时，推荐采用以下流程（仅使用当前可用工具）：
1. 先调用 `get_video_metadata` 获取完整时长。
2. 先用 `glance_video(video_path, max_frames=8~12, target_height=180~360)` 做全局粗扫，记录可能出现目标的时间点。
3. 如果 glance 无法定位，改用 `watch_clip` 按时间顺序做窗口扫：
   - 用连续窗口覆盖全视频（建议 120s 窗口上限）。
   - 首轮用低采样 `fps=0.2~0.5` 且 `target_height=360` 找到疑似出现的窗口。
4. 一旦在某个窗口中疑似出现目标，立刻缩小窗口并加密：
   - 120s -> 30s -> 10s（必要时到 5s），并将 `target_height` 提升到 640 以便读车牌/细节。
   - 用 `save_frame` 导出关键帧，必要时调用子 Agent（think_with_image_agent）进行放大/裁剪来读出车牌。
5. 对“首次出现/首次驶出/首次离开”等边界问题，必须做边界二分式细化：
   - 先定位到 30s 窗口，再在窗口起点附近反复缩小直到能稳定判断最早时刻。
""",

    "counting": """
## 计数任务专业指导

当题目要求统计车辆或其他交通目标数量时，推荐采用以下流程（仅使用当前可用工具）：
1. 先调用 `get_video_metadata` 获取完整时长。
2. 明确计数口径（方向/车道/目标类别/是否只统计完整通过路口的）。
3. 先用 `glance_video` 获取整体交通流与主要事件发生的时间段（如果题目给了 window，只看 window）。
4. 将时间段切成多个不超过 120s 的连续窗口，逐窗调用 `watch_clip`：
   - 对流量较大的窗口，用更小窗口来提高采样密度（例如 120s -> 60s -> 30s）。
   - 采样建议：窗口越大 `fps` 越低；窗口越小 `fps` 越高，目标是“尽量不漏过车身进入/驶出路口的关键时刻”。
5. 计数时优先以“穿越某条虚拟线/停止线/路口中心”为判据；同一车辆在相邻帧重复出现只计一次。
6. 得到初步计数后，回看最拥挤/最不确定的窗口做二次核验（必要时提高 `target_height=640`）。
""",

    "inference": """
"""
}


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                yield json.loads(ln)
            except json.JSONDecodeError:
                continue


def load_test_data(path: Path) -> List[Dict[str, Any]]:
    records = []
    for i, obj in enumerate(iter_jsonl(path)):
        # Keep external question ids when provided so mixed benchmarks remain traceable.
        qid = obj.get("question_id", i)
        obj["_question_id"] = str(qid)
        # Backward compatibility: some traffic sets use `label` instead of `answer`.
        if "answer" not in obj and "label" in obj:
            obj["answer"] = obj.get("label")
        records.append(obj)
    return records


def load_cached_predictions(path: Path) -> Dict[str, str]:
    """Load cached predictions from a jsonl file keyed by question_id."""
    cache: Dict[str, str] = {}
    if not path.exists():
        return cache
    for obj in iter_jsonl(path):
        qid = obj.get("question_id")
        pred = obj.get("pred_answer")
        if qid is None or pred is None:
            continue
        qid_s = str(qid).strip()
        pred_s = str(pred).strip()
        if qid_s and pred_s:
            cache[qid_s] = pred_s
    return cache


def extract_answer_from_tags(text: str) -> Optional[str]:
    """从 <answer>...</answer> 标签中提取答案"""
    if not text:
        return None
    m = ANSWER_TAG_RE.search(text)
    if m:
        return m.group(1).strip()
    return None


def build_prompt(sample: Dict[str, Any], include_category_prompt: bool = False) -> str:
    """构建 prompt，要求模型将答案放在 <answer>...</answer> 标签中"""
    question = sample.get("question", "").strip()
    window = sample.get("window", "total video")
    question_type = sample.get("type", "unknown")
    answer_spec = sample.get("answer_spec")
    
    if window == "total video" or window == "all video":
        window_hint = "请分析整个视频。"
    else:
        window_hint = f"请分析视频中 {window} 秒的时间段。"
    
    if isinstance(answer_spec, dict) and answer_spec.get("kind") == "choice":
        labels = [str(label).strip() for label in answer_spec.get("labels", []) if str(label).strip()]
        allowed_labels = ", ".join(labels) if labels else "A, B, C, D"
        answer_instructions = f"""这是选择题。只回答正确选项的标签（{allowed_labels}），不要回答选项文本。
例如：<answer>A</answer>
请确保 <answer> 标签内只包含一个选项标签，不要包含解释。"""
    else:
        answer_instructions = """你必须将最终答案放在 <answer>...</answer> 标签中，例如：
- 如果问题要求回答 yes 或 no：<answer>yes</answer> 或 <answer>no</answer>
- 如果问题要求回答数字：<answer>5</answer>
- 如果问题要求回答时间：<answer>120s</answer>
- 如果问题要求回答文字描述：<answer>your description</answer>
请确保 <answer> 标签内只包含简洁的答案，不要包含解释。"""

    prompt = f"""
{window_hint}

**问题：**
{question}

**重要要求：**
请仔细分析视频内容，然后回答问题。
{answer_instructions}

"""
    should_include_category_prompt = include_category_prompt and question_type in CATEGORY_SYSTEM_PROMPTS
    if should_include_category_prompt and question_type in CATEGORY_SYSTEM_PROMPTS:
        category_prompt = CATEGORY_SYSTEM_PROMPTS[question_type]
        prompt = f"""【专业知识参考】
{category_prompt}

---

{prompt}"""
    
    return prompt


def resolve_video_path(videos_root: Path, video_name: str) -> Path:
    video_name = video_name.strip()
    video_path = Path(video_name)
    if video_path.is_absolute():
        return video_path

    candidates = []
    candidates.append(videos_root / video_name)

    normalized_name = video_name
    for prefix in ("./VNBench/", "VNBench/", "./"):
        if normalized_name.startswith(prefix):
            normalized_name = normalized_name[len(prefix):]
            break

    if normalized_name != video_name:
        candidates.append(videos_root / normalized_name)
    candidates.extend(
        [
            videos_root / "videos" / normalized_name,
            videos_root / "videos" / "VNBench_new" / normalized_name,
            videos_root / "data" / normalized_name,
        ]
    )

    if not Path(normalized_name).suffix:
        for base in [videos_root, videos_root / "videos", videos_root / "videos" / "VNBench_new", videos_root / "data"]:
            for ext in [".flv", ".ts", ".mp4", ".avi", ".mkv", ".webm", ".mov"]:
                candidates.append(base / f"{normalized_name}{ext}")

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


def serialize_agent_history(
    history: List[Message],
    *,
    artifact_root: Optional[Path] = None,
    artifact_mode: str = "reference",
) -> List[Dict[str, Any]]:
    """Serialize history without ever persisting inline image bytes."""

    def serialize_image(block: ImageBlock) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "type": "image",
            "mime_type": block.mime_type,
            "detail": block.detail,
        }
        if artifact_mode != "off" and isinstance(block.artifact_ref, dict):
            payload["artifact_ref"] = block.artifact_ref
        elif block.url and not block.url.lower().startswith("data:image/"):
            payload["url"] = block.url
        return sanitize_trace_payload(payload, artifact_root=artifact_root)

    serialized: List[Dict[str, Any]] = []
    for msg in history:
        msg_dict: Dict[str, Any] = {"role": msg.role.value, "content": []}
        for block in msg.content:
            if isinstance(block, TextBlock):
                msg_dict["content"].append({"type": "text", "text": block.text})
            elif isinstance(block, ReasoningBlock):
                msg_dict["content"].append({"type": "reasoning", "text": block.text})
            elif isinstance(block, ImageBlock):
                msg_dict["content"].append(serialize_image(block))
            elif isinstance(block, ToolUseBlock):
                msg_dict["content"].append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": sanitize_trace_payload(block.input, artifact_root=artifact_root),
                })
            elif isinstance(block, ToolResultBlock):
                content_serialized: Any = block.content
                if isinstance(block.content, list):
                    content_serialized = []
                    for sub_block in block.content:
                        if isinstance(sub_block, TextBlock):
                            content_serialized.append({"type": "text", "text": sub_block.text})
                        elif isinstance(sub_block, ImageBlock):
                            content_serialized.append(serialize_image(sub_block))
                else:
                    content_serialized = sanitize_trace_payload(content_serialized, artifact_root=artifact_root)
                msg_dict["content"].append({
                    "type": "tool_result",
                    "tool_use_id": block.tool_use_id,
                    "is_error": block.is_error,
                    "content": content_serialized,
                })

        metadata_refs = msg.metadata.get("artifact_refs") if isinstance(msg.metadata, dict) else None
        if artifact_mode != "off" and isinstance(metadata_refs, list):
            refs = [
                sanitize_trace_payload(
                    {"type": "image", "artifact_ref": ref},
                    artifact_root=artifact_root,
                )
                for ref in metadata_refs
                if isinstance(ref, dict)
            ]
            if refs:
                tool_result = next(
                    (item for item in msg_dict["content"] if item.get("type") == "tool_result"),
                    None,
                )
                if tool_result is not None:
                    if not isinstance(tool_result["content"], list):
                        tool_result["content"] = [
                            {"type": "text", "text": str(tool_result["content"])},
                        ]
                    tool_result["content"].extend(refs)
                else:
                    msg_dict["content"].extend(refs)

        serialized.append(msg_dict)
    return sanitize_trace_payload(serialized, artifact_root=artifact_root)


def normalize_agent_output(result) -> str:
    content = str(result)
    if hasattr(result, "content"):
        content = result.content
        if isinstance(content, list):
            parts = []
            for blk in content:
                if isinstance(blk, ReasoningBlock):
                    continue
                if hasattr(blk, "text"):
                    parts.append(blk.text)
                elif isinstance(blk, str):
                    parts.append(blk)
            content = "\n".join(parts)
        else:
            content = str(content)
    return str(content).strip()


class JudgeLLM:
    """调用 Judge LLM API 来判断答案是否正确（使用 OpenAI 兼容接口）"""
    
    def __init__(self, api_key: str, base_url: str, model: str, timeout: int = 60):
        from openai import OpenAI
        
        self.model = model
        self.timeout = timeout
        
        # 处理 base_url 格式
        base_url = base_url.rstrip("/")
        if "/v1" not in base_url:
            base_url = base_url + "/v1"
        
        self.client = OpenAI(
            api_key=api_key if api_key else "empty",
            base_url=base_url,
            timeout=timeout,
        )
        logging.info(f"JudgeLLM initialized: model={model}, base_url={base_url}")
    
    def judge(self, question: str, ground_truth: str, prediction: str) -> Dict[str, Any]:
        """
        使用 Judge LLM 判断预测答案是否正确
        
        Returns:
            {
                "correct": bool,
                "reason": str,
                "confidence": float (0-1)
            }
        """
        prompt = f"""你是一个专业的答案评判员。请判断预测答案是否与标准答案语义一致。

**问题：**
{question}

**标准答案：**
{ground_truth}

**预测答案：**
{prediction}

**评判规则：**
1. 如果预测答案与标准答案语义一致，判定为正确
2. 对于 yes/no 问题，答案必须完全匹配
3. 对于数字问题，数值必须相等（允许格式差异，如 "3" 和 "3次" 视为相同）
4. 对于时间问题，数值必须相等（如 "120s" 和 "120秒" 视为相同）
5. 对于描述性问题，核心语义一致即可，不要求文字完全相同
6. 如果预测答案为空或无效，判定为错误

请用以下 JSON 格式回复：
```json
{{
    "correct": true/false,
    "reason": "简要说明判断理由",
    "confidence": 0.0-1.0
}}
```

只输出 JSON，不要有其他内容。"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=500,
            )
            
            content = response.choices[0].message.content.strip() if response.choices[0].message.content else ""
            
            # 提取 JSON
            json_match = re.search(r"\{[^{}]*\}", content, re.DOTALL)
            if json_match:
                judge_result = json.loads(json_match.group())
                return {
                    "correct": bool(judge_result.get("correct", False)),
                    "reason": str(judge_result.get("reason", "")),
                    "confidence": float(judge_result.get("confidence", 0.0))
                }
            else:
                # 尝试直接解析
                judge_result = json.loads(content)
                return {
                    "correct": bool(judge_result.get("correct", False)),
                    "reason": str(judge_result.get("reason", "")),
                    "confidence": float(judge_result.get("confidence", 0.0))
                }
                
        except Exception as e:
            # 如果 judge 失败，使用简单的字符串匹配
            return self._fallback_judge(ground_truth, prediction, str(e))
    
    def _fallback_judge(self, ground_truth: str, prediction: str, error: str) -> Dict[str, Any]:
        """当 API 调用失败时的回退判断逻辑"""
        if not prediction:
            return {"correct": False, "reason": f"预测答案为空 (API error: {error})", "confidence": 1.0}
        
        gt = ground_truth.lower().strip()
        pred = prediction.lower().strip()
        
        # 简单匹配
        if gt == pred:
            return {"correct": True, "reason": "精确匹配", "confidence": 1.0}
        
        # 数字提取匹配
        gt_nums = re.findall(r"\d+", gt)
        pred_nums = re.findall(r"\d+", pred)
        if gt_nums and pred_nums and gt_nums[0] == pred_nums[0]:
            return {"correct": True, "reason": "数值匹配", "confidence": 0.9}
        
        # yes/no 匹配
        if gt in ["yes", "no"] and pred in ["yes", "no"]:
            return {"correct": gt == pred, "reason": "yes/no判断", "confidence": 1.0}
        
        return {"correct": False, "reason": f"不匹配 (fallback, API error: {error})", "confidence": 0.5}


def simple_string_match_judge(ground_truth: str, prediction: str) -> Dict[str, Any]:
    """简单的字符串匹配判断（当 Judge LLM 禁用时使用）"""
    if not prediction:
        return {"correct": False, "reason": "预测答案为空", "confidence": 1.0}
    
    gt = ground_truth.lower().strip()
    pred = prediction.lower().strip()
    
    # 精确匹配
    if gt == pred:
        return {"correct": True, "reason": "精确匹配", "confidence": 1.0}
    
    # 数字提取匹配
    gt_nums = re.findall(r"\d+", gt)
    pred_nums = re.findall(r"\d+", pred)
    if gt_nums and pred_nums and gt_nums[0] == pred_nums[0]:
        return {"correct": True, "reason": "数值匹配", "confidence": 0.9}
    
    # yes/no 匹配
    if gt in ["yes", "no"] and pred in ["yes", "no"]:
        return {"correct": gt == pred, "reason": "yes/no判断", "confidence": 1.0}
    
    # 包含匹配（宽松）
    if gt in pred or pred in gt:
        return {"correct": True, "reason": "部分匹配", "confidence": 0.7}
    
    return {"correct": False, "reason": "不匹配", "confidence": 0.5}

def judge_prediction_safely(
    *,
    judge: Any,
    answer_spec: Any,
    question: str,
    question_type: str,
    ground_truth: str,
    prediction: Optional[str],
    time_tolerance_sec: float,
) -> tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Grade a completed inference without ever asking the Agent to rerun."""

    if not prediction:
        return (
            {"correct": False, "reason": "未找到 <answer> 标签中的答案", "confidence": 1.0},
            [],
        )

    errors: List[Dict[str, str]] = []

    def deterministic_judge() -> Dict[str, Any]:
        if isinstance(answer_spec, dict):
            return answer_spec_judge(answer_spec, prediction)
        return simple_string_match_judge(ground_truth, prediction)

    try:
        # Typed benchmark answers are canonical and must never be replaced by an
        # LLM judge. The judge is only for legacy open-ended records that do not
        # define an answer_spec.
        result = deterministic_judge() if isinstance(answer_spec, dict) else (
            judge.judge(question, ground_truth, prediction) if judge is not None else deterministic_judge()
        )
        result = apply_post_judge_rules(
            question=question,
            question_type=question_type,
            ground_truth=ground_truth,
            prediction=prediction,
            judge_result=result,
            time_tolerance_sec=time_tolerance_sec,
        )
        return result, errors
    except Exception as exc:
        errors.append({"stage": "judge", "error": f"{type(exc).__name__}: {exc}"})

    try:
        result = deterministic_judge()
        result = apply_post_judge_rules(
            question=question,
            question_type=question_type,
            ground_truth=ground_truth,
            prediction=prediction,
            judge_result=result,
            time_tolerance_sec=time_tolerance_sec,
        )
        result["reason"] = "[JUDGE_FALLBACK] " + str(result.get("reason", ""))
        return result, errors
    except Exception as exc:
        errors.append({"stage": "judge_fallback", "error": f"{type(exc).__name__}: {exc}"})
        return {
            "correct": False,
            "reason": "判分后处理失败（推理结果已保留）",
            "confidence": 0.0,
        }, errors


def main():
    ap = argparse.ArgumentParser(description="Traffic Video Understanding Open-QA Evaluation")
    ap.add_argument("--data", required=True, help="Test data JSONL file")
    ap.add_argument("--videos_root", required=True, help="Root directory of video files")
    ap.add_argument("--config", default=str(CONFIG_ROOT / "agents" / "video_understanding_agent.yaml"), help="Agent YAML config")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of samples (0=all)")
    ap.add_argument("--out", default="traffic_open_qa_preds_test.jsonl", help="Output predictions file")
    ap.add_argument("--raw_out", default="", help="Optional: save raw outputs with agent history")
    ap.add_argument("--trace_out", default="", help="Optional: save tracer spans per sample (jsonl)")
    ap.add_argument("--summary_out", default="", help="Optional: write run summary to a JSON file")
    ap.add_argument("--exp_log", default="", help="Optional: append one-line summary to an experiment log JSONL")
    ap.add_argument("--run_name", default="", help="Optional: human readable run name for logs")
    ap.add_argument("--resume", action="store_true", help="Resume from existing output file")
    ap.add_argument("--threads", type=int, default=5, help="Number of parallel threads")
    ap.add_argument("--verbose", action="store_true", help="Enable verbose output")
    ap.add_argument(
        "--artifact_mode",
        choices=["off", "path"],
        default="off",
        help="Persist model-observed frames once and store only path/hash references in traces.",
    )
    ap.add_argument(
        "--artifact_root",
        default="",
        help="Fixed content-addressed image root (or NEXVIDEO_ARTIFACT_ROOT).",
    )
    ap.add_argument("--harness_control", action="store_true", help="Enable cache/retry/evidence/termination controls")
    ap.add_argument("--harness_tool_retries", type=int, default=2)
    ap.add_argument("--harness_retry_backoff_sec", type=float, default=0.5)
    ap.add_argument("--harness_max_model_calls", type=int, default=10)
    ap.add_argument("--harness_max_tool_calls", type=int, default=24)
    ap.add_argument("--harness_max_watch_clip_calls", type=int, default=12)
    ap.add_argument("--harness_max_subagent_calls", type=int, default=1)
    ap.add_argument("--harness_max_run_seconds", type=float, default=1200.0)
    ap.add_argument(
        "--harness_budget_profile",
        choices=["off", "balanced", "quality"],
        default="off",
        help="Apply task-type-specific Harness limits; global limits remain hard ceilings.",
    )
    ap.add_argument(
        "--harness_final_answer_reserve_sec",
        type=float,
        default=90.0,
        help="Stop exploration this many seconds before the wall deadline so the Agent can answer.",
    )
    ap.add_argument(
        "--harness_default_tool_start_guard_sec",
        type=float,
        default=30.0,
        help="Do not start an unclassified tool unless this much time remains beyond the answer reserve.",
    )
    ap.add_argument("--harness_evidence_saturation", type=int, default=4)
    ap.add_argument(
        "--harness_max_timeline_sample_frames",
        type=int,
        default=720,
        help="Maximum estimated frames per full-video OCR/object timeline call; 0 disables the cap.",
    )
    ap.add_argument(
        "--harness_max_scratch_read_lines",
        type=int,
        default=200,
        help="Maximum lines per file_read on question-scoped tool-output JSON; 0 disables the cap.",
    )
    ap.add_argument(
        "--harness_global_glance_frames",
        type=int,
        default=0,
        help="Minimum glance_video frames for every question type; 0 preserves model requests.",
    )
    ap.add_argument(
        "--harness_event_order_glance_frames",
        type=int,
        default=32,
        help="Minimum first-pass glance frames for event_order questions; 0 disables adaptation.",
    )
    ap.add_argument(
        "--partial_trace_dir",
        default="",
        help="Crash-safe per-attempt Harness checkpoints; defaults to <out_dir>/partial_traces.",
    )
    ap.add_argument("--harness_no_tool_cache", action="store_true")
    ap.add_argument("--harness_no_termination_guard", action="store_true")
    ap.add_argument(
        "--harness_no_forced_tool_choice",
        action="store_true",
        help=(
            "Keep tools available but omit explicit tool_choice routing for providers whose "
            "reasoning mode rejects forced tool selection."
        ),
    )
    ap.add_argument(
        "--llm_retry_attempts",
        type=int,
        default=-1,
        help="Override outer LLM call attempts per Agent turn; -1 keeps the YAML value.",
    )
    ap.add_argument(
        "--llm_client_max_retries",
        type=int,
        default=-1,
        help="Override OpenAI SDK retries; 0 disables nested retries, -1 keeps the YAML value.",
    )
    ap.add_argument(
        "--llm_timeout_sec",
        type=float,
        default=-1,
        help="Override the OpenAI client request timeout in seconds; -1 keeps the YAML value.",
    )
    
    # Judge LLM 配置（使用 OpenAI 兼容接口）
    ap.add_argument("--no_judge", action="store_true", 
                    help="Disable Judge LLM, use simple string matching instead")
    ap.add_argument("--judge_model", default="gpt-4o-mini", help="Judge LLM model name")
    ap.add_argument("--judge_api_key", default="", help="Judge LLM API key (or use JUDGE_API_KEY env)")
    ap.add_argument("--judge_base_url", default="https://api.openai.com/v1", 
                    help="Judge LLM API base URL (or use JUDGE_BASE_URL env)")
    
    # Gemini 客户端
    ap.add_argument("--use_gemini", action="store_true", help="Use Gemini official API format")
    ap.add_argument("--media_resolution", default="MEDIA_RESOLUTION_HIGH",
                    choices=["MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM", "MEDIA_RESOLUTION_HIGH"])
    ap.add_argument("--gemini_thinking_level", default="", help="Optional Gemini thinking level (e.g. low/medium/high)")
    ap.add_argument("--gemini_thinking_budget", type=int, default=-1, help="Optional Gemini thinking budget; set >=0 to enable")
    ap.add_argument("--use_category_prompt", action="store_true", help="Include category-specific prompts")
    ap.add_argument("--temperature", type=float, default=0.6, help="LLM temperature")
    ap.add_argument("--max_attempts_other", type=int, default=1, help="Max attempts for non-traffic types")
    ap.add_argument("--max_attempts_traffic", type=int, default=2, help="Max attempts for traffic types")
    ap.add_argument(
        "--retry_on_agent_error",
        type=int,
        default=0,
        help="Legacy full-question retries when agent.run raises; prefer --llm_retry_attempts instead.",
    )
    ap.add_argument(
        "--skip_agent_errors",
        action="store_true",
        help="Do not write samples whose final result is an agent execution error; useful for clean resume reruns.",
    )
    ap.add_argument(
        "--min_agent_error_retries",
        type=int,
        default=0,
        help="Minimum extra retries when agent.run raises error, even if --retry_on_agent_error is lower",
    )
    ap.add_argument(
        "--process_max_try",
        type=int,
        default=1,
        help="Worker-level retries for unexpected process_one exceptions; supervisor resume handles omissions.",
    )
    ap.add_argument("--post_time_tolerance_sec", type=float, default=2.0, help="Post-judge tolerance (seconds) for tracking time answers")
    ap.add_argument("--cached_pred_jsonl", default="", help="Optional cached prediction jsonl path")
    ap.add_argument("--cache_qids", default="", help="Comma-separated question_ids to answer directly from cache")
    
    args = ap.parse_args()
    load_dotenv()

    # Unset proxy to avoid connection issues with 10.1.2.1:7890 or similar proxies.
    # This impacts requests/httpx (Gemini client, Judge client, MCP) when the environment
    # is configured with a proxy that is not reachable from the execution environment.
    for key in ["http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
        os.environ.pop(key, None)

    if not args.verbose:
        logging.disable(logging.CRITICAL)
    else:
        logging.disable(logging.NOTSET)
        logging.basicConfig(level=logging.INFO)
        logging.getLogger().setLevel(logging.INFO)
        # Agent owns a dedicated handler; avoid printing its records twice via root.
        logging.getLogger("nexau.archs.main_sub.agent").propagate = False

    output_root = runtime_root()
    
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = Path.cwd() / data_path
    
    videos_root = Path(args.videos_root)
    if not videos_root.is_absolute():
        videos_root = Path.cwd() / videos_root
    
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = output_root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_root: Optional[Path] = None
    effective_run_name = args.run_name.strip() or out_path.stem
    if args.artifact_mode == "path":
        configured_root = args.artifact_root.strip() or os.getenv("NEXVIDEO_ARTIFACT_ROOT", "").strip()
        artifact_root = Path(configured_root) if configured_root else out_path.parent / "artifacts"
        if not artifact_root.is_absolute():
            artifact_root = (Path.cwd() / artifact_root).resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
    
    cfg = Path(args.config)
    if not cfg.is_absolute():
        cwd_candidate = (Path.cwd() / cfg).resolve()
        cfg = cwd_candidate if cwd_candidate.exists() else CONFIG_ROOT / "agents" / cfg

    # 初始化 Judge LLM（使用 OpenAI 兼容接口）
    judge = None
    if not args.no_judge:
        judge_api_key = args.judge_api_key or os.getenv("JUDGE_API_KEY") or os.getenv("LLM_API_KEY", "")
        judge_base_url = args.judge_base_url or os.getenv("JUDGE_BASE_URL") or "https://api.openai.com/v1"
        judge = JudgeLLM(
            api_key=judge_api_key,
            base_url=judge_base_url,
            model=args.judge_model,
        )

    print("=" * 80)
    print("🚗 Traffic Video Understanding Open-QA Evaluation")
    print("=" * 80)
    print(f"📁 Data file: {data_path}")
    print(f"🎬 Videos root: {videos_root}")
    print(f"📋 Agent config: {cfg}")
    print(f"📤 Output file: {out_path}")
    if args.no_judge:
        print("⚖️  Judge: DISABLED (using deterministic grading)")
    else:
        print(f"⚖️  Judge model: {args.judge_model}")
        judge_base_url = args.judge_base_url or os.getenv("JUDGE_BASE_URL") or "https://api.openai.com/v1"
        print(f"   Judge API: {judge_base_url}")
    print()

    if not data_path.exists():
        print(f"❌ Data file not found: {data_path}")
        return 1
    if not videos_root.exists():
        print(f"❌ Videos root not found: {videos_root}")
        return 1
    if not cfg.exists():
        print(f"❌ Config file not found: {cfg}")
        return 1

    # Gemini provider
    gemini_provider = None
    if args.use_gemini:
        thinking_level = args.gemini_thinking_level.strip() or "High"
        thinking_budget = args.gemini_thinking_budget if args.gemini_thinking_budget >= 0 else None
        gemini_provider = create_gemini_client_provider(
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
            model=os.getenv("LLM_MODEL"),
            media_resolution=args.media_resolution,
            temperature=args.temperature,
            include_thought_summaries=True,
            thinking_level=thinking_level,
            thinking_budget=thinking_budget,
        )
        print("🔷 Using Gemini official API format")
        print(f"   Model: {os.getenv('LLM_MODEL')}")
        print(f"   Thinking: enabled (level={thinking_level}, budget={thinking_budget if thinking_budget is not None else 'default'})")
        print("   Thought summary: hidden from agent output, available in Langfuse")

    # 加载测试数据
    records = load_test_data(data_path)
    print(f"📊 Loaded {len(records)} test samples")

    cached_pred_map: Dict[str, str] = {}
    cache_qids_set: set[str] = set()
    if args.cached_pred_jsonl:
        cache_path = Path(args.cached_pred_jsonl)
        if not cache_path.is_absolute():
            cache_path = Path.cwd() / cache_path
        cached_pred_map = load_cached_predictions(cache_path)
        if args.cache_qids.strip():
            cache_qids_set = {x.strip() for x in args.cache_qids.split(",") if x.strip()}
        print(f"🧠 Loaded cached predictions: {len(cached_pred_map)}")
        if cache_qids_set:
            print(f"   Cache-only qids: {sorted(cache_qids_set)}")

    # Resume 功能
    done_ids: set = set()
    if args.resume and out_path.exists():
        for obj in iter_jsonl(out_path):
            qid = obj.get("question_id", None)
            if qid is not None:
                done_ids.add(str(qid))
        print(f"📌 Found {len(done_ids)} completed samples, resuming...")

    # 筛选待处理样本
    todo: List[Dict[str, Any]] = []
    for sample in records:
        qid = sample.get("_question_id")
        if args.resume and qid in done_ids:
            continue
        todo.append(sample)
        if args.limit and len(todo) >= args.limit:
            break

    print(f"🔄 Processing {len(todo)} samples...")
    print()

    # 统计
    total = 0
    correct = 0
    per_type_total = defaultdict(int)
    per_type_correct = defaultdict(int)

    out_f = out_path.open("a", encoding="utf-8")
    raw_out_path = None
    if args.raw_out:
        raw_out_path = Path(args.raw_out)
        if not raw_out_path.is_absolute():
            raw_out_path = output_root / raw_out_path
        raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out_f = raw_out_path.open("a", encoding="utf-8") if raw_out_path else None

    trace_out_path = None
    if args.trace_out:
        trace_out_path = Path(args.trace_out)
        if not trace_out_path.is_absolute():
            trace_out_path = output_root / trace_out_path
        trace_out_path.parent.mkdir(parents=True, exist_ok=True)
    trace_out_f = trace_out_path.open("a", encoding="utf-8") if trace_out_path else None

    partial_trace_dir_path: Optional[Path] = None
    if args.harness_control:
        partial_trace_dir_path = Path(args.partial_trace_dir) if args.partial_trace_dir.strip() else out_path.parent / "partial_traces"
        if not partial_trace_dir_path.is_absolute():
            partial_trace_dir_path = output_root / partial_trace_dir_path
        partial_trace_dir_path.mkdir(parents=True, exist_ok=True)

    def process_one(sample: Dict[str, Any]) -> Dict[str, Any]:
        qid = sample.get("_question_id", "")
        video_name = sample.get("video", "").strip()
        question_type = sample.get("type", "unknown")
        window = sample.get("window", "total video")
        question = sample.get("question", "")
        # Preserve structured references in the dataset; text is for legacy judging/output only.
        ground_truth = str(sample.get("answer", "")).strip()
        answer_spec = sample.get("answer_spec")

        # Optional forced cache path for known unstable samples.
        if qid in cache_qids_set and qid in cached_pred_map:
            cached_pred = cached_pred_map[qid]
            cached_spec = next(
                (sample.get("answer_spec") for sample in records if sample.get("_question_id") == qid),
                None,
            )
            if isinstance(cached_spec, dict):
                judge_result = answer_spec_judge(cached_spec, cached_pred)
            elif judge is not None:
                judge_result = judge.judge(question, ground_truth, cached_pred)
            else:
                judge_result = simple_string_match_judge(ground_truth, cached_pred)
            judge_result = apply_post_judge_rules(
                question=question,
                question_type=question_type,
                ground_truth=ground_truth,
                prediction=cached_pred,
                judge_result=judge_result,
                time_tolerance_sec=args.post_time_tolerance_sec,
            )
            cached_trace_quality = classify_trace_quality(
                correct=bool(judge_result["correct"]),
                pred_answer=cached_pred,
                agent_history=[],
                evidence_index=[],
                agent_error=False,
                judge_reason=f"[CACHE] {judge_result['reason']}",
                artifact_mode=args.artifact_mode,
            )
            return {
                "question_id": qid,
                "video": video_name,
                "type": question_type,
                "window": window,
                "question": question,
                "ground_truth": ground_truth,
                "pred_answer": cached_pred,
                "correct": judge_result["correct"],
                "judge_reason": f"[CACHE] {judge_result['reason']}",
                "judge_confidence": judge_result["confidence"],
                "raw": f"[CACHE] pred_answer={cached_pred}",
                "agent_history": [],
                "trace_dump": None,
                "evidence_index": [],
                "trace_quality": cached_trace_quality,
                "agent_error": False,
                "attempts_used": 0,
            }
        
        video_path = resolve_video_path(videos_root, video_name)
        prompt = build_prompt(sample, include_category_prompt=args.use_category_prompt)
        traffic_types = {"tracking", "counting", "Congestion Determination", "Traffic Violation Determination"}
        max_attempts = args.max_attempts_traffic if question_type in traffic_types else args.max_attempts_other
        max_attempts = max(1, int(max_attempts))
        retry_on_agent_error = max(0, int(args.retry_on_agent_error), int(args.min_agent_error_retries))
        checkpoint_sequence = 0
        harness_budget_limits: Dict[str, Any] = {
            "max_model_calls": args.harness_max_model_calls,
            "max_tool_calls": args.harness_max_tool_calls,
            "max_watch_clip_calls": args.harness_max_watch_clip_calls,
            "max_run_seconds": args.harness_max_run_seconds,
        }
        if args.harness_control:
            from nexsight.harness_control_middleware import resolve_harness_budget_limits

            harness_budget_limits = resolve_harness_budget_limits(
                question_type,
                args.harness_budget_profile,
                max_model_calls=args.harness_max_model_calls,
                max_tool_calls=args.harness_max_tool_calls,
                max_watch_clip_calls=args.harness_max_watch_clip_calls,
                max_run_seconds=args.harness_max_run_seconds,
            )

        def run_attempt(retry_hint: str = "") -> Dict[str, Any]:
            nonlocal checkpoint_sequence
            last_result = {
                "pred_answer": None,
                "judge_result": {"correct": False, "reason": "Agent 执行失败", "confidence": 1.0},
                "raw": "[ERROR] agent.run failed",
                "agent_history": [],
                "trace_dump": None,
                "evidence_index": [],
                "error": True,
            }
            adaptive_retry_hint = retry_hint.strip()
            added_413_hint = False

            for error_try_idx in range(retry_on_agent_error + 1):
                checkpoint_sequence += 1
                checkpoint_path_local: Optional[Path] = None
                if partial_trace_dir_path is not None:
                    safe_qid = re.sub(r"[^A-Za-z0-9._-]+", "_", str(qid)).strip("._") or "question"
                    checkpoint_path_local = partial_trace_dir_path / safe_qid / f"attempt_{checkpoint_sequence:03d}.json"
                agent_history_local = []
                pred_answer_local = None
                raw_local = ""
                judge_result_local = {"correct": False, "reason": "", "confidence": 0.0}
                trace_dump_local = None
                evidence_index_local: List[Dict[str, Any]] = []
                inmem_tracer_local = None
                error_local = False
                inference_error_local: Optional[str] = None
                postprocess_errors_local: List[Dict[str, str]] = []
                inference_completed_local = False

                try:
                    if not video_path.exists():
                        raise FileNotFoundError(f"Video file not found: {video_path}")

                    if (
                        args.llm_retry_attempts >= 0
                        or args.llm_client_max_retries >= 0
                        or args.llm_timeout_sec >= 0
                    ):
                        from nexau.archs.main_sub.config.config import AgentConfig

                        agent_config = AgentConfig.from_yaml(cfg)
                        if args.llm_retry_attempts >= 0:
                            if args.llm_retry_attempts < 1:
                                raise ValueError("--llm_retry_attempts must be at least 1")
                            agent_config.retry_attempts = args.llm_retry_attempts
                        if args.llm_client_max_retries >= 0:
                            if agent_config.llm_config is None:
                                raise ValueError("Agent config has no llm_config to override")
                            agent_config.llm_config.max_retries = args.llm_client_max_retries
                        if args.llm_timeout_sec >= 0:
                            if args.llm_timeout_sec <= 0:
                                raise ValueError("--llm_timeout_sec must be greater than 0")
                            if agent_config.llm_config is None:
                                raise ValueError("Agent config has no llm_config to override")
                            agent_config.llm_config.timeout = args.llm_timeout_sec
                        agent = Agent(agent_config)
                    else:
                        agent = Agent.from_yaml(config_path=cfg)
                    if args.harness_control:
                        from nexsight.harness_control_middleware import HarnessControlMiddleware

                        agent.executor.middleware_manager.add(
                            HarnessControlMiddleware(
                                cache_visual_tool_calls=not args.harness_no_tool_cache,
                                termination_guard=not args.harness_no_termination_guard,
                                allow_forced_tool_choice=not args.harness_no_forced_tool_choice,
                                max_tool_retries=args.harness_tool_retries,
                                retry_backoff_seconds=args.harness_retry_backoff_sec,
                                max_model_calls=int(harness_budget_limits["max_model_calls"]),
                                max_tool_calls=int(harness_budget_limits["max_tool_calls"]),
                                max_watch_clip_calls=int(harness_budget_limits["max_watch_clip_calls"]),
                                max_subagent_calls=args.harness_max_subagent_calls,
                                max_run_seconds=float(harness_budget_limits["max_run_seconds"]),
                                final_answer_reserve_seconds=args.harness_final_answer_reserve_sec,
                                default_tool_start_guard_seconds=args.harness_default_tool_start_guard_sec,
                                evidence_saturation_threshold=args.harness_evidence_saturation,
                                max_timeline_sample_frames=args.harness_max_timeline_sample_frames,
                                max_scratch_read_lines=args.harness_max_scratch_read_lines,
                                event_order_min_glance_frames=args.harness_event_order_glance_frames,
                                global_min_glance_frames=args.harness_global_glance_frames,
                                checkpoint_path=checkpoint_path_local,
                            )
                        )

                    # Optional in-memory tracing for offline analysis.
                    if args.trace_out:
                        try:
                            from nexau.archs.tracer.adapters.in_memory import InMemoryTracer
                            from nexau.archs.tracer.composite import CompositeTracer
                        except Exception:
                            InMemoryTracer = None  # type: ignore[assignment]
                            CompositeTracer = None  # type: ignore[assignment]
                        else:
                            inmem_tracer_local = InMemoryTracer()
                            base_tracer = agent.global_storage.get("tracer")
                            if base_tracer is not None:
                                agent.global_storage.set("tracer", CompositeTracer([base_tracer, inmem_tracer_local]))
                            else:
                                agent.global_storage.set("tracer", inmem_tracer_local)

                    message = f"Video path: {video_path}\n\n{prompt}"
                    if adaptive_retry_hint:
                        message += f"\n\n[Retry Hint]\n{adaptive_retry_hint}\n"

                    run_kwargs = {
                        "context": {
                            "date": now_str(),
                            "video_path": str(video_path),
                            "question_id": qid,
                            "question_type": question_type,
                            "time_window": window,
                            "artifact_mode": args.artifact_mode,
                            "artifact_root": str(artifact_root) if artifact_root else "",
                            "run_name": effective_run_name,
                            "harness_budget_profile": args.harness_budget_profile,
                            "harness_budget_limits": dict(harness_budget_limits),
                        },
                    }
                    if gemini_provider is not None:
                        run_kwargs["custom_llm_client_provider"] = gemini_provider

                    result = agent.run(message, **run_kwargs)
                    inference_completed_local = True
                    try:
                        raw_local = normalize_agent_output(result)
                    except Exception as exc:
                        postprocess_errors_local.append(
                            {"stage": "normalize_agent_output", "error": f"{type(exc).__name__}: {exc}"}
                        )
                        raw_local = repr(result)
                    try:
                        pred_answer_local = extract_answer_from_tags(raw_local)
                    except Exception as exc:
                        postprocess_errors_local.append(
                            {"stage": "extract_answer", "error": f"{type(exc).__name__}: {exc}"}
                        )
                        pred_answer_local = None
                    try:
                        agent_history_local = serialize_agent_history(
                            agent.history,
                            artifact_root=artifact_root,
                            artifact_mode=args.artifact_mode,
                        )
                    except Exception as exc:
                        postprocess_errors_local.append(
                            {"stage": "serialize_agent_history", "error": f"{type(exc).__name__}: {exc}"}
                        )
                        agent_history_local = []

                    if inmem_tracer_local is not None:
                        try:
                            trace_dump_local = inmem_tracer_local.dump_traces()
                        except Exception as exc:
                            postprocess_errors_local.append(
                                {"stage": "dump_traces", "error": f"{type(exc).__name__}: {exc}"}
                            )
                            trace_dump_local = None

                    judge_result_local, judge_errors = judge_prediction_safely(
                        judge=judge,
                        answer_spec=answer_spec,
                        question=question,
                        question_type=question_type,
                        ground_truth=ground_truth,
                        prediction=pred_answer_local,
                        time_tolerance_sec=args.post_time_tolerance_sec,
                    )
                    postprocess_errors_local.extend(judge_errors)

                except Exception as exc:
                    if inference_completed_local:
                        postprocess_errors_local.append(
                            {"stage": "unexpected_postprocess", "error": f"{type(exc).__name__}: {exc}"}
                        )
                        if not raw_local:
                            raw_local = repr(result)
                        if not judge_result_local.get("reason"):
                            judge_result_local = {
                                "correct": False,
                                "reason": "后处理失败（推理结果已保留）",
                                "confidence": 0.0,
                            }
                    else:
                        error_local = True
                        inference_error_local = traceback.format_exc()
                        raw_local = "[ERROR] agent.run failed\n" + inference_error_local
                        judge_result_local = {"correct": False, "reason": "Agent 执行失败", "confidence": 1.0}

                if inmem_tracer_local is not None and trace_dump_local is None:
                    try:
                        trace_dump_local = inmem_tracer_local.dump_traces()
                    except Exception as exc:
                        postprocess_errors_local.append(
                            {"stage": "dump_traces_after_error", "error": f"{type(exc).__name__}: {exc}"}
                        )
                        trace_dump_local = None

                try:
                    trace_dump_local = sanitize_trace_payload(
                        trace_dump_local,
                        artifact_root=artifact_root,
                    )
                except Exception as exc:
                    postprocess_errors_local.append(
                        {"stage": "sanitize_trace", "error": f"{type(exc).__name__}: {exc}"}
                    )
                    trace_dump_local = None
                try:
                    evidence_index_local = build_evidence_index(agent_history_local, trace_dump_local)
                except Exception as exc:
                    postprocess_errors_local.append(
                        {"stage": "build_evidence_index", "error": f"{type(exc).__name__}: {exc}"}
                    )
                    evidence_index_local = []

                last_result = {
                    "pred_answer": pred_answer_local,
                    "judge_result": judge_result_local,
                    "raw": raw_local,
                    "agent_history": agent_history_local,
                    "trace_dump": trace_dump_local,
                    "evidence_index": evidence_index_local,
                    "partial_trace_path": str(checkpoint_path_local) if checkpoint_path_local else None,
                    "error": error_local,
                    "inference_error": inference_error_local,
                    "postprocess_errors": postprocess_errors_local,
                    "harness_budget_profile": args.harness_budget_profile,
                    "harness_budget_limits": dict(harness_budget_limits),
                }

                # 成功运行或已经达到错误重试上限
                if not error_local:
                    return last_result
                if error_try_idx >= retry_on_agent_error:
                    break
                if (
                    (not added_413_hint)
                    and ("413" in (raw_local or "") or "Request Entity Too Large" in (raw_local or ""))
                ):
                    added_413_hint = True
                    budget_hint = (
                        "The previous attempt exceeded request size budget (413). "
                        "Use a minimal context strategy: avoid broad high-resolution sweeps, "
                        "prefer short targeted windows with lower fps/resolution, and output final <answer> only."
                    )
                    adaptive_retry_hint = (
                        (adaptive_retry_hint + "\n" + budget_hint).strip() if adaptive_retry_hint else budget_hint
                    )

            return last_result

        best = run_attempt()
        attempts_used = 1

        for attempt_idx in range(2, max_attempts + 1):
            if best["judge_result"].get("correct", False):
                break
            retry_hint = (
                f"Previous answer was judged incorrect. Previous answer: {best.get('pred_answer')}. "
                f"Reason: {best['judge_result'].get('reason', '')}. "
                "Please re-check key temporal boundaries/counting and output only final <answer>."
            )
            cand = run_attempt(retry_hint=retry_hint)
            attempts_used = attempt_idx

            best_correct = bool(best["judge_result"].get("correct", False))
            cand_correct = bool(cand["judge_result"].get("correct", False))
            if cand_correct and not best_correct:
                best = cand
                continue
            if cand_correct == best_correct:
                cand_conf = float(cand["judge_result"].get("confidence", 0.0))
                best_conf = float(best["judge_result"].get("confidence", 0.0))
                if cand_conf > best_conf:
                    best = cand
                elif cand_conf == best_conf and (not cand.get("error", False) and best.get("error", False)):
                    best = cand

        best_evidence_index = best.get("evidence_index", [])
        try:
            trace_quality = classify_trace_quality(
                correct=bool(best["judge_result"]["correct"]),
                pred_answer=best.get("pred_answer"),
                agent_history=best.get("agent_history", []),
                evidence_index=best_evidence_index,
                agent_error=bool(best.get("error", False)),
                judge_reason=str(best["judge_result"].get("reason", "")),
                artifact_mode=args.artifact_mode,
            )
        except Exception as exc:
            best.setdefault("postprocess_errors", []).append(
                {"stage": "classify_trace_quality", "error": f"{type(exc).__name__}: {exc}"}
            )
            trace_quality = {
                "status": "quarantined",
                "trainable": False,
                "issues": ["trace_quality_postprocess_failed"],
            }

        return {
            "question_id": qid,
            "video": video_name,
            "type": question_type,
            "window": window,
            "question": question,
            "ground_truth": ground_truth,
            "pred_answer": best.get("pred_answer"),
            "correct": best["judge_result"]["correct"],
            "judge_reason": best["judge_result"]["reason"],
            "judge_confidence": best["judge_result"]["confidence"],
            "raw": best.get("raw", ""),
            "agent_history": best.get("agent_history", []),
            "trace_dump": best.get("trace_dump"),
            "evidence_index": best_evidence_index,
            "trace_quality": trace_quality,
            "partial_trace_path": best.get("partial_trace_path"),
            "agent_error": bool(best.get("error", False)),
            "inference_error": best.get("inference_error"),
            "postprocess_errors": best.get("postprocess_errors", []),
            "harness_budget_profile": best.get("harness_budget_profile", args.harness_budget_profile),
            "harness_budget_limits": best.get("harness_budget_limits", harness_budget_limits),
            "attempts_used": attempts_used,
        }

    try:
        with open(os.devnull, "w") as _devnull:
            ctx = contextlib.redirect_stdout(_devnull) if not args.verbose else contextlib.nullcontext()
            with ctx:
                for rec in parallel(
                    todo,
                    process_one,
                    threads=args.threads,
                    cache_file=None,
                    get_key_func=lambda s: str(s.get("_question_id", "")),
                    desc="Open-QA Evaluation",
                    max_try=max(1, int(args.process_max_try)),
                    sleep_time=3,
                ):
                    if rec is None:
                        continue

                    if args.skip_agent_errors and rec.get("judge_reason") == "Agent 执行失败":
                        raw = rec.get("raw", "")
                        print(
                            f"[WARN] Skipping agent error at question_id={rec.get('question_id')}.\n{raw}",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue

                    total += 1
                    qtype = rec.get("type", "unknown")
                    per_type_total[qtype] += 1

                    if rec.get("correct", False):
                        correct += 1
                        per_type_correct[qtype] += 1

                    # 写入主输出
                    rec_for_main_out = {
                        k: v
                        for k, v in rec.items()
                        if k not in ("agent_history", "trace_dump", "evidence_index", "trace_quality", "agent_error")
                    }
                    out_f.write(json.dumps(rec_for_main_out, ensure_ascii=False) + "\n")
                    out_f.flush()
                    
                    # 写入 raw 输出
                    if raw_out_f is not None:
                        raw_record = {
                            "question_id": rec.get("question_id"),
                            "video": rec.get("video"),
                            "type": rec.get("type"),
                            "question": rec.get("question"),
                            "ground_truth": rec.get("ground_truth"),
                            "answer_spec": next(
                                (
                                    sample.get("answer_spec")
                                    for sample in records
                                    if sample.get("_question_id") == rec.get("question_id")
                                ),
                                None,
                            ),
                            "pred_answer": rec.get("pred_answer"),
                            "correct": rec.get("correct"),
                            "judge_reason": rec.get("judge_reason"),
                            "artifact_root": str(artifact_root) if artifact_root else None,
                            "run_name": effective_run_name,
                            "evidence_index": rec.get("evidence_index", []),
                            "trace_quality": rec.get("trace_quality"),
                            "partial_trace_path": rec.get("partial_trace_path"),
                            "agent_error": rec.get("agent_error", False),
                            "inference_error": rec.get("inference_error"),
                            "postprocess_errors": rec.get("postprocess_errors", []),
                            "harness_budget_profile": rec.get("harness_budget_profile"),
                            "harness_budget_limits": rec.get("harness_budget_limits"),
                            "attempts_used": rec.get("attempts_used"),
                            "agent_history": rec.get("agent_history", []),
                        }
                        raw_record = sanitize_trace_payload(raw_record, artifact_root=artifact_root)
                        raw_out_f.write(json.dumps(raw_record, ensure_ascii=False) + "\n")
                        raw_out_f.flush()

                    # 写入 trace 输出（跨度树，可能较大）
                    if trace_out_f is not None:
                        trace_record = {
                            "question_id": rec.get("question_id"),
                            "type": rec.get("type"),
                            "artifact_root": str(artifact_root) if artifact_root else None,
                            "run_name": effective_run_name,
                            "evidence_index": rec.get("evidence_index", []),
                            "trace_quality": rec.get("trace_quality"),
                            "partial_trace_path": rec.get("partial_trace_path"),
                            "inference_error": rec.get("inference_error"),
                            "postprocess_errors": rec.get("postprocess_errors", []),
                            "harness_budget_profile": rec.get("harness_budget_profile"),
                            "harness_budget_limits": rec.get("harness_budget_limits"),
                            "attempts_used": rec.get("attempts_used"),
                            "trace_dump": rec.get("trace_dump"),
                        }
                        trace_record = sanitize_trace_payload(trace_record, artifact_root=artifact_root)
                        trace_out_f.write(json.dumps(trace_record, ensure_ascii=False, default=_json_default) + "\n")
                        trace_out_f.flush()

                    raw = rec.get("raw", "")
                    if isinstance(raw, str) and raw.startswith("[ERROR]"):
                        print(f"[WARN] Error at question_id={rec.get('question_id')}.\n{raw}", 
                              file=sys.stderr, flush=True)

    finally:
        out_f.close()
        if raw_out_f is not None:
            raw_out_f.close()
        if trace_out_f is not None:
            trace_out_f.close()

    # 输出统计
    acc = (correct / total) if total else 0.0
    print()
    print("=" * 80)
    print(f"🎯 TOTAL: {correct}/{total}  ACC={acc:.4f}")
    print("-" * 80)

    print("[By Question Type]")
    for qtype in sorted(per_type_total.keys()):
        ct = per_type_total[qtype]
        cc = per_type_correct[qtype]
        ca = cc / ct if ct else 0.0
        print(f"  {qtype:>35s}: {cc:>3}/{ct:<3}  ACC={ca:.4f}")

    print("=" * 80)
    print(f"📤 Saved predictions to: {out_path.resolve()}")
    if raw_out_path:
        print(f"📤 Saved raw outputs to: {raw_out_path.resolve()}")
    if trace_out_path:
        print(f"📤 Saved traces to: {trace_out_path.resolve()}")

    summary = {
        "run_name": args.run_name or "",
        "timestamp": now_str(),
        "data": str(data_path),
        "videos_root": str(videos_root),
        "config": str(cfg),
        "out": str(out_path),
        "raw_out": str(raw_out_path) if raw_out_path else "",
        "trace_out": str(trace_out_path) if trace_out_path else "",
        "total": total,
        "correct": correct,
        "accuracy": acc,
        "by_type": {
            qtype: {
                "total": int(per_type_total[qtype]),
                "correct": int(per_type_correct[qtype]),
                "accuracy": (per_type_correct[qtype] / per_type_total[qtype]) if per_type_total[qtype] else 0.0,
            }
            for qtype in sorted(per_type_total.keys())
        },
        "args": {
            k: v
            for k, v in vars(args).items()
            if k not in {"judge_api_key"}  # avoid writing secrets
        },
    }

    if args.summary_out:
        summary_path = Path(args.summary_out)
        if not summary_path.is_absolute():
            summary_path = output_root / summary_path
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.exp_log:
        exp_log_path = Path(args.exp_log)
        if not exp_log_path.is_absolute():
            exp_log_path = output_root / exp_log_path
        exp_log_path.parent.mkdir(parents=True, exist_ok=True)
        with exp_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
