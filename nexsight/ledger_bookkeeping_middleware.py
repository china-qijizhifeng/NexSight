"""Bookkeeping middleware: extract structured facts from real frames BEFORE they
are stripped from context, using a dedicated bookkeeper LLM call.

Why this exists
---------------
Historical frames are removed by HistoryImageCleanupMiddleware to save tokens.
Models do not reliably keep their own notes, and even when nudged they tend to
*restate their own (possibly wrong) reasoning* rather than record fresh facts —
so a ledger rebuilt from the model's text just faithfully copies its mistakes.

This middleware instead performs the bookkeeping itself, at the moment a
visual-observation tool returns, while the real frames are still available:

    watch_clip / glance_video returns (real frames present)
        -> after_tool hook fires
        -> a dedicated *bookkeeper* prompt looks at THOSE frames and extracts
           task-relevant structured facts (e.g. countable targets + features +
           timestamps, or whether a tracked target is present)
        -> the extracted rows are appended to a ledger file on disk
    next turn -> before_model: HistoryImageCleanup strips the frames, and the
                 ledger (durable, fact-based) is injected instead.

The bookkeeper reuses the same LLM client as the main agent (obtained via the
custom provider passed in), so it needs no extra service.

Config params:
    ledger_path: absolute path to the ledger markdown file
    task_hint:   short description of what to record (counting/tracking/…)
    observation_tools: which tool outputs trigger bookkeeping
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable

from nexau.archs.main_sub.execution.hooks import (
    AfterToolHookInput,
    BeforeModelHookInput,
    HookResult,
    Middleware,
)
from nexau.core.messages import Message, Role, TextBlock

logger = logging.getLogger(__name__)

DEFAULT_OBSERVATION_TOOLS = ("watch_clip", "glance_video")

BOOKKEEPER_SYSTEM = (
    "You are a meticulous bookkeeper for a video-analysis agent. You are shown a "
    "batch of frames that were just observed in one time window. Your ONLY job is "
    "to record concrete, verifiable facts from THESE frames into a ledger — you do "
    "not answer the user's question and you do not speculate.\n\n"
    "{task_hint}\n\n"
    "Output STRICT JSON: {{\"rows\": [{{\"time\": \"<timestamp or window>\", "
    "\"observation\": \"<one concrete fact: object identity + distinguishing "
    "features + position/direction>\", \"new_or_seen\": \"new|continues|uncertain\"}}]}}. "
    "If nothing task-relevant is visible, return {{\"rows\": []}}. Be specific about "
    "distinguishing features (color, markings, plate/route digits, lane) so the same "
    "target is not double-counted later."
)


class LedgerBookkeepingMiddleware(Middleware):
    def __init__(
        self,
        *,
        enabled: bool = True,
        ledger_path: str = "/tmp/agent_ledger.md",
        task_hint: str = "Record every countable target of interest.",
        observation_tools: tuple[str, ...] | None = None,
        max_frames: int = 12,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.enabled = enabled
        self.ledger_path = ledger_path
        self.task_hint = task_hint
        self.observation_tools = tuple(observation_tools) if observation_tools else DEFAULT_OBSERVATION_TOOLS
        self.max_frames = max_frames
        # LLM connection for the bookkeeper (defaults to env, same endpoint as agent)
        self._model = model or os.getenv("LLM_MODEL")
        self._base_url = base_url or os.getenv("LLM_BASE_URL")
        self._api_key = api_key or os.getenv("LLM_API_KEY")
        self._client = None
        # reset ledger at construction
        try:
            os.makedirs(os.path.dirname(self.ledger_path), exist_ok=True)
            with open(self.ledger_path, "w", encoding="utf-8") as f:
                f.write("# Observation Ledger (bookkeeper-maintained)\n\n")
                f.write("| # | time | observation | new/seen |\n")
                f.write("|---|------|-------------|----------|\n")
            self._row_n = 0
        except Exception as e:  # pragma: no cover
            logger.warning("[Bookkeeper] could not init ledger: %s", e)

    # ------------------------------------------------------------------ #
    def before_model(self, hook_input: BeforeModelHookInput) -> HookResult:  # type: ignore[override]
        """Inject the current ledger file into context so the agent reasons over it."""
        if not self.enabled:
            return HookResult.no_changes()
        try:
            with open(self.ledger_path, encoding="utf-8") as f:
                ledger = f.read().strip()
        except Exception:
            return HookResult.no_changes()
        # only inject once there is at least one recorded data row (header is 3 rows)
        data_rows = [ln for ln in ledger.splitlines() if ln.startswith("| ") and not ln.startswith("| #")
                     and "---" not in ln]
        if not data_rows:
            return HookResult.no_changes()
        messages = hook_input.messages
        if not messages:
            return HookResult.no_changes()
        note = (
            "📒 Your bookkeeper has been recording facts from the frames you watched "
            "(the frames themselves are no longer in context). Reason over THIS ledger "
            "and base your final count/answer on it, de-duplicating targets that "
            "'continue' rather than counting them again:\n\n" + ledger
        )
        updated = list(messages)
        if updated[-1].role == Role.USER:
            last = updated[-1]
            blocks = list(last.content) + [TextBlock(text=note)]
            updated[-1] = last.model_copy(update={"content": blocks})
        else:
            updated.append(Message(role=Role.USER, content=[TextBlock(text=note)]))
        return HookResult.with_modifications(messages=updated)

    def _get_client(self):
        if self._client is None:
            # Use OpenAI-compatible client (works with the qwen SGLang endpoint).
            from openai import OpenAI

            base = (self._base_url or "").rstrip("/")
            if base and not base.endswith("/v1"):
                base = base + "/v1"
            self._client = OpenAI(api_key=self._api_key or "-", base_url=base)
        return self._client

    def _extract_frames(self, tool_output: Any) -> list[dict]:
        """Pull image blocks out of a watch_clip/glance mixed result and normalize
        them to the OpenAI image_url shape the gemini client expects.

        watch_clip returns blocks like {"type":"image","image_url":<data_uri str>,"detail":...}.
        """
        if not isinstance(tool_output, dict):
            return []
        content = tool_output.get("content")
        if not isinstance(content, list):
            return []
        raw_imgs = [
            b for b in content
            if isinstance(b, dict) and b.get("type") in ("image", "image_url") and b.get("image_url")
        ]
        if len(raw_imgs) > self.max_frames:  # subsample to bound cost
            step = len(raw_imgs) / self.max_frames
            raw_imgs = [raw_imgs[int(i * step)] for i in range(self.max_frames)]
        norm = []
        for b in raw_imgs:
            url = b.get("image_url")
            detail = b.get("detail", "high")
            if isinstance(url, dict):  # already OpenAI-nested
                norm.append({"type": "image_url", "image_url": url})
            elif isinstance(url, str):
                norm.append({"type": "image_url", "image_url": {"url": url, "detail": detail}})
        return norm

    def after_tool(self, hook_input: AfterToolHookInput) -> HookResult:  # type: ignore[override]
        if not self.enabled or hook_input.tool_name not in self.observation_tools:
            return HookResult.no_changes()

        frames = self._extract_frames(hook_input.tool_output)
        if not frames:
            return HookResult.no_changes()

        window = ""
        ti = hook_input.tool_input or {}
        if "start_time" in ti or "end_time" in ti:
            window = f"[{ti.get('start_time','?')}-{ti.get('end_time','?')}s]"

        user_content = [{"type": "text",
                         "text": f"These frames are from window {window}. Extract the ledger rows now."}]
        user_content.extend(frames)
        messages = [
            {"role": "system", "content": self.task_hint and BOOKKEEPER_SYSTEM.format(task_hint=self.task_hint)},
            {"role": "user", "content": user_content},
        ]

        try:
            rows = []
            last_err = None
            for attempt in range(5):  # endpoint is flaky (503/400); retry the bookkeeper call
                try:
                    resp = self._get_client().chat.completions.create(
                        model=self._model or "qwen35-35a3b-256k-0705-2ep-nokill",
                        messages=messages,
                        max_tokens=8192,
                        temperature=0,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    text = resp.choices[0].message.content or ""
                    rows = self._parse_rows(text)
                    if rows or text.strip():
                        break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    time.sleep(2 * (attempt + 1))
            if last_err and not rows:
                logger.warning("[Bookkeeper] extraction failed for %s after retries: %s", window, last_err)
        except Exception as e:  # pragma: no cover
            logger.warning("[Bookkeeper] extraction failed for %s: %s", window, e)
            return HookResult.no_changes()

        if rows:
            self._append(window, rows)
            logger.info("[Bookkeeper] window %s -> +%d ledger rows", window, len(rows))
        return HookResult.no_changes()

    @staticmethod
    def _parse_rows(text: str) -> list[dict]:
        text = text.strip()
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < 0:
            return []
        try:
            obj = json.loads(text[start : end + 1])
            rows = obj.get("rows", [])
            return rows if isinstance(rows, list) else []
        except Exception:
            return []

    def _append(self, window: str, rows: list[dict]) -> None:
        try:
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                for r in rows:
                    self._row_n += 1
                    t = str(r.get("time", window)).replace("|", "/")
                    obs = str(r.get("observation", "")).replace("|", "/").replace("\n", " ")
                    ns = str(r.get("new_or_seen", "")).replace("|", "/")
                    f.write(f"| {self._row_n} | {t} | {obs} | {ns} |\n")
        except Exception as e:  # pragma: no cover
            logger.warning("[Bookkeeper] append failed: %s", e)
