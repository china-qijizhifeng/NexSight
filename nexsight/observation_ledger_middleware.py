"""Middleware that auto-maintains an observation ledger and forces it into context.

Motivation
----------
Historical video frames are stripped from context by HistoryImageCleanupMiddleware
to save tokens. The model therefore loses the actual pixels of everything it
watched more than one step ago. In practice models do NOT reliably write their
own notes (file_write usage was ~0 across runs), so their only surviving memory
is whatever text they happened to emit — scattered and un-consulted.

This middleware makes the ledger unavoidable and automatic:

- It reconstructs, every turn, a compact ledger of "at window [X,Y]s the model
  observed: <its own words>" by pairing each observation tool call
  (watch_clip / glance_video / run_ocr_model / run_object_detect* / sub-agent)
  with the assistant text that immediately followed it. Both survive image
  cleanup, so the ledger is fully recoverable from history.
- It injects that ledger as a fresh block at the end of the prompt before every
  model call, so the model is always looking at the accumulated evidence when it
  decides the next action or gives its final answer.

The model does not have to call any tool for this to work; compliance is not
required. This is the architecture-level version of "keep a case notebook and
read it while thinking".
"""

from __future__ import annotations

import logging

from nexau.core.messages import (
    Message,
    Role,
    TextBlock,
    ToolUseBlock,
)

from nexau.archs.main_sub.execution.hooks import (
    BeforeModelHookInput,
    HookResult,
    Middleware,
)

logger = logging.getLogger(__name__)

# Tools whose result is a visual observation worth recording in the ledger.
DEFAULT_OBSERVATION_TOOLS = (
    "watch_clip",
    "glance_video",
    "run_ocr_model",
    "run_video_ocr_timeline",
    "run_object_detect_model",
    "run_video_object_detect_timeline",
    "run_reid_match_model",
    "run_reid_search_model",
    "sub-agent-think_with_image_agent",
)


class ObservationLedgerMiddleware(Middleware):
    """Rebuild an observation ledger from history and inject it every turn."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        observation_tools: tuple[str, ...] | None = None,
        max_note_chars: int = 320,
        header: str = "📒 OBSERVATION LEDGER (auto-maintained from your own notes)",
    ) -> None:
        self.enabled = enabled
        self.observation_tools = tuple(observation_tools) if observation_tools else DEFAULT_OBSERVATION_TOOLS
        self.max_note_chars = max_note_chars
        self.header = header

    # ------------------------------------------------------------------ #
    def before_model(self, hook_input: BeforeModelHookInput) -> HookResult:  # type: ignore[override]
        if not self.enabled:
            return HookResult.no_changes()

        messages = hook_input.messages
        if not messages:
            return HookResult.no_changes()

        entries = self._build_ledger(messages)
        if not entries:
            return HookResult.no_changes()

        ledger_text = self._render(entries)
        updated = list(messages)

        # Append as a trailing user block so it is the last thing the model sees.
        if updated[-1].role == Role.USER:
            last = updated[-1]
            blocks = list(last.content)
            blocks.append(TextBlock(text=ledger_text))
            updated[-1] = last.model_copy(update={"content": blocks})
        else:
            updated.append(Message(role=Role.USER, content=[TextBlock(text=ledger_text)]))

        logger.info("[ObservationLedgerMiddleware] injected ledger with %d entries", len(entries))
        return HookResult.with_modifications(messages=updated)

    # ------------------------------------------------------------------ #
    def _build_ledger(self, messages: list[Message]) -> list[tuple[str, str]]:
        """Pair each observation tool call with the assistant text that follows it.

        Returns a list of (label, note) in chronological order.
        """
        # 1) collect observation tool calls in order: (index, tool_name, label)
        pending: list[tuple[int, str, str]] = []
        for i, msg in enumerate(messages):
            if msg.role != Role.ASSISTANT:
                continue
            for block in msg.content:
                if isinstance(block, ToolUseBlock) and block.name in self.observation_tools:
                    pending.append((i, block.name, self._label(block)))

        if not pending:
            return []

        entries: list[tuple[str, str]] = []
        for k, (idx, tool_name, label) in enumerate(pending):
            # the observation is described in the FIRST assistant text appearing
            # after this tool call (usually the next assistant message)
            note = self._first_assistant_text_after(messages, idx)
            if not note:
                continue
            entries.append((label, note))
        return entries

    @staticmethod
    def _label(block: ToolUseBlock) -> str:
        name = block.name
        inp = getattr(block, "input", None) or {}
        if not isinstance(inp, dict):
            return name
        if "start_time" in inp or "end_time" in inp:
            return f"{name}[{inp.get('start_time','?')}-{inp.get('end_time','?')}s]"
        if "timestamp" in inp:
            return f"{name}@{inp.get('timestamp')}s"
        if "text_prompt" in inp:
            return f"{name}({inp.get('text_prompt')})"
        return name

    def _first_assistant_text_after(self, messages: list[Message], idx: int) -> str:
        for j in range(idx + 1, len(messages)):
            msg = messages[j]
            if msg.role != Role.ASSISTANT:
                continue
            texts = [b.text for b in msg.content if isinstance(b, TextBlock) and b.text.strip()]
            if texts:
                joined = " ".join(texts).strip()
                joined = " ".join(joined.split())  # collapse whitespace
                if len(joined) > self.max_note_chars:
                    joined = joined[: self.max_note_chars] + " …"
                return joined
            # the assistant may have emitted only a tool call with no text; keep looking
        return ""

    def _render(self, entries: list[tuple[str, str]]) -> str:
        lines = [
            self.header,
            "",
            "This is the running record of everything you have observed so far "
            "(video frames themselves are no longer in context — this ledger is your memory).",
            "**Base your next action and your final answer on this ledger, not on trying to recall the frames.**",
            "",
            "| # | observation source | what you noted |",
            "|---|--------------------|----------------|",
        ]
        for n, (label, note) in enumerate(entries, start=1):
            safe = note.replace("|", "/").replace("\n", " ")
            lines.append(f"| {n} | {label} | {safe} |")
        return "\n".join(lines)
