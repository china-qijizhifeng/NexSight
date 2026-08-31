"""Observation ledger variant that also reads thinking-model reasoning notes."""

from __future__ import annotations

from nexau.core.messages import ReasoningBlock, Role, TextBlock

from .observation_ledger_middleware import ObservationLedgerMiddleware


class ReasoningObservationLedgerMiddleware(ObservationLedgerMiddleware):
    """Build ledger entries from either visible text or reasoning blocks."""

    def _first_assistant_text_after(self, messages, idx: int) -> str:
        for message in messages[idx + 1 :]:
            if message.role != Role.ASSISTANT:
                continue
            texts = [
                block.text
                for block in message.content
                if isinstance(block, (TextBlock, ReasoningBlock)) and block.text.strip()
            ]
            if texts:
                joined = " ".join(" ".join(texts).split())
                if len(joined) > self.max_note_chars:
                    joined = joined[: self.max_note_chars] + " …"
                return joined
        return ""
