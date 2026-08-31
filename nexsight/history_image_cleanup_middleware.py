"""Middleware to replace historical images with a text placeholder.

Behavior:
- Runs at before_model stage for every model iteration within each agent.run()
- Replaces historical image blocks with placeholder text
- Keeps images from the most recent N tool-result rounds (default N=1)
- Keeps the latest user message unchanged (to preserve current request attachments)
"""

from __future__ import annotations

import logging

from nexau.archs.main_sub.execution.hooks import BeforeModelHookInput, HookResult, Middleware
from nexau.core.messages import ImageBlock, Message, TextBlock, ToolResultBlock

logger = logging.getLogger(__name__)


class HistoryImageCleanupMiddleware(Middleware):
    """Replace historical image blocks with a placeholder text.

    Strategy:
    - Preserve the latest user message as-is.
    - Preserve tool-result images from the latest `keep_last_tool_image_rounds`.
    - Replace other image blocks with placeholder text.
    """

    def __init__(
        self,
        *,
        placeholder: str = "[history image]",
        enabled: bool = True,
        keep_last_tool_image_rounds: int = 1,
    ) -> None:
        self.placeholder = placeholder
        self.enabled = enabled
        self.keep_last_tool_image_rounds = max(0, int(keep_last_tool_image_rounds))

    def before_model(self, hook_input: BeforeModelHookInput) -> HookResult:  # type: ignore[override]
        if not self.enabled:
            return HookResult.no_changes()

        messages = hook_input.messages
        if not messages:
            return HookResult.no_changes()

        # Keep the latest user message (current request) unchanged.
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].role.value == "user":
                last_user_idx = idx
                break

        keep_tool_msg_indices = self._collect_tool_messages_to_keep(messages)

        replaced_count = 0
        updated_messages: list[Message] = []

        for idx, message in enumerate(messages):
            if idx == last_user_idx:
                updated_messages.append(message)
                continue

            keep_tool_images = idx in keep_tool_msg_indices
            updated_message, replaced = self._replace_images_in_message(
                message,
                keep_tool_images=keep_tool_images,
            )
            replaced_count += replaced
            updated_messages.append(updated_message)

        if replaced_count == 0:
            return HookResult.no_changes()

        logger.info(
            "[HistoryImageCleanupMiddleware] Iteration=%s, replaced=%s, keep_last_tool_image_rounds=%s, placeholder='%s'",
            hook_input.current_iteration,
            replaced_count,
            self.keep_last_tool_image_rounds,
            self.placeholder,
        )
        return HookResult.with_modifications(messages=updated_messages)

    def _collect_tool_messages_to_keep(self, messages: list[Message]) -> set[int]:
        """Find tool-result message indices that belong to the latest N tool rounds."""
        if self.keep_last_tool_image_rounds <= 0:
            return set()

        # Round marker: each assistant message starts a new tool-call round.
        assistant_round = -1
        tool_msg_round_pairs: list[tuple[int, int]] = []
        for idx, message in enumerate(messages):
            role = message.role.value
            if role == "assistant":
                assistant_round += 1
                continue
            if role != "tool":
                continue
            if not self._has_tool_image(message):
                continue
            tool_msg_round_pairs.append((idx, assistant_round))

        if not tool_msg_round_pairs:
            return set()

        unique_rounds: list[int] = []
        for _, round_id in tool_msg_round_pairs:
            if round_id not in unique_rounds:
                unique_rounds.append(round_id)
        keep_rounds = set(unique_rounds[-self.keep_last_tool_image_rounds :])
        return {idx for idx, round_id in tool_msg_round_pairs if round_id in keep_rounds}

    def _has_tool_image(self, message: Message) -> bool:
        for block in message.content:
            if isinstance(block, ToolResultBlock) and isinstance(block.content, list):
                for content_block in block.content:
                    if isinstance(content_block, ImageBlock):
                        return True
        return False

    def _replace_images_in_message(self, message: Message, *, keep_tool_images: bool) -> tuple[Message, int]:
        replaced_count = 0
        changed = False
        updated_blocks = []
        artifact_refs: list[dict] = []

        def replace_image(image: ImageBlock) -> TextBlock:
            if isinstance(image.artifact_ref, dict):
                artifact_refs.append(dict(image.artifact_ref))
                label = image.artifact_ref.get("artifact_id") or image.artifact_ref.get("path")
                if label:
                    return TextBlock(text=f"{self.placeholder[:-1]}: {label}]")
            return TextBlock(text=self.placeholder)

        for block in message.content:
            if isinstance(block, ImageBlock):
                updated_blocks.append(replace_image(block))
                replaced_count += 1
                changed = True
                continue

            if isinstance(block, ToolResultBlock) and isinstance(block.content, list):
                if keep_tool_images:
                    updated_blocks.append(block)
                    continue

                updated_tool_content = []
                tool_changed = False

                for content_block in block.content:
                    if isinstance(content_block, ImageBlock):
                        updated_tool_content.append(replace_image(content_block))
                        replaced_count += 1
                        tool_changed = True
                    else:
                        updated_tool_content.append(content_block)

                if tool_changed:
                    updated_blocks.append(block.model_copy(update={"content": updated_tool_content}))
                    changed = True
                else:
                    updated_blocks.append(block)
                continue

            updated_blocks.append(block)

        if not changed:
            return message, 0

        metadata = dict(message.metadata)
        existing_refs = metadata.get("artifact_refs")
        merged_refs = list(existing_refs) if isinstance(existing_refs, list) else []
        seen = {
            (ref.get("artifact_id"), ref.get("path"))
            for ref in merged_refs
            if isinstance(ref, dict)
        }
        for ref in artifact_refs:
            key = (ref.get("artifact_id"), ref.get("path"))
            if key not in seen:
                merged_refs.append(ref)
                seen.add(key)
        if merged_refs:
            metadata["artifact_refs"] = merged_refs

        return message.model_copy(update={"content": updated_blocks, "metadata": metadata}), replaced_count
