"""Execution controls for reliable, inspectable video-agent runs.

This middleware deliberately keeps *objective* execution state separate from the
model's semantic notes.  It can cache repeated visual observations, retry safe
transient failures, normalize tool errors, maintain a compact evidence index,
and prevent an agent from silently terminating without the required answer
shape or without observing the video.

The implementation does not persist image bytes.  It only discovers and keeps
``artifact_ref``/``image_ref`` objects already produced by tools.  Artifact
creation and trace serialization remain the responsibility of the artifact
store/trace layer.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from .trace_artifacts import sanitize_trace_payload

from nexau.archs.main_sub.execution.hooks import (
    AfterAgentHookInput,
    AfterModelHookInput,
    BeforeAgentHookInput,
    BeforeModelHookInput,
    HookResult,
    Middleware,
    ModelCallFn,
    ModelCallParams,
    ToolCallFn,
    ToolCallParams,
)
from nexau.core.messages import Message, Role, TextBlock, ToolResultBlock

logger = logging.getLogger(__name__)

PROGRESS_MARKER = "[NEXVIDEO_HARNESS_PROGRESS]"

DEFAULT_VISUAL_TOOLS = (
    "glance_video",
    "watch_clip",
    "save_frame",
    "run_ocr_model",
    "run_video_ocr_timeline",
    "run_object_detect_model",
    "run_video_object_detect_timeline",
    "run_reid_match_model",
    "run_reid_search_model",
    "sub-agent-think_with_image_agent",
)

# These tools operate on the benchmark sample's source video. The model may
# repeat or abbreviate a long path incorrectly, so execution must bind the path
# to the authoritative value placed in AgentState by the evaluator.
DEFAULT_VIDEO_PATH_TOOLS = (
    "get_video_metadata",
    "glance_video",
    "watch_clip",
    "save_frame",
    "run_video_ocr_timeline",
    "run_video_object_detect_timeline",
    "embed_video_frames",
    "retrieve_video_frames",
)

DEFAULT_IDEMPOTENT_TOOLS = DEFAULT_VISUAL_TOOLS + (
    "get_video_metadata",
    "file_read",
    "ledger_read",
)

# Tools with side effects must never be retried automatically, even if a caller
# accidentally also lists one in ``idempotent_tools``.
DEFAULT_NON_IDEMPOTENT_TOOLS = (
    "file_write",
    "file_append",
    "ledger_add",
    "ledger_clear",
    "finish",
)


BALANCED_BUDGETS_BY_QUESTION_TYPE: dict[str, dict[str, int | float]] = {
    # Temporal ordering benefits from a wider visual search, but should still
    # converge within twenty minutes rather than consuming the global ceiling.
    "event_order": {
        "max_model_calls": 12,
        "max_tool_calls": 30,
        "max_watch_clip_calls": 20,
        "max_run_seconds": 1200.0,
    },
    "sparse_ocr": {
        "max_model_calls": 8,
        "max_tool_calls": 16,
        "max_watch_clip_calls": 6,
        "max_run_seconds": 900.0,
    },
    "identity_tracking": {
        "max_model_calls": 6,
        "max_tool_calls": 12,
        "max_watch_clip_calls": 8,
        "max_run_seconds": 600.0,
    },
    "cross_window_count": {
        "max_model_calls": 8,
        "max_tool_calls": 18,
        "max_watch_clip_calls": 12,
        "max_run_seconds": 900.0,
    },
}


QUALITY_BUDGETS_BY_QUESTION_TYPE: dict[str, dict[str, int | float]] = {
    "event_order": {
        "max_model_calls": 14,
        "max_tool_calls": 36,
        "max_watch_clip_calls": 24,
        "max_run_seconds": 1500.0,
    },
    "sparse_ocr": {
        "max_model_calls": 10,
        "max_tool_calls": 20,
        "max_watch_clip_calls": 8,
        "max_run_seconds": 1080.0,
    },
    "identity_tracking": {
        "max_model_calls": 8,
        "max_tool_calls": 16,
        "max_watch_clip_calls": 10,
        "max_run_seconds": 720.0,
    },
    "cross_window_count": {
        "max_model_calls": 10,
        "max_tool_calls": 22,
        "max_watch_clip_calls": 14,
        "max_run_seconds": 1080.0,
    },
}


DEFAULT_TOOL_START_GUARD_SECONDS: dict[str, float] = {
    "get_video_metadata": 20.0,
    "file_read": 10.0,
    "ledger_read": 10.0,
    "save_frame": 30.0,
    "glance_video": 90.0,
    "watch_clip": 90.0,
    "run_ocr_model": 90.0,
    "run_object_detect_model": 90.0,
    "run_reid_match_model": 120.0,
    "run_reid_search_model": 120.0,
    "run_video_ocr_timeline": 300.0,
    "run_video_object_detect_timeline": 300.0,
    "sub-agent-think_with_image_agent": 240.0,
}


def resolve_harness_budget_limits(
    question_type: str,
    profile: str,
    *,
    max_model_calls: int,
    max_tool_calls: int,
    max_watch_clip_calls: int,
    max_run_seconds: float,
) -> dict[str, int | float]:
    """Resolve per-question limits while treating positive CLI values as ceilings.

    ``off`` preserves the old global-budget behavior. In ``balanced`` mode,
    known task types receive a smaller purpose-built budget; an explicit
    positive global limit can only tighten that preset, never silently expand
    it. Unknown task types retain the supplied global limits.
    """

    limits: dict[str, int | float] = {
        "max_model_calls": max(0, int(max_model_calls)),
        "max_tool_calls": max(0, int(max_tool_calls)),
        "max_watch_clip_calls": max(0, int(max_watch_clip_calls)),
        "max_run_seconds": max(0.0, float(max_run_seconds)),
    }
    normalized_profile = str(profile or "off").strip().lower()
    if normalized_profile == "off":
        return limits
    if normalized_profile not in {"balanced", "quality"}:
        raise ValueError(f"Unsupported Harness budget profile: {profile}")

    profile_budgets = (
        BALANCED_BUDGETS_BY_QUESTION_TYPE
        if normalized_profile == "balanced"
        else QUALITY_BUDGETS_BY_QUESTION_TYPE
    )
    preset = profile_budgets.get(str(question_type or "").strip().lower())
    if preset is None:
        return limits
    for key, profile_value in preset.items():
        configured_ceiling = limits[key]
        limits[key] = min(profile_value, configured_ceiling) if configured_ceiling > 0 else profile_value
    return limits


@dataclass(frozen=True, slots=True)
class HarnessControlFeatureFlags:
    """Independently switchable controls for ablation and gradual rollout."""

    cache_visual_tool_calls: bool = True
    retry_transient_tool_errors: bool = True
    structured_tool_errors: bool = True
    objective_evidence_index: bool = True
    inject_progress: bool = True
    force_initial_metadata: bool = True
    force_saved_frame_ocr: bool = True
    allow_forced_tool_choice: bool = True
    termination_guard: bool = True
    stagnation_hints: bool = True
    budget_control: bool = True
    bound_timeline_sampling: bool = True
    bound_scratch_reads: bool = True
    restrict_support_paths: bool = True
    controlled_artifact_paths: bool = True
    partial_checkpoints: bool = True


@dataclass(slots=True)
class _AgentHarnessState:
    tool_cache: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    evidence_fingerprints: set[str] = field(default_factory=set)
    started_monotonic: float = field(default_factory=time.monotonic)
    started_unix_ns: int = field(default_factory=time.time_ns)
    model_calls: int = 0
    tool_calls: int = 0
    tool_counts: dict[str, int] = field(default_factory=dict)
    subagent_calls: int = 0
    visual_tool_calls: int = 0
    successful_visual_tool_calls: int = 0
    cache_hits: int = 0
    retries: int = 0
    tool_errors: int = 0
    consecutive_no_new_evidence: int = 0
    guard_continues: int = 0
    blocked_tool_calls: int = 0
    rewritten_output_paths: int = 0
    adjusted_timeline_calls: int = 0
    adjusted_scratch_reads: int = 0
    adjusted_glance_calls: int = 0
    policy_blocked_tool_calls: int = 0
    video_durations: dict[str, float] = field(default_factory=dict)
    finalization_required: bool = False
    budget_reason: str | None = None
    partial_events: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)


class HarnessControlMiddleware(Middleware):
    """Execution controller for a video-understanding agent harness.

    State is isolated by the concrete ``AgentState`` object.  It is reset by
    ``before_agent`` and released by ``after_agent``.  The weak-key store also
    prevents abandoned runs from leaking memory.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        feature_flags: HarnessControlFeatureFlags | Mapping[str, bool] | None = None,
        cache_visual_tool_calls: bool | None = None,
        retry_transient_tool_errors: bool | None = None,
        structured_tool_errors: bool | None = None,
        objective_evidence_index: bool | None = None,
        inject_progress: bool | None = None,
        force_initial_metadata: bool | None = None,
        force_saved_frame_ocr: bool | None = None,
        allow_forced_tool_choice: bool | None = None,
        termination_guard: bool | None = None,
        stagnation_hints: bool | None = None,
        budget_control: bool | None = None,
        bound_timeline_sampling: bool | None = None,
        bound_scratch_reads: bool | None = None,
        restrict_support_paths: bool | None = None,
        controlled_artifact_paths: bool | None = None,
        partial_checkpoints: bool | None = None,
        visual_tools: tuple[str, ...] | list[str] | None = None,
        cacheable_visual_tools: tuple[str, ...] | list[str] | None = None,
        idempotent_tools: tuple[str, ...] | list[str] | None = None,
        non_idempotent_tools: tuple[str, ...] | list[str] | None = None,
        max_tool_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        retryable_error_codes: tuple[str, ...] | list[str] | None = None,
        stagnation_threshold: int = 2,
        max_guard_continues: int = 2,
        max_progress_evidence: int = 6,
        max_progress_chars: int = 2400,
        initial_metadata_tool: str = "get_video_metadata",
        max_model_calls: int = 10,
        max_tool_calls: int = 24,
        max_watch_clip_calls: int = 12,
        max_subagent_calls: int = 1,
        max_run_seconds: float = 1200.0,
        final_answer_reserve_seconds: float = 90.0,
        default_tool_start_guard_seconds: float = 30.0,
        tool_start_guard_seconds: Mapping[str, float] | None = None,
        evidence_saturation_threshold: int = 4,
        max_timeline_sample_frames: int = 720,
        max_scratch_read_lines: int = 200,
        global_min_glance_frames: int = 0,
        event_order_min_glance_frames: int = 32,
        controlled_output_tools: tuple[str, ...] | list[str] | None = None,
        checkpoint_path: str | Path | None = None,
        max_checkpoint_events: int = 160,
        max_checkpoint_value_chars: int = 24000,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.flags = self._resolve_flags(
            feature_flags,
            cache_visual_tool_calls=cache_visual_tool_calls,
            retry_transient_tool_errors=retry_transient_tool_errors,
            structured_tool_errors=structured_tool_errors,
            objective_evidence_index=objective_evidence_index,
            inject_progress=inject_progress,
            force_initial_metadata=force_initial_metadata,
            force_saved_frame_ocr=force_saved_frame_ocr,
            allow_forced_tool_choice=allow_forced_tool_choice,
            termination_guard=termination_guard,
            stagnation_hints=stagnation_hints,
            budget_control=budget_control,
            bound_timeline_sampling=bound_timeline_sampling,
            bound_scratch_reads=bound_scratch_reads,
            restrict_support_paths=restrict_support_paths,
            controlled_artifact_paths=controlled_artifact_paths,
            partial_checkpoints=partial_checkpoints,
        )
        self.visual_tools = frozenset(visual_tools or DEFAULT_VISUAL_TOOLS)
        self.cacheable_visual_tools = frozenset(cacheable_visual_tools or self.visual_tools)
        self.idempotent_tools = frozenset(idempotent_tools or DEFAULT_IDEMPOTENT_TOOLS)
        self.non_idempotent_tools = frozenset(non_idempotent_tools or DEFAULT_NON_IDEMPOTENT_TOOLS)
        self.max_tool_retries = max(0, int(max_tool_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.retryable_error_codes = frozenset(
            retryable_error_codes or ("RATE_LIMITED", "SERVICE_UNAVAILABLE", "TIMEOUT")
        )
        self.stagnation_threshold = max(1, int(stagnation_threshold))
        self.max_guard_continues = max(0, int(max_guard_continues))
        self.max_progress_evidence = max(1, int(max_progress_evidence))
        self.max_progress_chars = max(400, int(max_progress_chars))
        self.initial_metadata_tool = str(initial_metadata_tool)
        self.max_model_calls = max(0, int(max_model_calls))
        self.max_tool_calls = max(0, int(max_tool_calls))
        self.max_watch_clip_calls = max(0, int(max_watch_clip_calls))
        self.max_subagent_calls = max(0, int(max_subagent_calls))
        self.max_run_seconds = max(0.0, float(max_run_seconds))
        self.final_answer_reserve_seconds = max(0.0, float(final_answer_reserve_seconds))
        self.default_tool_start_guard_seconds = max(0.0, float(default_tool_start_guard_seconds))
        self.tool_start_guard_seconds = {
            **DEFAULT_TOOL_START_GUARD_SECONDS,
            **{
                str(name): max(0.0, float(seconds))
                for name, seconds in (tool_start_guard_seconds or {}).items()
            },
        }
        self.evidence_saturation_threshold = max(0, int(evidence_saturation_threshold))
        self.max_timeline_sample_frames = max(0, int(max_timeline_sample_frames))
        self.max_scratch_read_lines = max(0, int(max_scratch_read_lines))
        self.global_min_glance_frames = max(0, int(global_min_glance_frames))
        self.event_order_min_glance_frames = max(0, int(event_order_min_glance_frames))
        self.controlled_output_tools = frozenset(
            controlled_output_tools
            or ("save_frame", "run_video_ocr_timeline", "run_video_object_detect_timeline")
        )
        self.checkpoint_path = Path(checkpoint_path).expanduser() if checkpoint_path else None
        self.max_checkpoint_events = max(8, int(max_checkpoint_events))
        self.max_checkpoint_value_chars = max(1000, int(max_checkpoint_value_chars))
        self._sleep = sleep_fn or time.sleep
        self._checkpoint_lock = threading.RLock()

        self._states: weakref.WeakKeyDictionary[Any, _AgentHarnessState] = weakref.WeakKeyDictionary()
        # A fallback makes the middleware usable with small test/integration state
        # proxies that do not support weak references.
        self._fallback_states: dict[int, _AgentHarnessState] = {}
        self._states_lock = threading.RLock()

    @staticmethod
    def _resolve_flags(
        feature_flags: HarnessControlFeatureFlags | Mapping[str, bool] | None,
        **overrides: bool | None,
    ) -> HarnessControlFeatureFlags:
        if feature_flags is None:
            flags = HarnessControlFeatureFlags()
        elif isinstance(feature_flags, HarnessControlFeatureFlags):
            flags = feature_flags
        else:
            flags = HarnessControlFeatureFlags(**dict(feature_flags))
        for name, value in overrides.items():
            if value is not None:
                flags = replace(flags, **{name: bool(value)})
        return flags

    # ------------------------------------------------------------------
    # Lifecycle and state inspection
    # ------------------------------------------------------------------
    def before_agent(self, hook_input: BeforeAgentHookInput) -> HookResult:  # type: ignore[override]
        if self.enabled:
            state = _AgentHarnessState()
            self._set_state(hook_input.agent_state, state)
            self._append_checkpoint_event(state, "agent_started", agent_name=hook_input.agent_state.agent_name)
            self._write_checkpoint(state, status="running")
        return HookResult.no_changes()

    def after_agent(self, hook_input: AfterAgentHookInput) -> HookResult:  # type: ignore[override]
        if self.enabled:
            state = self._get_state(hook_input.agent_state)
            self._append_checkpoint_event(
                state,
                "agent_finished",
                stop_reason=str(hook_input.stop_reason) if hook_input.stop_reason is not None else None,
                response=self._bounded_checkpoint_value(hook_input.agent_response),
            )
            self._write_checkpoint(state, status="completed")
            self._drop_state(hook_input.agent_state)
        return HookResult.no_changes()

    def get_state_snapshot(self, agent_state: Any) -> dict[str, Any]:
        """Return a JSON-safe snapshot for tests, tracing, and run summaries."""

        state = self._get_state(agent_state)
        with state.lock:
            return {
                "tool_calls": state.tool_calls,
                "model_calls": state.model_calls,
                "tool_counts": dict(state.tool_counts),
                "subagent_calls": state.subagent_calls,
                "visual_tool_calls": state.visual_tool_calls,
                "successful_visual_tool_calls": state.successful_visual_tool_calls,
                "cache_hits": state.cache_hits,
                "retries": state.retries,
                "tool_errors": state.tool_errors,
                "consecutive_no_new_evidence": state.consecutive_no_new_evidence,
                "guard_continues": state.guard_continues,
                "blocked_tool_calls": state.blocked_tool_calls,
                "rewritten_output_paths": state.rewritten_output_paths,
                "adjusted_timeline_calls": state.adjusted_timeline_calls,
                "adjusted_scratch_reads": state.adjusted_scratch_reads,
                "adjusted_glance_calls": state.adjusted_glance_calls,
                "policy_blocked_tool_calls": state.policy_blocked_tool_calls,
                "video_durations": dict(state.video_durations),
                "finalization_required": state.finalization_required,
                "budget_reason": state.budget_reason,
                "elapsed_seconds": round(time.monotonic() - state.started_monotonic, 3),
                "evidence": copy.deepcopy(state.evidence),
                "feature_flags": asdict(self.flags),
            }

    def _get_state(self, agent_state: Any) -> _AgentHarnessState:
        with self._states_lock:
            try:
                state = self._states.get(agent_state)
                if state is None:
                    state = _AgentHarnessState()
                    self._states[agent_state] = state
                return state
            except TypeError:
                return self._fallback_states.setdefault(id(agent_state), _AgentHarnessState())

    def _set_state(self, agent_state: Any, state: _AgentHarnessState) -> None:
        with self._states_lock:
            try:
                self._states[agent_state] = state
            except TypeError:
                self._fallback_states[id(agent_state)] = state

    def _drop_state(self, agent_state: Any) -> None:
        with self._states_lock:
            try:
                self._states.pop(agent_state, None)
            except TypeError:
                self._fallback_states.pop(id(agent_state), None)

    # ------------------------------------------------------------------
    # Crash-safe checkpoints and hard execution budgets
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_component(value: Any, fallback: str) -> str:
        text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "")).strip("._")
        return (text[:120] or fallback)

    def _bounded_checkpoint_value(self, value: Any) -> Any:
        sanitized = sanitize_trace_payload(value)
        try:
            rendered = json.dumps(sanitized, ensure_ascii=False, default=str)
        except Exception:
            rendered = str(sanitized)
        if len(rendered) <= self.max_checkpoint_value_chars:
            return sanitized
        return {
            "truncated": True,
            "preview": rendered[: self.max_checkpoint_value_chars],
            "original_chars": len(rendered),
        }

    def _append_checkpoint_event(self, state: _AgentHarnessState, event: str, **payload: Any) -> None:
        if not self.flags.partial_checkpoints or self.checkpoint_path is None:
            return
        record = {
            "event": event,
            "unix_ns": time.time_ns(),
            "elapsed_seconds": round(time.monotonic() - state.started_monotonic, 3),
            **{key: self._bounded_checkpoint_value(value) for key, value in payload.items()},
        }
        with state.lock:
            state.partial_events.append(record)
            if len(state.partial_events) > self.max_checkpoint_events:
                state.partial_events = state.partial_events[-self.max_checkpoint_events :]

    def _write_checkpoint(self, state: _AgentHarnessState, *, status: str) -> None:
        if not self.flags.partial_checkpoints or self.checkpoint_path is None:
            return
        with state.lock:
            payload = {
                "schema_version": "nexvideo_partial_trace_v1",
                "status": status,
                "updated_unix_ns": time.time_ns(),
                "started_unix_ns": state.started_unix_ns,
                "model_calls": state.model_calls,
                "tool_calls": state.tool_calls,
                "tool_counts": dict(state.tool_counts),
                "subagent_calls": state.subagent_calls,
                "visual_tool_calls": state.visual_tool_calls,
                "successful_visual_tool_calls": state.successful_visual_tool_calls,
                "cache_hits": state.cache_hits,
                "retries": state.retries,
                "tool_errors": state.tool_errors,
                "blocked_tool_calls": state.blocked_tool_calls,
                "rewritten_output_paths": state.rewritten_output_paths,
                "adjusted_timeline_calls": state.adjusted_timeline_calls,
                "adjusted_scratch_reads": state.adjusted_scratch_reads,
                "adjusted_glance_calls": state.adjusted_glance_calls,
                "policy_blocked_tool_calls": state.policy_blocked_tool_calls,
                "video_durations": dict(state.video_durations),
                "finalization_required": state.finalization_required,
                "budget_reason": state.budget_reason,
                "evidence": copy.deepcopy(state.evidence),
                "events": copy.deepcopy(state.partial_events),
            }
        payload = sanitize_trace_payload(payload)
        destination = self.checkpoint_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        with self._checkpoint_lock:
            try:
                temporary.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8",
                )
                os.replace(temporary, destination)
            finally:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass

    def _mark_finalization(self, state: _AgentHarnessState, reason: str) -> None:
        with state.lock:
            if not state.finalization_required:
                state.finalization_required = True
                state.budget_reason = reason
                logger.info("[HarnessControl] finalization required: %s", reason)

    def _remaining_seconds(self, state: _AgentHarnessState) -> float | None:
        if self.max_run_seconds <= 0:
            return None
        elapsed = time.monotonic() - state.started_monotonic
        return self.max_run_seconds - elapsed

    def _elapsed_budget_reason(
        self,
        state: _AgentHarnessState,
        *,
        reserve_seconds: float = 0.0,
    ) -> str | None:
        remaining = self._remaining_seconds(state)
        if remaining is None:
            return None
        elapsed = self.max_run_seconds - remaining
        if remaining <= 0:
            return f"wall-clock budget reached ({elapsed:.1f}s/{self.max_run_seconds:.1f}s)"
        reserve_seconds = max(0.0, float(reserve_seconds))
        if reserve_seconds > 0 and remaining <= reserve_seconds:
            return (
                f"final-answer reserve reached ({remaining:.1f}s remaining; "
                f"{reserve_seconds:.1f}s required)"
            )
        return None

    def _tool_budget_reason(self, state: _AgentHarnessState, tool_name: str) -> str | None:
        if self.max_tool_calls > 0 and state.tool_calls >= self.max_tool_calls:
            return f"total tool-call budget reached ({state.tool_calls}/{self.max_tool_calls})"
        count = state.tool_counts.get(tool_name, 0)
        if tool_name == "watch_clip" and self.max_watch_clip_calls > 0 and count >= self.max_watch_clip_calls:
            return f"watch_clip budget reached ({count}/{self.max_watch_clip_calls})"
        if (
            tool_name.startswith("sub-agent-")
            and self.max_subagent_calls > 0
            and sum(v for k, v in state.tool_counts.items() if k.startswith("sub-agent-")) >= self.max_subagent_calls
        ):
            return f"sub-agent budget reached ({self.max_subagent_calls})"
        guard_seconds = self.tool_start_guard_seconds.get(tool_name, self.default_tool_start_guard_seconds)
        return self._elapsed_budget_reason(
            state,
            reserve_seconds=self.final_answer_reserve_seconds + guard_seconds,
        )

    @staticmethod
    def _finalization_feedback(reason: str | None) -> str:
        return (
            "[NEXVIDEO_HARNESS_FINALIZE]\n"
            f"Exploration is closed because {reason or 'the execution budget was reached'}. "
            "Do not request more tools. Use the strongest already-observed evidence, resolve the question now, "
            "and return one concise final answer inside <answer>...</answer>."
        )

    def _rewrite_controlled_output_path(
        self,
        params: ToolCallParams,
        state: _AgentHarnessState,
    ) -> ToolCallParams:
        if not self.flags.controlled_artifact_paths or params.tool_name not in self.controlled_output_tools:
            return params
        artifact_root = params.agent_state.get_context_value("artifact_root", "")
        if not artifact_root:
            return params

        root = Path(str(artifact_root)).expanduser().resolve()
        run_name = self._safe_component(params.agent_state.get_context_value("run_name", "run"), "run")
        question_id = self._safe_component(params.agent_state.get_context_value("question_id", "question"), "question")
        call_id = self._safe_component(params.tool_call_id, "call")
        original = str(params.parameters.get("output_path") or "")
        original_suffix = Path(original).suffix.lower() if original else ""
        if params.tool_name == "save_frame":
            folder = "frames"
            suffix = original_suffix if original_suffix in {".png", ".jpg", ".jpeg"} else ".png"
        else:
            folder = "tool_outputs"
            suffix = ".json"
        destination = (root / "runs" / run_name / question_id / folder / f"{params.tool_name}_{call_id}{suffix}").resolve()
        destination.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)

        parameters = dict(params.parameters)
        execution_params = dict(params.execution_params)
        parameters["output_path"] = str(destination)
        execution_params.update(parameters)
        execution_params["agent_state"] = params.agent_state
        if original != str(destination):
            with state.lock:
                state.rewritten_output_paths += 1
            logger.info("[HarnessControl] rewrote %s output_path under artifact_root", params.tool_name)
        return replace(params, parameters=parameters, execution_params=execution_params)

    def _bind_authoritative_video_path(
        self,
        params: ToolCallParams,
        state: _AgentHarnessState,
    ) -> ToolCallParams:
        if params.tool_name not in DEFAULT_VIDEO_PATH_TOOLS:
            return params
        authoritative = str(
            params.agent_state.get_context_value("video_path", "") or ""
        ).strip()
        if not authoritative:
            return params

        original = str(params.parameters.get("video_path", "") or "").strip()
        if self._video_path_keys(original) == self._video_path_keys(authoritative):
            return params

        parameters = dict(params.parameters)
        execution_params = dict(params.execution_params)
        parameters["video_path"] = authoritative
        execution_params.update(parameters)
        execution_params["agent_state"] = params.agent_state
        self._append_checkpoint_event(
            state,
            "video_path_bound",
            tool_name=params.tool_name,
            tool_call_id=params.tool_call_id,
            requested_video_path=original or None,
            authoritative_video_path=authoritative,
        )
        logger.warning(
            "[HarnessControl] bound %s video_path to the evaluator sample",
            params.tool_name,
        )
        return replace(params, parameters=parameters, execution_params=execution_params)

    @staticmethod
    def _video_path_keys(value: Any) -> tuple[str, ...]:
        raw = str(value or "").strip()
        if not raw:
            return ()
        keys = [raw]
        try:
            resolved = str(Path(raw).expanduser().resolve())
        except Exception:
            resolved = raw
        if resolved not in keys:
            keys.append(resolved)
        return tuple(keys)

    def _remember_video_duration(
        self,
        state: _AgentHarnessState,
        parameters: Mapping[str, Any],
        result: Any,
    ) -> None:
        if not isinstance(result, Mapping) or result.get("success") is False:
            return
        try:
            duration = float(result.get("duration"))
        except (TypeError, ValueError):
            return
        if duration <= 0:
            return
        paths: list[Any] = [parameters.get("video_path"), result.get("path"), result.get("video_path")]
        with state.lock:
            for path in paths:
                for key in self._video_path_keys(path):
                    state.video_durations[key] = duration

    def _bound_timeline_sampling(
        self,
        params: ToolCallParams,
        state: _AgentHarnessState,
    ) -> ToolCallParams:
        if (
            not self.flags.bound_timeline_sampling
            or self.max_timeline_sample_frames <= 0
            or params.tool_name not in {"run_video_ocr_timeline", "run_video_object_detect_timeline"}
        ):
            return params

        duration: float | None = None
        for key in self._video_path_keys(params.parameters.get("video_path")):
            with state.lock:
                duration = state.video_durations.get(key)
            if duration is not None:
                break
        if duration is None:
            return params

        start_time = 0.0
        end_time = duration
        if params.tool_name == "run_video_object_detect_timeline":
            try:
                start_time = max(0.0, float(params.parameters.get("start_time", 0.0)))
                end_time = min(duration, float(params.parameters.get("end_time", duration)))
            except (TypeError, ValueError):
                start_time, end_time = 0.0, duration
        interval = max(0.0, end_time - start_time)
        if interval <= 0:
            return params
        try:
            requested_fps = float(params.parameters.get("sampling_fps", 0.2))
        except (TypeError, ValueError):
            requested_fps = 0.2
        if requested_fps <= 0:
            return params

        # Timeline scanners include the frame at t=0, so N frames span N-1
        # sampling intervals. Round down after limiting to keep the cap strict.
        max_intervals = max(1, self.max_timeline_sample_frames - 1)
        bounded_fps = min(requested_fps, max_intervals / interval)
        # The timeline tools currently clamp their own minimum to 0.01 FPS.
        bounded_fps = max(0.01, bounded_fps)
        if bounded_fps >= requested_fps - 1e-12:
            return params

        effective_fps = math.floor(bounded_fps * 1_000_000) / 1_000_000
        estimated_frames = int(interval * effective_fps) + 1

        parameters = dict(params.parameters)
        execution_params = dict(params.execution_params)
        parameters["sampling_fps"] = effective_fps
        execution_params.update(parameters)
        execution_params["agent_state"] = params.agent_state
        with state.lock:
            state.adjusted_timeline_calls += 1
        self._append_checkpoint_event(
            state,
            "timeline_sampling_adjusted",
            tool_name=params.tool_name,
            tool_call_id=params.tool_call_id,
            requested_sampling_fps=requested_fps,
            effective_sampling_fps=parameters["sampling_fps"],
            interval_seconds=round(interval, 3),
            estimated_sample_frames=estimated_frames,
            max_timeline_sample_frames=self.max_timeline_sample_frames,
        )
        logger.info(
            "[HarnessControl] bounded %s sampling %.6f -> %.6f FPS (~%d frames)",
            params.tool_name,
            requested_fps,
            parameters["sampling_fps"],
            estimated_frames,
        )
        return replace(params, parameters=parameters, execution_params=execution_params)

    def _bound_scratch_read(
        self,
        params: ToolCallParams,
        state: _AgentHarnessState,
    ) -> ToolCallParams:
        if (
            not self.flags.bound_scratch_reads
            or self.max_scratch_read_lines <= 0
            or params.tool_name != "file_read"
        ):
            return params
        artifact_root = str(params.agent_state.get_context_value("artifact_root", "") or "").strip()
        file_path = str(params.parameters.get("file_path", "") or "").strip()
        if not artifact_root or not file_path or Path(file_path).suffix.lower() != ".json":
            return params

        root = Path(artifact_root).expanduser().resolve()
        run_name = self._safe_component(params.agent_state.get_context_value("run_name", "run"), "run")
        question_id = self._safe_component(
            params.agent_state.get_context_value("question_id", "question"),
            "question",
        )
        controlled_dir = (root / "runs" / run_name / question_id / "tool_outputs").resolve()
        candidate = Path(file_path).expanduser().resolve()
        try:
            candidate.relative_to(controlled_dir)
        except ValueError:
            return params

        try:
            requested_limit = int(params.parameters.get("limit", 2000))
        except (TypeError, ValueError):
            requested_limit = 2000
        effective_limit = min(max(1, requested_limit), self.max_scratch_read_lines)
        if effective_limit == requested_limit:
            return params

        parameters = dict(params.parameters)
        execution_params = dict(params.execution_params)
        parameters["limit"] = effective_limit
        execution_params.update(parameters)
        execution_params["agent_state"] = params.agent_state
        with state.lock:
            state.adjusted_scratch_reads += 1
        self._append_checkpoint_event(
            state,
            "scratch_read_bounded",
            tool_name=params.tool_name,
            tool_call_id=params.tool_call_id,
            file_path=str(candidate),
            requested_limit=requested_limit,
            effective_limit=effective_limit,
            suggested_action="Use grep first, then file_read a small line range around relevant matches.",
        )
        logger.info(
            "[HarnessControl] bounded controlled JSON read from %d to %d lines",
            requested_limit,
            effective_limit,
        )
        return replace(params, parameters=parameters, execution_params=execution_params)

    def _adapt_glance_coverage(
        self,
        params: ToolCallParams,
        state: _AgentHarnessState,
    ) -> ToolCallParams:
        if params.tool_name != "glance_video":
            return params
        question_type = str(params.agent_state.get_context_value("question_type", "") or "").strip().lower()
        target_frames = self.global_min_glance_frames
        if question_type == "event_order":
            target_frames = max(target_frames, self.event_order_min_glance_frames)
        if target_frames <= 0:
            return params
        try:
            requested_frames = int(params.parameters.get("max_frames", 8))
        except (TypeError, ValueError):
            requested_frames = 8
        effective_frames = max(requested_frames, target_frames)
        if effective_frames == requested_frames:
            return params

        parameters = dict(params.parameters)
        execution_params = dict(params.execution_params)
        parameters["max_frames"] = effective_frames
        execution_params.update(parameters)
        execution_params["agent_state"] = params.agent_state
        with state.lock:
            state.adjusted_glance_calls += 1
        self._append_checkpoint_event(
            state,
            "glance_coverage_adjusted",
            tool_name=params.tool_name,
            tool_call_id=params.tool_call_id,
            question_type=question_type,
            requested_max_frames=requested_frames,
            effective_max_frames=effective_frames,
            global_min_glance_frames=self.global_min_glance_frames,
            event_order_min_glance_frames=self.event_order_min_glance_frames,
        )
        logger.info(
            "[HarnessControl] expanded %s glance from %d to %d frames",
            question_type or "unknown",
            requested_frames,
            effective_frames,
        )
        return replace(params, parameters=parameters, execution_params=execution_params)

    def _support_path_policy_error(
        self,
        params: ToolCallParams,
        state: _AgentHarnessState,
    ) -> dict[str, Any] | None:
        path_keys = {"file_read": "file_path", "grep": "path", "ls": "path"}
        path_key = path_keys.get(params.tool_name)
        if not self.flags.restrict_support_paths or path_key is None:
            return None

        artifact_root = str(params.agent_state.get_context_value("artifact_root", "") or "").strip()
        requested_path = str(params.parameters.get(path_key, "") or "").strip()
        allowed = False
        allowed_root: Path | None = None
        candidate: Path | None = None
        if artifact_root and requested_path:
            root = Path(artifact_root).expanduser().resolve()
            run_name = self._safe_component(params.agent_state.get_context_value("run_name", "run"), "run")
            question_id = self._safe_component(
                params.agent_state.get_context_value("question_id", "question"),
                "question",
            )
            allowed_root = (root / "runs" / run_name / question_id).resolve()
            candidate = Path(requested_path).expanduser().resolve()
            try:
                candidate.relative_to(allowed_root)
                allowed = True
            except ValueError:
                allowed = False
        if allowed:
            return None

        with state.lock:
            state.policy_blocked_tool_calls += 1
        message = (
            f"{params.tool_name} may only access this question's Harness artifact directory"
            f" ({allowed_root or '<artifact_root unavailable>'}); requested {candidate or requested_path or '<empty>'}"
        )
        result = {
            "ok": False,
            "success": False,
            "status": "error",
            "code": "POLICY_BLOCKED",
            "retryable": False,
            "suggested_action": "Use only files created for this question, or return to the video observation tools.",
            "error": message,
            "tool_name": params.tool_name,
            "attempts": 0,
        }
        self._append_checkpoint_event(
            state,
            "tool_call_policy_blocked",
            tool_name=params.tool_name,
            tool_call_id=params.tool_call_id,
            parameters=params.parameters,
            reason=message,
        )
        self._write_checkpoint(state, status="running")
        return result

    # ------------------------------------------------------------------
    # Deterministic model-call routing
    # ------------------------------------------------------------------
    def wrap_model_call(self, params: ModelCallParams, call_next: ModelCallFn) -> Any:  # type: ignore[override]
        """Apply deterministic first-step routing and hard finalization."""

        if not self.enabled or params.agent_state is None:
            return call_next(params)

        state = self._get_state(params.agent_state)
        with state.lock:
            state.model_calls += 1
            model_calls = state.model_calls
            untouched = state.tool_calls == 0

        if self.flags.budget_control:
            reason = self._elapsed_budget_reason(
                state,
                reserve_seconds=self.final_answer_reserve_seconds,
            )
            if reason is None and self.max_model_calls > 0 and model_calls >= self.max_model_calls:
                reason = f"model-call budget reached ({model_calls}/{self.max_model_calls})"
            if reason:
                self._mark_finalization(state, reason)

        with state.lock:
            finalization_required = state.finalization_required
            budget_reason = state.budget_reason

        routed_params = params
        route = "auto"
        api_type = str(getattr(params.llm_config, "api_type", ""))
        api_params = dict(params.api_params)
        if not self.flags.allow_forced_tool_choice:
            # Some OpenAI-compatible reasoning endpoints accept tools but reject
            # any explicit tool_choice value (including a named function). The
            # system prompt still specifies the required workflow, while the
            # Harness retains budgets, guards, and the complete tool inventory.
            api_params.pop("tool_choice", None)
        if finalization_required:
            route = "finalize"
            messages = self._append_user_text(
                self._remove_previous_finalization(list(params.messages)),
                self._finalization_feedback(budget_reason),
            )
            if self.flags.allow_forced_tool_choice:
                api_params["tool_choice"] = "none"
            routed_params = replace(params, messages=messages, tools=[], api_params=api_params)
        elif (
            self.flags.force_initial_metadata
            and untouched
            and self.initial_metadata_tool in self._model_tool_names(params.tools)
        ):
            if not self.flags.allow_forced_tool_choice:
                route = "guided_metadata"
            else:
                route = "forced_metadata"
                if api_type == "openai_responses":
                    api_params["tool_choice"] = {"type": "function", "name": self.initial_metadata_tool}
                elif api_type == "openai_chat_completion":
                    api_params["tool_choice"] = {
                        "type": "function",
                        "function": {"name": self.initial_metadata_tool},
                    }
                else:
                    route = "auto"
            if route == "forced_metadata":
                logger.info("[HarnessControl] forcing initial tool: %s", self.initial_metadata_tool)
                routed_params = replace(params, api_params=api_params)
            elif route == "guided_metadata":
                logger.info(
                    "[HarnessControl] provider compatibility: leaving initial tool selection automatic"
                )
                routed_params = replace(params, api_params=api_params)
        elif self.flags.force_saved_frame_ocr:
            question_type = str(
                params.agent_state.get_context_value("question_type", "") or ""
            ).strip().lower()
            with state.lock:
                saved_frame_evidence = any(
                    item.get("source_tool") == "save_frame" for item in state.evidence
                )
                single_frame_ocr_calls = state.tool_counts.get("run_ocr_model", 0)
            if (
                question_type == "sparse_ocr"
                and saved_frame_evidence
                and single_frame_ocr_calls == 0
                and "run_ocr_model" in self._model_tool_names(params.tools)
            ):
                if not self.flags.allow_forced_tool_choice:
                    route = "guided_single_frame_ocr"
                else:
                    route = "forced_single_frame_ocr"
                    if api_type == "openai_responses":
                        api_params["tool_choice"] = {"type": "function", "name": "run_ocr_model"}
                    elif api_type == "openai_chat_completion":
                        api_params["tool_choice"] = {
                            "type": "function",
                            "function": {"name": "run_ocr_model"},
                        }
                    else:
                        route = "auto"
                if route == "forced_single_frame_ocr":
                    logger.info("[HarnessControl] forcing single-frame OCR after save_frame")
                    routed_params = replace(params, api_params=api_params)
                elif route == "guided_single_frame_ocr":
                    logger.info(
                        "[HarnessControl] provider compatibility: leaving OCR tool selection automatic"
                    )
                    routed_params = replace(params, api_params=api_params)

        # Bound each provider request by the remaining wall time. LLMCaller may
        # retry the same turn internally, so divide the available time among
        # the configured attempts; this preserves conversation/tool history
        # without allowing one turn to overrun the question deadline.
        remaining = self._remaining_seconds(state)
        applied_timeout: float | None = None
        if remaining is not None:
            usable = remaining if route == "finalize" else remaining - self.final_answer_reserve_seconds
            retry_attempts = max(1, int(getattr(routed_params, "retry_attempts", 1) or 1))
            per_attempt_budget = max(1.0, usable / retry_attempts)
            configured_timeout = routed_params.api_params.get("timeout")
            if not isinstance(configured_timeout, (int, float)) or configured_timeout <= 0:
                configured_timeout = getattr(routed_params.llm_config, "timeout", None)
            if isinstance(configured_timeout, (int, float)) and configured_timeout > 0:
                applied_timeout = min(float(configured_timeout), per_attempt_budget)
            else:
                applied_timeout = per_attempt_budget
            routed_api_params = dict(routed_params.api_params)
            routed_api_params["timeout"] = max(1.0, applied_timeout)
            routed_params = replace(routed_params, api_params=routed_api_params)

        self._append_checkpoint_event(
            state,
            "model_call_started",
            model_call=model_calls,
            route=route,
            advertised_tools=len(routed_params.tools or []),
            request_timeout_seconds=round(applied_timeout, 3) if applied_timeout is not None else None,
            remaining_seconds=round(remaining, 3) if remaining is not None else None,
        )
        self._write_checkpoint(state, status="running")
        try:
            response = call_next(routed_params)
        except Exception as exc:
            self._append_checkpoint_event(
                state,
                "model_call_failed",
                model_call=model_calls,
                route=route,
                error=f"{type(exc).__name__}: {exc}",
            )
            self._write_checkpoint(state, status="running")
            raise

        response_text = ""
        if response is not None:
            try:
                response_text = response.render_text() or response.content or ""
            except Exception:
                response_text = str(response)
        self._append_checkpoint_event(
            state,
            "model_call_completed",
            model_call=model_calls,
            route=route,
            response=response_text,
        )
        self._write_checkpoint(state, status="running")
        return response

    @staticmethod
    def _remove_previous_finalization(messages: list[Message]) -> list[Message]:
        marker = "[NEXVIDEO_HARNESS_FINALIZE]"
        updated: list[Message] = []
        for message in messages:
            content = [
                block
                for block in message.content
                if not (isinstance(block, TextBlock) and block.text.startswith(marker))
            ]
            if content:
                updated.append(message if len(content) == len(message.content) else message.model_copy(update={"content": content}))
        return updated

    @staticmethod
    def _model_tool_names(tools: Any) -> set[str]:
        names: set[str] = set()
        for tool in tools or []:
            if not isinstance(tool, Mapping):
                continue
            name = tool.get("name")
            function = tool.get("function")
            if not name and isinstance(function, Mapping):
                name = function.get("name")
            if isinstance(name, str):
                names.add(name)
        return names

    # ------------------------------------------------------------------
    # Tool call caching, retry, normalization, and objective evidence
    # ------------------------------------------------------------------
    def wrap_tool_call(self, params: ToolCallParams, call_next: ToolCallFn) -> Any:  # type: ignore[override]
        if not self.enabled:
            return call_next(params)

        state = self._get_state(params.agent_state)
        tool_name = params.tool_name
        is_visual = tool_name in self.visual_tools

        with state.lock:
            budget_reason = self._tool_budget_reason(state, tool_name) if self.flags.budget_control else None
            if budget_reason:
                state.blocked_tool_calls += 1
                self._mark_finalization(state, budget_reason)
            else:
                state.tool_calls += 1
                state.tool_counts[tool_name] = state.tool_counts.get(tool_name, 0) + 1
                if is_visual:
                    state.visual_tool_calls += 1

        if budget_reason:
            result = {
                "ok": False,
                "success": False,
                "status": "error",
                "code": "BUDGET_EXHAUSTED",
                "retryable": False,
                "suggested_action": "Do not call another tool; answer now from the evidence already collected.",
                "error": budget_reason,
                "tool_name": tool_name,
                "attempts": 0,
            }
            self._append_checkpoint_event(
                state,
                "tool_call_blocked",
                tool_name=tool_name,
                tool_call_id=params.tool_call_id,
                parameters=params.parameters,
                reason=budget_reason,
            )
            self._write_checkpoint(state, status="running")
            return result

        policy_error = self._support_path_policy_error(params, state)
        if policy_error is not None:
            return policy_error

        bounded_params = self._bind_authoritative_video_path(params, state)
        bounded_params = self._adapt_glance_coverage(bounded_params, state)
        bounded_params = self._bound_timeline_sampling(bounded_params, state)
        bounded_params = self._bound_scratch_read(bounded_params, state)
        cache_key = self._tool_cache_key(tool_name, bounded_params.parameters)

        with state.lock:
            if self.flags.cache_visual_tool_calls and tool_name in self.cacheable_visual_tools:
                if cache_key in state.tool_cache:
                    state.cache_hits += 1
                    state.consecutive_no_new_evidence += 1
                    logger.info("[HarnessControl] cache hit: %s", tool_name)
                    cached_result = state.tool_cache[cache_key]
                    self._append_checkpoint_event(
                        state,
                        "tool_cache_hit",
                        tool_name=tool_name,
                        tool_call_id=params.tool_call_id,
                        parameters=params.parameters,
                    )
                    self._write_checkpoint(state, status="running")
                    return cached_result

        effective_params = self._rewrite_controlled_output_path(bounded_params, state)
        self._append_checkpoint_event(
            state,
            "tool_call_started",
            tool_name=tool_name,
            tool_call_id=params.tool_call_id,
            parameters=effective_params.parameters,
        )
        self._write_checkpoint(state, status="running")

        result: Any = None
        failure: tuple[str, str, Any] | None = None
        attempts = 0
        max_attempts = 1 + self.max_tool_retries
        safely_retryable_tool = tool_name in self.idempotent_tools and tool_name not in self.non_idempotent_tools

        while attempts < max_attempts:
            attempts += 1
            try:
                result = call_next(effective_params)
                failure = self._failure_from_output(result)
            except Exception as exc:  # noqa: BLE001 - normalize arbitrary tool/provider failures
                failure = self._failure_from_exception(exc)
                result = exc

            if failure is None:
                break

            code, _, _ = failure
            may_retry = (
                self.flags.retry_transient_tool_errors
                and safely_retryable_tool
                and code in self.retryable_error_codes
                and attempts < max_attempts
            )
            if not may_retry:
                break

            with state.lock:
                state.retries += 1
            delay = self.retry_backoff_seconds * (2 ** (attempts - 1))
            logger.warning(
                "[HarnessControl] retrying %s after %s (attempt %d/%d, sleep %.2fs)",
                tool_name,
                code,
                attempts + 1,
                max_attempts,
                delay,
            )
            if delay:
                self._sleep(delay)

        if failure is not None:
            code, message, raw_failure = failure
            with state.lock:
                state.tool_errors += 1
                if is_visual:
                    state.consecutive_no_new_evidence += 1
            if self.flags.structured_tool_errors:
                structured = self._structured_error(
                    tool_name=tool_name,
                    code=code,
                    message=message,
                    raw_failure=raw_failure,
                    attempts=attempts,
                    safely_retryable_tool=safely_retryable_tool,
                )
                self._append_checkpoint_event(
                    state,
                    "tool_call_failed",
                    tool_name=tool_name,
                    tool_call_id=params.tool_call_id,
                    result=structured,
                )
                self._write_checkpoint(state, status="running")
                return structured
            if isinstance(result, BaseException):
                raise result
            return result

        if is_visual:
            with state.lock:
                state.successful_visual_tool_calls += 1
            if self.flags.objective_evidence_index:
                evidence = self._build_evidence(tool_name, effective_params.parameters, result)
                self._record_evidence(state, evidence)

        if tool_name == self.initial_metadata_tool:
            self._remember_video_duration(state, effective_params.parameters, result)

        if self.flags.cache_visual_tool_calls and tool_name in self.cacheable_visual_tools:
            with state.lock:
                state.tool_cache[cache_key] = result
        self._append_checkpoint_event(
            state,
            "tool_call_completed",
            tool_name=tool_name,
            tool_call_id=params.tool_call_id,
            parameters=effective_params.parameters,
            result=result,
        )
        self._write_checkpoint(state, status="running")
        return result

    @staticmethod
    def _tool_cache_key(tool_name: str, parameters: Mapping[str, Any]) -> str:
        def default(value: Any) -> str:
            if isinstance(value, Path):
                return str(value)
            return repr(value)

        payload = json.dumps(parameters, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=default)
        return f"{tool_name}:{payload}"

    @classmethod
    def _failure_from_exception(cls, exc: BaseException) -> tuple[str, str, Any]:
        status_code = getattr(exc, "status_code", None)
        response = getattr(exc, "response", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)
        message = str(exc) or type(exc).__name__
        return cls._classify_failure(message, status_code=status_code, raw_failure=exc)

    @classmethod
    def _failure_from_output(cls, output: Any) -> tuple[str, str, Any] | None:
        if not isinstance(output, Mapping):
            return None
        metadata = output.get("metadata")
        metadata_failed = isinstance(metadata, Mapping) and metadata.get("success") is False
        status = str(output.get("status", "")).lower()
        failed = (
            output.get("success") is False
            or output.get("ok") is False
            or status in {"error", "failed", "failure"}
            or metadata_failed
            or bool(output.get("error"))
        )
        if not failed:
            return None
        message = str(output.get("error") or output.get("message") or output.get("detail") or "Tool returned an error")
        status_code = output.get("status_code") or output.get("http_status")
        existing_code = output.get("code")
        return cls._classify_failure(
            message,
            status_code=status_code,
            existing_code=existing_code,
            raw_failure=output,
        )

    @staticmethod
    def _classify_failure(
        message: str,
        *,
        status_code: Any = None,
        existing_code: Any = None,
        raw_failure: Any,
    ) -> tuple[str, str, Any]:
        text = f"{status_code or ''} {existing_code or ''} {message}".lower()
        if str(status_code) == "429" or re.search(r"\b429\b|rate.?limit|too many requests", text):
            code = "RATE_LIMITED"
        elif str(status_code) == "503" or re.search(
            r"\b503\b|service unavailable|temporarily unavailable|upstream unavailable|"
            r"incomplete chunked read|peer closed connection|connection reset|"
            r"remote protocol error|server disconnected",
            text,
        ):
            code = "SERVICE_UNAVAILABLE"
        elif re.search(r"timeout|timed out|deadline exceeded|sse.*(?:timeout|closed)", text):
            code = "TIMEOUT"
        elif isinstance(existing_code, str) and re.fullmatch(r"[A-Z][A-Z0-9_]+", existing_code):
            code = existing_code
        elif re.search(r"invalid (?:argument|parameter)|validation error|must be", text):
            code = "INVALID_ARGUMENT"
        else:
            code = "TOOL_EXECUTION_ERROR"
        return code, message, raw_failure

    def _structured_error(
        self,
        *,
        tool_name: str,
        code: str,
        message: str,
        raw_failure: Any,
        attempts: int,
        safely_retryable_tool: bool,
    ) -> dict[str, Any]:
        retryable = code in self.retryable_error_codes and safely_retryable_tool
        suggestions = {
            "RATE_LIMITED": "Wait and resume this question with lower concurrency.",
            "SERVICE_UNAVAILABLE": "Retry later or continue with another available observation tool.",
            "TIMEOUT": "Retry the same read-only call or narrow the requested video interval.",
            "INVALID_ARGUMENT": "Correct the tool parameters before calling it again.",
            "TOOL_EXECUTION_ERROR": "Inspect the error and choose a different tool or parameters.",
        }
        if code in self.retryable_error_codes and not safely_retryable_tool:
            suggestion = "Do not retry automatically because this tool may have side effects; inspect its state first."
        else:
            suggestion = suggestions.get(code, "Inspect the structured error before choosing the next action.")

        result: dict[str, Any] = {}
        if isinstance(raw_failure, Mapping):
            # Preserve small diagnostic fields, but never copy mixed image payloads.
            for key in ("error", "message", "detail", "status", "status_code", "http_status", "error_type"):
                if key in raw_failure:
                    result[key] = raw_failure[key]
        result.update(
            {
                "ok": False,
                "success": False,
                "status": "error",
                "code": code,
                "retryable": retryable,
                "suggested_action": suggestion,
                "error": message,
                "tool_name": tool_name,
                "attempts": attempts,
            }
        )
        if isinstance(raw_failure, BaseException):
            result["error_type"] = type(raw_failure).__name__
        return result

    def _record_evidence(self, state: _AgentHarnessState, evidence: dict[str, Any]) -> None:
        fingerprint = json.dumps(evidence, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        with state.lock:
            if fingerprint in state.evidence_fingerprints:
                state.consecutive_no_new_evidence += 1
                return
            state.evidence_fingerprints.add(fingerprint)
            evidence = dict(evidence)
            evidence["evidence_index"] = len(state.evidence) + 1
            state.evidence.append(evidence)
            state.consecutive_no_new_evidence = 0

    def _build_evidence(self, tool_name: str, parameters: Mapping[str, Any], output: Any) -> dict[str, Any]:
        artifact_refs = self._collect_artifact_refs(output)
        if tool_name == "save_frame" and isinstance(output, Mapping):
            saved_path = output.get("output_path")
            if isinstance(saved_path, str) and saved_path:
                saved_ref = {
                    "path": saved_path,
                    "timestamp_sec": output.get("timestamp"),
                    "frame_index": output.get("frame_index"),
                    "tool_name": tool_name,
                }
                artifact_refs.append({key: value for key, value in saved_ref.items() if value is not None})
        frame_timestamps = self._collect_frame_timestamps(output)
        time_range = self._extract_time_range(parameters, output, frame_timestamps)
        evidence: dict[str, Any] = {
            "source_tool": tool_name,
            "time_range": time_range,
            "artifact_refs": artifact_refs,
        }
        if frame_timestamps:
            evidence["frame_timestamps"] = frame_timestamps
        return evidence

    @classmethod
    def _collect_artifact_refs(cls, value: Any) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []

        def add_ref(raw: Any) -> None:
            if isinstance(raw, str):
                refs.append({"path": raw})
                return
            if not isinstance(raw, Mapping):
                return
            ref = {
                str(key): raw[key]
                for key in ("artifact_id", "path", "relative_path", "sha256", "timestamp_sec", "frame_index", "tool_name")
                if key in raw and raw[key] is not None
            }
            if ref:
                refs.append(ref)

        def visit(node: Any) -> None:
            if isinstance(node, Mapping):
                node_type = str(node.get("type", "")).lower()
                if node_type in {"artifact_ref", "image_ref"} or "artifact_id" in node:
                    add_ref(node)
                for key, child in node.items():
                    if key in {"artifact_ref", "image_ref"}:
                        add_ref(child)
                    elif key in {"artifact_refs", "image_refs", "artifacts"} and isinstance(child, (list, tuple)):
                        for item in child:
                            add_ref(item)
                    if isinstance(child, (Mapping, list, tuple)):
                        visit(child)
            elif isinstance(node, (list, tuple)):
                for child in node:
                    visit(child)

        visit(value)
        deduplicated: list[dict[str, Any]] = []
        seen: set[str] = set()
        for ref in refs:
            key = json.dumps(ref, ensure_ascii=False, sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                deduplicated.append(ref)
        return deduplicated

    @staticmethod
    def _collect_frame_timestamps(output: Any) -> list[float]:
        timestamps: set[float] = set()

        def visit(node: Any) -> None:
            if isinstance(node, Mapping):
                if "timestamp" in node:
                    try:
                        timestamps.add(round(float(node["timestamp"]), 3))
                    except (TypeError, ValueError):
                        pass
                if "timestamp_sec" in node:
                    try:
                        timestamps.add(round(float(node["timestamp_sec"]), 3))
                    except (TypeError, ValueError):
                        pass
                for child in node.values():
                    if isinstance(child, (Mapping, list, tuple)):
                        visit(child)
            elif isinstance(node, (list, tuple)):
                for child in node:
                    visit(child)

        visit(output)
        return sorted(timestamps)

    @staticmethod
    def _extract_time_range(parameters: Mapping[str, Any], output: Any, frame_timestamps: list[float]) -> list[float] | None:
        candidates: list[Mapping[str, Any]] = [parameters]
        if isinstance(output, Mapping):
            candidates.append(output)
            metadata = output.get("metadata")
            if isinstance(metadata, Mapping):
                candidates.append(metadata)
        for candidate in candidates:
            if "start_time" in candidate and "end_time" in candidate:
                try:
                    return [round(float(candidate["start_time"]), 3), round(float(candidate["end_time"]), 3)]
                except (TypeError, ValueError):
                    pass
            raw_range = candidate.get("time_range")
            if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
                try:
                    return [round(float(raw_range[0]), 3), round(float(raw_range[1]), 3)]
                except (TypeError, ValueError):
                    pass
            if "timestamp" in candidate:
                try:
                    timestamp = round(float(candidate["timestamp"]), 3)
                    return [timestamp, timestamp]
                except (TypeError, ValueError):
                    pass
        if frame_timestamps:
            return [frame_timestamps[0], frame_timestamps[-1]]
        return None

    # ------------------------------------------------------------------
    # Progress injection, stagnation hints, and termination guard
    # ------------------------------------------------------------------
    def before_model(self, hook_input: BeforeModelHookInput) -> HookResult:  # type: ignore[override]
        if not self.enabled:
            return HookResult.no_changes()
        state = self._get_state(hook_input.agent_state)
        if self.flags.budget_control:
            reason = self._elapsed_budget_reason(state)
            with state.lock:
                saturated = (
                    self.evidence_saturation_threshold > 0
                    and state.successful_visual_tool_calls > 0
                    and state.consecutive_no_new_evidence >= self.evidence_saturation_threshold
                )
            if reason:
                self._mark_finalization(state, reason)
            elif saturated:
                self._mark_finalization(
                    state,
                    f"evidence search saturated ({state.consecutive_no_new_evidence} calls added no new evidence)",
                )
        if not self.flags.inject_progress or not hook_input.messages:
            return HookResult.no_changes()
        progress = self._render_progress(state, hook_input.current_iteration, hook_input.max_iterations)
        updated = self._remove_previous_progress(list(hook_input.messages))
        updated = self._append_user_text(updated, progress)
        return HookResult.with_modifications(messages=updated)

    def _render_progress(self, state: _AgentHarnessState, iteration: int, max_iterations: int) -> str:
        with state.lock:
            evidence = copy.deepcopy(state.evidence[-self.max_progress_evidence :])
            lines = [
                PROGRESS_MARKER,
                (
                    f"Harness progress: round {iteration}/{max_iterations}; model calls={state.model_calls}/{self.max_model_calls or 'unlimited'}; "
                    f"tool calls={state.tool_calls}/{self.max_tool_calls or 'unlimited'}; "
                    f"visual observations={state.successful_visual_tool_calls}; cache hits={state.cache_hits}; "
                    f"retries={state.retries}; objective evidence entries={len(state.evidence)}."
                ),
            ]
            if evidence:
                lines.append("Recent objective evidence (tool outputs only; no semantic claims):")
                for item in evidence:
                    time_range = item.get("time_range")
                    time_label = "unknown time" if time_range is None else f"{time_range[0]}-{time_range[1]}s"
                    refs = item.get("artifact_refs") or []
                    ref_labels = []
                    for ref in refs[:2]:
                        label = ref.get("path") or ref.get("relative_path") or ref.get("artifact_id")
                        if label:
                            ref_labels.append(str(label))
                    refs_text = ", ".join(ref_labels) if ref_labels else "no artifact path reported"
                    lines.append(f"- #{item['evidence_index']} {item['source_tool']} @ {time_label}; refs: {refs_text}")
            else:
                lines.append("No successful visual observation has been recorded yet.")

            if self.flags.stagnation_hints and state.consecutive_no_new_evidence >= self.stagnation_threshold:
                lines.append(
                    "Soft warning: recent visual calls added no new evidence. Change the time window, sampling, or tool instead of repeating the same call."
                )
            if state.finalization_required:
                lines.append(self._finalization_feedback(state.budget_reason))
        rendered = "\n".join(lines)
        if len(rendered) > self.max_progress_chars:
            rendered = rendered[: self.max_progress_chars - 16] + "\n[truncated]"
        return rendered

    @staticmethod
    def _remove_previous_progress(messages: list[Message]) -> list[Message]:
        updated: list[Message] = []
        for message in messages:
            changed = False
            content = []
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.startswith(PROGRESS_MARKER):
                    changed = True
                    continue
                content.append(block)
            if changed:
                if content:
                    updated.append(message.model_copy(update={"content": content}))
            else:
                updated.append(message)
        return updated

    @staticmethod
    def _append_user_text(messages: list[Message], text: str) -> list[Message]:
        if messages and messages[-1].role == Role.USER:
            last = messages[-1]
            messages[-1] = last.model_copy(update={"content": list(last.content) + [TextBlock(text=text)]})
        else:
            messages.append(Message(role=Role.USER, content=[TextBlock(text=text)]))
        return messages

    def after_model(self, hook_input: AfterModelHookInput) -> HookResult:  # type: ignore[override]
        if not self.enabled:
            return HookResult.no_changes()
        state = self._get_state(hook_input.agent_state)
        parsed = hook_input.parsed_response
        self._append_checkpoint_event(
            state,
            "after_model",
            iteration=hook_input.current_iteration,
            tool_calls=len(parsed.tool_calls) if parsed is not None else 0,
            subagent_calls=len(parsed.sub_agent_calls) if parsed is not None else 0,
            response=hook_input.original_response or "",
        )
        self._write_checkpoint(state, status="running")

        parsed_modified = False
        blocked_subagents = 0
        blocked_subagent_calls: list[Any] = []
        blocked_protocol_messages: list[Message] | None = None
        if parsed is not None and parsed.sub_agent_calls and self.flags.budget_control and self.max_subagent_calls > 0:
            with state.lock:
                remaining = max(0, self.max_subagent_calls - state.subagent_calls)
                allowed = list(parsed.sub_agent_calls[:remaining])
                blocked_subagent_calls = list(parsed.sub_agent_calls[remaining:])
                blocked_subagents = len(blocked_subagent_calls)
                state.subagent_calls += len(allowed)
                state.tool_calls += len(allowed)
                for call in allowed:
                    name = f"sub-agent-{call.agent_name}"
                    state.tool_counts[name] = state.tool_counts.get(name, 0) + 1
                if blocked_subagents:
                    state.blocked_tool_calls += blocked_subagents
            if blocked_subagents:
                self._mark_finalization(
                    state,
                    f"sub-agent budget reached ({self.max_subagent_calls}); blocked {blocked_subagents} extra call(s)",
                )
                parsed = copy.copy(parsed)
                parsed.sub_agent_calls = allowed
                parsed_modified = True
                self._append_checkpoint_event(
                    state,
                    "subagent_calls_blocked",
                    blocked=blocked_subagents,
                    allowed=len(allowed),
                )
                self._write_checkpoint(state, status="running")

                # A structured sub-agent call is represented as an OpenAI tool
                # call in the assistant message. If the Harness blocks it, add
                # an explicit error result so the next request still has a
                # protocol-complete assistant/tool exchange.
                protocol_messages = list(hook_input.messages)
                for call in blocked_subagent_calls:
                    call_id = getattr(call, "tool_call_id", None)
                    if not call_id:
                        continue
                    protocol_messages.append(
                        Message(
                            role=Role.TOOL,
                            content=[
                                ToolResultBlock(
                                    tool_use_id=str(call_id),
                                    content=json.dumps(
                                        {
                                            "ok": False,
                                            "status": "blocked",
                                            "code": "SUBAGENT_BUDGET_EXHAUSTED",
                                            "retryable": False,
                                            "error": "Sub-agent call blocked by Harness budget.",
                                        },
                                        ensure_ascii=False,
                                    ),
                                    is_error=True,
                                )
                            ],
                        )
                    )
                if len(protocol_messages) != len(hook_input.messages):
                    blocked_protocol_messages = protocol_messages

        if parsed is not None and parsed.has_calls():
            if parsed_modified:
                return HookResult.with_modifications(
                    messages=blocked_protocol_messages,
                    parsed_response=parsed,
                )
            return HookResult.no_changes()

        if blocked_subagents:
            with state.lock:
                reason = state.budget_reason
            updated = self._append_user_text(
                list(blocked_protocol_messages or hook_input.messages),
                self._finalization_feedback(reason),
            )
            return HookResult.with_modifications(messages=updated, parsed_response=parsed, force_continue=True)

        if not self.flags.termination_guard:
            return HookResult.no_changes()

        response = hook_input.original_response or ""
        has_answer = bool(re.search(r"<answer(?:\s[^>]*)?>\s*\S.*?</answer\s*>", response, flags=re.IGNORECASE | re.DOTALL))
        with state.lock:
            has_observation = state.successful_visual_tool_calls > 0
            if state.guard_continues >= self.max_guard_continues:
                return HookResult.no_changes()

        reasons: list[str] = []
        if not has_answer:
            reasons.append("Your response did not contain a non-empty <answer>...</answer> block.")
        if not has_observation:
            reasons.append("You attempted to finish before any visual observation tool completed successfully.")
        if not reasons:
            return HookResult.no_changes()

        with state.lock:
            state.guard_continues += 1
        feedback = (
            "[NEXVIDEO_HARNESS_GUARD]\n"
            + " ".join(reasons)
            + (
                " Return the final answer now inside <answer>...</answer>; no more tools are available."
                if state.finalization_required
                else " Continue the investigation, use a relevant visual tool if needed, and only then return the final answer inside <answer>...</answer>."
            )
        )
        updated = self._append_user_text(list(hook_input.messages), feedback)
        logger.info("[HarnessControl] forced continuation: %s", " ".join(reasons))
        return HookResult.with_modifications(messages=updated, force_continue=True)


__all__ = [
    "HarnessControlFeatureFlags",
    "HarnessControlMiddleware",
    "PROGRESS_MARKER",
]
