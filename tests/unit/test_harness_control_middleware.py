"""Focused regression tests for :mod:`harness_control_middleware`."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from nexsight import harness_control_middleware as harness_module
from nexsight.harness.eval_traffic_open_qa import judge_prediction_safely
from nexsight.harness_control_middleware import (
    HarnessControlFeatureFlags,
    HarnessControlMiddleware,
    PROGRESS_MARKER,
    resolve_harness_budget_limits,
)
from nexau.archs.main_sub.execution.hooks import (
    AfterModelHookInput,
    BeforeModelHookInput,
    ModelCallParams,
    ToolCallParams,
)
from nexau.archs.main_sub.execution.parse_structures import ParsedResponse, SubAgentCall
from nexau.core.messages import Message, Role, ToolResultBlock, ToolUseBlock


@dataclass(eq=False)
class FakeAgentState:
    agent_id: str
    agent_name: str = "video-agent"
    context: dict = field(default_factory=dict)

    def get_context_value(self, key: str, default=None):
        return self.context.get(key, default)


def make_params(state: FakeAgentState, tool_name: str, parameters: dict | None = None) -> ToolCallParams:
    parameters = parameters or {}
    return ToolCallParams(
        agent_state=state,  # type: ignore[arg-type]
        tool_name=tool_name,
        parameters=parameters,
        tool_call_id=f"call-{tool_name}",
        execution_params=dict(parameters),
    )


def empty_parsed(response: str) -> ParsedResponse:
    return ParsedResponse(
        original_response=response,
        tool_calls=[],
        sub_agent_calls=[],
        batch_agent_calls=[],
    )


def visual_result(path: str = "/artifacts/frame.jpg") -> dict:
    return {
        "type": "mixed",
        "content": [
            {"type": "image_ref", "artifact_id": "sha256:abc", "path": path, "timestamp_sec": 3.0},
        ],
        "metadata": {
            "success": True,
            "start_time": 2.0,
            "end_time": 4.0,
            "frame_info": [{"timestamp": 2.0}, {"timestamp": 3.0}, {"timestamp": 4.0}],
        },
    }


def make_model_params(state: FakeAgentState, *, api_type: str = "openai_responses") -> ModelCallParams:
    return ModelCallParams(
        messages=[Message.user("question")],
        max_tokens=None,
        force_stop_reason=None,
        agent_state=state,  # type: ignore[arg-type]
        tool_call_mode="openai",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_video_metadata",
                    "description": "Read metadata",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        api_params={"tool_choice": "auto"},
        llm_config=SimpleNamespace(api_type=api_type),
    )


def test_first_model_call_forces_metadata_then_returns_to_auto() -> None:
    middleware = HarnessControlMiddleware()
    state = FakeAgentState("routing")
    seen: list[ModelCallParams] = []

    middleware.wrap_model_call(make_model_params(state), lambda params: seen.append(params))
    assert seen[-1].api_params["tool_choice"] == {"type": "function", "name": "get_video_metadata"}

    middleware.wrap_tool_call(make_params(state, "get_video_metadata"), lambda _: {"success": True})
    middleware.wrap_model_call(make_model_params(state), lambda params: seen.append(params))
    assert seen[-1].api_params["tool_choice"] == "auto"


def test_initial_metadata_force_uses_chat_schema_and_respects_flag() -> None:
    state = FakeAgentState("chat-routing")
    seen: list[ModelCallParams] = []
    HarnessControlMiddleware().wrap_model_call(
        make_model_params(state, api_type="openai_chat_completion"),
        lambda params: seen.append(params),
    )
    assert seen[-1].api_params["tool_choice"] == {
        "type": "function",
        "function": {"name": "get_video_metadata"},
    }

    disabled = HarnessControlMiddleware(force_initial_metadata=False)
    disabled.wrap_model_call(make_model_params(FakeAgentState("disabled-routing")), lambda params: seen.append(params))
    assert seen[-1].api_params["tool_choice"] == "auto"


def test_provider_compatibility_keeps_tools_without_explicit_tool_choice() -> None:
    middleware = HarnessControlMiddleware(allow_forced_tool_choice=False)
    state = FakeAgentState("provider-compat")
    seen: list[ModelCallParams] = []

    middleware.wrap_model_call(
        make_model_params(state, api_type="openai_chat_completion"),
        lambda params: seen.append(params),
    )

    assert seen[-1].tools
    assert "tool_choice" not in seen[-1].api_params


def test_exact_visual_calls_are_cached_and_agent_states_are_isolated() -> None:
    middleware = HarnessControlMiddleware(retry_backoff_seconds=0)
    first = FakeAgentState("first")
    second = FakeAgentState("second")
    calls = 0

    def execute(_: ToolCallParams) -> dict:
        nonlocal calls
        calls += 1
        return visual_result()

    first_params = make_params(first, "watch_clip", {"video_path": "/v.mp4", "start_time": 2, "end_time": 4})
    second_params = make_params(second, "watch_clip", {"video_path": "/v.mp4", "start_time": 2, "end_time": 4})
    first_result = middleware.wrap_tool_call(first_params, execute)
    cached_result = middleware.wrap_tool_call(first_params, execute)
    second_result = middleware.wrap_tool_call(second_params, execute)

    assert calls == 2
    assert first_result is cached_result
    assert second_result == first_result
    assert middleware.get_state_snapshot(first)["cache_hits"] == 1
    assert middleware.get_state_snapshot(first)["successful_visual_tool_calls"] == 1
    assert middleware.get_state_snapshot(second)["cache_hits"] == 0
    assert len(middleware.get_state_snapshot(first)["evidence"]) == 1
    assert len(middleware.get_state_snapshot(second)["evidence"]) == 1


def test_cache_key_requires_identical_parameters() -> None:
    middleware = HarnessControlMiddleware(retry_backoff_seconds=0)
    state = FakeAgentState("agent")
    calls = 0

    def execute(_: ToolCallParams) -> dict:
        nonlocal calls
        calls += 1
        return visual_result()

    middleware.wrap_tool_call(make_params(state, "watch_clip", {"start_time": 0, "end_time": 5}), execute)
    middleware.wrap_tool_call(make_params(state, "watch_clip", {"start_time": 0, "end_time": 6}), execute)
    assert calls == 2


def test_video_tools_are_bound_to_authoritative_sample_path() -> None:
    authoritative = "/bench/LVBench/videos/real-video.webm"
    state = FakeAgentState("bound-video", context={"video_path": authoritative})
    middleware = HarnessControlMiddleware(retry_backoff_seconds=0)
    seen: list[ToolCallParams] = []

    middleware.wrap_tool_call(
        make_params(
            state,
            "watch_clip",
            {
                "video_path": "/hallucinated/short-path.webm",
                "start_time": 10,
                "end_time": 20,
            },
        ),
        lambda params: seen.append(params) or visual_result(),
    )

    assert seen[0].parameters["video_path"] == authoritative
    assert seen[0].execution_params["video_path"] == authoritative


def test_non_video_tool_does_not_receive_authoritative_video_path() -> None:
    state = FakeAgentState("non-video", context={"video_path": "/bench/real.webm"})
    middleware = HarnessControlMiddleware(retry_backoff_seconds=0)
    seen: list[ToolCallParams] = []

    middleware.wrap_tool_call(
        make_params(state, "ledger_read", {"section": "evidence"}),
        lambda params: seen.append(params) or {"success": True},
    )

    assert "video_path" not in seen[0].parameters


def test_timeline_sampling_is_bounded_using_metadata_duration(tmp_path) -> None:
    middleware = HarnessControlMiddleware(max_timeline_sample_frames=240)
    state = FakeAgentState("timeline")
    video_path = str(tmp_path / "long.mp4")
    middleware.wrap_tool_call(
        make_params(state, "get_video_metadata", {"video_path": video_path}),
        lambda _: {"success": True, "path": video_path, "duration": 3384.81},
    )
    seen: list[ToolCallParams] = []
    middleware.wrap_tool_call(
        make_params(
            state,
            "run_video_ocr_timeline",
            {"video_path": video_path, "sampling_fps": 0.2},
        ),
        lambda params: seen.append(params) or {"success": True},
    )
    effective_fps = seen[0].parameters["sampling_fps"]
    assert effective_fps < 0.2
    assert int(effective_fps * 3384.81) + 1 <= 240
    snapshot = middleware.get_state_snapshot(state)
    assert snapshot["adjusted_timeline_calls"] == 1
    assert snapshot["video_durations"][video_path] == 3384.81


def test_default_timeline_budget_preserves_point_two_fps_for_current_long_video(tmp_path) -> None:
    middleware = HarnessControlMiddleware()
    state = FakeAgentState("timeline-default")
    video_path = str(tmp_path / "current-long.mp4")
    middleware.wrap_tool_call(
        make_params(state, "get_video_metadata", {"video_path": video_path}),
        lambda _: {"success": True, "path": video_path, "duration": 3384.81},
    )
    seen: list[ToolCallParams] = []
    middleware.wrap_tool_call(
        make_params(
            state,
            "run_video_ocr_timeline",
            {"video_path": video_path, "sampling_fps": 0.2},
        ),
        lambda params: seen.append(params) or {"success": True},
    )
    assert seen[0].parameters["sampling_fps"] == 0.2
    assert middleware.get_state_snapshot(state)["adjusted_timeline_calls"] == 0


def test_question_scoped_json_reads_are_bounded_and_external_reads_are_blocked(tmp_path) -> None:
    root = tmp_path / "artifacts"
    state = FakeAgentState(
        "scratch-read",
        context={"artifact_root": str(root), "run_name": "run-a", "question_id": "q-1"},
    )
    controlled = root / "runs" / "run-a" / "q-1" / "tool_outputs" / "timeline.json"
    unrelated = tmp_path / "user.json"
    middleware = HarnessControlMiddleware(max_scratch_read_lines=200)
    seen: list[ToolCallParams] = []

    middleware.wrap_tool_call(
        make_params(state, "file_read", {"file_path": str(controlled), "offset": 1, "limit": 2000}),
        lambda params: seen.append(params) or {"success": True},
    )
    blocked = middleware.wrap_tool_call(
        make_params(state, "file_read", {"file_path": str(unrelated), "offset": 1, "limit": 2000}),
        lambda params: seen.append(params) or {"success": True},
    )

    assert seen[0].parameters["limit"] == 200
    assert len(seen) == 1
    assert blocked["code"] == "POLICY_BLOCKED"
    assert middleware.get_state_snapshot(state)["adjusted_scratch_reads"] == 1
    assert middleware.get_state_snapshot(state)["policy_blocked_tool_calls"] == 1

    permissive = HarnessControlMiddleware(restrict_support_paths=False)
    permissive_seen: list[ToolCallParams] = []
    permissive.wrap_tool_call(
        make_params(state, "file_read", {"file_path": str(unrelated), "offset": 1, "limit": 2000}),
        lambda params: permissive_seen.append(params) or {"success": True},
    )
    assert permissive_seen[0].parameters["limit"] == 2000


def test_event_order_glance_is_expanded_without_affecting_other_types() -> None:
    middleware = HarnessControlMiddleware(event_order_min_glance_frames=32)
    event_state = FakeAgentState("event", context={"question_type": "event_order"})
    ocr_state = FakeAgentState("ocr", context={"question_type": "sparse_ocr"})
    seen: list[ToolCallParams] = []

    middleware.wrap_tool_call(
        make_params(event_state, "glance_video", {"video_path": "/v.mp4", "max_frames": 8}),
        lambda params: seen.append(params) or visual_result(),
    )
    middleware.wrap_tool_call(
        make_params(ocr_state, "glance_video", {"video_path": "/v.mp4", "max_frames": 8}),
        lambda params: seen.append(params) or visual_result(),
    )

    assert seen[0].parameters["max_frames"] == 32
    assert seen[1].parameters["max_frames"] == 8
    assert middleware.get_state_snapshot(event_state)["adjusted_glance_calls"] == 1
    assert middleware.get_state_snapshot(ocr_state)["adjusted_glance_calls"] == 0



def test_global_glance_floor_applies_to_every_question_type() -> None:
    middleware = HarnessControlMiddleware(
        global_min_glance_frames=64,
        event_order_min_glance_frames=32,
    )
    count_state = FakeAgentState("count", context={"question_type": "cross_window_count"})
    event_state = FakeAgentState("event-global", context={"question_type": "event_order"})
    seen: list[ToolCallParams] = []

    middleware.wrap_tool_call(
        make_params(count_state, "glance_video", {"video_path": "/v.mp4", "max_frames": 8}),
        lambda params: seen.append(params) or visual_result(),
    )
    middleware.wrap_tool_call(
        make_params(event_state, "glance_video", {"video_path": "/v.mp4", "max_frames": 8}),
        lambda params: seen.append(params) or visual_result(),
    )

    assert seen[0].parameters["max_frames"] == 64
    assert seen[1].parameters["max_frames"] == 64
    assert middleware.get_state_snapshot(count_state)["adjusted_glance_calls"] == 1
    assert middleware.get_state_snapshot(event_state)["adjusted_glance_calls"] == 1


def test_sparse_ocr_forces_one_single_frame_ocr_after_successful_save() -> None:
    middleware = HarnessControlMiddleware(force_initial_metadata=False)
    state = FakeAgentState("sparse-ocr-route", context={"question_type": "sparse_ocr"})
    middleware.wrap_tool_call(
        make_params(state, "save_frame", {"video_path": "/v.mp4", "timestamp": 3.0}),
        lambda _: visual_result("/artifacts/frame.png"),
    )
    params = make_model_params(state)
    params.tools.append(
        {
            "type": "function",
            "function": {
                "name": "run_ocr_model",
                "description": "OCR one frame",
                "parameters": {"type": "object", "properties": {"image_path": {"type": "string"}}},
            },
        }
    )
    seen: list[ModelCallParams] = []
    middleware.wrap_model_call(params, lambda routed: seen.append(routed))
    assert seen[-1].api_params["tool_choice"] == {"type": "function", "name": "run_ocr_model"}

    middleware.wrap_tool_call(
        make_params(state, "run_ocr_model", {"image_path": "/artifacts/frame.png"}),
        lambda _: {"success": True, "texts": []},
    )
    middleware.wrap_model_call(params, lambda routed: seen.append(routed))
    assert seen[-1].api_params["tool_choice"] == "auto"


def test_provider_compatibility_does_not_force_saved_frame_ocr() -> None:
    middleware = HarnessControlMiddleware(
        force_initial_metadata=False,
        allow_forced_tool_choice=False,
    )
    state = FakeAgentState("sparse-ocr-provider-compat", context={"question_type": "sparse_ocr"})
    middleware.wrap_tool_call(
        make_params(state, "save_frame", {"video_path": "/v.mp4", "timestamp": 3.0}),
        lambda _: visual_result("/artifacts/frame.png"),
    )
    params = make_model_params(state)
    params.tools.append(
        {
            "type": "function",
            "function": {
                "name": "run_ocr_model",
                "description": "OCR one frame",
                "parameters": {"type": "object", "properties": {"image_path": {"type": "string"}}},
            },
        }
    )
    seen: list[ModelCallParams] = []
    middleware.wrap_model_call(params, lambda routed: seen.append(routed))

    assert seen[-1].tools
    assert "tool_choice" not in seen[-1].api_params


def test_transient_exception_is_retried_for_idempotent_tool() -> None:
    sleeps: list[float] = []
    middleware = HarnessControlMiddleware(max_tool_retries=3, retry_backoff_seconds=0.25, sleep_fn=sleeps.append)
    state = FakeAgentState("retry")
    calls = 0

    def flaky(_: ToolCallParams) -> dict:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise RuntimeError("HTTP 503 Service Unavailable")
        return visual_result()

    result = middleware.wrap_tool_call(
        make_params(state, "watch_clip", {"video_path": "/v.mp4", "start_time": 0, "end_time": 1}),
        flaky,
    )
    snapshot = middleware.get_state_snapshot(state)
    assert result["metadata"]["success"] is True
    assert calls == 3
    assert snapshot["retries"] == 2
    assert snapshot["tool_errors"] == 0
    assert sleeps == [0.25, 0.5]


def test_timeout_on_non_idempotent_tool_is_not_retried() -> None:
    middleware = HarnessControlMiddleware(max_tool_retries=5, retry_backoff_seconds=0)
    state = FakeAgentState("writer")
    calls = 0

    def fail(_: ToolCallParams) -> dict:
        nonlocal calls
        calls += 1
        raise TimeoutError("write timed out")

    result = middleware.wrap_tool_call(make_params(state, "file_write", {"path": "/tmp/x"}), fail)
    assert calls == 1
    assert result == {
        "ok": False,
        "success": False,
        "status": "error",
        "code": "TIMEOUT",
        "retryable": False,
        "suggested_action": "Do not retry automatically because this tool may have side effects; inspect its state first.",
        "error": "write timed out",
        "tool_name": "file_write",
        "attempts": 1,
        "error_type": "TimeoutError",
    }


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        ({"success": False, "error": "429 Too Many Requests"}, "RATE_LIMITED"),
        ({"status": "error", "status_code": 503, "message": "upstream down"}, "SERVICE_UNAVAILABLE"),
        (
            {"error": "peer closed connection without sending complete message body (incomplete chunked read)"},
            "SERVICE_UNAVAILABLE",
        ),
        ({"ok": False, "detail": "SSE timeout while reading"}, "TIMEOUT"),
        ({"success": False, "error": "start_time must be less than end_time"}, "INVALID_ARGUMENT"),
    ],
)
def test_returned_tool_failures_are_structured(failure: dict, expected_code: str) -> None:
    middleware = HarnessControlMiddleware(max_tool_retries=0)
    state = FakeAgentState(expected_code)
    result = middleware.wrap_tool_call(make_params(state, "watch_clip"), lambda _: failure)
    assert result["ok"] is False
    assert result["success"] is False
    assert result["code"] == expected_code
    assert result["suggested_action"]


def test_returned_transport_failure_is_retried_for_idempotent_tool() -> None:
    middleware = HarnessControlMiddleware(max_tool_retries=2, retry_backoff_seconds=0)
    state = FakeAgentState("transport-retry")
    calls = 0

    def flaky(_: ToolCallParams) -> dict:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"error": "peer closed connection without sending complete message body (incomplete chunked read)"}
        return visual_result()

    result = middleware.wrap_tool_call(make_params(state, "run_video_ocr_timeline"), flaky)
    snapshot = middleware.get_state_snapshot(state)
    assert result["metadata"]["success"] is True
    assert calls == 2
    assert snapshot["retries"] == 1
    assert snapshot["tool_errors"] == 0


def test_disabled_middleware_passes_exception_and_does_not_cache() -> None:
    middleware = HarnessControlMiddleware(enabled=False)
    state = FakeAgentState("disabled")
    calls = 0

    def execute(_: ToolCallParams) -> dict:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("503")
        return visual_result()

    with pytest.raises(RuntimeError, match="503"):
        middleware.wrap_tool_call(make_params(state, "watch_clip"), execute)
    assert middleware.wrap_tool_call(make_params(state, "watch_clip"), execute)["metadata"]["success"] is True
    assert calls == 2


def test_objective_evidence_collects_only_references_and_time_metadata() -> None:
    middleware = HarnessControlMiddleware()
    state = FakeAgentState("evidence")
    output = visual_result("artifacts/run/frame.jpg")
    # Image bytes may still be present in the runtime response.  They must not
    # be copied into the objective evidence index.
    output["content"].append({"type": "image", "image_url": "data:image/jpeg;base64,VERY_LARGE"})
    middleware.wrap_tool_call(
        make_params(state, "watch_clip", {"start_time": 2, "end_time": 4}),
        lambda _: output,
    )
    evidence = middleware.get_state_snapshot(state)["evidence"][0]
    assert evidence["source_tool"] == "watch_clip"
    assert evidence["time_range"] == [2.0, 4.0]
    assert evidence["frame_timestamps"] == [2.0, 3.0, 4.0]
    assert evidence["artifact_refs"] == [
        {
            "artifact_id": "sha256:abc",
            "path": "artifacts/run/frame.jpg",
            "timestamp_sec": 3.0,
        }
    ]
    assert "data:image" not in str(evidence)


def test_before_model_injects_single_compact_progress_and_stagnation_hint() -> None:
    middleware = HarnessControlMiddleware(stagnation_threshold=1)
    state = FakeAgentState("progress")
    params = make_params(state, "watch_clip", {"start_time": 2, "end_time": 4})
    middleware.wrap_tool_call(params, lambda _: visual_result())
    middleware.wrap_tool_call(params, lambda _: pytest.fail("cache should have handled this call"))
    hook_input = BeforeModelHookInput(
        agent_state=state,  # type: ignore[arg-type]
        max_iterations=20,
        current_iteration=3,
        messages=[Message.user("question")],
    )
    first = middleware.before_model(hook_input)
    assert first.messages is not None
    text = "\n".join(message.get_text_content() for message in first.messages)
    assert text.count(PROGRESS_MARKER) == 1
    assert "artifacts/frame.jpg" in text
    assert "recent visual calls added no new evidence" in text

    hook_input.messages = first.messages
    second = middleware.before_model(hook_input)
    assert second.messages is not None
    text = "\n".join(message.get_text_content() for message in second.messages)
    assert text.count(PROGRESS_MARKER) == 1


def test_termination_guard_forces_missing_answer_then_stops_at_limit() -> None:
    middleware = HarnessControlMiddleware(max_guard_continues=1)
    state = FakeAgentState("guard")
    messages = [Message.user("question")]
    first = middleware.after_model(
        AfterModelHookInput(
            agent_state=state,  # type: ignore[arg-type]
            max_iterations=20,
            current_iteration=1,
            messages=messages,
            original_response="I think it is B.",
            parsed_response=empty_parsed("I think it is B."),
        )
    )
    assert first.force_continue is True
    assert first.messages is not None
    assert "did not contain" in first.messages[-1].get_text_content()
    assert "before any visual observation" in first.messages[-1].get_text_content()

    second = middleware.after_model(
        AfterModelHookInput(
            agent_state=state,  # type: ignore[arg-type]
            max_iterations=20,
            current_iteration=2,
            messages=first.messages,
            original_response="still no answer tag",
            parsed_response=empty_parsed("still no answer tag"),
        )
    )
    assert second.has_modifications() is False


def test_blocked_structured_subagent_gets_protocol_complete_tool_result() -> None:
    middleware = HarnessControlMiddleware(max_subagent_calls=1)
    state = FakeAgentState("blocked-subagent")
    middleware._get_state(state).subagent_calls = 1
    call_id = "call_blocked_subagent"
    parsed = ParsedResponse(
        original_response="",
        tool_calls=[],
        sub_agent_calls=[
            SubAgentCall(
                agent_name="think_with_image_agent",
                message="inspect",
                tool_call_id=call_id,
            )
        ],
        batch_agent_calls=[],
    )
    messages = [
        Message.user("question"),
        Message(
            role=Role.ASSISTANT,
            content=[
                ToolUseBlock(
                    id=call_id,
                    name="sub-agent-think_with_image_agent",
                    input={"message": "inspect"},
                )
            ],
        ),
    ]

    result = middleware.after_model(
        AfterModelHookInput(
            agent_state=state,  # type: ignore[arg-type]
            max_iterations=20,
            current_iteration=2,
            messages=messages,
            original_response="",
            parsed_response=parsed,
        )
    )

    assert result.force_continue is True
    assert result.parsed_response is not None
    assert result.parsed_response.sub_agent_calls == []
    assert result.messages is not None
    tool_message = next(message for message in result.messages if message.role == Role.TOOL)
    tool_result = next(block for block in tool_message.content if isinstance(block, ToolResultBlock))
    assert tool_result.tool_use_id == call_id
    assert tool_result.is_error is True
    assert "SUBAGENT_BUDGET_EXHAUSTED" in str(tool_result.content)
    assert "NEXVIDEO_HARNESS_FINALIZE" in result.messages[-1].get_text_content()


def test_valid_answer_requires_observation_but_state_does_not_leak_between_agents() -> None:
    middleware = HarnessControlMiddleware()
    observed = FakeAgentState("observed")
    unobserved = FakeAgentState("unobserved")
    middleware.wrap_tool_call(
        make_params(observed, "glance_video", {"video_path": "/v.mp4"}),
        lambda _: visual_result(),
    )

    def finish(state: FakeAgentState):
        response = "<answer>C</answer>"
        return middleware.after_model(
            AfterModelHookInput(
                agent_state=state,  # type: ignore[arg-type]
                max_iterations=10,
                current_iteration=2,
                messages=[Message.user("question")],
                original_response=response,
                parsed_response=empty_parsed(response),
            )
        )

    assert finish(observed).has_modifications() is False
    unobserved_result = finish(unobserved)
    assert unobserved_result.force_continue is True
    assert unobserved_result.messages is not None
    assert "before any visual observation" in unobserved_result.messages[-1].get_text_content()


def test_feature_flags_can_disable_individual_controls() -> None:
    middleware = HarnessControlMiddleware(
        feature_flags=HarnessControlFeatureFlags(
            cache_visual_tool_calls=False,
            retry_transient_tool_errors=False,
            structured_tool_errors=False,
            objective_evidence_index=False,
            inject_progress=False,
            termination_guard=False,
            stagnation_hints=False,
        )
    )
    state = FakeAgentState("flags")
    calls = 0

    def execute(_: ToolCallParams) -> dict:
        nonlocal calls
        calls += 1
        return visual_result()

    params = make_params(state, "watch_clip")
    middleware.wrap_tool_call(params, execute)
    middleware.wrap_tool_call(params, execute)
    assert calls == 2
    assert middleware.get_state_snapshot(state)["evidence"] == []
    before = middleware.before_model(BeforeModelHookInput(state, 10, 1, [Message.user("q")]))  # type: ignore[arg-type]
    assert before.has_modifications() is False


def test_model_budget_hides_tools_and_injects_finalization() -> None:
    middleware = HarnessControlMiddleware(force_initial_metadata=False, max_model_calls=2)
    state = FakeAgentState("model-budget")
    seen: list[ModelCallParams] = []

    middleware.wrap_model_call(make_model_params(state), lambda params: seen.append(params))
    middleware.wrap_model_call(make_model_params(state), lambda params: seen.append(params))

    assert seen[0].tools
    assert seen[1].tools == []
    assert seen[1].api_params["tool_choice"] == "none"
    assert "NEXVIDEO_HARNESS_FINALIZE" in seen[1].messages[-1].get_text_content()


def test_provider_compatibility_finalizes_without_tool_choice() -> None:
    middleware = HarnessControlMiddleware(
        force_initial_metadata=False,
        allow_forced_tool_choice=False,
        max_model_calls=1,
    )
    state = FakeAgentState("provider-compat-finalize")
    seen: list[ModelCallParams] = []

    middleware.wrap_model_call(make_model_params(state), lambda params: seen.append(params))

    assert seen[-1].tools == []
    assert "tool_choice" not in seen[-1].api_params
    assert "NEXVIDEO_HARNESS_FINALIZE" in seen[-1].messages[-1].get_text_content()


def test_balanced_budget_profile_is_task_specific_and_respects_ceilings() -> None:
    event_budget = resolve_harness_budget_limits(
        "event_order",
        "balanced",
        max_model_calls=14,
        max_tool_calls=36,
        max_watch_clip_calls=20,
        max_run_seconds=1800,
    )
    ocr_budget = resolve_harness_budget_limits(
        "sparse_ocr",
        "balanced",
        max_model_calls=7,
        max_tool_calls=36,
        max_watch_clip_calls=20,
        max_run_seconds=1800,
    )
    unknown_budget = resolve_harness_budget_limits(
        "unknown",
        "balanced",
        max_model_calls=14,
        max_tool_calls=36,
        max_watch_clip_calls=20,
        max_run_seconds=1800,
    )

    assert event_budget == {
        "max_model_calls": 12,
        "max_tool_calls": 30,
        "max_watch_clip_calls": 20,
        "max_run_seconds": 1200.0,
    }
    assert ocr_budget["max_model_calls"] == 7
    assert ocr_budget["max_run_seconds"] == 900.0
    assert unknown_budget["max_run_seconds"] == 1800.0

    quality_budget = resolve_harness_budget_limits(
        "event_order",
        "quality",
        max_model_calls=16,
        max_tool_calls=42,
        max_watch_clip_calls=24,
        max_run_seconds=1800,
    )
    assert quality_budget == {
        "max_model_calls": 14,
        "max_tool_calls": 36,
        "max_watch_clip_calls": 24,
        "max_run_seconds": 1500.0,
    }


def test_model_timeout_is_bounded_by_remaining_time_and_retry_count(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(harness_module.time, "monotonic", lambda: now[0])
    middleware = HarnessControlMiddleware(
        force_initial_metadata=False,
        max_run_seconds=600,
        final_answer_reserve_seconds=90,
    )
    state = FakeAgentState("deadline-model")
    middleware._get_state(state).started_monotonic = 100.0
    now[0] = 200.0

    params = make_model_params(state)
    params.retry_attempts = 2
    params.llm_config.timeout = 300
    seen: list[ModelCallParams] = []
    middleware.wrap_model_call(params, lambda routed: seen.append(routed))

    # 500s remain, 90s are reserved for finalization, and two in-call
    # attempts share the remaining 410s.
    assert seen[0].api_params["timeout"] == pytest.approx(205.0)
    assert seen[0].tools


def test_deadline_reserve_forces_answer_and_blocks_late_tool(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(harness_module.time, "monotonic", lambda: now[0])
    middleware = HarnessControlMiddleware(
        force_initial_metadata=False,
        max_run_seconds=300,
        final_answer_reserve_seconds=90,
    )
    state = FakeAgentState("deadline-finalize")
    middleware._get_state(state).started_monotonic = 100.0

    # watch_clip needs its 90s start guard plus the 90s final-answer reserve.
    now[0] = 221.0
    calls = 0

    def execute(_: ToolCallParams) -> dict:
        nonlocal calls
        calls += 1
        return visual_result()

    blocked = middleware.wrap_tool_call(make_params(state, "watch_clip"), execute)
    assert calls == 0
    assert blocked["code"] == "BUDGET_EXHAUSTED"

    # Once only the answer reserve remains, the next model turn loses tools
    # and receives an explicit finalization instruction.
    now[0] = 311.0
    seen: list[ModelCallParams] = []
    middleware.wrap_model_call(make_model_params(state), lambda routed: seen.append(routed))
    assert seen[0].tools == []
    assert seen[0].api_params["tool_choice"] == "none"
    assert seen[0].api_params["timeout"] <= 89.0


def test_judge_failure_falls_back_without_losing_completed_prediction() -> None:
    class BrokenJudge:
        def judge(self, *_: object) -> dict:
            raise TimeoutError("judge timed out")

    result, errors = judge_prediction_safely(
        judge=BrokenJudge(),
        # The optional LLM judge is only used by legacy, untyped records.
        # Typed references bypass it and are covered by the benchmark tests.
        answer_spec=None,
        question="Is the event present?",
        question_type="event_order",
        ground_truth="yes",
        prediction="yes",
        time_tolerance_sec=0,
    )
    assert result["correct"] is True
    assert result["reason"].startswith("[JUDGE_FALLBACK]")
    assert errors[0]["stage"] == "judge"


def test_watch_clip_budget_blocks_without_executing_tool() -> None:
    middleware = HarnessControlMiddleware(max_watch_clip_calls=1, retry_backoff_seconds=0)
    state = FakeAgentState("watch-budget")
    calls = 0

    def execute(_: ToolCallParams) -> dict:
        nonlocal calls
        calls += 1
        return visual_result()

    middleware.wrap_tool_call(make_params(state, "watch_clip", {"start_time": 0, "end_time": 2}), execute)
    blocked = middleware.wrap_tool_call(make_params(state, "watch_clip", {"start_time": 2, "end_time": 4}), execute)
    assert calls == 1
    assert blocked["code"] == "BUDGET_EXHAUSTED"
    assert middleware.get_state_snapshot(state)["finalization_required"] is True


def test_save_frame_output_path_is_rewritten_under_artifact_root(tmp_path) -> None:
    state = FakeAgentState(
        "path-control",
        context={"artifact_root": str(tmp_path), "run_name": "run/unsafe", "question_id": "q:1"},
    )
    middleware = HarnessControlMiddleware()
    seen: list[ToolCallParams] = []

    def execute(params: ToolCallParams) -> dict:
        seen.append(params)
        return {"success": True, "output_path": params.parameters["output_path"], "timestamp": 1.0}

    result = middleware.wrap_tool_call(
        make_params(state, "save_frame", {"output_path": "/external/frames/bad.png", "timestamp": 1.0}),
        execute,
    )
    rewritten = seen[0].parameters["output_path"]
    assert rewritten.startswith(str(tmp_path.resolve()))
    assert "/runs/run_unsafe/q_1/frames/" in rewritten
    assert result["output_path"] == rewritten


def test_partial_checkpoint_never_persists_inline_image(tmp_path) -> None:
    checkpoint = tmp_path / "partial" / "attempt.json"
    middleware = HarnessControlMiddleware(checkpoint_path=checkpoint)
    state = FakeAgentState("checkpoint")
    output = visual_result("objects/sha256/aa/frame.jpg")
    output["content"].append({"type": "image", "image_url": "data:image/jpeg;base64,SECRETDATA"})

    middleware.wrap_tool_call(make_params(state, "watch_clip", {"start_time": 0, "end_time": 2}), lambda _: output)

    saved = checkpoint.read_text(encoding="utf-8")
    parsed = json.loads(saved)
    assert parsed["status"] == "running"
    assert "data:image" not in saved
    assert "SECRETDATA" not in saved
