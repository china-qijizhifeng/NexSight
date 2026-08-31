import base64
import json
from pathlib import Path

from nexsight.data.convert_agent_traces_to_step_training import (
    ImageStore,
    build_step_record,
    iter_selected_main_llm_spans,
)


def test_streaming_trace_conversion(tmp_path: Path) -> None:
    image_data = b"not-a-real-image-but-valid-test-bytes"
    image_url = "data:image/png;base64," + base64.b64encode(image_data).decode()
    root_id = "root-agent"
    llm_span = {
        "id": "llm-1",
        "name": "OpenAI responses.create",
        "type": "LLM",
        "parent_id": root_id,
        "error": None,
        "inputs": {
            "model": "gpt-test",
            "instructions": "system prompt",
            "tools": [
                {
                    "type": "function",
                    "name": "watch_clip",
                    "description": "Watch a clip.",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "question"}],
                },
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]},
                {
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "watch_clip",
                    "arguments": '{"start_time": 0}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call-1",
                    "output": [
                        {"type": "input_text", "text": "frame at 0s"},
                        {"type": "input_image", "image_url": image_url},
                    ],
                },
            ],
        },
        "outputs": {
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "answer now"}],
                    "encrypted_content": "opaque",
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "<answer>A</answer>"}],
                },
            ]
        },
    }
    trace_record = {
        "question_id": "qid-1",
        "type": "event_order",
        "trace_dump": [
            {
                "id": root_id,
                "name": "Agent: video_understanding_agent",
                "type": "AGENT",
                "parent_id": None,
                "children": [llm_span],
            }
        ],
    }
    trace_path = tmp_path / "traces.jsonl"
    trace_path.write_text(json.dumps(trace_record) + "\n", encoding="utf-8")

    spans = list(iter_selected_main_llm_spans(trace_path, {"qid-1"}, chunk_size=17))
    assert len(spans) == 1
    assert spans[0].question_id == "qid-1"

    image_store = ImageStore(tmp_path / "images")
    built = build_step_record(spans[0].span, image_store)
    assert built is not None
    record, metadata = built
    assert set(record) == {"messages", "tools"}
    assert metadata["target_kind"] == "answer"
    assert record["messages"][-1]["content"] == "<answer>A</answer>"
    assert "use_loss" not in record["messages"][-1]
    historical_assistants = [
        message for message in record["messages"][:-1] if message["role"] == "assistant"
    ]
    assert historical_assistants
    assert all(message["use_loss"] is False for message in historical_assistants)
    tool_message = next(message for message in record["messages"] if message["role"] == "tool")
    image_block = next(block for block in tool_message["content"] if block["type"] == "image")
    assert Path(image_block["image"]).read_bytes() == image_data
    assert record["tools"][0]["function"]["name"] == "watch_clip"
