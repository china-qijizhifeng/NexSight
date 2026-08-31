"""Regression tests for path-only video-agent trace artifacts."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from nexsight.artifact_store import ArtifactStore
from nexsight.harness.eval_traffic_open_qa import serialize_agent_history
from nexsight.history_image_cleanup_middleware import HistoryImageCleanupMiddleware
from nexau.core.messages import ImageBlock, Message, Role, TextBlock, ToolResultBlock, coerce_tool_result_content
from nexsight.trace_artifacts import (
    build_evidence_index,
    classify_trace_quality,
    find_trace_safety_issues,
    sanitize_trace_payload,
)


def _ref(payload: bytes, path: str) -> dict:
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "artifact_id": f"sha256:{digest}",
        "path": path,
        "sha256": digest,
        "mime_type": "image/jpeg",
        "timestamp_sec": 1.25,
        "frame_index": 5,
    }


def test_artifact_store_deduplicates_bytes_and_keeps_observation_manifest(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path, run_id="run")
    payload = b"encoded-jpeg-payload"
    first = store.put_jpeg(
        payload,
        tool_name="watch_clip",
        video_path="/video.mp4",
        frame_index=5,
        timestamp_sec=1.25,
        question_id="q1",
    )
    second = store.put_jpeg(
        payload,
        tool_name="watch_clip",
        video_path="/video.mp4",
        frame_index=5,
        timestamp_sec=1.25,
        question_id="q1",
    )

    assert first["path"] == second["path"]
    assert store.resolve(first).read_bytes() == payload
    assert len(list((tmp_path / "objects").rglob("*.jpg"))) == 1
    manifest = (tmp_path / "runs" / "run" / "manifest.jsonl").read_text(encoding="utf-8")
    assert len(manifest.splitlines()) == 2
    assert "data:image" not in manifest


def test_tool_image_keeps_artifact_ref_beside_transient_base64() -> None:
    payload = b"jpeg"
    artifact_ref = _ref(payload, "objects/sha256/aa/frame.jpg")
    data_uri = "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")
    content = coerce_tool_result_content(
        {"type": "image", "image_url": data_uri, "artifact_ref": artifact_ref},
    )

    assert isinstance(content, list)
    image = content[0]
    assert isinstance(image, ImageBlock)
    assert image.base64
    assert image.artifact_ref == artifact_ref


def test_cleanup_removes_bytes_but_preserves_ref_in_message_metadata() -> None:
    payload = b"jpeg"
    artifact_ref = _ref(payload, "objects/sha256/aa/frame.jpg")
    image = ImageBlock(
        base64=base64.b64encode(payload).decode("ascii"),
        artifact_ref=artifact_ref,
    )
    message = Message(
        role=Role.TOOL,
        content=[
            ToolResultBlock(
                tool_use_id="call-1",
                content=[TextBlock(text="frame"), image],
            ),
        ],
    )
    middleware = HistoryImageCleanupMiddleware(keep_last_tool_image_rounds=0)
    cleaned, count = middleware._replace_images_in_message(message, keep_tool_images=False)

    assert count == 1
    assert cleaned.metadata["artifact_refs"] == [artifact_ref]
    serialized = json.dumps(cleaned.model_dump(mode="json"))
    assert "base64" not in serialized or base64.b64encode(payload).decode("ascii") not in serialized


def test_history_serialization_emits_replayable_image_ref_without_base64(tmp_path: Path) -> None:
    payload = b"encoded-image"
    store = ArtifactStore(tmp_path, run_id="run")
    artifact_ref = store.put_jpeg(
        payload,
        tool_name="glance_video",
        video_path="/video.mp4",
        frame_index=0,
        timestamp_sec=0,
        question_id="q",
    )
    image = ImageBlock(
        base64=base64.b64encode(payload).decode("ascii"),
        artifact_ref=artifact_ref,
    )
    history = [
        Message(
            role=Role.TOOL,
            content=[ToolResultBlock(tool_use_id="call", content=[image])],
        )
    ]

    serialized = serialize_agent_history(history, artifact_root=tmp_path, artifact_mode="path")
    encoded = json.dumps(serialized, ensure_ascii=False)
    assert "data:image" not in encoded
    assert base64.b64encode(payload).decode("ascii") not in encoded
    refs = build_evidence_index(serialized)
    assert len(refs) == 1
    assert refs[0]["status"] == "available"
    assert refs[0]["path"] == artifact_ref["path"]


def test_recursive_sanitizer_never_decodes_or_keeps_inline_images(tmp_path: Path) -> None:
    value = {
        "request": {
            "content": [
                {"type": "image", "image_url": "data:image/jpeg;base64,QUJD"},
                {"type": "text", "text": "prefix data:image/png;base64,REVG suffix"},
            ],
            "base64": "SHOULD_DROP",
        },
        "ordinary": {"base64": "DROP_ONLY_THIS_FIELD", "keep": 1},
    }
    sanitized = sanitize_trace_payload(value, artifact_root=tmp_path)
    encoded = json.dumps(sanitized)
    assert "data:image" not in encoded
    assert "SHOULD_DROP" not in encoded
    assert sanitized["ordinary"] == {"keep": 1}
    assert find_trace_safety_issues(sanitized) == []


def test_trace_quality_is_conservative_and_non_destructive(tmp_path: Path) -> None:
    image_path = tmp_path / "objects" / "frame.jpg"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"jpeg")
    sanitized = sanitize_trace_payload(
        {"type": "image", "url": str(image_path)},
        artifact_root=tmp_path,
    )
    evidence = build_evidence_index(sanitized)
    history = [{"role": "assistant", "content": [{"type": "text", "text": "<answer>A</answer>"}]}]

    good = classify_trace_quality(
        correct=True,
        pred_answer="A",
        agent_history=history,
        evidence_index=evidence,
        artifact_mode="path",
    )
    wrong = classify_trace_quality(
        correct=False,
        pred_answer="B",
        agent_history=history,
        evidence_index=evidence,
        artifact_mode="path",
    )
    failed = classify_trace_quality(
        correct=False,
        pred_answer=None,
        agent_history=[],
        evidence_index=[],
        agent_error=True,
        artifact_mode="path",
    )
    assert good["status"] == "trainable"
    assert wrong["status"] == "quarantined"
    assert failed["status"] == "failed"

