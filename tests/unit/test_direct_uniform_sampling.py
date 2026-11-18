import numpy as np

from nexsight.harness import eval_direct_uniform_frames as MODULE


def test_nested_sampling_preserves_uniform_base_indices() -> None:
    total_frames = 100_003
    base = MODULE.select_frame_indices(total_frames, 32)
    nested = MODULE.select_frame_indices(total_frames, 64, nested_base_frames=32)

    assert len(nested) == 64
    assert nested == sorted(set(nested))
    assert set(base).issubset(nested)


def test_default_sampling_remains_numpy_linspace() -> None:
    expected = np.linspace(0, 999, num=32, dtype=np.int64).tolist()

    assert MODULE.select_frame_indices(1000, 32) == expected


def test_plain_answer_is_used_when_answer_spec_is_missing() -> None:
    answer_spec = MODULE.effective_answer_spec({"answer": "D"})

    assert answer_spec == {"kind": "text", "value": "D"}
    assert MODULE.score_prediction("D", answer_spec) == {"exact": True, "normalized": True}


def test_extensionless_video_id_resolves_mixed_container(tmp_path) -> None:
    video = tmp_path / "youtube-id.webm"
    video.write_bytes(b"fixture")

    assert MODULE.resolve_video_path(tmp_path, "youtube-id") == video.resolve()


def test_lvbench_official_prompt_and_bare_choice_extraction(tmp_path) -> None:
    record = {
        "question": "What happens?\n(A) One\n(B) Two\n(C) Three\n(D) Four",
        "answer_spec": {"kind": "choice", "labels": ["A", "B", "C", "D"], "value": "C"},
    }
    prompt = MODULE.render_question(record, {}, "frames", "lvbench_official")

    assert "directly provide the letter" in prompt
    assert "<answer>" not in prompt
    assert MODULE.extract_answer("C", record["answer_spec"]) == "C"
    assert MODULE.extract_answer("The answer is C.", record["answer_spec"]) == "C"

    image_path = tmp_path / "frame.jpg"
    image_path.write_bytes(b"jpeg-fixture")
    payload = MODULE.build_payload(
        record,
        {"images": [{"path": str(image_path)}]},
        "model",
        "xhigh",
        128,
        "frames",
        "high",
        None,
        "lvbench_official",
    )
    assert [message["role"] for message in payload["messages"]] == ["user"]


def test_cv2_frame_read_backs_off_from_overreported_tail() -> None:
    class FakeCapture:
        position = 0

        def set(self, _property: int, value: int) -> None:
            self.position = int(value)

        def read(self):
            if self.position > 96:
                return False, None
            return True, MODULE.np.zeros((2, 3, 3), dtype=MODULE.np.uint8)

        def get(self, _property: int) -> int:
            return self.position + 1

    result = MODULE.read_cv2_frame_with_backoff(FakeCapture(), 99)

    assert result is not None
    frame, actual_index = result
    assert frame.shape == (2, 3, 3)
    assert actual_index == 96
