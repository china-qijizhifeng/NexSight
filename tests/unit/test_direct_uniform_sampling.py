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
