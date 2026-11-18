import pytest

from nexsight.benchmarks.lvbench import leaderboard_result, score_predictions
from scripts.build_lvbench_manifest import read_video_ids, select_video_subset


def _record(question_id: str, answer: str, *, question_types: list[str], video_type: str) -> dict:
    return {
        "question_id": question_id,
        "answer": answer,
        "metadata": {
            "question_types": question_types,
            "video_type": video_type,
        },
    }


def test_lvbench_scoring_preserves_multi_label_categories() -> None:
    manifest = [
        _record(
            "55",
            "D",
            question_types=["entity recognition", "reasoning"],
            video_type="cartoon",
        ),
        _record(
            "56",
            "B",
            question_types=["event understanding"],
            video_type="cartoon",
        ),
    ]
    predictions = [
        {"question_id": "55", "status": "ok", "pred_answer": "The answer is D."},
        {"question_id": "56", "status": "ok", "pred_answer": "A"},
    ]

    summary = score_predictions(manifest, predictions)

    assert summary["accuracy"] == 0.5
    assert summary["official_accuracy"] == 0.5
    assert summary["by_question_type"]["entity recognition"]["accuracy"] == 1.0
    assert summary["by_question_type"]["reasoning"]["accuracy"] == 1.0
    assert summary["by_question_type"]["event understanding"]["accuracy"] == 0.0
    assert summary["by_video_type"]["cartoon"]["total"] == 2


def test_lvbench_reports_strict_and_official_partial_denominators() -> None:
    manifest = [
        _record("1", "A", question_types=["key information retrieval"], video_type="live"),
        _record("2", "B", question_types=["temporal grounding"], video_type="sport"),
        _record("3", "C", question_types=["summarization"], video_type="tv"),
    ]
    predictions = [
        {"question_id": "1", "status": "ok", "pred_answer": "B"},
        {"question_id": "1", "status": "ok", "pred_answer": "A"},
        {"question_id": "2", "status": "error", "error": "missing video"},
    ]

    summary = score_predictions(manifest, predictions)

    assert summary["completed"] == 2
    assert summary["submitted"] == 1
    assert summary["missing"] == 1
    assert summary["errors"] == 1
    assert summary["correct"] == 1
    assert summary["accuracy"] == 1 / 3
    assert summary["official_accuracy"] == 1.0
    assert summary["error_question_ids"] == ["2"]
    assert summary["missing_question_ids"] == ["3"]


def test_lvbench_leaderboard_export_uses_official_names() -> None:
    manifest = [
        _record("1", "A", question_types=["key information retrieval"], video_type="live"),
        _record("2", "B", question_types=["temporal grounding"], video_type="sport"),
    ]
    predictions = [
        {"question_id": "1", "pred_answer": "A"},
        {"question_id": "2", "pred_answer": "B"},
    ]

    result = leaderboard_result(score_predictions(manifest, predictions))

    assert result["KIR"] == 1.0
    assert result["TG"] == 1.0
    assert result["Overall"] == 1.0
    assert set(result) == {"KIR", "EU", "Sum", "ER", "Rea", "TG", "Overall"}


def test_lvbench_video_subset_preserves_source_order(tmp_path) -> None:
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("# available videos\nvideo-c\nvideo-a\n", encoding="utf-8")
    records = [
        {"question_id": "1", "video": "video-a"},
        {"question_id": "2", "video": "video-b"},
        {"question_id": "3", "video": "video-c"},
    ]

    selected = select_video_subset(records, read_video_ids(ids_path))

    assert [record["question_id"] for record in selected] == ["1", "3"]


def test_lvbench_video_subset_rejects_unknown_ids() -> None:
    with pytest.raises(ValueError, match="Unknown LVBench video IDs"):
        select_video_subset([{"video": "video-a"}], ["missing-video"])
