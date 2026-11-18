from nexsight.benchmarks.videomme import score_predictions
from nexsight.harness.eval_traffic_open_qa import judge_prediction_safely


def _record(question_id: str, answer: str, *, domain: str, task_type: str) -> dict:
    return {
        "question_id": question_id,
        "answer": answer,
        "type": task_type,
        "metadata": {
            "duration": "long",
            "domain": domain,
            "sub_category": f"{domain}-sub",
        },
    }


def test_videomme_scoring_uses_latest_prediction_and_counts_missing_as_wrong() -> None:
    manifest = [
        _record("q1", "C", domain="Knowledge", task_type="Counting Problem"),
        _record("q2", "A", domain="Sports", task_type="Action Reasoning"),
        _record("q3", "B", domain="Sports", task_type="Action Reasoning"),
    ]
    predictions = [
        {"question_id": "q1", "pred_answer": "A"},
        {"question_id": "q1", "pred_answer": "The answer is C."},
        {"question_id": "q2", "pred_answer": "A"},
    ]

    summary = score_predictions(manifest, predictions)

    assert summary["total"] == 3
    assert summary["completed"] == 2
    assert summary["missing"] == 1
    assert summary["correct"] == 2
    assert summary["accuracy"] == 2 / 3
    assert summary["by_domain"]["Knowledge"]["accuracy"] == 1.0
    assert summary["by_domain"]["Sports"]["accuracy"] == 0.5
    assert summary["missing_question_ids"] == ["q3"]


def test_videomme_scoring_rejects_ambiguous_choice_text() -> None:
    manifest = [_record("q1", "B", domain="Knowledge", task_type="Object Recognition")]
    predictions = [{"question_id": "q1", "pred_answer": "It could be A or B."}]

    summary = score_predictions(manifest, predictions)

    assert summary["invalid"] == 1
    assert summary["correct"] == 0


def test_typed_choice_bypasses_llm_judge() -> None:
    class FailingJudge:
        def judge(self, question: str, ground_truth: str, prediction: str) -> dict:
            raise AssertionError("typed answers must not call the LLM judge")

    result, errors = judge_prediction_safely(
        judge=FailingJudge(),
        answer_spec={"kind": "choice", "labels": ["A", "B", "C", "D"], "value": "B"},
        question="Pick one",
        question_type="multiple_choice",
        ground_truth="B",
        prediction="B",
        time_tolerance_sec=0.0,
    )

    assert result["correct"] is True
    assert errors == []
