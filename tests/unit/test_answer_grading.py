from nexsight import answer_grading as MODULE


def test_integer_accepts_a_single_number_with_a_unit() -> None:
    result = MODULE.answer_spec_judge({"kind": "integer", "value": 3}, "3 people")

    assert result["correct"] is True


def test_integer_rejects_an_ambiguous_extra_number() -> None:
    result = MODULE.answer_spec_judge({"kind": "integer", "value": 3}, "3 people in 2 scenes")

    assert result["correct"] is False


def test_timestamp_uses_answer_spec_tolerance() -> None:
    result = MODULE.answer_spec_judge(
        {"kind": "timestamp", "value": 120.0, "tolerance": 2.0},
        "about 121.5 seconds",
    )

    assert result["correct"] is True


def test_text_order_accepts_connective_words_but_not_wrong_order() -> None:
    answer_spec = {"kind": "ordered_list", "value": ["enters", "takes cup", "leaves"]}

    assert MODULE.answer_spec_judge(answer_spec, "First enters, then takes cup, finally leaves")["correct"] is True
    assert MODULE.answer_spec_judge(answer_spec, "First takes cup, then enters, finally leaves")["correct"] is False


def test_label_order_requires_the_exact_label_sequence() -> None:
    answer_spec = {"kind": "ordered_list", "unit": "labels", "value": ["A", "C", "B"]}

    assert MODULE.answer_spec_judge(answer_spec, "A -> C -> B")["correct"] is True
    assert MODULE.answer_spec_judge(answer_spec, "A -> B -> C")["correct"] is False


def test_plain_answer_falls_back_to_normalized_text() -> None:
    answer_spec = MODULE.effective_answer_spec({"answer": "Bus-42"})

    assert answer_spec == {"kind": "text", "value": "Bus-42"}
    assert MODULE.answer_spec_judge(answer_spec, "bus 42")["correct"] is True


def test_post_rules_apply_the_same_time_tolerance_used_by_agent_runs() -> None:
    result = MODULE.judge_answer_spec_prediction(
        answer_spec={"kind": "text", "value": "120s"},
        question="请问这一动作发生在什么时刻？",
        question_type="temporal_boundary",
        ground_truth="120s",
        prediction="121.5 seconds",
        time_tolerance_sec=2.0,
    )

    assert result["correct"] is True
