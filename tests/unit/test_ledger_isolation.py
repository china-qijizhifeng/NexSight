"""Focused regression tests for concurrent per-question ledgers."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from nexsight.ledger_tools import clear_ledger, get_ledger_path, ledger_add, ledger_read


class FakeAgentState:
    def __init__(self, question_id: str, agent_id: str = "agent") -> None:
        self.question_id = question_id
        self.agent_id = agent_id

    def get_context_value(self, key: str, default=None):
        return self.question_id if key == "question_id" else default


def test_ledgers_are_isolated_by_question(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LEDGER_DIR", str(tmp_path))
    first = FakeAgentState("question/one")
    second = FakeAgentState("question two")
    ledger_add("1s", "first observation", agent_state=first)
    ledger_add("2s", "second observation", agent_state=second)
    first_result = json.loads(ledger_read(agent_state=first))
    second_result = json.loads(ledger_read(agent_state=second))
    assert first_result["total_entries"] == 1
    assert "first observation" in first_result["ledger"]
    assert "second observation" not in first_result["ledger"]
    assert second_result["total_entries"] == 1
    assert get_ledger_path(first) != get_ledger_path(second)


def test_parallel_adds_do_not_lose_entries(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LEDGER_DIR", str(tmp_path))
    state = FakeAgentState("parallel-question")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda index: ledger_add(f"{index}s", f"obs-{index}", agent_state=state), range(32)))
    result = json.loads(ledger_read(agent_state=state))
    assert result["total_entries"] == 32


def test_reset_does_not_clear_other_question(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LEDGER_DIR", str(tmp_path))
    first = FakeAgentState("first")
    second = FakeAgentState("second")
    ledger_add("1s", "first", agent_state=first)
    ledger_add("2s", "second", agent_state=second)
    clear_ledger(first)
    assert json.loads(ledger_read(agent_state=first))["total_entries"] == 0
    assert json.loads(ledger_read(agent_state=second))["total_entries"] == 1
