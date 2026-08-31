"""Reset only the current question's observation ledger before an agent run."""
from __future__ import annotations

from .ledger_tools import clear_ledger
from nexau.archs.main_sub.execution.hooks import BeforeAgentHookInput, HookResult, Middleware


class LedgerResetMiddleware(Middleware):
    def before_agent(self, hook_input: BeforeAgentHookInput) -> HookResult:  # type: ignore[override]
        clear_ledger(hook_input.agent_state)
        return HookResult.no_changes()
