"""DeepSeek-compatible wrappers for ledger tools."""
from __future__ import annotations

from typing import Any

from .ledger_tools import ledger_add, ledger_read as _ledger_read


def ledger_read(request: str, agent_state: Any = None) -> str:
    """Read the current ledger while accepting a provider-required argument."""
    del request
    return _ledger_read(agent_state=agent_state)
