"""Per-question observation-ledger tools for the video agent."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


DEFAULT_LEDGER_DIR = "/tmp/nexvideoagent_ledgers"
_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _ledger_identity(agent_state: Any = None) -> str:
    """Return a stable question/run identity without exposing it as a tool arg."""
    identity = None
    if agent_state is not None:
        getter = getattr(agent_state, "get_context_value", None)
        if callable(getter):
            identity = getter("question_id", None)
        if identity in (None, ""):
            identity = getattr(agent_state, "agent_id", None)
    return str(identity or "default")


def _safe_identity(identity: str) -> str:
    slug = _SAFE_COMPONENT_RE.sub("_", identity).strip("._-")[:64] or "run"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"{slug}-{digest}"


def get_ledger_path(agent_state: Any = None) -> Path:
    """Resolve the isolated ledger path for the current question/agent."""
    identity = _safe_identity(_ledger_identity(agent_state))
    legacy_path = os.environ.get("AGENT_LEDGER_PATH")
    if legacy_path:
        base = Path(legacy_path)
        return base.with_name(f"{base.stem}.{identity}{base.suffix or '.json'}")
    ledger_dir = Path(os.environ.get("AGENT_LEDGER_DIR", DEFAULT_LEDGER_DIR))
    return ledger_dir / f"ledger-{identity}.json"


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(f"{path.suffix}.lock")
    with lock_path.open("a", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_unlocked(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with path.open(encoding="utf-8") as ledger_file:
            value = json.load(ledger_file)
        return value if isinstance(value, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _write_unlocked(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as ledger_file:
            json.dump(entries, ledger_file, ensure_ascii=False, indent=2)
            ledger_file.flush()
            os.fsync(ledger_file.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def _render(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return "(ledger is empty)"
    lines = ["| # | when | observation |", "|---|------|-------------|"]
    for index, entry in enumerate(entries, 1):
        when = str(entry.get("when", "")).replace("|", "/")
        observation = str(entry.get("observation", "")).replace("|", "/").replace("\n", " ")
        lines.append(f"| {index} | {when} | {observation} |")
    return "\n".join(lines)


def clear_ledger(agent_state: Any = None) -> None:
    """Clear only the ledger owned by this question/agent."""
    path = get_ledger_path(agent_state)
    with _locked(path):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def ledger_add(when: str, observation: str, agent_state: Any = None) -> str:
    """Record one observation and return the full per-question ledger."""
    path = get_ledger_path(agent_state)
    with _locked(path):
        entries = _read_unlocked(path)
        entries.append({"when": when, "observation": observation})
        _write_unlocked(path, entries)
    return json.dumps(
        {
            "success": True,
            "total_entries": len(entries),
            "ledger": _render(entries),
            "ledger_scope": _ledger_identity(agent_state),
        },
        ensure_ascii=False,
    )


def ledger_read(agent_state: Any = None) -> str:
    """Read the full ledger owned by this question/agent."""
    path = get_ledger_path(agent_state)
    with _locked(path):
        entries = _read_unlocked(path)
    return json.dumps(
        {
            "success": True,
            "total_entries": len(entries),
            "ledger": _render(entries),
            "ledger_scope": _ledger_identity(agent_state),
        },
        ensure_ascii=False,
    )
