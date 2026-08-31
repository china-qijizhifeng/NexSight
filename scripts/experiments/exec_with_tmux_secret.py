#!/usr/bin/env python3
"""Exec a command with one secret copied from a live tmux pane environment.

The secret value is kept in memory only. It is never printed or written by
this helper.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-session", required=True)
    parser.add_argument("--source-var", default="LLM_API_KEY")
    parser.add_argument("--target-var", default="LLM_API_KEY")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser.parse_args()


def pane_environment(session: str) -> dict[str, str]:
    result = subprocess.run(
        ["tmux", "display-message", "-p", "-t", session, "#{pane_pid}"],
        check=True,
        capture_output=True,
        text=True,
    )
    pane_pid = result.stdout.strip()
    raw = (Path("/proc") / pane_pid / "environ").read_bytes()
    environment: dict[str, str] = {}
    for item in raw.split(b"\0"):
        key, separator, value = item.partition(b"=")
        if separator:
            environment[key.decode()] = value.decode()
    return environment


def main() -> None:
    args = parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("No command provided")

    source_environment = pane_environment(args.source_session)
    secret = source_environment.get(args.source_var)
    if not secret:
        raise SystemExit(
            f"Secret variable {args.source_var!r} is absent from the source pane"
        )

    child_environment = os.environ.copy()
    child_environment[args.target_var] = secret
    os.execvpe(command[0], command, child_environment)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"tmux secret injection failed: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None
