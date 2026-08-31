"""Stable paths for package resources and runtime output."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_ROOT = PROJECT_ROOT / "configs"
BENCHMARK_ROOT = PROJECT_ROOT / "benchmarks"


def runtime_root() -> Path:
    """Return the configurable root for generated NexSight artifacts."""

    configured = os.getenv("NEXSIGHT_RUNTIME_ROOT")
    return Path(configured).expanduser().resolve() if configured else PROJECT_ROOT / "artifacts"

