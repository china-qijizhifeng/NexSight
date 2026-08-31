"""Test bootstrap for running NexSight from a source checkout."""

from __future__ import annotations

import sys
from pathlib import Path

NEXSIGHT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = NEXSIGHT_ROOT.parent

for path in (NEXSIGHT_ROOT, REPOSITORY_ROOT):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

