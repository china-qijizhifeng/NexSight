"""Guard the published question/GT version and its convenient reference view."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "benchmarks" / "annotations" / "core310"
EXPECTED_SHA256 = "51c128a9e6ad4a923568190d6a054cd93ce3ca7d3d9d2285f0922f1a3b7f167e"


def test_core310_canonical_input_preserves_the_frozen_version() -> None:
    raw = (ROOT / "eval.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    manifest = json.loads((ROOT / "manifest.json").read_text())
    ids = {row["question_id"] for row in rows}

    assert hashlib.sha256(raw).hexdigest() == EXPECTED_SHA256
    assert manifest["files"]["eval.jsonl"]["sha256"] == EXPECTED_SHA256
    assert len(rows) == len(ids) == manifest["active_count"] == 310
    assert len({row["video"] for row in rows}) == manifest["video_count"] == 108
    assert ids.isdisjoint(manifest["excluded_question_ids"])
    assert all(row["question"] and row["answer_spec"] for row in rows)
    # Three ordered references are lists; publishing must not stringify them.
    assert sum(isinstance(row["answer"], list) for row in rows) == 3


def test_core310_reference_view_has_exact_queries_and_answers() -> None:
    rows = [json.loads(line) for line in (ROOT / "eval.jsonl").read_text().splitlines()]
    raw_view = (ROOT / "qa.jsonl").read_bytes()
    view = [json.loads(line) for line in raw_view.splitlines()]
    manifest = json.loads((ROOT / "manifest.json").read_text())
    fields = manifest["files"]["qa.jsonl"]["fields"]

    assert view == [{key: row[key] for key in fields} for row in rows]
    assert hashlib.sha256(raw_view).hexdigest() == manifest["files"]["qa.jsonl"]["sha256"]
