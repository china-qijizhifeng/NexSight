from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_quota_matrix.py"


class AuditQuotaMatrixTest(unittest.TestCase):
    def run_audit(self, duplicate_video: bool) -> tuple[subprocess.CompletedProcess[str], dict]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection = root / "selection.jsonl"
            annotations = root / "annotations.jsonl"
            quota = root / "quota.json"
            report = root / "report.json"

            selection.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "video_id": video_id,
                            "domain": "D",
                            "sub_category": "S",
                        }
                    )
                    for video_id in ("1", "2")
                )
                + "\n",
                encoding="utf-8",
            )
            records = [
                {
                    "annotation_id": "a1",
                    "video_id": "1",
                    "task_type": "event_order",
                    "answer": {"kind": "ordered_list", "value": ["A", "B", "C"]},
                    "evidence": [],
                },
                {
                    "annotation_id": "a2",
                    "video_id": "1" if duplicate_video else "2",
                    "task_type": "event_order",
                    "answer": {"kind": "ordered_list", "value": ["B", "C", "A"]},
                    "evidence": [],
                },
            ]
            annotations.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            quota.write_text(
                json.dumps(
                    {
                        "benchmark_id": "test",
                        "domains": ["D"],
                        "capabilities": ["event_order"],
                        "task_type_to_capability": {"event_order": "event_order"},
                        "quota": {"D": {"event_order": 2}},
                        "constraints": {
                            "expected_items": 2,
                            "expected_videos": 2,
                            "max_items_per_video": 1,
                            "distinct_capabilities_per_video": True,
                        },
                    }
                ),
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--selection",
                    str(selection),
                    "--annotations",
                    str(annotations),
                    "--quota",
                    str(quota),
                    "--report",
                    str(report),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            return result, json.loads(report.read_text(encoding="utf-8"))

    def test_accepts_exact_quota(self) -> None:
        result, report = self.run_audit(duplicate_video=False)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(report["valid"])

    def test_rejects_repeated_capability_on_one_video(self) -> None:
        result, report = self.run_audit(duplicate_video=True)

        self.assertEqual(result.returncode, 1)
        self.assertFalse(report["valid"])
        self.assertIn(
            "duplicate_video_capability",
            {issue["code"] for issue in report["issues"]},
        )


if __name__ == "__main__":
    unittest.main()
