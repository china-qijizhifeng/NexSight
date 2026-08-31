from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "extract_storyboards.py"
SPEC = importlib.util.spec_from_file_location("extract_storyboards", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
sampling_timestamps = MODULE.sampling_timestamps


class StoryboardSamplingTest(unittest.TestCase):
    def test_uniform_midpoints_remain_compatible(self) -> None:
        timestamps = sampling_timestamps(720.0, 72, "uniform_midpoint", "", "1", 0.1)

        self.assertEqual(timestamps[0], 5.0)
        self.assertEqual(timestamps[-1], 715.0)

    def test_jittered_sampling_is_seeded_and_stratified(self) -> None:
        first = sampling_timestamps(720.0, 72, "stratified_jittered", "build-a", "1", 0.0)
        repeated = sampling_timestamps(
            720.0, 72, "stratified_jittered", "build-a", "1", 0.0
        )
        different = sampling_timestamps(
            720.0, 72, "stratified_jittered", "build-b", "1", 0.0
        )

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, different)
        for index, timestamp in enumerate(first):
            segment_start = index * 10.0
            self.assertGreaterEqual(timestamp, segment_start)
            self.assertLess(timestamp, segment_start + 10.0)

    def test_jittered_sampling_changes_by_video(self) -> None:
        first = sampling_timestamps(720.0, 72, "stratified_jittered", "build", "1", 0.0)
        second = sampling_timestamps(720.0, 72, "stratified_jittered", "build", "2", 0.0)

        self.assertNotEqual(first, second)

    def test_jittered_sampling_requires_seed(self) -> None:
        with self.assertRaisesRegex(ValueError, "sampling-seed"):
            sampling_timestamps(720.0, 72, "stratified_jittered", "", "1", 0.0)


if __name__ == "__main__":
    unittest.main()
