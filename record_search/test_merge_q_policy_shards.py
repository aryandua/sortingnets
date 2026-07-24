#!/usr/bin/env python3
"""Tests for deterministic Q-policy shard consolidation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from merge_q_policy_shards import main


class MergeQPolicyShardsTest(unittest.TestCase):
    def test_merge_deduplicates_masks_and_selects_best_near(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            success_files = [root / "s0.json", root / "s1.json"]
            near_files = [root / "n0.json", root / "n1.json"]
            frontier_files = [root / "f0.json", root / "f1.json"]
            action_a = [[0, 1], [1, 2]]
            action_b = [[0, 2], [0, 1]]
            success_files[0].write_text(
                json.dumps([{"length": 2, "actions": action_a}])
            )
            success_files[1].write_text(
                json.dumps(
                    [
                        {"length": 2, "actions": action_a},
                        {"length": 2, "actions": action_b},
                    ]
                )
            )
            near_files[0].write_text(
                json.dumps(
                    {
                        "failing_inputs": [1, 2, 3],
                        "inversion_events": 3,
                        "actions": action_a,
                    }
                )
            )
            near_files[1].write_text(
                json.dumps(
                    {
                        "failing_inputs": [1, 2],
                        "inversion_events": 2,
                        "actions": action_b,
                    }
                )
            )
            frontier_files[0].write_text(
                json.dumps(
                    [
                        {
                            "candidate_sha256": "a",
                            "failure_mask_sha256": "same-mask",
                            "failing_input_count": 4,
                            "inversion_events": 4,
                            "actions": action_a,
                        }
                    ]
                )
            )
            frontier_files[1].write_text(
                json.dumps(
                    [
                        {
                            "candidate_sha256": "b",
                            "failure_mask_sha256": "same-mask",
                            "failing_input_count": 2,
                            "inversion_events": 2,
                            "actions": action_b,
                        }
                    ]
                )
            )
            output = root / "successes.json"
            near_output = root / "near.json"
            frontier_output = root / "frontier.json"
            arguments = [
                "merge_q_policy_shards.py",
                str(output),
                str(near_output),
                str(frontier_output),
                "--success-files",
                *(str(path) for path in success_files),
                "--near-files",
                *(str(path) for path in near_files),
                "--frontier-files",
                *(str(path) for path in frontier_files),
            ]
            with patch.object(sys, "argv", arguments):
                self.assertEqual(main(), 0)

            self.assertEqual(len(json.loads(output.read_text())), 2)
            self.assertEqual(
                json.loads(near_output.read_text())["actions"],
                action_b,
            )
            frontier = json.loads(frontier_output.read_text())
            self.assertEqual(len(frontier), 1)
            self.assertEqual(frontier[0]["candidate_sha256"], "b")


if __name__ == "__main__":
    unittest.main()
