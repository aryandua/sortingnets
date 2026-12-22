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
            self.assertEqual(
                [item["candidate_sha256"] for item in frontier],
                ["b", "a"],
            )

    def test_merge_retains_a_genotype_portfolio_per_mask(self) -> None:
        from merge_q_policy_shards import merge_frontiers

        items = [
            {
                "candidate_sha256": label,
                "failure_mask_sha256": "same-mask",
                "failing_input_count": failures,
                "inversion_events": inversions,
                "actions": actions,
            }
            for label, failures, inversions, actions in (
                ("a", 2, 3, [[0, 1], [1, 2]]),
                ("b", 2, 2, [[0, 2], [1, 2]]),
                ("c", 2, 2, [[0, 1], [0, 2]]),
            )
        ]
        items.append(dict(items[1]))

        merged, masks = merge_frontiers(items, per_mask=2, limit=10)

        self.assertEqual(masks, 1)
        self.assertEqual(
            [item["candidate_sha256"] for item in merged],
            ["c", "b"],
        )

    def test_global_pruning_preserves_total_mask_count(self) -> None:
        from merge_q_policy_shards import merge_frontiers

        items = [
            {
                "candidate_sha256": str(index),
                "failure_mask_sha256": f"mask-{index}",
                "failing_input_count": index + 2,
                "inversion_events": index + 2,
                "actions": [[0, index + 1]],
            }
            for index in range(8)
        ]
        items.append(
            {
                "candidate_sha256": "late-best",
                "failure_mask_sha256": "late-best-mask",
                "failing_input_count": 1,
                "inversion_events": 1,
                "actions": [[0, 9]],
            }
        )
        merged, masks = merge_frontiers(items, per_mask=1, limit=2)

        self.assertEqual(masks, 9)
        self.assertEqual(
            [item["candidate_sha256"] for item in merged],
            ["late-best", "0"],
        )


if __name__ == "__main__":
    unittest.main()
