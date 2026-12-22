#!/usr/bin/env python3
"""Tests for widening Q-guided repair templates."""

from __future__ import annotations

import unittest

from widen_q_guided_templates import widen_templates


class WidenQGuidedTemplatesTest(unittest.TestCase):
    def test_preserves_positions_and_adds_ranked_choices(self) -> None:
        source = {
            "n": 4,
            "length": 5,
            "actions": [[0, 1]] * 5,
            "mutable_positions": [1, 4],
            "ranked_q_positions": [4, 3, 1, 2, 0],
        }
        widened = widen_templates([source], 4)

        self.assertEqual(
            widened[0]["mutable_positions"], [1, 2, 3, 4]
        )
        self.assertEqual(
            widened[0]["widened_from_position_count"], 2
        )
        self.assertEqual(source["mutable_positions"], [1, 4])

    def test_rejects_narrowing(self) -> None:
        source = {
            "length": 3,
            "actions": [[0, 1]] * 3,
            "mutable_positions": [0, 1],
            "ranked_q_positions": [0, 1, 2],
        }
        with self.assertRaisesRegex(ValueError, "narrow"):
            widen_templates([source], 1)

    def test_rejects_insufficient_ranking(self) -> None:
        source = {
            "length": 3,
            "actions": [[0, 1]] * 3,
            "mutable_positions": [0],
            "ranked_q_positions": [0, 1],
        }
        with self.assertRaisesRegex(ValueError, "only 2"):
            widen_templates([source], 3)

    def test_compact_mode_drops_action_pool_details(self) -> None:
        source = {
            "length": 3,
            "actions": [[0, 1]] * 3,
            "mutable_positions": [0],
            "ranked_q_positions": [0, 1, 2],
            "pool_file": "template0.pool",
            "q_action_pools": [{"position": 0}],
        }
        widened = widen_templates([source], 2, compact=True)

        self.assertNotIn("pool_file", widened[0])
        self.assertNotIn("q_action_pools", widened[0])
        self.assertTrue(widened[0]["widened_compact"])


if __name__ == "__main__":
    unittest.main()
