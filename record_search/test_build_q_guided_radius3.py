#!/usr/bin/env python3
"""Focused tests for heterogeneous Q-guided exact-repair pools."""

from __future__ import annotations

import unittest

import numpy as np

from build_q_guided_radius3 import effective_action_pool
from q_policy_search import comparator_table


class QGuidedPoolTest(unittest.TestCase):
    def test_pool_reserves_each_policy_favorite(self) -> None:
        state = np.arange(8, dtype=np.uint16)
        comparators = comparator_table(3)
        combined = np.asarray([100.0, 90.0, 80.0])
        members = np.asarray(
            [
                [100.0, 90.0, 200.0],
                [100.0, 300.0, 80.0],
            ]
        )
        pool = effective_action_pool(
            state,
            combined,
            comparators,
            original_action=0,
            count=2,
            member_values=members,
            actions_per_policy=1,
        )
        self.assertEqual(pool, [2, 1])

    def test_zero_policy_reservation_uses_combined_order(self) -> None:
        state = np.arange(8, dtype=np.uint16)
        pool = effective_action_pool(
            state,
            np.asarray([100.0, 90.0, 80.0]),
            comparator_table(3),
            original_action=0,
            count=2,
        )
        self.assertEqual(pool, [1, 2])


if __name__ == "__main__":
    unittest.main()
