#!/usr/bin/env python3

import unittest

from fixed_network_sat import flatten_network, verify_fixed_network


class FixedNetworkSatTest(unittest.TestCase):
    network4 = [
        (0, 2),
        (1, 3),
        (0, 1),
        (2, 3),
        (1, 2),
    ]

    def test_proves_known_four_input_sorter(self) -> None:
        result = verify_fixed_network(4, self.network4)
        self.assertTrue(result["valid"])
        self.assertIsNone(result["counterexample"])

    def test_extracts_checked_counterexample(self) -> None:
        result = verify_fixed_network(4, self.network4[:-1])
        self.assertFalse(result["valid"])
        self.assertIsInstance(result["counterexample"], int)
        self.assertIsInstance(result["counterexample_output"], int)
        self.assertEqual(len(result["counterexamples"]), 1)

    def test_enumerates_all_counterexamples(self) -> None:
        result = verify_fixed_network(
            4, self.network4[:-1], counterexample_limit=16
        )
        self.assertFalse(result["valid"])
        self.assertTrue(result["counterexamples_exhausted"])
        self.assertGreater(len(result["counterexamples"]), 0)
        self.assertEqual(
            len(result["counterexamples"]),
            len(set(result["counterexamples"])),
        )

    def test_blocks_known_failure_before_harvesting(self) -> None:
        first = verify_fixed_network(4, self.network4[:-1])
        result = verify_fixed_network(
            4,
            self.network4[:-1],
            counterexample_limit=16,
            blocked_inputs=[first["counterexample"]],
        )
        self.assertFalse(result["valid"])
        self.assertEqual(result["preblocked_input_count"], 1)
        self.assertNotIn(
            first["counterexample"], result["counterexamples"]
        )

    def test_flattens_and_validates_layers(self) -> None:
        value = {
            "n": 4,
            "size": 5,
            "depth": 3,
            "layers": [
                [[0, 2], [1, 3]],
                [[0, 1], [2, 3]],
                [[1, 2]],
            ],
        }
        self.assertEqual(flatten_network(value, 4), self.network4)

    def test_rejects_overlapping_layer(self) -> None:
        with self.assertRaisesRegex(ValueError, "more than once"):
            flatten_network(
                {
                    "size": 2,
                    "depth": 1,
                    "layers": [[[0, 1], [1, 2]]],
                },
                3,
            )


if __name__ == "__main__":
    unittest.main()
