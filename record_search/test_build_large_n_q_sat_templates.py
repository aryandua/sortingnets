#!/usr/bin/env python3

import json
import tempfile
import unittest
from pathlib import Path

from build_large_n_q_sat_templates import (
    comparator_table,
    load_archived_candidate,
)
from large_n_q_cegis import network_sha256


class BuildLargeNQSatTemplatesTest(unittest.TestCase):
    def test_comparator_table_is_complete(self) -> None:
        comparators, identifiers = comparator_table(8)
        self.assertEqual(len(comparators), 28)
        self.assertEqual(int(identifiers[(0, 7)]), 6)

    def test_loads_best_matching_archived_candidate(self) -> None:
        comparators, identifiers = comparator_table(4)
        first = comparators[[0, 1, 2]].tolist()
        second = comparators[[3, 4, 5]].tolist()
        entries = [
            {
                "generation": 10,
                "n": 4,
                "length": 3,
                "failing_counterexamples": 5,
                "inversion_events": 7,
                "network_sha256": network_sha256(first),
                "actions": first,
            },
            {
                "generation": 20,
                "n": 4,
                "length": 3,
                "failing_counterexamples": 2,
                "inversion_events": 3,
                "network_sha256": network_sha256(second),
                "actions": second,
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "archive.jsonl"
            path.write_text(
                "\n".join(json.dumps(entry) for entry in entries) + "\n"
            )
            candidate, selected = load_archived_candidate(
                path, None, 4, 3, identifiers
            )
        self.assertEqual(selected["generation"], 20)
        self.assertEqual(candidate.tolist(), [3, 4, 5])


if __name__ == "__main__":
    unittest.main()
