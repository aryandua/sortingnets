#!/usr/bin/env python3

import unittest

from build_large_n_deletion_census import audit_deletion


class BuildLargeNDeletionCensusTest(unittest.TestCase):
    network4 = (
        (0, 2),
        (1, 3),
        (0, 1),
        (2, 3),
        (1, 2),
    )

    def test_deleted_candidate_has_exact_counterexample(self) -> None:
        result = audit_deletion(
            (4, self.network4, 4, "cadical195", 16)
        )
        self.assertFalse(result["valid"])
        self.assertGreater(result["sampled_failure_count"], 0)
        self.assertEqual(
            result["sampled_failure_count"],
            len(set(result["counterexamples"])),
        )


if __name__ == "__main__":
    unittest.main()
