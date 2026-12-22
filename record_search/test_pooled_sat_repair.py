#!/usr/bin/env python3

import unittest

from pooled_sat_repair import PooledSatRepairProblem
from verifier import verify_scalar


class PooledSatRepairProblemTest(unittest.TestCase):
    sorter4 = [
        (0, 2),
        (1, 3),
        (0, 1),
        (2, 3),
        (1, 2),
    ]

    def test_repairs_one_pooled_position(self) -> None:
        original = self.sorter4[:-1] + [(0, 1)]
        failures = verify_scalar(4, original)["failing_inputs"]
        problem = PooledSatRepairProblem(
            4,
            original,
            {4: [(0, 1), (1, 2)]},
            max_changes=1,
            solver_name="cadical195",
        )
        try:
            for value in failures:
                problem.add_input(value)
            status, candidate = problem.solve()
            self.assertEqual(status, "sat")
            self.assertIsNotNone(candidate)
            self.assertTrue(verify_scalar(4, candidate)["valid"])
        finally:
            problem.close()


if __name__ == "__main__":
    unittest.main()
