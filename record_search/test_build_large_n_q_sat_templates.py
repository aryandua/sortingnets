#!/usr/bin/env python3

import unittest

from build_large_n_q_sat_templates import comparator_table


class BuildLargeNQSatTemplatesTest(unittest.TestCase):
    def test_comparator_table_is_complete(self) -> None:
        comparators, identifiers = comparator_table(8)
        self.assertEqual(len(comparators), 28)
        self.assertEqual(int(identifiers[(0, 7)]), 6)


if __name__ == "__main__":
    unittest.main()
