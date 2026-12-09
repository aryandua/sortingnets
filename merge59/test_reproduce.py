"""Check the four-way merge construction and reject damaged circuits."""

import json
import unittest

from merge58.reproduce import check_product

from . import reproduce


class MergeTests(unittest.TestCase):
    def test_projection(self):
        # Two free bits have three reachable words after sorting.
        self.assertEqual(reproduce.projection([1, 1], [(0, 1)], 2), [0, 2, 3])
        self.assertEqual(reproduce.projection([1, 1], [(0, 1)], 1), [0, 1])

    def test_interleave(self):
        for wire_count in (14, 15):
            with self.subTest(n=wire_count):
                a = json.loads((reproduce.HERE / "data/15.json").read_text())
                b = json.loads((reproduce.HERE / f"data/{wire_count}.json").read_text())
                widths = (wire_count - 9, 8, 8, 8)
                net = reproduce.interleave(widths, a, b)
                self.assertEqual(len(net), 39 + len(b) + 27)
                check_product(widths, net)

    def test_certificate(self):
        reproduce.verify(json.loads(reproduce.PATH.read_text()))

    def test_missing_merge_gate(self):
        record = json.loads(reproduce.PATH.read_text())
        with self.assertRaisesRegex(ValueError, "Inversion"):
            check_product(reproduce.WIDTHS, record["nw"][sum(reproduce.SIZES) : -1])
