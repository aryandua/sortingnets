"""Checks for terminal extraction, released lists, and the CPU search."""

import itertools
import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from . import records, reproduce


def apply(gates, bits):
    state = list(bits)
    for a, b in gates:
        state[a], state[b] = sorted((state[a], state[b]))
    return state


class RecordsTest(unittest.TestCase):
    def test_terminal_extraction_respects_dependencies(self):
        net = [(1, 2), (2, 4), (0, 1), (3, 4), (1, 2)]
        first, tail = records.split(net, 3)
        self.assertEqual(tail, [(0, 1), (1, 2)])
        for bits in itertools.product((0, 1), repeat=5):
            self.assertEqual(apply(net, bits), apply(first + tail, bits))

    def test_shapes_match_explicit_enumeration(self):
        oracle = {
            a
            for a in itertools.product(range(17), repeat=3)
            if a[0] >= a[1] >= a[2] and sum(a) < 18
        }
        self.assertEqual(sorted(oracle), sorted(records.small_shapes(3, 18)))

    def test_released_lists(self):
        for n in records.WIDTHS:
            item = json.loads((records.HERE / "networks" / f"{n}.json").read_text())
            self.assertEqual(item, json.loads(json.dumps(records.build(n))))

    def test_rejects_damaged_replacement_even_if_build_matches(self):
        k, left, right = records.ends(256)
        patch = mock.patch.object(records, "ends", return_value=(k, left, right[:-1]))
        with patch, self.assertRaisesRegex(ValueError, "terminal rewrite fails"):
            records.verify(records.build(256))

    def test_search_and_pruning(self):
        with tempfile.TemporaryDirectory() as directory:
            exe = pathlib.Path(directory) / "search"
            subprocess.run(
                ["c++", "-O2", "-std=c++17", records.HERE / "search.cpp", "-o", exe],
                check=True,
            )
            # Repeated gates and all four binary words, including an inversion.
            got = reproduce.search(exe, 2, 1, 2, 100, False, [(0, 1)] * 2, [0, 1, 2, 3])
            self.assertEqual(got, [(0, 1)])
            bad = subprocess.run(
                [exe],
                check=False,
                input="3 3 1 0 0 1 1 0 1 3",
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("seed fails", bad.stderr)


if __name__ == "__main__":
    unittest.main()
