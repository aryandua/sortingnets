import csv
import importlib.util
import pathlib
import unittest

from . import run


class SweepTests(unittest.TestCase):
    def test_disjoint_gates_commute_around_a_bypass(self):
        gates = [(0, 1), (0, 2), (3, 4), (1, 3)]
        trial = dict(run.edits(gates))[(0, 3)]
        self.assertEqual(trial, [(3, 4), (0, 3), (0, 2)])

    def test_indirect_dependency_blocks_bypass(self):
        trials = dict(run.edits([(0, 1), (0, 2), (1, 2)]))
        self.assertNotIn((0, 2), trials)

    @unittest.skipUnless(importlib.util.find_spec("pysat"), "requires python-sat")
    def test_bypass_can_succeed_when_deletion_cannot(self):
        # Independently compare the scanner to all 16 binary cases.
        gates = [(0, 1), (1, 2), (1, 3), (0, 1), (2, 3), (1, 2)]
        bits = [sum(((k >> i) & 1) << k for k in range(16)) for i in range(4)]
        valid = [tag for tag, trial in run.edits(gates) if not run.rejects(trial, bits)]
        self.assertEqual(valid, [(0, 1)])
        self.assertEqual(run.scan(run.record(4, gates))[-2:], [1, "0-1"])

    def test_archived_widths_and_baselines(self):
        with pathlib.Path(__file__).with_name("results.csv").open() as file:
            rows = {int(r["n"]): r for r in csv.DictReader(file)}
        self.assertEqual(list(rows), list(range(32, 65)))
        self.assertEqual(int(rows[43]["size"]), 303)
        self.assertEqual(int(rows[58]["size"]), 463)
        for row in rows.values():
            self.assertEqual(row["size"], row["deletions"])
            self.assertGreater(int(row["bypasses"]), 0)
            self.assertEqual(int(row["accepted"]), len(row["sites"].split()))


if __name__ == "__main__":
    unittest.main()
