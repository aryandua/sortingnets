"""Checks that do not require the search binary or SAT solver."""

import csv
import itertools
import json
import unittest

from learning import study


class StudyTest(unittest.TestCase):
    def test_record(self):
        record = json.loads(study.RECORD.read_text())
        study.verify(record)
        tail = [tuple(gate) for gate in record["nw"][205:]]
        self.assertEqual(study.assemble(453, tail), record["nw"])
        with self.assertRaisesRegex(ValueError, "Inversion"):
            study.assemble(453, tail[:-1])
        with self.assertRaisesRegex(ValueError, "group boundaries"):
            study.verify({**record, "sizes": [60, 60, 45, 40]})

    def test_source_cases(self):
        for start in study.CASES:
            data, prefix_size = study.prepare(start)
            _, widths, target, budget = study.CASES[start]
            fields = list(map(int, data.split()))
            self.assertEqual(fields[:6], [target, budget, *widths])
            self.assertEqual(len(fields), 6 + 2 * (sum(widths) + start - prefix_size))

    def test_paired_budgets(self):
        with (study.HERE / "trials.csv").open() as file:
            rows = list(csv.DictReader(file))
        for start in study.CASES:
            trials = [r for r in rows if int(r["start"]) == start]
            seeds = list(range(1, 5))
            modes = ["immediate", "uniform"]
            if start in (463, 464):
                seeds += [5, 6, 7, 8, 42, 177, 314, 1658]
                modes.append("delayed")
            self.assertCountEqual(
                [(int(r["seed"]), r["mode"]) for r in trials], list(itertools.product(seeds, modes))
            )
            for r in trials:
                self.assertEqual(int(r["attempts"]), 400_000)
                self.assertEqual(int(r["size_hit"]) > 0, int(r["size"]) < start)
                self.assertEqual(int(r["depth_hit"]) > 0, int(r["best_score"]) < 512)


if __name__ == "__main__":
    unittest.main()
