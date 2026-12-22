import json
import unittest

from . import replay


class ReplayTests(unittest.TestCase):
    def test_exact_certificate(self):
        item = json.loads(replay.CIRCUIT.read_text())
        self.assertEqual(replay.build(), item)
        self.assertEqual((item["N"], item["L"], item["D"]), (43, 302, 19))
        self.assertEqual(replay.verify(item), 7581 * 51)

    def test_pruning_only_ties_the_size_bound(self):
        seed = json.loads(replay.SOURCE.read_text())
        gates = replay.prune(seed["nw"])
        self.assertEqual(len(gates), 303)
        replay.verify({"N": 43, "L": 303, "D": replay.depth(43, gates), "nw": gates})

    def test_rediscovery(self):
        source = json.loads(replay.SOURCE.read_text())
        patch = replay.discover(replay.prune(source["nw"]))
        self.assertEqual(patch, replay.REPLACEMENTS)

    def test_missing_comparator(self):
        item = replay.build()
        item["nw"].pop()
        item["L"] -= 1
        item["D"] = replay.depth(43, item["nw"])
        with self.assertRaisesRegex(ValueError, "unsorted"):
            replay.verify(item)

    def test_rejects_unrecognized_prefix(self):
        item = replay.build()
        item["nw"][0] = [0, 2]
        item["D"] = replay.depth(43, item["nw"])
        with self.assertRaisesRegex(ValueError, "outer prefix"):
            replay.verify(item)


if __name__ == "__main__":
    unittest.main()
