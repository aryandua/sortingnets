import json
import tempfile
import unittest
from pathlib import Path

from complete_candidate_insertions import enumerate_source
from merge_candidate_corpora import mask_values
from verifier import load_networks, score_bit_parallel, verify_scalar


OPTIMAL_N4 = [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)]


class VerifierTests(unittest.TestCase):
    def test_known_n4_network(self):
        bit_parallel = score_bit_parallel(4, OPTIMAL_N4)
        scalar = verify_scalar(4, OPTIMAL_N4)
        self.assertTrue(bit_parallel["valid"])
        self.assertTrue(scalar["valid"])
        self.assertEqual(0, bit_parallel["failing_input_count"])

    def test_deleted_comparator_fails_identically(self):
        candidate = OPTIMAL_N4[:-1]
        bit_parallel = score_bit_parallel(4, candidate)
        scalar = verify_scalar(4, candidate)
        self.assertFalse(bit_parallel["valid"])
        self.assertEqual(
            scalar["failing_input_count"], bit_parallel["failing_input_count"]
        )
        self.assertGreater(bit_parallel["inversion_events"], 0)

    def test_candidate_json_object(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.json"
            path.write_text(json.dumps({"n": 4, "actions": OPTIMAL_N4}))
            self.assertEqual([OPTIMAL_N4], load_networks(path, 4))

    def test_one_insertion_recovers_known_network(self):
        source = tuple(OPTIMAL_N4[:-1])
        _, completions = enumerate_source((0, 4, source))
        recovered = {
            tuple(tuple(comparator) for comparator in item["actions"])
            for item in completions
        }
        self.assertIn(tuple(OPTIMAL_N4), recovered)

    def test_failure_mask_values(self):
        self.assertEqual([1, 4, 7], mask_values((1 << 1) | (1 << 4) | (1 << 7)))


if __name__ == "__main__":
    unittest.main()
