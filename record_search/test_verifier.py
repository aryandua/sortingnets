import json
import tempfile
import unittest
from pathlib import Path

from complete_candidate_insertions import enumerate_source
from merge_candidate_corpora import mask_values
from subtract_candidate_corpora import mirror_network, network_key
from summarize_exact_queue import summarize
from verifier import load_networks, score_bit_parallel, verify_scalar


OPTIMAL_N4 = [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)]


class VerifierTests(unittest.TestCase):
    def test_mirror_canonical_network_key(self):
        network = ((0, 1), (2, 4), (1, 3))
        mirrored = ((3, 4), (0, 2), (1, 3))
        self.assertEqual(mirror_network(5, network), mirrored)
        self.assertEqual(
            network_key(5, network, True),
            network_key(5, mirrored, True),
        )
        self.assertNotEqual(
            network_key(5, network, False),
            network_key(5, mirrored, False),
        )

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

    def test_exact_queue_summary_rechecks_gpu_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "templates.json"
            source.write_text(json.dumps([{"actions": OPTIMAL_N4}]))
            template = root / "run" / "template0"
            template.mkdir(parents=True)
            template.joinpath("status.json").write_text(
                json.dumps(
                    {
                        "phase": "stopped",
                        "generation": 1,
                        "candidates_evaluated": 17,
                        "elapsed_seconds": 2.5,
                        "gpu_kernel_seconds": 1.25,
                    }
                )
            )
            template.joinpath("best_candidate.json").write_text(
                json.dumps(
                    {
                        "actions": OPTIMAL_N4,
                        "failing_input_count": 0,
                        "inversion_events": 0,
                    }
                )
            )
            summary, bests = summarize(root / "run", source, 4, 5, 1)
            self.assertTrue(summary["all_complete"])
            self.assertEqual([0], summary["verified_record_indices"])
            self.assertEqual(17, summary["total_candidates_evaluated"])
            self.assertTrue(bests[0]["valid"])


if __name__ == "__main__":
    unittest.main()
