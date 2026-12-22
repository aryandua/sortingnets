import json
import tempfile
import unittest
from pathlib import Path

from complete_candidate_insertions import enumerate_source
from compare_q_guided_radius3 import (
    action_pools,
    combination_count,
    intersection_count,
    triple_count,
)
from compare_q_guided_policies import compare_policies, intersect_pools
from merge_candidate_corpora import mask_values
from subtract_candidate_corpora import mirror_network, network_key
from summarize_exact_queue import summarize
from verifier import (
    bit_parallel_prefix_states,
    load_networks,
    score_bit_parallel,
    score_bit_parallel_from_state,
    verify_scalar,
    verify_vectorized_inputs,
)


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
        vectorized = verify_vectorized_inputs(4, OPTIMAL_N4)
        self.assertTrue(bit_parallel["valid"])
        self.assertTrue(scalar["valid"])
        self.assertEqual(scalar, vectorized)
        self.assertEqual(0, bit_parallel["failing_input_count"])

    def test_deleted_comparator_fails_identically(self):
        candidate = OPTIMAL_N4[:-1]
        bit_parallel = score_bit_parallel(4, candidate)
        scalar = verify_scalar(4, candidate)
        vectorized = verify_vectorized_inputs(4, candidate)
        self.assertFalse(bit_parallel["valid"])
        self.assertEqual(scalar, vectorized)
        self.assertEqual(
            scalar["failing_input_count"], bit_parallel["failing_input_count"]
        )
        self.assertGreater(bit_parallel["inversion_events"], 0)

    def test_prefix_state_replacement_matches_full_score(self):
        candidate = OPTIMAL_N4[:-1]
        states = bit_parallel_prefix_states(4, candidate)
        replacement = (0, 3)
        position = 2
        mutated = list(candidate)
        mutated[position] = replacement
        full = score_bit_parallel(4, mutated)
        incremental = score_bit_parallel_from_state(
            4,
            states[position],
            [replacement, *candidate[position + 1 :]],
        )
        self.assertEqual(full, incremental)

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

    def test_q_radius_three_pool_overlap(self):
        left = {
            1: {1, 2},
            2: {3, 4},
            3: {5, 6},
            4: {7},
        }
        right = {
            1: {2, 8},
            2: {3, 9},
            3: {5, 10},
            5: {11},
        }
        self.assertEqual(20, triple_count(left))
        self.assertEqual(20, triple_count(right))
        self.assertEqual(1, intersection_count(left, right))
        self.assertEqual(8, combination_count(left, 4))
        self.assertEqual(0, intersection_count(left, right, radius=4))
        self.assertEqual(0, combination_count(left, 5))
        self.assertEqual(
            {1: {2}, 2: {3}, 3: {5}},
            intersect_pools([left, right]),
        )
        with self.assertRaises(ValueError):
            combination_count(left, 0)
        self.assertEqual(
            {4: {2, 3}},
            action_pools(
                {
                    "q_action_pools": [
                        {
                            "position": 4,
                            "original_action": 1,
                            "action_ids": [1, 2, 3],
                        }
                    ]
                }
            ),
        )

    def test_multi_policy_union_uses_inclusion_exclusion(self):
        def template(candidate_sha256, pools):
            return [
                {
                    "candidate_sha256": candidate_sha256,
                    "q_action_pools": [
                        {
                            "position": position,
                            "original_action": 99,
                            "action_ids": sorted(actions),
                        }
                        for position, actions in pools.items()
                    ],
                }
            ]

        left = {
            1: {1, 2},
            2: {3, 4},
            3: {5, 6},
            4: {7},
        }
        right = {
            1: {2, 8},
            2: {3, 9},
            3: {5, 10},
            5: {11},
        }
        with tempfile.TemporaryDirectory() as directory:
            paths = [
                Path(directory) / "left.json",
                Path(directory) / "right.json",
                Path(directory) / "duplicate_left.json",
            ]
            paths[0].write_text(json.dumps(template("candidate", left)))
            paths[1].write_text(json.dumps(template("candidate", right)))
            paths[2].write_text(json.dumps(template("candidate", left)))
            report = compare_policies(paths, radius=3)
        self.assertEqual(39, report["union_combinations"])
        self.assertEqual(
            1, report["intersection_combinations"]["0&1&2"]
        )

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
