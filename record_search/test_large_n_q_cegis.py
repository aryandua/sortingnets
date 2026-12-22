#!/usr/bin/env python3

import unittest

import numpy as np
import torch

from large_n_q_cegis import (
    FactorizedMutationQ,
    TransitionReplay,
    comparator_table,
    historical_anchor_sample,
    propose_mutations,
    known_failing_inputs,
    reward_values,
    score_features,
)


class LargeNQCegisTest(unittest.TestCase):
    def test_historical_anchor_sample_is_stable_and_exclusive(self) -> None:
        master = set(range(100))
        base = set(range(10))
        recent = list(range(90, 100))
        first = historical_anchor_sample(master, base, recent, 20, 7)
        second = historical_anchor_sample(master, base, recent, 20, 7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertFalse(first & base)
        self.assertFalse(first & set(recent))

    def test_score_features_decodes_bad_channels(self) -> None:
        scores = np.asarray([[2, 3, (1 << 1) | (1 << 4)]], dtype=np.int64)
        features = score_features(scores, n=6, input_count=32)
        self.assertEqual(features.shape, (1, 7))
        self.assertEqual(features[0, :5].tolist(), [0, 1, 0, 0, 1])

    def test_factorized_q_shapes(self) -> None:
        comparators, _ = comparator_table(6)
        model = FactorizedMutationQ(6, 7, comparators)
        candidates = torch.zeros((3, 7), dtype=torch.long)
        features = torch.zeros((3, 7), dtype=torch.float32)
        positions, actions = model.greedy_actions(candidates, features)
        values = model.action_values(
            candidates, features, positions, actions
        )
        self.assertEqual(positions.shape, (3,))
        self.assertEqual(actions.shape, (3,))
        self.assertEqual(values.shape, (3,))

    def test_proposals_replace_the_selected_action(self) -> None:
        comparators, _ = comparator_table(6)
        model = FactorizedMutationQ(6, 7, comparators)
        parents = np.zeros((4, 7), dtype=np.uint16)
        features = np.zeros((4, 7), dtype=np.float32)
        children, parent_indices, positions, actions = propose_mutations(
            model,
            parents,
            features,
            offspring_count=16,
            action_count=len(comparators),
            epsilon=0.5,
            temperature=1.0,
            exploration_top_k=4,
            rng=np.random.default_rng(7),
            device=torch.device("cpu"),
        )
        self.assertEqual(children.shape, (16, 7))
        rows = np.arange(16)
        self.assertTrue(np.all(children[rows, positions] == actions))
        self.assertTrue(
            np.all(
                children[rows, positions]
                != parents[parent_indices, positions]
            )
        )

    def test_rewards_improvements(self) -> None:
        parent = np.asarray([[10, 20, 1], [2, 2, 1]], dtype=np.int64)
        child = np.asarray([[5, 10, 1], [3, 3, 1]], dtype=np.int64)
        rewards = reward_values(parent, child)
        self.assertGreater(rewards[0], 0)
        self.assertLess(rewards[1], 0)

    def test_known_failures_match_small_network(self) -> None:
        comparators, identifiers = comparator_table(4)
        network = [
            (0, 2),
            (1, 3),
            (0, 1),
            (2, 3),
        ]
        candidate = np.asarray(
            [identifiers[action] for action in network],
            dtype=np.uint16,
        )
        failures = known_failing_inputs(
            4, candidate, comparators, list(range(16))
        )
        self.assertGreater(len(failures), 0)

    def test_replay_round_trip(self) -> None:
        replay = TransitionReplay(4, 3, 2)
        states = np.arange(18, dtype=np.uint16).reshape(6, 3)
        features = np.arange(12, dtype=np.float32).reshape(6, 2)
        replay.add_batch(
            states,
            features,
            np.arange(6, dtype=np.uint16),
            np.arange(6, dtype=np.uint16),
            np.arange(6, dtype=np.float32),
            states + 1,
            features + 1,
        )
        self.assertEqual(replay.size, 4)
        sample = replay.sample(3, np.random.default_rng(3))
        self.assertEqual(sample[0].shape, (3, 3))
        self.assertEqual(sample[-1].shape, (3, 2))


if __name__ == "__main__":
    unittest.main()
