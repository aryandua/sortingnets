#!/usr/bin/env python3
"""Focused tests for the set-valued Q-network encoders."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from q_policy_search import (
    SetQNetwork,
    evaluate_policy,
    verified_parent_networks,
)
from q_suffix_dqn import choose_epsilon_greedy_action


class SetQNetworkTest(unittest.TestCase):
    def _states(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor([0, 1, 3, 7, 2, 6, 14], dtype=torch.long),
            torch.tensor([0, 4], dtype=torch.long),
        )

    def test_pooling_modes_have_expected_shape(self) -> None:
        tokens, offsets = self._states()
        for pooling in SetQNetwork.supported_pooling:
            with self.subTest(pooling=pooling):
                model = SetQNetwork(
                    4,
                    16,
                    [24],
                    ["cardinality", "inversion"],
                    pooling,
                )
                self.assertEqual(
                    tuple(model(tokens, offsets).shape),
                    (2, 6),
                )

    def test_attention_pooling_is_permutation_invariant(self) -> None:
        model = SetQNetwork(4, 16, [24], pooling="attention")
        model.eval()
        first_tokens = torch.tensor(
            [0, 1, 3, 7, 2, 6, 14], dtype=torch.long
        )
        permuted_tokens = torch.tensor(
            [7, 1, 0, 3, 14, 2, 6], dtype=torch.long
        )
        offsets = torch.tensor([0, 4], dtype=torch.long)
        torch.testing.assert_close(
            model(first_tokens, offsets),
            model(permuted_tokens, offsets),
        )

    def test_attention_embedding_gradient_stays_sparse(self) -> None:
        model = SetQNetwork(4, 16, [24], pooling="attention")
        tokens, offsets = self._states()
        model(tokens, offsets).sum().backward()
        self.assertIsNotNone(model.embedding.weight.grad)
        assert model.embedding.weight.grad is not None
        self.assertTrue(model.embedding.weight.grad.is_sparse)

    def test_top_k_epsilon_exploration_stays_policy_guided(self) -> None:
        values = np.asarray([0.0, 10.0, 5.0, 3.0])
        mask = np.asarray([True, True, True, True])
        greedy = choose_epsilon_greedy_action(
            values,
            mask,
            epsilon=0.0,
            exploration_top_k=2,
            rng=np.random.default_rng(7),
        )
        self.assertEqual(greedy, 1)
        explored = {
            choose_epsilon_greedy_action(
                values,
                mask,
                epsilon=1.0,
                exploration_top_k=2,
                rng=np.random.default_rng(seed),
            )
            for seed in range(20)
        }
        self.assertEqual(explored, {1, 2})

    def test_policy_validation_metrics_cover_held_out_indices(self) -> None:
        model = SetQNetwork(4, 16, [24], pooling="attention")
        states = np.asarray([0, 1, 3, 7, 2, 6, 14], dtype=np.uint16)
        offsets = np.asarray([0, 4, 7], dtype=np.uint64)
        actions = np.asarray([0, 1], dtype=np.uint16)
        returns = np.asarray([1.0, 0.5], dtype=np.float32)
        policy_targets = np.zeros((2, 6), dtype=np.uint8)
        policy_targets[0, [0, 2]] = 1
        policy_targets[1, [1, 3]] = 1
        metrics = evaluate_policy(
            model,
            states,
            offsets,
            actions,
            returns,
            policy_targets,
            np.asarray([0, 1]),
            batch_size=1,
            policy_weight=1.0,
            device=torch.device("cpu"),
        )
        self.assertGreater(metrics["loss"], 0)
        self.assertGreaterEqual(metrics["demonstration_accuracy"], 0)
        self.assertLessEqual(metrics["demonstration_accuracy"], 1)
        self.assertGreaterEqual(metrics["acceptable_action_accuracy"], 0)
        self.assertLessEqual(metrics["acceptable_action_accuracy"], 1)

    def test_trusted_parents_skip_repeated_exact_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parents.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "n": 4,
                            "length": 1,
                            "valid": True,
                            "actions": [[0, 1]],
                        }
                    ]
                )
            )
            with patch(
                "q_policy_search.score_bit_parallel",
                side_effect=AssertionError("unexpected verification"),
            ):
                self.assertEqual(
                    verified_parent_networks(
                        [path], 4, 1, trusted=True
                    ),
                    [((0, 1),)],
                )


if __name__ == "__main__":
    unittest.main()
