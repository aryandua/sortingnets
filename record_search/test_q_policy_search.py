#!/usr/bin/env python3
"""Focused tests for the set-valued Q-network encoders."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from q_policy_search import SetQNetwork, verified_parent_networks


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
