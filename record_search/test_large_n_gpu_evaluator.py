#!/usr/bin/env python3

import unittest

import torch

from large_n_gpu_evaluator import (
    candidate_tensor,
    evaluate,
    input_tensor,
)
from verifier import apply_scalar, is_sorted_value


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class LargeNGpuEvaluatorTest(unittest.TestCase):
    network4 = [
        (0, 2),
        (1, 3),
        (0, 1),
        (2, 3),
        (1, 2),
    ]

    def test_matches_scalar_on_all_four_input_values(self) -> None:
        candidates = candidate_tensor(
            [self.network4, self.network4[:-1] + [(0, 1)]]
        )
        inputs = list(range(16))
        scores = evaluate(candidates, input_tensor(inputs)).cpu().numpy()
        expected = []
        for network in (
            self.network4,
            self.network4[:-1] + [(0, 1)],
        ):
            outputs = [apply_scalar(value, network) for value in inputs]
            failures = sum(
                not is_sorted_value(output) for output in outputs
            )
            inversions = 0
            bad_mask = 0
            for output in outputs:
                for left in range(3):
                    if not ((output >> left) & 1) and (
                        (output >> (left + 1)) & 1
                    ):
                        bad_mask |= 1 << left
                for left in range(3):
                    for right in range(left + 1, 4):
                        inversions += (
                            not ((output >> left) & 1)
                            and ((output >> right) & 1)
                        )
            expected.append([failures, inversions, bad_mask])
        self.assertEqual(scores.tolist(), expected)


if __name__ == "__main__":
    unittest.main()
