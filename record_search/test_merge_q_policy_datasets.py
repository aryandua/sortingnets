#!/usr/bin/env python3
"""Tests for exact-state Q demonstration merging."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from merge_q_policy_datasets import merge_datasets


def write_dataset(
    path: Path,
    chunks: list[list[int]],
    actions: list[int],
    returns: list[float],
    targets: list[list[int]],
    transitions: int,
) -> None:
    offsets = [0]
    for chunk in chunks:
        offsets.append(offsets[-1] + len(chunk))
    policy_targets = np.zeros((len(chunks), 6), dtype=np.uint8)
    for index, acceptable in enumerate(targets):
        policy_targets[index, acceptable] = 1
    np.savez(
        path,
        states=np.asarray(
            [value for chunk in chunks for value in chunk],
            dtype=np.uint16,
        ),
        offsets=np.asarray(offsets, dtype=np.uint64),
        actions=np.asarray(actions, dtype=np.uint16),
        returns=np.asarray(returns, dtype=np.float32),
        policy_targets=policy_targets,
        original_transitions=np.asarray(
            [transitions], dtype=np.uint64
        ),
        n=np.asarray([4], dtype=np.uint8),
        parent_length=np.asarray([5], dtype=np.uint16),
        minimum_position=np.asarray([2], dtype=np.uint16),
    )


class MergeQPolicyDatasetsTest(unittest.TestCase):
    def test_duplicate_state_unions_actions_and_keeps_shortest_return(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.npz"
            second = root / "second.npz"
            write_dataset(
                first,
                [[0, 1, 3], [0, 2]],
                [1, 3],
                [-3, -2],
                [[1, 2], [3]],
                7,
            )
            write_dataset(
                second,
                [[0, 1, 3], [0, 4]],
                [4, 5],
                [-2, -1],
                [[4], [5]],
                9,
            )
            merged = merge_datasets([first, second])

        self.assertEqual(int(merged["loaded_samples"][0]), 4)
        self.assertEqual(int(merged["original_transitions"][0]), 16)
        self.assertEqual(len(merged["actions"]), 3)
        offsets = merged["offsets"]
        duplicate_index = next(
            index
            for index in range(len(merged["actions"]))
            if merged["states"][
                offsets[index] : offsets[index + 1]
            ].tolist()
            == [0, 1, 3]
        )
        self.assertEqual(int(merged["actions"][duplicate_index]), 4)
        self.assertEqual(float(merged["returns"][duplicate_index]), -2.0)
        self.assertEqual(
            set(
                np.flatnonzero(
                    merged["policy_targets"][duplicate_index]
                ).tolist()
            ),
            {1, 2, 4},
        )

    def test_incompatible_metadata_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.npz"
            second = root / "second.npz"
            write_dataset(first, [[0]], [0], [-1], [[0]], 1)
            write_dataset(second, [[0]], [0], [-1], [[0]], 1)
            with np.load(second) as data:
                changed = {name: data[name] for name in data.files}
            changed["n"] = np.asarray([3], dtype=np.uint8)
            np.savez(second, **changed)
            with self.assertRaisesRegex(RuntimeError, "incompatible"):
                merge_datasets([first, second])


if __name__ == "__main__":
    unittest.main()
