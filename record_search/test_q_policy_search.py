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
    apply_comparator,
    beam_complete,
    beam_complete_batch,
    combine_policy_values,
    comparator_table,
    demonstration_trajectory,
    demonstration_trajectory_batch,
    effective_action_mask,
    evaluate_policy,
    inversion_count_table,
    load_model,
    retain_beam_genotype,
    select_beam_actions,
    state_inversion_potential,
    verified_parent_networks,
)
from q_suffix_dqn import (
    EffectiveActionCache,
    ReplayBuffer,
    Transition,
    add_replay_copies,
    choose_epsilon_greedy_action,
    demonstration_anchor_return,
    potential_shaping_reward,
    sample_replay_batch,
    retain_frontier_candidate,
    seed_demonstration_dataset,
)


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

    def test_inference_load_strips_optimizer_tensor_state(self) -> None:
        model = SetQNetwork(4, 16, [24], pooling="attention")
        tokens, offsets = self._states()
        expected = model(tokens, offsets).detach()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save(
                {
                    "n": 4,
                    "embed_dim": 16,
                    "hidden_dims": [24],
                    "state_features": [],
                    "pooling": "attention",
                    "model_state_dict": model.state_dict(),
                    "embedding_optimizer_state_dict": {
                        "large": torch.ones(32)
                    },
                    "dense_optimizer_state_dict": {
                        "large": torch.ones(32)
                    },
                    "epoch": 7,
                },
                path,
            )
            loaded, metadata = load_model(
                path, torch.device("cpu")
            )
        torch.testing.assert_close(
            loaded(tokens, offsets), expected
        )
        self.assertEqual(metadata["epoch"], 7)
        self.assertNotIn("model_state_dict", metadata)
        self.assertNotIn(
            "embedding_optimizer_state_dict", metadata
        )
        self.assertNotIn("dense_optimizer_state_dict", metadata)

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

    def test_zscore_ensemble_is_robust_to_member_scale(self) -> None:
        values = torch.tensor(
            [
                [[100.0, 0.0, 0.0]],
                [[0.0, 1.0, 0.0]],
            ]
        )
        raw = combine_policy_values(values)
        normalized = combine_policy_values(values, "zscore")
        self.assertGreater(raw[0, 0], raw[0, 1])
        torch.testing.assert_close(
            normalized[0, 0], normalized[0, 1]
        )
        self.assertGreater(normalized[0, 0], normalized[0, 2])

    def test_ensemble_disagreement_adds_optimistic_bonus(self) -> None:
        values = torch.tensor(
            [
                [[2.0, 0.0]],
                [[0.0, 0.0]],
            ]
        )
        combined = combine_policy_values(
            values, disagreement_weight=0.5
        )
        torch.testing.assert_close(
            combined, torch.tensor([[1.5, 0.0]])
        )

    def test_thesis_inversion_potential_rewards_exact_progress(self) -> None:
        initial = np.arange(1 << 4, dtype=np.uint16)
        advanced = apply_comparator(initial, (0, 3))
        counts = inversion_count_table(4)
        self.assertGreater(
            state_inversion_potential(advanced, counts),
            state_inversion_potential(initial, counts),
        )
        sorted_outputs = np.asarray(
            [0, 1, 3, 7, 15], dtype=np.uint16
        )
        self.assertEqual(
            state_inversion_potential(sorted_outputs, counts),
            0.0,
        )

    def test_beam_action_union_preserves_member_favorites(self) -> None:
        combined = np.asarray([4.0, 3.0, 2.0, 1.0])
        members = np.asarray(
            [
                [4.0, 3.0, 20.0, 1.0],
                [4.0, 3.0, 2.0, 30.0],
            ]
        )
        selected = select_beam_actions(
            combined,
            members,
            beam_actions=2,
            actions_per_policy=1,
        )
        np.testing.assert_array_equal(selected, [0, 1, 2, 3])

    def test_beam_action_union_masks_noop_comparators_first(self) -> None:
        combined = np.asarray([100.0, 4.0, 90.0, 3.0])
        members = np.asarray(
            [
                [200.0, 4.0, 190.0, 3.0],
                [100.0, 3.0, 90.0, 5.0],
            ]
        )
        selected = select_beam_actions(
            combined,
            members,
            beam_actions=1,
            actions_per_policy=1,
            action_mask=np.asarray([False, True, False, True]),
        )
        np.testing.assert_array_equal(selected, [1, 3])

    def test_effective_action_mask_matches_exact_transition(self) -> None:
        state = np.asarray([0, 2, 5, 8, 15], dtype=np.uint16)
        comparators = comparator_table(4)
        mask = effective_action_mask(state, comparators)
        expected = np.asarray(
            [
                not np.array_equal(
                    apply_comparator(state, comparator), state
                )
                for comparator in comparators
            ]
        )
        np.testing.assert_array_equal(mask, expected)

    def test_dqn_effective_action_cache_matches_exact_mask(self) -> None:
        state = np.asarray([0, 2, 5, 8, 15], dtype=np.uint16)
        comparators = comparator_table(4)
        cache = EffectiveActionCache(comparators, state.dtype)
        expected = effective_action_mask(state, comparators)
        np.testing.assert_array_equal(cache.get(state), expected)
        self.assertIs(cache.get(state.copy()), cache.get(state))

    def test_beam_can_retain_genotype_portfolio_for_one_state(self) -> None:
        state = np.asarray([0, 1], dtype=np.uint16)
        first = ((0, 1),)
        second = ((0, 2),)
        third = ((1, 2),)
        expanded = {}
        retain_beam_genotype(
            expanded, b"same", (1.0, first, state), 2
        )
        retain_beam_genotype(
            expanded, b"same", (2.0, second, state), 2
        )
        retain_beam_genotype(
            expanded, b"same", (0.5, third, state), 2
        )
        self.assertEqual(set(expanded[b"same"]), {first, second})

    def test_batched_beams_match_independent_searches(self) -> None:
        torch.manual_seed(7)
        model = SetQNetwork(
            4,
            16,
            [24],
            ["cardinality", "inversion"],
            pooling="attention",
        ).eval()
        initial = np.arange(1 << 4, dtype=np.uint16)
        comparators = tuple(comparator_table(4))
        prefixes = [
            ((0, 1),),
            ((2, 3), (0, 2)),
            ((0, 3),),
        ]
        options = (
            [model],
            initial,
            comparators,
            5,
            4,
            3,
            torch.device("cpu"),
            4,
            2,
            True,
            "cumulative-advantage",
            "none",
            0.0,
            2,
            0,
            inversion_count_table(4),
            0.25,
        )
        expected = [
            beam_complete(
                options[0],
                options[1],
                prefix,
                *options[2:],
            )
            for prefix in prefixes
        ]
        actual = beam_complete_batch(
            options[0],
            options[1],
            prefixes,
            *options[2:],
        )
        self.assertEqual(
            [(network, captured) for network, _state, captured in actual],
            [
                (network, captured)
                for network, _state, captured in expected
            ],
        )
        for (_network, expected_state, _captured), (
            _network,
            actual_state,
            _captured,
        ) in zip(expected, actual):
            np.testing.assert_array_equal(expected_state, actual_state)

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

    def test_batched_demonstrations_match_individual_replay(self) -> None:
        first = (
            (0, 1),
            (2, 3),
            (0, 2),
            (1, 3),
            (1, 2),
        )
        second = (
            (2, 3),
            (0, 1),
            (0, 2),
            (1, 3),
            (1, 2),
        )
        networks = tuple(sorted((first, second)))
        expected = [
            demonstration_trajectory((4, network, 1))
            for network in networks
        ]
        actual = demonstration_trajectory_batch(
            (4, networks, 1)
        )
        self.assertEqual(
            [network for network, _states in actual],
            list(networks),
        )
        for (_network, expected_states), (
            _network,
            actual_states,
        ) in zip(expected, actual):
            self.assertEqual(len(expected_states), len(actual_states))
            for expected_state, actual_state in zip(
                expected_states, actual_states
            ):
                np.testing.assert_array_equal(
                    expected_state, actual_state
                )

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

    def test_dqn_replay_can_seed_from_demonstration_dataset(self) -> None:
        comparators = comparator_table(3)
        network = ((0, 1), (1, 2), (0, 1))
        action_ids = {
            comparator: index
            for index, comparator in enumerate(comparators)
        }
        initial = np.arange(1 << 3, dtype=np.uint16)
        first = apply_comparator(initial, network[0])
        second = apply_comparator(first, network[1])
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "demonstrations.npz"
            np.savez(
                dataset,
                states=np.concatenate([first, second]),
                offsets=np.asarray([0, len(first), len(first) + len(second)]),
                actions=np.asarray(
                    [action_ids[network[1]], action_ids[network[2]]]
                ),
                returns=np.asarray([-2.0, -1.0], dtype=np.float32),
                n=np.asarray([3]),
                parent_length=np.asarray([3]),
                minimum_position=np.asarray([1]),
            )
            replay = ReplayBuffer(8)
            added = seed_demonstration_dataset(
                replay,
                dataset,
                comparators,
                n=3,
                parent_length=3,
                minimum_position=2,
                repeats=2,
            )
        self.assertEqual(added, 2)
        transition = replay.items[0]
        self.assertIsNotNone(transition)
        assert transition is not None
        self.assertEqual(transition.action, action_ids[network[2]])
        self.assertEqual(transition.anchor_return, -1.0)
        self.assertTrue(transition.done)
        self.assertIs(replay.items[0], replay.items[1])

    def test_dqn_demonstration_targets_match_potential_shaping(self) -> None:
        comparators = comparator_table(3)
        network = ((0, 1), (1, 2), (0, 1))
        action_ids = {
            comparator: index
            for index, comparator in enumerate(comparators)
        }
        initial = np.arange(1 << 3, dtype=np.uint16)
        first = apply_comparator(initial, network[0])
        second = apply_comparator(first, network[1])
        inversion_counts = inversion_count_table(3)
        weight = 0.5
        gamma = 0.75
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "demonstrations.npz"
            np.savez(
                dataset,
                states=np.concatenate([first, second]),
                offsets=np.asarray([0, len(first), len(first) + len(second)]),
                actions=np.asarray(
                    [action_ids[network[1]], action_ids[network[2]]]
                ),
                returns=np.asarray([-2.0, -1.0], dtype=np.float32),
                n=np.asarray([3]),
                parent_length=np.asarray([3]),
                minimum_position=np.asarray([1]),
            )
            replay = ReplayBuffer(8)
            added = seed_demonstration_dataset(
                replay,
                dataset,
                comparators,
                n=3,
                parent_length=3,
                minimum_position=1,
                inversion_counts=inversion_counts,
                potential_shaping_weight=weight,
                gamma=gamma,
            )
        self.assertEqual(added, 2)
        first_transition = replay.items[0]
        second_transition = replay.items[1]
        assert first_transition is not None
        assert second_transition is not None
        self.assertAlmostEqual(
            first_transition.reward,
            -1.0
            + potential_shaping_reward(
                first,
                second,
                inversion_counts,
                weight,
                gamma,
            ),
        )
        self.assertAlmostEqual(
            first_transition.anchor_return,
            demonstration_anchor_return(
                first,
                2,
                inversion_counts,
                weight,
                gamma,
            ),
        )
        self.assertAlmostEqual(
            second_transition.anchor_return,
            demonstration_anchor_return(
                second,
                1,
                inversion_counts,
                weight,
                gamma,
            ),
        )
        self.assertAlmostEqual(
            first_transition.anchor_return,
            first_transition.reward
            + gamma * second_transition.anchor_return,
        )

    def test_online_replay_reuses_state_storage(self) -> None:
        state = np.asarray([0, 1], dtype=np.uint16)
        transition = Transition(
            state=state,
            action=0,
            reward=-1.0,
            next_state=state,
            done=False,
        )
        replay = ReplayBuffer(8)
        add_replay_copies(replay, [transition], 4)
        self.assertEqual(len(replay), 4)
        self.assertTrue(
            all(item is transition for item in replay.items[:4])
        )
        with self.assertRaises(ValueError):
            add_replay_copies(replay, [transition], -1)

    def test_dqn_stratifies_near_frontier_replay(self) -> None:
        state = np.asarray([0, 1], dtype=np.uint16)
        replay = ReplayBuffer(16)
        priority_replay = ReplayBuffer(16)
        for action in range(4):
            replay.add(
                Transition(
                    state=state,
                    action=action,
                    reward=-1.0,
                    next_state=state,
                    done=False,
                )
            )
        priority = Transition(
            state=state,
            action=99,
            reward=-1.0,
            next_state=state,
            done=False,
        )
        priority_replay.add(priority)
        rng = np.random.default_rng(7)
        batch = sample_replay_batch(
            replay,
            priority_replay,
            batch_size=10,
            priority_fraction=0.4,
            rng=rng,
        )
        self.assertEqual(len(batch), 10)
        self.assertEqual(
            sum(transition is priority for transition in batch),
            4,
        )
        uniform = sample_replay_batch(
            replay,
            priority_replay,
            batch_size=10,
            priority_fraction=0.0,
            rng=rng,
        )
        self.assertTrue(
            all(transition is not priority for transition in uniform)
        )

    def test_dqn_frontier_retains_distinct_genotypes_per_mask(self) -> None:
        first = ((0, 1), (1, 2))
        second = ((0, 2), (0, 1))
        third = ((1, 2), (0, 2))
        frontier = {}
        retain_frontier_candidate(frontier, 7, (2, 4), first, 2)
        retain_frontier_candidate(frontier, 7, (2, 3), second, 2)
        retain_frontier_candidate(frontier, 7, (2, 5), third, 2)
        self.assertEqual(
            set(frontier[7]),
            {first, second},
        )
        retain_frontier_candidate(frontier, 7, (2, 2), first, 2)
        self.assertEqual(frontier[7][first][0], (2, 2))


if __name__ == "__main__":
    unittest.main()
