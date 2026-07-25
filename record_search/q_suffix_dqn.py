#!/usr/bin/env python3
"""Fine-tune a warm-started Q network with online suffix-search replay."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from q_policy_search import (
    Comparator,
    Network,
    SetQNetwork,
    apply_comparator,
    commute_variant,
    comparator_table,
    demonstration_trajectory,
    effective_action_mask,
    inversion_count_table,
    load_model,
    mirror_network,
    network_sha256,
    state_inversion_potential,
    sorted_state,
    verified_parent_networks,
)
from verifier import score_bit_parallel, verify_scalar

Objective = tuple[int, int]
FrontierEntry = tuple[Objective, Network]
Frontier = dict[int, dict[Network, FrontierEntry]]


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    anchor_return: float = math.nan


class ReplayBuffer:
    """A compact ring buffer for late, variable-length reachable-state sets."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.items: list[Transition | None] = [None] * capacity
        self.size = 0
        self.position = 0

    def add(self, transition: Transition) -> None:
        self.items[self.position] = transition
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> list[Transition]:
        indices = rng.integers(0, self.size, size=batch_size)
        return [self.items[int(index)] for index in indices]  # type: ignore[misc]

    def __len__(self) -> int:
        return self.size


def sample_replay_batch(
    replay: ReplayBuffer,
    priority_replay: ReplayBuffer | None,
    batch_size: int,
    priority_fraction: float,
    rng: np.random.Generator,
) -> list[Transition]:
    """Mix a guaranteed share of rare outcome-prioritized transitions."""

    priority_size = 0
    if (
        priority_replay is not None
        and len(priority_replay)
        and priority_fraction > 0.0
    ):
        priority_size = min(
            batch_size,
            max(1, round(batch_size * priority_fraction)),
        )
    batch = replay.sample(batch_size - priority_size, rng)
    if priority_size:
        batch.extend(priority_replay.sample(priority_size, rng))
        rng.shuffle(batch)
    return batch


def add_replay_copies(
    replay: ReplayBuffer,
    transitions: Sequence[Transition],
    copies: int,
) -> None:
    """Add shared transition objects repeatedly without copying state arrays."""

    if copies < 0:
        raise ValueError("replay copy count must be nonnegative")
    for _ in range(copies):
        for transition in transitions:
            replay.add(transition)


def retain_frontier_candidate(
    frontier: Frontier,
    failure_mask: int,
    objective: Objective,
    candidate: Network,
    per_mask: int,
) -> None:
    """Retain the best distinct genotypes for one exact failure mask."""

    if per_mask < 1:
        raise ValueError("per-mask frontier capacity must be positive")
    bucket = frontier.setdefault(failure_mask, {})
    old = bucket.get(candidate)
    if old is None or objective < old[0]:
        bucket[candidate] = (objective, candidate)
    if len(bucket) > per_mask:
        worst = max(
            bucket,
            key=lambda network: (
                bucket[network][0],
                network,
            ),
        )
        del bucket[worst]


def write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, separators=(",", ":")) + "\n"
    )
    temporary.replace(path)


def assign_rollout_returns(
    transitions: Sequence[Transition],
    gamma: float,
) -> None:
    """Attach exact Monte-Carlo returns once a rollout reaches its horizon."""

    rollout_return = 0.0
    for transition in reversed(transitions):
        rollout_return = transition.reward + gamma * rollout_return
        transition.anchor_return = rollout_return


def potential_shaping_reward(
    state: np.ndarray,
    next_state: np.ndarray,
    inversion_counts: np.ndarray | None,
    weight: float,
    gamma: float,
) -> float:
    """Return the potential-based reward increment for one transition."""

    if inversion_counts is None or weight == 0.0:
        return 0.0
    return weight * (
        gamma * state_inversion_potential(next_state, inversion_counts)
        - state_inversion_potential(state, inversion_counts)
    )


def demonstration_anchor_return(
    state: np.ndarray,
    remaining: int,
    inversion_counts: np.ndarray | None,
    weight: float,
    gamma: float,
) -> float:
    """Return a shaped exact return for a demonstration ending at the goal."""

    if gamma == 1.0:
        sparse_return = -float(remaining)
    else:
        sparse_return = -(1.0 - gamma**remaining) / (1.0 - gamma)
    if inversion_counts is None or weight == 0.0:
        return sparse_return
    # The demonstration terminates in the sorted state, whose potential is
    # zero. Potential shaping therefore telescopes to -weight * Phi(state).
    return sparse_return - weight * state_inversion_potential(
        state, inversion_counts
    )


def pack_states(
    states: Sequence[np.ndarray], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = np.asarray([len(state) for state in states], dtype=np.int64)
    offsets = np.zeros(len(states), dtype=np.int64)
    if len(states) > 1:
        offsets[1:] = np.cumsum(lengths[:-1])
    tokens = np.concatenate(states).astype(np.int64, copy=False)
    return (
        torch.as_tensor(tokens, device=device, dtype=torch.long),
        torch.as_tensor(offsets, device=device, dtype=torch.long),
    )


class EffectiveActionCache:
    """Cache which comparators change each reachable-state set."""

    def __init__(
        self,
        comparators: Sequence[Comparator],
        state_dtype: np.dtype,
        capacity: int = 100_000,
    ):
        self.comparators = tuple(comparators)
        self.state_dtype = state_dtype
        self.capacity = capacity
        self.cache: dict[bytes, np.ndarray] = {}

    def get(self, state: np.ndarray) -> np.ndarray:
        key = state.tobytes()
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        values = np.frombuffer(key, dtype=self.state_dtype)
        mask = effective_action_mask(values, self.comparators)
        if len(self.cache) >= self.capacity:
            self.cache.clear()
        self.cache[key] = mask
        return mask


def seed_demonstrations(
    replay: ReplayBuffer,
    parents: Sequence[Network],
    comparators: Sequence[Comparator],
    n: int,
    minimum_position: int,
    workers: int,
    inversion_counts: np.ndarray | None = None,
    potential_shaping_weight: float = 0.0,
    gamma: float = 1.0,
) -> int:
    action_ids = {
        comparator: index
        for index, comparator in enumerate(comparators)
    }
    added = 0

    def append_trajectory(
        result: tuple[Network, list[np.ndarray]],
    ) -> None:
        nonlocal added
        parent, states = result
        for offset, state in enumerate(states):
            position = minimum_position + offset
            next_state = apply_comparator(
                state, parent[position]
            )
            remaining = len(parent) - position
            replay.add(
                Transition(
                    state=state,
                    action=action_ids[parent[position]],
                    reward=-1.0
                    + potential_shaping_reward(
                        state,
                        next_state,
                        inversion_counts,
                        potential_shaping_weight,
                        gamma,
                    ),
                    next_state=next_state,
                    done=position + 1 == len(parent),
                    anchor_return=demonstration_anchor_return(
                        state,
                        remaining,
                        inversion_counts,
                        potential_shaping_weight,
                        gamma,
                    ),
                )
            )
            added += 1

    tasks = [
        (n, parent, minimum_position) for parent in parents
    ]
    if workers == 1:
        for task in tasks:
            append_trajectory(demonstration_trajectory(task))
    else:
        with multiprocessing.Pool(workers) as pool:
            for result in pool.imap(
                demonstration_trajectory, tasks, chunksize=1
            ):
                append_trajectory(result)
    return added


def seed_demonstration_dataset(
    replay: ReplayBuffer,
    dataset: Path,
    comparators: Sequence[Comparator],
    n: int,
    parent_length: int,
    minimum_position: int,
    repeats: int = 1,
    inversion_counts: np.ndarray | None = None,
    potential_shaping_weight: float = 0.0,
    gamma: float = 1.0,
) -> int:
    """Load precomputed demonstration states without replaying every parent."""

    if repeats < 1:
        raise RuntimeError("replay seed dataset repeats must be positive")
    transitions = []
    with np.load(dataset) as data:
        required = {"states", "offsets", "actions", "returns"}
        missing = required.difference(data.files)
        if missing:
            raise RuntimeError(
                "replay seed dataset is missing: "
                + ", ".join(sorted(missing))
            )
        if "n" in data.files and int(data["n"][0]) != n:
            raise RuntimeError("replay seed dataset n does not match --n")
        if (
            "parent_length" in data.files
            and int(data["parent_length"][0]) != parent_length
        ):
            raise RuntimeError(
                "replay seed dataset parent length does not match"
            )
        if (
            "minimum_position" in data.files
            and int(data["minimum_position"][0]) > minimum_position
        ):
            raise RuntimeError(
                "replay seed dataset starts after --replay-seed-cut"
            )

        states = data["states"]
        offsets = data["offsets"]
        actions = data["actions"]
        returns = data["returns"]
        if len(offsets) != len(actions) + 1 or len(returns) != len(actions):
            raise RuntimeError("replay seed dataset arrays are inconsistent")
        if int(offsets[0]) != 0 or int(offsets[-1]) != len(states):
            raise RuntimeError("replay seed dataset offsets are invalid")

        for index, (action_value, return_value) in enumerate(
            zip(actions, returns)
        ):
            action = int(action_value)
            anchor_return = float(return_value)
            remaining = -anchor_return
            if (
                action < 0
                or action >= len(comparators)
                or not math.isfinite(anchor_return)
                or remaining < 1
                or not remaining.is_integer()
            ):
                raise RuntimeError(
                    "replay seed dataset contains an invalid transition"
                )
            position = parent_length - int(remaining)
            if position < minimum_position:
                continue
            if position >= parent_length:
                raise RuntimeError(
                    "replay seed dataset return exceeds parent horizon"
                )
            begin = int(offsets[index])
            end = int(offsets[index + 1])
            state = states[begin:end]
            next_state = apply_comparator(state, comparators[action])
            done = sorted_state(n, next_state)
            if done != (position + 1 == parent_length):
                raise RuntimeError(
                    "replay seed dataset return and terminal state disagree"
                )
            transitions.append(
                Transition(
                    state=state,
                    action=action,
                    reward=-1.0
                    + potential_shaping_reward(
                        state,
                        next_state,
                        inversion_counts,
                        potential_shaping_weight,
                        gamma,
                    ),
                    next_state=next_state,
                    done=done,
                    anchor_return=demonstration_anchor_return(
                        state,
                        int(remaining),
                        inversion_counts,
                        potential_shaping_weight,
                        gamma,
                    ),
                )
            )
    if not transitions:
        raise RuntimeError(
            "replay seed dataset has no states at --replay-seed-cut"
        )
    for _ in range(repeats):
        for transition in transitions:
            replay.add(transition)
    return len(transitions) * repeats


def choose_epsilon_greedy_action(
    values: np.ndarray,
    action_mask: np.ndarray,
    epsilon: float,
    exploration_top_k: int,
    rng: np.random.Generator,
) -> int:
    """Choose greedily or explore within the policy's best effective actions."""

    available = np.flatnonzero(action_mask)
    if not len(available):
        raise RuntimeError("unsorted state has no effective comparator")
    if rng.random() >= epsilon:
        return int(available[np.argmax(values[available])])
    if exploration_top_k and len(available) > exploration_top_k:
        ranked = np.argsort(
            values[available], kind="stable"
        )[-exploration_top_k:]
        available = available[ranked]
    return int(rng.choice(available))


def update_q_network(
    online: SetQNetwork,
    target: SetQNetwork,
    replay: ReplayBuffer,
    priority_replay: ReplayBuffer | None,
    priority_fraction: float,
    effective_actions: EffectiveActionCache,
    embedding_optimizer: torch.optim.Optimizer,
    dense_optimizer: torch.optim.Optimizer,
    dense_parameters: Sequence[nn.Parameter],
    batch_size: int,
    gamma: float,
    anchor_weight: float,
    conservative_weight: float,
    grad_clip: float,
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    batch = sample_replay_batch(
        replay,
        priority_replay,
        batch_size,
        priority_fraction,
        rng,
    )
    state_tokens, state_offsets = pack_states(
        [transition.state for transition in batch], device
    )
    next_tokens, next_offsets = pack_states(
        [transition.next_state for transition in batch], device
    )
    actions = torch.as_tensor(
        [transition.action for transition in batch],
        device=device,
        dtype=torch.long,
    )
    rewards = torch.as_tensor(
        [transition.reward for transition in batch],
        device=device,
        dtype=torch.float32,
    )
    dones = torch.as_tensor(
        [transition.done for transition in batch],
        device=device,
        dtype=torch.float32,
    )
    anchors = torch.as_tensor(
        [transition.anchor_return for transition in batch],
        device=device,
        dtype=torch.float32,
    )
    state_masks = np.stack(
        [
            effective_actions.get(transition.state)
            for transition in batch
        ]
    )
    if not state_masks.any(axis=1).all():
        raise RuntimeError("replay contains a terminal current state")
    state_mask_tensor = torch.as_tensor(
        state_masks, device=device, dtype=torch.bool
    )

    embedding_optimizer.zero_grad(set_to_none=True)
    dense_optimizer.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        q_values = online(state_tokens, state_offsets)
        chosen = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_online = online(next_tokens, next_offsets).float()
            next_target = target(next_tokens, next_offsets).float()
            masks = np.stack(
                [
                    effective_actions.get(transition.next_state)
                    for transition in batch
                ]
            )
            # Terminal states have no effective comparator.  Action zero is
            # harmless because its bootstrapped value is multiplied by zero.
            empty = ~masks.any(axis=1)
            masks[empty, 0] = True
            mask_tensor = torch.as_tensor(
                masks, device=device, dtype=torch.bool
            )
            next_online.masked_fill_(~mask_tensor, -torch.inf)
            next_actions = next_online.argmax(dim=1)
            bootstrap = next_target.gather(
                1, next_actions.unsqueeze(1)
            ).squeeze(1)
            bellman_target = rewards + gamma * bootstrap * (1.0 - dones)
        td_loss = nn.functional.smooth_l1_loss(
            chosen.float(), bellman_target
        )
        anchor_mask = torch.isfinite(anchors)
        if bool(anchor_mask.any()):
            anchor_loss = nn.functional.smooth_l1_loss(
                chosen.float()[anchor_mask], anchors[anchor_mask]
            )
        else:
            anchor_loss = chosen.float().sum() * 0.0
        effective_q_values = q_values.float().masked_fill(
            ~state_mask_tensor, -torch.inf
        )
        conservative_loss = (
            torch.logsumexp(effective_q_values, dim=1) - chosen.float()
        ).mean()
        loss = (
            td_loss
            + anchor_weight * anchor_loss
            + conservative_weight * conservative_loss
        )
    loss.backward()
    nn.utils.clip_grad_norm_(dense_parameters, grad_clip)
    embedding_optimizer.step()
    dense_optimizer.step()
    return (
        float(loss.item()),
        float(td_loss.item()),
        float(anchor_loss.item()),
    )


def save_checkpoint(
    path: Path,
    model: SetQNetwork,
    source_checkpoint: Path,
    episode: int,
    updates: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "n": model.n,
            "embed_dim": model.embed_dim,
            "hidden_dims": model.hidden_dims,
            "state_features": model.state_features,
            "pooling": model.pooling,
            "model_state_dict": model.state_dict(),
            "epoch": 0,
            "training_mode": "suffix-double-dqn",
            "source_checkpoint": str(source_checkpoint),
            "dqn_episode": episode,
            "dqn_updates": updates,
        },
        temporary,
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("parents", nargs="+", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--parent-length", type=int, required=True)
    parser.add_argument("--record-length", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument(
        "--curriculum-episodes",
        type=int,
        default=0,
        help=(
            "episodes over which the prefix floor descends; zero uses the "
            "full run length"
        ),
    )
    parser.add_argument("--prefix-min", type=int, default=40)
    parser.add_argument("--prefix-max", type=int, default=54)
    parser.add_argument("--prefix-perturb-probability", type=float, default=0.25)
    parser.add_argument("--prefix-perturbations", type=int, default=1)
    parser.add_argument("--max-total-length", type=int, default=56)
    parser.add_argument("--failure-penalty", type=float, default=8.0)
    parser.add_argument(
        "--failure-score-weight",
        type=float,
        default=0.0,
        help=(
            "additional terminal penalty times log2(1 + failing inputs); "
            "zero preserves the thesis's sparse reward"
        ),
    )
    parser.add_argument(
        "--truncated-repair-threshold",
        type=int,
        default=0,
        help=(
            "try every one-comparator deletion when a truncated network "
            "has at most this many failing inputs; zero disables repair"
        ),
    )
    parser.add_argument(
        "--potential-shaping-weight",
        type=float,
        default=0.0,
        help=(
            "weight for potential-based dense inversion shaping; this "
            "uses the thesis inversion statistic without changing the "
            "shortest-path ordering of successful trajectories"
        ),
    )
    parser.add_argument(
        "--prefix-deletion-probability",
        type=float,
        default=0.0,
        help="probability of deleting actions from the sampled parent prefix",
    )
    parser.add_argument(
        "--prefix-deletions",
        type=int,
        default=1,
        help="number of parent-prefix actions deleted when deletion fires",
    )
    parser.add_argument(
        "--parent-commutations",
        type=int,
        default=0,
        help=(
            "attempt this many adjacent independent swaps on the parent "
            "before taking its prefix"
        ),
    )
    parser.add_argument("--epsilon-start", type=float, default=0.35)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument(
        "--exploration-top-k",
        type=int,
        default=0,
        help=(
            "when positive, epsilon exploration samples only among the "
            "policy's top-k effective actions; zero samples every effective "
            "action as in conventional epsilon-greedy"
        ),
    )
    parser.add_argument("--replay-capacity", type=int, default=200_000)
    parser.add_argument(
        "--online-replay-repeats",
        type=int,
        default=1,
        help=(
            "copies of each newly collected transition added to replay; "
            "values above one gradually rebalance demonstration-heavy buffers"
        ),
    )
    parser.add_argument(
        "--near-frontier-replay-threshold",
        type=int,
        default=0,
        help=(
            "when positive, outcome-prioritize truncated trajectories with "
            "at most this many failing inputs"
        ),
    )
    parser.add_argument(
        "--near-frontier-replay-repeats",
        type=int,
        default=1,
        help=(
            "total replay copies of every transition in a qualifying "
            "near-frontier trajectory"
        ),
    )
    parser.add_argument(
        "--near-frontier-sample-fraction",
        type=float,
        default=0.0,
        help=(
            "guaranteed fraction of each update batch sampled from a "
            "separate recent near-frontier trajectory buffer; zero disables "
            "stratified outcome replay"
        ),
    )
    parser.add_argument(
        "--near-frontier-replay-capacity",
        type=int,
        default=100_000,
        help=(
            "transition capacity of the separate near-frontier replay "
            "buffer used by --near-frontier-sample-fraction"
        ),
    )
    parser.add_argument("--replay-seed-cut", type=int, default=40)
    parser.add_argument(
        "--replay-seed-workers",
        type=int,
        default=1,
        help="parallel deterministic parent replay processes",
    )
    parser.add_argument(
        "--replay-seed-dataset",
        type=Path,
        help=(
            "precomputed q_policy_search demonstration dataset; filters "
            "states at replay-seed-cut and avoids replaying every parent"
        ),
    )
    parser.add_argument(
        "--replay-seed-dataset-repeats",
        type=int,
        default=1,
        help=(
            "logical copies of every cached transition; references share "
            "state storage while retaining demonstration replay weight"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup-updates", type=int, default=1000)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--target-update-every", type=int, default=1000)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--anchor-weight", type=float, default=0.25)
    parser.add_argument("--conservative-weight", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--frontier-per-mask",
        type=int,
        default=1,
        help=(
            "retain this many distinct network genotypes for each exact "
            "failure mask"
        ),
    )
    parser.add_argument("--frontier-limit", type=int, default=16_384)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument(
        "--reset-training-progress",
        action="store_true",
        help=(
            "warm-start model weights but restart the episode schedule and "
            "update counter for a new search curriculum"
        ),
    )
    parser.add_argument(
        "--rollout-anchors",
        action="store_true",
        help=(
            "attach exact Monte-Carlo returns to replayed rollout actions "
            "after each terminal or truncated episode"
        ),
    )
    parser.add_argument("--scalar-parents", action="store_true")
    parser.add_argument(
        "--trusted-parents",
        action="store_true",
        help=(
            "skip repeated parent verification only for a corpus already "
            "produced by an independent exact-verification pipeline"
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=231268642)
    args = parser.parse_args()

    if not 0 <= args.prefix_min <= args.prefix_max < args.parent_length:
        raise SystemExit("invalid prefix range")
    if args.max_total_length < args.record_length:
        raise SystemExit(
            "max-total-length must be at least record-length"
        )
    if args.replay_seed_cut < 0 or args.replay_seed_cut >= args.parent_length:
        raise SystemExit("invalid replay seed cut")
    if args.replay_seed_workers < 1:
        raise SystemExit("--replay-seed-workers must be positive")
    if args.replay_seed_dataset_repeats < 1:
        raise SystemExit("--replay-seed-dataset-repeats must be positive")
    if args.online_replay_repeats < 1:
        raise SystemExit("--online-replay-repeats must be positive")
    if args.near_frontier_replay_threshold < 0:
        raise SystemExit(
            "--near-frontier-replay-threshold must be nonnegative"
        )
    if args.near_frontier_replay_repeats < 1:
        raise SystemExit(
            "--near-frontier-replay-repeats must be positive"
        )
    if not 0.0 <= args.near_frontier_sample_fraction <= 1.0:
        raise SystemExit(
            "--near-frontier-sample-fraction must lie in [0, 1]"
        )
    if args.near_frontier_replay_capacity < 1:
        raise SystemExit(
            "--near-frontier-replay-capacity must be positive"
        )
    if args.failure_score_weight < 0:
        raise SystemExit("failure-score-weight must be nonnegative")
    if args.truncated_repair_threshold < 0:
        raise SystemExit("truncated-repair-threshold must be nonnegative")
    if args.potential_shaping_weight < 0:
        raise SystemExit("potential-shaping-weight must be nonnegative")
    if not 0.0 <= args.prefix_deletion_probability <= 1.0:
        raise SystemExit(
            "prefix-deletion-probability must lie in [0, 1]"
        )
    if args.prefix_deletions < 0:
        raise SystemExit("prefix-deletions must be nonnegative")
    if args.parent_commutations < 0:
        raise SystemExit("parent-commutations must be nonnegative")
    if args.curriculum_episodes < 0:
        raise SystemExit("curriculum-episodes must be nonnegative")
    if args.exploration_top_k < 0:
        raise SystemExit("--exploration-top-k must be nonnegative")
    if args.frontier_per_mask < 1 or args.frontier_limit < 1:
        raise SystemExit(
            "--frontier-per-mask and --frontier-limit must be positive"
        )

    device = torch.device(args.device)
    online, source_metadata = load_model(args.checkpoint, device)
    if online.n != args.n:
        raise SystemExit("checkpoint n does not match --n")
    target = copy.deepcopy(online).to(device).eval()
    online.train()
    embedding_optimizer = torch.optim.SparseAdam(
        online.embedding.parameters(), lr=args.learning_rate
    )
    dense_parameters = online.dense_parameters()
    dense_optimizer = torch.optim.AdamW(
        dense_parameters, lr=args.learning_rate
    )

    loaded_parents = verified_parent_networks(
        args.parents,
        args.n,
        args.parent_length,
        args.scalar_parents,
        trusted=args.trusted_parents,
    )
    parent_set = {
        orientation
        for parent in loaded_parents
        for orientation in (parent, mirror_network(args.n, parent))
    }
    successes: dict[Network, dict] = {}
    previous_successes_path = args.output_dir / "successes.json"
    if previous_successes_path.exists():
        for item in json.loads(previous_successes_path.read_text()):
            network = tuple(
                tuple(comparator) for comparator in item["actions"]
            )
            if len(network) != args.parent_length:
                raise RuntimeError(
                    "saved DQN success has the wrong parent length"
                )
            if not score_bit_parallel(args.n, network)["valid"]:
                raise RuntimeError(
                    "saved DQN success is not a sorting network"
                )
            successes[network] = item
            parent_set.add(network)
            parent_set.add(mirror_network(args.n, network))
    parents = sorted(parent_set)
    comparators = comparator_table(args.n)
    state_dtype = np.uint16 if args.n <= 15 else np.uint32
    initial = np.arange(1 << args.n, dtype=state_dtype)
    action_ids = {
        comparator: index
        for index, comparator in enumerate(comparators)
    }
    inversion_counts = (
        inversion_count_table(args.n)
        if args.potential_shaping_weight
        else None
    )
    replay = ReplayBuffer(args.replay_capacity)
    priority_replay = ReplayBuffer(
        args.near_frontier_replay_capacity
    )
    if args.replay_seed_dataset is None:
        seeded = seed_demonstrations(
            replay,
            parents,
            comparators,
            args.n,
            args.replay_seed_cut,
            args.replay_seed_workers,
            inversion_counts,
            args.potential_shaping_weight,
            args.gamma,
        )
        replay_seed_source = "parent-replay"
    else:
        seeded = seed_demonstration_dataset(
            replay,
            args.replay_seed_dataset,
            comparators,
            args.n,
            args.parent_length,
            args.replay_seed_cut,
            args.replay_seed_dataset_repeats,
            inversion_counts,
            args.potential_shaping_weight,
            args.gamma,
        )
        replay_seed_source = str(args.replay_seed_dataset)
    effective_actions = EffectiveActionCache(comparators, state_dtype)
    rng = np.random.default_rng(args.seed)
    starting_episode = 0
    if (
        not args.reset_training_progress
        and source_metadata.get("training_mode") == "suffix-double-dqn"
    ):
        starting_episode = int(source_metadata.get("dqn_episode", 0))
    updates = (
        int(source_metadata.get("dqn_updates", 0))
        if starting_episode > 0
        else 0
    )
    print(
        "parents={} orientations={} learned_parents={} replay_seeded={} "
        "replay_seed_source={} checkpoint_epoch={} resume_episode={} "
        "resume_updates={} device={} near_frontier_threshold={} "
        "near_frontier_repeats={} near_frontier_sample_fraction={} "
        "near_frontier_replay_capacity={}".format(
            len(loaded_parents),
            len(parents),
            len(successes),
            seeded,
            replay_seed_source,
            source_metadata.get("epoch"),
            starting_episode,
            updates,
            device,
            args.near_frontier_replay_threshold,
            args.near_frontier_replay_repeats,
            args.near_frontier_sample_fraction,
            args.near_frontier_replay_capacity,
        ),
        flush=True,
    )

    recent_losses: list[tuple[float, float, float]] = []
    warmup_updates = (
        min(100, args.warmup_updates)
        if starting_episode > 0
        else args.warmup_updates
    )
    for _ in range(warmup_updates):
        recent_losses.append(
            update_q_network(
                online,
                target,
                replay,
                priority_replay,
                args.near_frontier_sample_fraction,
                effective_actions,
                embedding_optimizer,
                dense_optimizer,
                dense_parameters,
                args.batch_size,
                args.gamma,
                args.anchor_weight,
                args.conservative_weight,
                args.grad_clip,
                device,
                rng,
            )
        )
        updates += 1
        if updates % args.target_update_every == 0:
            target.load_state_dict(online.state_dict())

    frontier: Frontier = {}
    best_frontier: tuple[int, int] | None = None
    previous_frontier_path = args.output_dir / "frontier.json"
    if previous_frontier_path.exists():
        for item in json.loads(previous_frontier_path.read_text()):
            network = tuple(
                tuple(comparator) for comparator in item["actions"]
            )
            if len(network) != args.record_length:
                raise RuntimeError(
                    "saved DQN frontier has the wrong record length"
                )
            score = score_bit_parallel(args.n, network)
            if score["valid"]:
                raise RuntimeError(
                    "saved DQN frontier unexpectedly contains a sorter"
                )
            objective = (
                score["failing_input_count"],
                score["inversion_events"],
            )
            retain_frontier_candidate(
                frontier,
                score["failure_mask"],
                objective,
                network,
                args.frontier_per_mask,
            )
            if best_frontier is None or objective < best_frontier:
                best_frontier = objective
    best_success_length = (
        min(len(network) for network in successes)
        if successes
        else None
    )
    best_truncated: tuple[int, int] | None = None
    truncated_frontier: Frontier = {}
    previous_truncated_path = (
        args.output_dir / "truncated_frontier.json"
    )
    if previous_truncated_path.exists():
        for item in json.loads(previous_truncated_path.read_text()):
            network = tuple(
                tuple(comparator) for comparator in item["actions"]
            )
            if len(network) != args.max_total_length:
                raise RuntimeError(
                    "saved truncated frontier has the wrong length"
                )
            score = score_bit_parallel(args.n, network)
            if score["valid"]:
                raise RuntimeError(
                    "saved truncated frontier unexpectedly contains a sorter"
                )
            objective = (
                score["failing_input_count"],
                score["inversion_events"],
            )
            retain_frontier_candidate(
                truncated_frontier,
                score["failure_mask"],
                objective,
                network,
                args.frontier_per_mask,
            )
            if best_truncated is None or objective < best_truncated:
                best_truncated = objective

    def write_artifacts(episode: int) -> None:
        success_output = sorted(
            successes.values(),
            key=lambda item: (item["length"], item["actions"]),
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            args.output_dir / "successes.json", success_output
        )
        ordered_frontier = sorted(
            (
                entry
                for bucket in frontier.values()
                for entry in bucket.values()
            ),
            key=lambda item: (item[0], item[1]),
        )[: args.frontier_limit]
        frontier_output = [
            {
                "n": args.n,
                "length": len(network),
                "valid": False,
                "source": "suffix Double-DQN record-length frontier",
                "candidate_sha256": network_sha256(network),
                "failing_input_count": objective[0],
                "inversion_events": objective[1],
                "actions": [list(action) for action in network],
            }
            for objective, network in ordered_frontier
        ]
        write_json_atomic(
            args.output_dir / "frontier.json", frontier_output
        )
        ordered_truncated = sorted(
            (
                entry
                for bucket in truncated_frontier.values()
                for entry in bucket.values()
            ),
            key=lambda item: (item[0], item[1]),
        )[: args.frontier_limit]
        truncated_output = [
            {
                "n": args.n,
                "length": len(network),
                "valid": False,
                "source": "suffix Double-DQN truncated frontier",
                "candidate_sha256": network_sha256(network),
                "failing_input_count": objective[0],
                "inversion_events": objective[1],
                "actions": [list(action) for action in network],
            }
            for objective, network in ordered_truncated
        ]
        write_json_atomic(previous_truncated_path, truncated_output)
        save_checkpoint(
            args.output_dir / "latest.pt",
            online,
            args.checkpoint,
            episode,
            updates,
        )

    for episode in range(starting_episode, args.episodes):
        progress = episode / max(1, args.episodes - 1)
        curriculum_duration = (
            args.curriculum_episodes
            if args.curriculum_episodes
            else args.episodes
        )
        curriculum_progress = min(
            1.0,
            episode / max(1, curriculum_duration - 1),
        )
        curriculum_min = max(
            args.prefix_min,
            args.prefix_max
            - int(
                curriculum_progress
                * (args.prefix_max - args.prefix_min)
            ),
        )
        parent = parents[int(rng.integers(len(parents)))]
        if args.parent_commutations:
            parent = commute_variant(
                parent,
                random.Random(int(rng.integers(1 << 63))),
                args.parent_commutations,
            )
        cut = int(rng.integers(curriculum_min, args.prefix_max + 1))
        prefix = list(parent[:cut])
        if (
            prefix
            and args.prefix_deletions > 0
            and rng.random() < args.prefix_deletion_probability
        ):
            count = min(args.prefix_deletions, len(prefix))
            deleted = set(
                int(position)
                for position in rng.choice(
                    len(prefix), size=count, replace=False
                )
            )
            prefix = [
                comparator
                for position, comparator in enumerate(prefix)
                if position not in deleted
            ]
        if (
            prefix
            and args.prefix_perturbations > 0
            and rng.random() < args.prefix_perturb_probability
        ):
            count = min(args.prefix_perturbations, len(prefix))
            positions = rng.choice(len(prefix), size=count, replace=False)
            for position in positions:
                prefix[int(position)] = comparators[
                    int(rng.integers(len(comparators)))
                ]

        state = initial
        network: list[Comparator] = []
        for comparator in prefix:
            next_state = apply_comparator(state, comparator)
            if not np.array_equal(next_state, state):
                network.append(comparator)
                state = next_state

        epsilon = args.epsilon_end + (
            args.epsilon_start - args.epsilon_end
        ) * (1.0 - progress)
        success = False
        episode_transitions: list[Transition] = []
        while len(network) < args.max_total_length:
            if len(network) == args.record_length:
                score = score_bit_parallel(args.n, network)
                objective = (
                    score["failing_input_count"],
                    score["inversion_events"],
                )
                candidate = tuple(network)
                retain_frontier_candidate(
                    frontier,
                    score["failure_mask"],
                    objective,
                    candidate,
                    args.frontier_per_mask,
                )
                if best_frontier is None or objective < best_frontier:
                    best_frontier = objective

            with torch.no_grad():
                tokens, offsets = pack_states([state], device)
                values = online(tokens, offsets)[0].float().cpu().numpy()
            action_mask = effective_actions.get(state)
            action = choose_epsilon_greedy_action(
                values,
                action_mask,
                epsilon,
                args.exploration_top_k,
                rng,
            )
            next_state = apply_comparator(state, comparators[action])
            network.append(comparators[action])
            done = sorted_state(args.n, next_state)
            truncated = (
                not done and len(network) >= args.max_total_length
            )
            terminal_objective: tuple[int, int] | None = None
            score_penalty = 0.0
            if truncated:
                terminal_score = score_bit_parallel(args.n, network)
                if terminal_score["valid"]:
                    raise RuntimeError(
                        "truncated DQN state unexpectedly sorts"
                    )
                terminal_objective = (
                    terminal_score["failing_input_count"],
                    terminal_score["inversion_events"],
                )
                terminal_candidate = tuple(network)
                if len(network) == args.record_length:
                    retain_frontier_candidate(
                        frontier,
                        terminal_score["failure_mask"],
                        terminal_objective,
                        terminal_candidate,
                        args.frontier_per_mask,
                    )
                    if (
                        best_frontier is None
                        or terminal_objective < best_frontier
                    ):
                        best_frontier = terminal_objective
                retain_frontier_candidate(
                    truncated_frontier,
                    terminal_score["failure_mask"],
                    terminal_objective,
                    terminal_candidate,
                    args.frontier_per_mask,
                )
                if (
                    best_truncated is None
                    or terminal_objective < best_truncated
                ):
                    best_truncated = terminal_objective
                if (
                    args.truncated_repair_threshold
                    and terminal_objective[0]
                    <= args.truncated_repair_threshold
                ):
                    for removed in range(len(network)):
                        repaired = tuple(
                            network[:removed] + network[removed + 1 :]
                        )
                        repaired_score = score_bit_parallel(
                            args.n, repaired
                        )
                        if repaired_score["valid"]:
                            scalar = verify_scalar(args.n, repaired)
                            if not scalar["valid"]:
                                raise RuntimeError(
                                    "DQN deletion repair and scalar "
                                    "verifier disagree"
                                )
                            record_item = {
                                "n": args.n,
                                "length": len(repaired),
                                "valid": True,
                                "source": (
                                    "suffix Double-DQN truncated "
                                    "one-deletion repair"
                                ),
                                "removed_position": removed,
                                "candidate_sha256": network_sha256(
                                    repaired
                                ),
                                "actions": [
                                    list(comparator)
                                    for comparator in repaired
                                ],
                            }
                            args.output_dir.mkdir(
                                parents=True, exist_ok=True
                            )
                            (
                                args.output_dir
                                / "record_candidate.json"
                            ).write_text(
                                json.dumps(record_item, indent=2) + "\n"
                            )
                            write_artifacts(episode + 1)
                            print(
                                "RECORD CANDIDATE FOUND "
                                f"episode={episode + 1} "
                                f"length={len(repaired)} "
                                f"hash={network_sha256(repaired)} "
                                f"repair=delete:{removed}",
                                flush=True,
                            )
                            return 10
                        # A failed deletion remains useful only when it is
                        # still at the designated record horizon. With the
                        # usual max_total_length == record_length curriculum,
                        # it is one comparator shorter and must not corrupt
                        # the fixed-length frontier artifact.
                        if len(repaired) == args.record_length:
                            repaired_objective = (
                                repaired_score["failing_input_count"],
                                repaired_score["inversion_events"],
                            )
                            retain_frontier_candidate(
                                frontier,
                                repaired_score["failure_mask"],
                                repaired_objective,
                                repaired,
                                args.frontier_per_mask,
                            )
                            if (
                                best_frontier is None
                                or repaired_objective < best_frontier
                            ):
                                best_frontier = repaired_objective
                score_penalty = (
                    args.failure_score_weight
                    * math.log2(1.0 + terminal_objective[0])
                )
            potential_reward = potential_shaping_reward(
                state,
                next_state,
                inversion_counts,
                args.potential_shaping_weight,
                args.gamma,
            )
            reward = -1.0 + potential_reward - (
                args.failure_penalty + score_penalty
                if truncated
                else 0.0
            )
            transition = Transition(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done or truncated,
            )
            add_replay_copies(
                replay,
                [transition],
                args.online_replay_repeats,
            )
            episode_transitions.append(transition)
            if args.rollout_anchors and (done or truncated):
                assign_rollout_returns(
                    episode_transitions,
                    args.gamma,
                )
            if (
                truncated
                and terminal_objective is not None
                and args.near_frontier_replay_threshold
                and terminal_objective[0]
                <= args.near_frontier_replay_threshold
            ):
                additional_copies = max(
                    0,
                    args.near_frontier_replay_repeats
                    - args.online_replay_repeats,
                )
                add_replay_copies(
                    replay,
                    episode_transitions,
                    additional_copies,
                )
                if args.near_frontier_sample_fraction > 0.0:
                    add_replay_copies(
                        priority_replay,
                        episode_transitions,
                        1,
                    )
            state = next_state

            for _ in range(args.updates_per_step):
                recent_losses.append(
                    update_q_network(
                        online,
                        target,
                        replay,
                        priority_replay,
                        args.near_frontier_sample_fraction,
                        effective_actions,
                        embedding_optimizer,
                        dense_optimizer,
                        dense_parameters,
                        args.batch_size,
                        args.gamma,
                        args.anchor_weight,
                        args.conservative_weight,
                        args.grad_clip,
                        device,
                        rng,
                    )
                )
                if len(recent_losses) > 1000:
                    del recent_losses[:500]
                updates += 1
                if updates % args.target_update_every == 0:
                    target.load_state_dict(online.state_dict())

            if done:
                candidate = tuple(network)
                scalar = verify_scalar(args.n, candidate)
                if not scalar["valid"]:
                    raise RuntimeError(
                        "DQN environment and scalar verifier disagree"
                    )
                successes.setdefault(
                    candidate,
                    {
                        "n": args.n,
                        "length": len(candidate),
                        "valid": True,
                        "source": "suffix Double-DQN completion",
                        "candidate_sha256": network_sha256(candidate),
                        "actions": [
                            list(comparator) for comparator in candidate
                        ],
                    },
                )
                for orientation in (
                    candidate,
                    mirror_network(args.n, candidate),
                ):
                    if orientation not in parent_set:
                        parent_set.add(orientation)
                        parents.append(orientation)
                if (
                    best_success_length is None
                    or len(candidate) < best_success_length
                ):
                    best_success_length = len(candidate)
                success = True
                if len(candidate) <= args.record_length:
                    write_artifacts(episode + 1)
                    print(
                        "RECORD CANDIDATE FOUND "
                        f"episode={episode + 1} length={len(candidate)} "
                        f"hash={network_sha256(candidate)}",
                        flush=True,
                    )
                    return 10
                break
            if truncated:
                break

        if (episode + 1) % args.log_every == 0:
            means = (
                np.mean(np.asarray(recent_losses), axis=0)
                if recent_losses
                else np.zeros(3)
            )
            print(
                "episode={} curriculum_min={} epsilon={:.4f} "
                "replay={} priority_replay={} updates={} successes={} "
                "best_success_length={} "
                "frontier_masks={} frontier_genotypes={} "
                "best_frontier={} best_truncated={} "
                "loss={:.5f} td={:.5f} anchor={:.5f} last_success={}".format(
                    episode + 1,
                    curriculum_min,
                    epsilon,
                    len(replay),
                    len(priority_replay),
                    updates,
                    len(successes),
                    best_success_length,
                    len(frontier),
                    sum(len(bucket) for bucket in frontier.values()),
                    best_frontier,
                    best_truncated,
                    means[0],
                    means[1],
                    means[2],
                    success,
                ),
                flush=True,
            )
        if (episode + 1) % args.save_every == 0:
            write_artifacts(episode + 1)

    write_artifacts(args.episodes)
    print(
        f"episodes={args.episodes} successes={len(successes)} "
        f"best_success={best_success_length} frontier_masks={len(frontier)} "
        "frontier_genotypes="
        f"{sum(len(bucket) for bucket in frontier.values())} "
        f"best_frontier={best_frontier} updates={updates}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
