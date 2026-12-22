#!/usr/bin/env python3
"""Warm-start a set-valued Q policy and use it to complete sorting networks."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import multiprocessing
import random
from pathlib import Path
from typing import Iterable, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from verifier import load_networks, score_bit_parallel, verify_scalar

Comparator = Tuple[int, int]
Network = Tuple[Comparator, ...]


def comparator_table(n: int) -> list[Comparator]:
    return [
        (left, right)
        for left in range(n)
        for right in range(left + 1, n)
    ]


def apply_comparator(
    state: np.ndarray, comparator: Comparator
) -> np.ndarray:
    left, right = comparator
    swap = (((state >> left) & 1) == 0) & (
        ((state >> right) & 1) == 1
    )
    if not np.any(swap):
        return state
    output = state.copy()
    output[swap] ^= (1 << left) | (1 << right)
    return np.unique(output)


def sorted_state(n: int, state: np.ndarray) -> bool:
    return len(state) == n + 1 and bool(
        np.all((state & (state + 1)) == 0)
    )


def inversion_count_table(n: int) -> np.ndarray:
    """Return the thesis inversion statistic for every binary output."""

    values = np.arange(1 << n, dtype=np.uint32)
    counts = np.zeros(1 << n, dtype=np.uint16)
    for left in range(n):
        left_zero = ((values >> left) & 1) == 0
        for right in range(left + 1, n):
            counts += (
                left_zero & (((values >> right) & 1) == 1)
            ).astype(np.uint16)
    return counts


def state_inversion_potential(
    state: np.ndarray,
    inversion_counts: np.ndarray,
) -> float:
    """A zero-at-goal potential derived from the thesis dense reward."""

    inversion_mass = int(
        inversion_counts[state.astype(np.int64, copy=False)].sum(
            dtype=np.uint64
        )
    )
    return -math.log2(1.0 + inversion_mass)


@functools.lru_cache(maxsize=None)
def comparator_inversion_words(
    comparators: tuple[Comparator, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute compact action masks for every binary output.

    A comparator is effective for a reachable-state set exactly when at
    least one output has a zero at its left endpoint and a one at its right
    endpoint.  Packing those predicates into uint64 words makes each mask
    query linear in the number of reachable outputs rather than in
    ``outputs * comparators``.
    """

    n = 1 + max(
        endpoint for comparator in comparators for endpoint in comparator
    )
    values = np.arange(1 << n, dtype=np.uint32)
    action_words = np.zeros(
        (1 << n, (len(comparators) + 63) // 64),
        dtype=np.uint64,
    )
    for action, (left, right) in enumerate(comparators):
        inverted = (
            (((values >> left) & 1) == 0)
            & (((values >> right) & 1) == 1)
        )
        action_words[inverted, action // 64] |= (
            np.uint64(1) << np.uint64(action % 64)
        )
    action_indices = np.arange(len(comparators))
    return (
        action_words,
        action_indices // 64,
        np.left_shift(
            np.uint64(1),
            (action_indices % 64).astype(np.uint64),
        ),
    )


def effective_action_mask(
    state: np.ndarray,
    comparators: Sequence[Comparator],
) -> np.ndarray:
    """Return exactly the comparators that change this reachable-state set."""

    action_words, word_indices, bit_masks = comparator_inversion_words(
        tuple(comparators)
    )
    present_words = np.bitwise_or.reduce(
        action_words[state.astype(np.intp, copy=False)],
        axis=0,
        initial=np.uint64(0),
    )
    return (present_words[word_indices] & bit_masks) != 0


def mirror_network(n: int, network: Sequence[Comparator]) -> Network:
    return tuple(
        (n - 1 - right, n - 1 - left) for left, right in network
    )


def commute_variant(
    network: Sequence[Comparator], rng: random.Random, attempts: int
) -> Network:
    variant = list(network)
    for _ in range(attempts):
        position = rng.randrange(len(variant) - 1)
        first = variant[position]
        second = variant[position + 1]
        if set(first).isdisjoint(second):
            variant[position], variant[position + 1] = second, first
    return tuple(variant)


def network_sha256(network: Sequence[Comparator]) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def failure_mask_sha256(failure_mask: int, n: int) -> str:
    return hashlib.sha256(
        failure_mask.to_bytes((1 << n) // 8, byteorder="little")
    ).hexdigest()


class SetQNetwork(nn.Module):
    """The thesis set Q-network with optional exact state summary features."""

    supported_state_features = ("cardinality", "inversion")
    supported_pooling = ("mean", "attention")

    def __init__(
        self,
        n: int,
        embed_dim: int,
        hidden_dims: Sequence[int],
        state_features: Sequence[str] = (),
        pooling: str = "mean",
    ):
        super().__init__()
        self.n = n
        self.embed_dim = embed_dim
        self.hidden_dims = list(hidden_dims)
        self.state_features = list(state_features)
        self.pooling = pooling
        if self.pooling not in self.supported_pooling:
            raise ValueError(f"unsupported pooling mode: {self.pooling}")
        unknown = set(self.state_features) - set(
            self.supported_state_features
        )
        if unknown:
            raise ValueError(
                f"unsupported state features: {sorted(unknown)}"
            )
        self.embedding = nn.EmbeddingBag(
            (1 << n) + 1,
            embed_dim,
            mode="mean",
            sparse=True,
        )
        if self.pooling == "attention":
            # A single learned query is the lightweight attention encoder
            # proposed in the thesis.  It is linear in the number of reachable
            # substates, unlike self-attention, and preserves sparse embedding
            # gradients for the 2**n token table.
            self.attention_query = nn.Parameter(
                torch.empty(embed_dim)
            )
            nn.init.normal_(
                self.attention_query,
                mean=0.0,
                std=1.0 / math.sqrt(embed_dim),
            )
        else:
            self.register_parameter("attention_query", None)
        if "inversion" in self.state_features:
            values = np.arange(1 << n, dtype=np.uint32)
            inversion_counts = np.zeros(1 << n, dtype=np.float32)
            for left in range(n):
                left_zero = ((values >> left) & 1) == 0
                for right in range(left + 1, n):
                    inversion_counts += (
                        left_zero & (((values >> right) & 1) == 1)
                    ).astype(np.float32)
            inversion_counts = np.concatenate(
                (inversion_counts, np.zeros(1, dtype=np.float32))
            )
            self.inversion_pool = nn.EmbeddingBag.from_pretrained(
                torch.from_numpy(inversion_counts[:, None]),
                freeze=True,
                mode="sum",
            )
        else:
            self.inversion_pool = None
        layers: list[nn.Module] = []
        width = embed_dim + len(self.state_features)
        for hidden in hidden_dims:
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()
        self.linear_proj = nn.Linear(width, math.comb(n, 2))

    def dense_parameters(self) -> list[nn.Parameter]:
        parameters = list(self.mlp.parameters()) + list(
            self.linear_proj.parameters()
        )
        if self.attention_query is not None:
            parameters.append(self.attention_query)
        return parameters

    def pool(
        self, tokens: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        if self.pooling == "mean":
            return self.embedding(tokens, offsets)

        ends = torch.cat(
            (
                offsets[1:],
                offsets.new_tensor([tokens.numel()]),
            )
        )
        lengths = ends - offsets
        batch_size = offsets.numel()
        bag_ids = torch.repeat_interleave(
            torch.arange(
                batch_size, device=tokens.device, dtype=torch.long
            ),
            lengths,
            output_size=tokens.numel(),
        )
        embedded = nn.functional.embedding(
            tokens,
            self.embedding.weight,
            sparse=True,
        )
        logits = (
            embedded * self.attention_query.to(embedded.dtype)
        ).sum(dim=1) / math.sqrt(self.embed_dim)
        maxima = torch.full(
            (batch_size,),
            -torch.inf,
            device=logits.device,
            dtype=logits.dtype,
        )
        maxima.scatter_reduce_(
            0, bag_ids, logits, reduce="amax", include_self=True
        )
        weights = torch.exp(logits - maxima[bag_ids])
        normalizers = torch.zeros_like(maxima)
        normalizers.scatter_add_(0, bag_ids, weights)
        weights = weights / normalizers[bag_ids]
        pooled = embedded.new_zeros((batch_size, self.embed_dim))
        pooled.index_add_(0, bag_ids, embedded * weights.unsqueeze(1))
        return pooled

    def forward(
        self, tokens: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        pooled = self.pool(tokens, offsets)
        if self.state_features:
            ends = torch.cat(
                (
                    offsets[1:],
                    offsets.new_tensor([tokens.numel()]),
                )
            )
            lengths = ends - offsets
            features = []
            for feature in self.state_features:
                if feature == "cardinality":
                    value = torch.log2(
                        lengths.float() / float(self.n + 1)
                    ).clamp_min_(0.0) / float(self.n)
                elif feature == "inversion":
                    assert self.inversion_pool is not None
                    inversion_mass = self.inversion_pool(
                        tokens, offsets
                    ).squeeze(1)
                    value = torch.log2(1.0 + inversion_mass) / float(
                        2 * self.n
                    )
                else:  # Guarded in __init__; keeps type checkers honest.
                    raise RuntimeError(f"unexpected feature {feature}")
                features.append(value)
            pooled = torch.cat(
                (
                    pooled,
                    torch.stack(features, dim=1).to(pooled.dtype),
                ),
                dim=1,
            )
        return self.linear_proj(self.mlp(pooled))


def parse_state_features(value: str) -> list[str]:
    features = [item.strip() for item in value.split(",") if item.strip()]
    if len(features) != len(set(features)):
        raise ValueError("state features must not be repeated")
    unknown = set(features) - set(SetQNetwork.supported_state_features)
    if unknown:
        raise ValueError(f"unsupported state features: {sorted(unknown)}")
    return features


def load_compatible_model_state(
    model: SetQNetwork,
    source_state: dict[str, torch.Tensor],
    source_n: int | None = None,
) -> list[str]:
    """Load a checkpoint while allowing features or input count to grow.

    State tokens whose new high input bit is zero have the same integer
    encoding at n+1, so their learned embeddings transfer exactly.  Output
    rows are remapped by comparator pair because action indices shift when a
    new rightmost channel is introduced.
    """

    target_state = model.state_dict()
    upgraded = []
    if source_n is None:
        embedding = source_state.get("embedding.weight")
        if embedding is not None:
            source_n = int(math.log2(embedding.shape[0] - 1))
    input_count_changed = source_n is not None and source_n != model.n
    source_actions = (
        comparator_table(source_n) if input_count_changed else []
    )
    target_action_ids = (
        {
            comparator: index
            for index, comparator in enumerate(comparator_table(model.n))
        }
        if input_count_changed
        else {}
    )
    for key, source in source_state.items():
        target = target_state.get(key)
        if target is None:
            continue
        if target.shape == source.shape:
            target_state[key] = source
            continue
        if (
            input_count_changed
            and key in ("embedding.weight", "inversion_pool.weight")
            and target.ndim == 2
            and source.ndim == 2
            and target.shape[0] > source.shape[0]
            and target.shape[1] == source.shape[1]
        ):
            expanded = target.clone()
            old_state_count = (1 << int(source_n))
            expanded[:old_state_count] = source[:old_state_count]
            # EmbeddingBag uses the last row as the empty-state sentinel.
            expanded[-1] = source[-1]
            target_state[key] = expanded
            upgraded.append(key)
            continue
        if (
            input_count_changed
            and key in ("linear_proj.weight", "linear_proj.bias")
            and target.shape[0] > source.shape[0]
        ):
            expanded = target.clone()
            for source_index, comparator in enumerate(source_actions):
                target_index = target_action_ids[comparator]
                if source.ndim == 2:
                    if target.shape[1] < source.shape[1]:
                        raise RuntimeError(
                            f"cannot shrink transferred action head {key}"
                        )
                    expanded[target_index, : source.shape[1]] = source[
                        source_index
                    ]
                    if target.shape[1] > source.shape[1]:
                        expanded[
                            target_index, source.shape[1] :
                        ] = 0
                else:
                    expanded[target_index] = source[source_index]
            target_state[key] = expanded
            upgraded.append(key)
            continue
        if (
            key in ("mlp.0.weight", "linear_proj.weight")
            and target.ndim == 2
            and source.ndim == 2
            and target.shape[0] == source.shape[0]
            and target.shape[1] >= source.shape[1]
        ):
            expanded = target.clone()
            expanded[:, : source.shape[1]] = source
            expanded[:, source.shape[1] :] = 0
            target_state[key] = expanded
            upgraded.append(key)
            continue
        raise RuntimeError(
            f"incompatible checkpoint tensor {key}: "
            f"source={tuple(source.shape)} target={tuple(target.shape)}"
        )
    model.load_state_dict(target_state)
    return upgraded


def verified_parent_networks(
    paths: Iterable[Path],
    n: int,
    length: int,
    scalar: bool = False,
    source_count: int | None = None,
    trusted: bool = False,
) -> list[Network]:
    unique = set()
    for path in paths:
        for network in load_networks(path, n):
            candidate = tuple(network)
            if len(candidate) != length:
                raise RuntimeError(
                    f"{path} contains a length-{len(candidate)} network"
                )
            unique.add(candidate)
    parents = sorted(unique)
    if source_count:
        parents = parents[:source_count]
    if trusted:
        return parents
    for parent in parents:
        score = score_bit_parallel(n, parent)
        if not score["valid"]:
            raise RuntimeError("parent corpus contains an invalid network")
        if scalar and not verify_scalar(n, parent)["valid"]:
            raise RuntimeError(
                "parent corpus fails independent scalar verification"
            )
    return parents


def demonstration_trajectory(
    task: tuple[int, Network, int],
) -> tuple[Network, list[np.ndarray]]:
    n, network, minimum_position = task
    state_dtype = np.uint16 if n <= 15 else np.uint32
    state = np.arange(1 << n, dtype=state_dtype)
    states = []
    for position, comparator in enumerate(network):
        if position >= minimum_position:
            states.append(state)
        state = apply_comparator(state, comparator)
    if not sorted_state(n, state):
        raise RuntimeError("demonstration stopped before a sorted state")
    return network, states


def demonstration_trajectory_batch(
    task: tuple[int, tuple[Network, ...], int],
) -> list[tuple[Network, list[np.ndarray]]]:
    """Replay a sorted batch while reusing every exact common-prefix state."""

    n, networks, minimum_position = task
    state_dtype = np.uint16 if n <= 15 else np.uint32
    previous: Network = ()
    # cache[position] is the reachable state immediately before the
    # comparator at that position in ``previous``.
    cache = [np.arange(1 << n, dtype=state_dtype)]
    results = []
    for network in networks:
        common = 0
        common_limit = min(len(previous), len(network))
        while (
            common < common_limit
            and previous[common] == network[common]
        ):
            common += 1
        states_by_position = cache[: common + 1]
        state = states_by_position[-1]
        for comparator in network[common:]:
            state = apply_comparator(state, comparator)
            states_by_position.append(state)
        if not sorted_state(n, state):
            raise RuntimeError("demonstration stopped before a sorted state")
        results.append(
            (
                network,
                states_by_position[
                    minimum_position : len(network)
                ],
            )
        )
        previous = network
        cache = states_by_position
    return results


def build_demonstrations(args: argparse.Namespace) -> int:
    parents = verified_parent_networks(
        args.parents,
        args.n,
        args.parent_length,
        args.scalar_parents,
        args.source_count,
        trusted=args.trusted_parents,
    )
    rng = random.Random(args.seed)
    variants = set()
    for parent in parents:
        for orientation in (parent, mirror_network(args.n, parent)):
            variants.add(orientation)
            for _ in range(args.commuted_variants):
                variants.add(
                    commute_variant(
                        orientation,
                        rng,
                        args.commutation_attempts,
                    )
                )

    comparators = tuple(comparator_table(args.n))
    comparator_ids = {
        comparator: identifier
        for identifier, comparator in enumerate(comparators)
    }
    chunks = []
    actions = []
    returns = []
    action_sets: list[set[int]] = []
    trajectories = []
    unique_states: dict[
        tuple[int, bytes], dict[str, object]
    ] = {}
    transition_count = 0

    def append_trajectory(
        result: tuple[Network, list[np.ndarray]],
    ) -> None:
        nonlocal transition_count
        network, states = result
        first_sample = len(actions)
        for offset, state in enumerate(states):
            position = args.minimum_position + offset
            action = comparator_ids[network[position]]
            target_return = -(len(network) - position)
            transition_count += 1
            if args.deduplicate_states:
                key = (len(state), state.tobytes())
                entry = unique_states.get(key)
                if entry is None:
                    unique_states[key] = {
                        "state": state,
                        "action": action,
                        "return": target_return,
                        "actions": {action},
                    }
                else:
                    acceptable = entry["actions"]
                    assert isinstance(acceptable, set)
                    acceptable.add(action)
                    if target_return > int(entry["return"]):
                        entry["action"] = action
                        entry["return"] = target_return
            else:
                chunks.append(state)
                actions.append(action)
                returns.append(target_return)
                action_sets.append({action})
        if not args.deduplicate_states:
            trajectories.append(
                (first_sample, len(network) - args.minimum_position)
            )

    ordered_variants = sorted(variants)
    batches = [
        tuple(
            ordered_variants[
                start : start + args.trajectory_batch_size
            ]
        )
        for start in range(
            0, len(ordered_variants), args.trajectory_batch_size
        )
    ]
    tasks = [
        (args.n, batch, args.minimum_position) for batch in batches
    ]
    if args.workers == 1:
        for task in tasks:
            for result in demonstration_trajectory_batch(task):
                append_trajectory(result)
    else:
        with multiprocessing.Pool(args.workers) as pool:
            for batch_results in pool.imap(
                demonstration_trajectory_batch, tasks, chunksize=1
            ):
                for result in batch_results:
                    append_trajectory(result)

    if args.deduplicate_states:
        for entry in unique_states.values():
            state = entry["state"]
            acceptable = entry["actions"]
            assert isinstance(state, np.ndarray)
            assert isinstance(acceptable, set)
            chunks.append(state)
            actions.append(int(entry["action"]))
            returns.append(int(entry["return"]))
            action_sets.append(acceptable)
    else:
        # Multiple trajectories may reach the same state; preserve the old
        # sampling weights while allowing every demonstrated continuation.
        demonstrated_actions: dict[
            tuple[int, bytes], set[int]
        ] = {}
        state_keys = []
        for state, action in zip(chunks, actions):
            key = (
                len(state),
                hashlib.blake2b(state, digest_size=16).digest(),
            )
            state_keys.append(key)
            demonstrated_actions.setdefault(key, set()).add(action)
        action_sets = [
            demonstrated_actions[key] for key in state_keys
        ]

    offsets = [0]
    for state in chunks:
        offsets.append(offsets[-1] + len(state))
    flat_states = np.concatenate(chunks)
    policy_targets = np.zeros(
        (len(actions), len(comparators)), dtype=np.uint8
    )
    for index, acceptable in enumerate(action_sets):
        policy_targets[index, list(acceptable)] = 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        states=flat_states,
        offsets=np.asarray(offsets, dtype=np.uint64),
        actions=np.asarray(actions, dtype=np.uint16),
        returns=np.asarray(returns, dtype=np.float32),
        policy_targets=policy_targets,
        trajectories=np.asarray(trajectories, dtype=np.uint32),
        original_transitions=np.asarray(
            [transition_count], dtype=np.uint64
        ),
        deduplicated_states=np.asarray(
            [len(actions) if args.deduplicate_states else 0],
            dtype=np.uint64,
        ),
        n=np.asarray([args.n], dtype=np.uint8),
        parent_length=np.asarray(
            [args.parent_length], dtype=np.uint16
        ),
        minimum_position=np.asarray(
            [args.minimum_position], dtype=np.uint16
        ),
    )
    print(
        "parents={} variants={} workers={} trajectory_batch_size={} minimum_position={} transitions={} samples={} unique_states={} "
        "state_tokens={} dataset_mib={:.1f} output={}".format(
            len(parents),
            len(variants),
            args.workers,
            args.trajectory_batch_size,
            args.minimum_position,
            transition_count,
            len(actions),
            (
                len(actions)
                if args.deduplicate_states
                else len(demonstrated_actions)
            ),
            len(flat_states),
            args.output.stat().st_size / (1024 * 1024),
            args.output,
        ),
        flush=True,
    )
    return 0


def pack_samples(
    states: np.ndarray,
    offsets: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    pieces = [
        states[offsets[index] : offsets[index + 1]]
        for index in indices
    ]
    lengths = np.fromiter(
        (len(piece) for piece in pieces),
        dtype=np.int64,
        count=len(pieces),
    )
    batch_offsets = np.zeros(len(pieces), dtype=np.int64)
    if len(pieces) > 1:
        batch_offsets[1:] = np.cumsum(lengths[:-1])
    tokens = np.concatenate(pieces).astype(np.int64, copy=False)
    return (
        torch.as_tensor(tokens, device=device, dtype=torch.long),
        torch.as_tensor(
            batch_offsets, device=device, dtype=torch.long
        ),
    )


@torch.no_grad()
def evaluate_policy(
    model: SetQNetwork,
    states: np.ndarray,
    offsets: np.ndarray,
    actions: np.ndarray,
    returns: np.ndarray,
    policy_targets: np.ndarray | None,
    indices: np.ndarray,
    batch_size: int,
    policy_weight: float,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_acceptable = 0
    total = 0
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        tokens, batch_offsets = pack_samples(
            states, offsets, batch_indices, device
        )
        targets = torch.as_tensor(
            actions[batch_indices].astype(np.int64),
            device=device,
        )
        target_returns = torch.as_tensor(
            returns[batch_indices],
            device=device,
        )
        acceptable_targets = None
        if policy_targets is not None:
            acceptable_targets = torch.as_tensor(
                policy_targets[batch_indices].astype(
                    np.float32, copy=False
                ),
                device=device,
            )
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            q_values = model(tokens, batch_offsets)
            chosen = q_values.gather(
                1, targets.unsqueeze(1)
            ).squeeze(1)
            return_loss = nn.functional.smooth_l1_loss(
                chosen.float(), target_returns
            )
            if acceptable_targets is None:
                policy_loss = nn.functional.cross_entropy(
                    q_values.float(), targets
                )
            else:
                target_distribution = (
                    acceptable_targets
                    / acceptable_targets.sum(dim=1, keepdim=True)
                )
                policy_loss = -(
                    target_distribution
                    * nn.functional.log_softmax(
                        q_values.float(), dim=1
                    )
                ).sum(dim=1).mean()
            loss = return_loss + policy_weight * policy_loss
        total_loss += float(loss.item()) * len(batch_indices)
        total_correct += int(
            (q_values.argmax(dim=1) == targets).sum().item()
        )
        if acceptable_targets is not None:
            predicted = q_values.argmax(dim=1, keepdim=True)
            total_acceptable += int(
                acceptable_targets.gather(
                    1, predicted
                ).sum().item()
            )
        else:
            total_acceptable = total_correct
        total += len(batch_indices)
    if total == 0:
        raise RuntimeError("cannot evaluate an empty policy split")
    return {
        "loss": total_loss / total,
        "demonstration_accuracy": total_correct / total,
        "acceptable_action_accuracy": total_acceptable / total,
    }


def save_model(
    path: Path,
    model: SetQNetwork,
    embedding_optimizer: torch.optim.Optimizer,
    dense_optimizer: torch.optim.Optimizer,
    epoch: int,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "n": model.n,
            "embed_dim": model.embed_dim,
            "hidden_dims": model.hidden_dims,
            "state_features": model.state_features,
            "pooling": model.pooling,
            "model_state_dict": model.state_dict(),
            "embedding_optimizer_state_dict":
                embedding_optimizer.state_dict(),
            "dense_optimizer_state_dict":
                dense_optimizer.state_dict(),
            "epoch": epoch,
            "source_dataset": str(args.dataset),
        },
        path,
    )


def train_policy(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    data = np.load(args.dataset, mmap_mode="r")
    n = int(data["n"][0])
    states = data["states"]
    offsets = data["offsets"]
    actions = data["actions"]
    returns = data["returns"]
    policy_targets = (
        data["policy_targets"]
        if "policy_targets" in data.files
        else None
    )
    hidden_dims = [int(value) for value in args.hidden_dims.split(",")]
    state_features = parse_state_features(args.state_features)
    model = SetQNetwork(
        n,
        args.embed_dim,
        hidden_dims,
        state_features,
        pooling=args.pooling,
    ).to(device)
    embedding_optimizer = torch.optim.SparseAdam(
        model.embedding.parameters(), lr=args.learning_rate
    )
    dense_parameters = model.dense_parameters()
    dense_optimizer = torch.optim.AdamW(
        dense_parameters, lr=args.learning_rate
    )
    first_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        checkpoint_n = int(checkpoint["n"])
        checkpoint_features = list(
            checkpoint.get("state_features", [])
        )
        checkpoint_pooling = checkpoint.get("pooling", "mean")
        upgraded = load_compatible_model_state(
            model,
            checkpoint["model_state_dict"],
            source_n=checkpoint_n,
        )
        architecture_upgrade = (
            checkpoint_n != n
            or checkpoint_features != state_features
            or checkpoint_pooling != args.pooling
        )
        if architecture_upgrade:
            print(
                "upgraded checkpoint n={} -> {} state_features={} -> {} "
                "pooling={} -> {} expanded={}".format(
                    checkpoint_n,
                    n,
                    checkpoint_features,
                    state_features,
                    checkpoint_pooling,
                    args.pooling,
                    upgraded,
                ),
                flush=True,
            )
        if (
            not architecture_upgrade
            and "embedding_optimizer_state_dict" in checkpoint
        ):
            embedding_optimizer.load_state_dict(
                checkpoint["embedding_optimizer_state_dict"]
            )
        if (
            not architecture_upgrade
            and "dense_optimizer_state_dict" in checkpoint
        ):
            dense_optimizer.load_state_dict(
                checkpoint["dense_optimizer_state_dict"]
            )
        if not architecture_upgrade:
            first_epoch = int(checkpoint.get("epoch", 0)) + 1

    if not 0 <= args.validation_fraction < 1:
        raise ValueError("--validation-fraction must lie in [0, 1)")
    all_indices = np.arange(len(actions))
    validation_indices = np.asarray([], dtype=np.int64)
    if args.validation_fraction:
        split_rng = np.random.default_rng(args.seed)
        split_order = split_rng.permutation(all_indices)
        validation_count = max(
            1, round(len(split_order) * args.validation_fraction)
        )
        if validation_count >= len(split_order):
            raise ValueError("validation split leaves no training samples")
        validation_indices = np.sort(split_order[:validation_count])
        all_indices = np.sort(split_order[validation_count:])
    print(
        "training_samples={} validation_samples={}".format(
            len(all_indices), len(validation_indices)
        ),
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    best_validation_key: tuple[float, float] | None = None
    if len(validation_indices):
        baseline = evaluate_policy(
            model,
            states,
            offsets,
            actions,
            returns,
            policy_targets,
            validation_indices,
            args.batch_size,
            args.policy_weight,
            device,
        )
        print(
            "epoch={} baseline_validation_loss={:.6f} "
            "baseline_validation_demonstration_accuracy={:.4f} "
            "baseline_validation_acceptable_action_accuracy={:.4f}".format(
                first_epoch - 1,
                baseline["loss"],
                baseline["demonstration_accuracy"],
                baseline["acceptable_action_accuracy"],
            ),
            flush=True,
        )
        best_validation_key = (
            baseline["acceptable_action_accuracy"],
            -baseline["loss"],
        )
        save_model(
            args.output_dir / "best_validation.pt",
            model,
            embedding_optimizer,
            dense_optimizer,
            first_epoch - 1,
            args,
        )
    for epoch in range(first_epoch, args.epochs + 1):
        rng.shuffle(all_indices)
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_acceptable = 0
        total = 0
        for start in range(0, len(all_indices), args.batch_size):
            indices = all_indices[start : start + args.batch_size]
            tokens, batch_offsets = pack_samples(
                states, offsets, indices, device
            )
            targets = torch.as_tensor(
                actions[indices].astype(np.int64),
                device=device,
            )
            target_returns = torch.as_tensor(
                returns[indices],
                device=device,
            )
            acceptable_targets = None
            if policy_targets is not None:
                acceptable_targets = torch.as_tensor(
                    policy_targets[indices].astype(
                        np.float32, copy=False
                    ),
                    device=device,
                )
            embedding_optimizer.zero_grad(set_to_none=True)
            dense_optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                q_values = model(tokens, batch_offsets)
                chosen = q_values.gather(
                    1, targets.unsqueeze(1)
                ).squeeze(1)
                return_loss = nn.functional.smooth_l1_loss(
                    chosen.float(), target_returns
                )
                if acceptable_targets is None:
                    policy_loss = nn.functional.cross_entropy(
                        q_values.float(), targets
                    )
                else:
                    target_distribution = (
                        acceptable_targets
                        / acceptable_targets.sum(
                            dim=1, keepdim=True
                        )
                    )
                    policy_loss = -(
                        target_distribution
                        * nn.functional.log_softmax(
                            q_values.float(), dim=1
                        )
                    ).sum(dim=1).mean()
                loss = return_loss + args.policy_weight * policy_loss
            loss.backward()
            nn.utils.clip_grad_norm_(dense_parameters, args.grad_clip)
            embedding_optimizer.step()
            dense_optimizer.step()
            total_loss += float(loss.item()) * len(indices)
            total_correct += int(
                (q_values.argmax(dim=1) == targets).sum().item()
            )
            if acceptable_targets is not None:
                predicted = q_values.argmax(dim=1, keepdim=True)
                total_acceptable += int(
                    acceptable_targets.gather(
                        1, predicted
                    ).sum().item()
                )
            else:
                total_acceptable = total_correct
            total += len(indices)

        print(
            "epoch={} loss={:.6f} demonstration_accuracy={:.4f} "
            "acceptable_action_accuracy={:.4f}".format(
                epoch,
                total_loss / total,
                total_correct / total,
                total_acceptable / total,
            ),
            flush=True,
        )
        if len(validation_indices):
            validation = evaluate_policy(
                model,
                states,
                offsets,
                actions,
                returns,
                policy_targets,
                validation_indices,
                args.batch_size,
                args.policy_weight,
                device,
            )
            print(
                "epoch={} validation_loss={:.6f} "
                "validation_demonstration_accuracy={:.4f} "
                "validation_acceptable_action_accuracy={:.4f}".format(
                    epoch,
                    validation["loss"],
                    validation["demonstration_accuracy"],
                    validation["acceptable_action_accuracy"],
                ),
                flush=True,
            )
            validation_key = (
                validation["acceptable_action_accuracy"],
                -validation["loss"],
            )
            if (
                best_validation_key is None
                or validation_key > best_validation_key
            ):
                best_validation_key = validation_key
                save_model(
                    args.output_dir / "best_validation.pt",
                    model,
                    embedding_optimizer,
                    dense_optimizer,
                    epoch,
                    args,
                )
        model.train()
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_model(
                args.output_dir / f"checkpoint_epoch{epoch}.pt",
                model,
                embedding_optimizer,
                dense_optimizer,
                epoch,
                args,
            )
        save_model(
            args.output_dir / "latest.pt",
            model,
            embedding_optimizer,
            dense_optimizer,
            epoch,
            args,
        )
    return 0


def load_model(
    path: Path, device: torch.device
) -> tuple[SetQNetwork, dict]:
    # Training checkpoints contain two optimizer states that inference never
    # uses. Loading the archive directly onto CUDA needlessly leaves those
    # tensors in the caching allocator for the lifetime of every sampler.
    # Stage on CPU, copy only model weights, and return lightweight metadata.
    checkpoint = torch.load(path, map_location="cpu")
    model = SetQNetwork(
        int(checkpoint["n"]),
        int(checkpoint["embed_dim"]),
        checkpoint["hidden_dims"],
        checkpoint.get("state_features", []),
        checkpoint.get("pooling", "mean"),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    metadata = {
        key: value
        for key, value in checkpoint.items()
        if key
        not in {
            "model_state_dict",
            "embedding_optimizer_state_dict",
            "dense_optimizer_state_dict",
        }
    }
    return model, metadata


@torch.no_grad()
def combine_policy_values(
    member_values: torch.Tensor,
    normalization: str = "none",
    disagreement_weight: float = 0.0,
) -> torch.Tensor:
    """Combine model Q-values without letting checkpoint scale dominate.

    ``member_values`` has shape ``(models, ..., actions)``.  Per-state
    z-score normalization is useful when an imitation-policy checkpoint and
    an online-DQN checkpoint have learned different affine Q scales.  The
    optional population standard deviation is an optimistic ensemble bonus
    that exposes actions on which independently trained policies disagree.
    """

    if member_values.ndim < 2 or member_values.shape[0] < 1:
        raise ValueError("member Q-values must include models and actions")
    values = member_values.float()
    if normalization == "zscore":
        means = values.mean(dim=-1, keepdim=True)
        scales = values.std(
            dim=-1, correction=0, keepdim=True
        ).clamp_min_(1e-6)
        values = (values - means) / scales
    elif normalization != "none":
        raise ValueError(
            f"unsupported ensemble normalization: {normalization}"
        )
    combined = values.mean(dim=0)
    if disagreement_weight and values.shape[0] > 1:
        combined = combined + disagreement_weight * values.std(
            dim=0, correction=0
        )
    return combined


@torch.no_grad()
def policy_values(
    models: Sequence[SetQNetwork],
    state: np.ndarray,
    device: torch.device,
    ensemble_normalization: str = "none",
    ensemble_disagreement_weight: float = 0.0,
) -> np.ndarray:
    tokens = torch.as_tensor(
        state.astype(np.int64, copy=False),
        device=device,
        dtype=torch.long,
    )
    offsets = torch.zeros(1, device=device, dtype=torch.long)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        values = combine_policy_values(
            torch.stack(
                [model(tokens, offsets)[0] for model in models]
            ),
            ensemble_normalization,
            ensemble_disagreement_weight,
        )
    return values.float().cpu().numpy()


@torch.no_grad()
def batch_policy_values(
    models: Sequence[SetQNetwork],
    states: Sequence[np.ndarray],
    device: torch.device,
    ensemble_normalization: str = "none",
    ensemble_disagreement_weight: float = 0.0,
    return_member_values: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray([len(state) for state in states], dtype=np.int64)
    offsets = np.zeros(len(states), dtype=np.int64)
    if len(states) > 1:
        offsets[1:] = np.cumsum(lengths[:-1])
    tokens = np.concatenate(states).astype(np.int64, copy=False)
    token_tensor = torch.as_tensor(
        tokens, device=device, dtype=torch.long
    )
    offset_tensor = torch.as_tensor(
        offsets, device=device, dtype=torch.long
    )
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        member_values = torch.stack(
            [
                model(token_tensor, offset_tensor)
                for model in models
            ]
        )
        values = combine_policy_values(
            member_values,
            ensemble_normalization,
            ensemble_disagreement_weight,
        )
    combined_output = values.float().cpu().numpy()
    if not return_member_values:
        return combined_output
    return (
        combined_output,
        member_values.float().cpu().numpy(),
    )


def select_beam_actions(
    values: np.ndarray,
    member_values: np.ndarray | None,
    beam_actions: int,
    actions_per_policy: int = 0,
    action_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Retain consensus actions plus each ensemble member's favorites.

    Ensemble averaging can suppress an action strongly preferred by one
    independently trained policy.  The optional member union preserves a
    bounded number of those dissenting actions while ranking every expanded
    path with the combined ensemble value.
    """

    available = (
        np.arange(len(values), dtype=np.int64)
        if action_mask is None
        else np.flatnonzero(action_mask)
    )
    if not len(available):
        return np.asarray([], dtype=np.int64)
    action_count = min(beam_actions, len(available))
    available_values = values[available]
    selected = set(
        int(available[index])
        for index in np.argpartition(
            available_values, -action_count
        )[-action_count:]
    )
    if actions_per_policy > 0 and member_values is not None:
        member_action_count = min(actions_per_policy, len(available))
        for policy_values in member_values:
            available_policy_values = policy_values[available]
            selected.update(
                int(available[index])
                for index in np.argpartition(
                    available_policy_values, -member_action_count
                )[-member_action_count:]
            )
    return np.asarray(
        sorted(selected, key=lambda action: (-values[action], action)),
        dtype=np.int64,
    )


def choose_action(
    values: np.ndarray,
    rng: np.random.Generator,
    epsilon: float,
    temperature: float,
    top_k: int,
) -> int:
    available = np.flatnonzero(np.isfinite(values))
    if not len(available):
        raise RuntimeError("no policy actions remain")
    if rng.random() < epsilon:
        return int(rng.choice(available))
    if temperature <= 0:
        return int(np.argmax(values))
    top_k = min(top_k, len(available))
    available_values = values[available]
    top = available[
        np.argpartition(available_values, -top_k)[-top_k:]
    ]
    logits = values[top] / temperature
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    return int(rng.choice(top, p=weights))


def initial_prefix(
    episode: int,
    mode: str,
    action_count: int,
    parents: Sequence[Network],
    comparators: Sequence[Comparator],
    rng: np.random.Generator,
    prefix_min: int,
    prefix_max: int,
    perturb_probability: float,
    perturbations: int,
    deletion_probability: float,
    deletions: int,
    parent_commutations: int,
) -> list[Comparator]:
    selected_mode = mode
    if mode == "mixed":
        selected_mode = "fixed2" if episode % 2 == 0 else "parent"
    if selected_mode == "fixed2":
        return [
            comparators[(episode // action_count) % action_count],
            comparators[episode % action_count],
        ]
    if selected_mode == "random":
        length = int(rng.integers(prefix_min, prefix_max + 1))
        return [
            comparators[int(rng.integers(action_count))]
            for _ in range(length)
        ]
    if selected_mode == "parent-grid":
        parent = parents[episode % len(parents)]
        maximum = min(prefix_max, len(parent))
        span = maximum - prefix_min + 1
        # Sweep from the deepest prefix down.  This tests the cheapest and
        # most constrained suffix replacements first, and makes partial runs
        # useful even when a large grid is interrupted.
        length = maximum - ((episode // len(parents)) % span)
    else:
        parent = parents[int(rng.integers(len(parents)))]
        maximum = min(prefix_max, len(parent))
        length = int(rng.integers(prefix_min, maximum + 1))
    if parent_commutations:
        parent = commute_variant(
            parent,
            random.Random(int(rng.integers(1 << 63))),
            parent_commutations,
        )
    prefix = list(parent[:length])
    if (
        prefix
        and deletions > 0
        and rng.random() < deletion_probability
    ):
        count = min(deletions, len(prefix))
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
        and perturbations > 0
        and rng.random() < perturb_probability
    ):
        count = min(perturbations, len(prefix))
        positions = rng.choice(len(prefix), size=count, replace=False)
        for position in positions:
            prefix[int(position)] = comparators[
                int(rng.integers(action_count))
            ]
    return prefix


def retain_beam_genotype(
    expanded: dict[
        bytes,
        dict[
            Network,
            tuple[float, Network, np.ndarray],
        ],
    ],
    state_key: bytes,
    candidate: tuple[float, Network, np.ndarray],
    per_state: int,
) -> None:
    """Retain structurally distinct paths to the same reachable state."""

    if per_state < 1:
        raise ValueError("per-state beam capacity must be positive")
    score, network, _state = candidate
    bucket = expanded.setdefault(state_key, {})
    old = bucket.get(network)
    if old is None or score > old[0]:
        bucket[network] = candidate
    if len(bucket) > per_state:
        worst = max(
            bucket,
            key=lambda retained_network: (
                -bucket[retained_network][0],
                retained_network,
            ),
        )
        del bucket[worst]


def beam_complete_batch(
    models: Sequence[SetQNetwork],
    initial_state: np.ndarray,
    prefixes: Sequence[Sequence[Comparator]],
    comparators: Sequence[Comparator],
    max_steps: int,
    beam_width: int,
    beam_actions: int,
    device: torch.device,
    capture_length: int | None = None,
    capture_count: int = 0,
    stop_at_capture: bool = False,
    score_mode: str = "cumulative-advantage",
    ensemble_normalization: str = "none",
    ensemble_disagreement_weight: float = 0.0,
    beam_genotypes_per_state: int = 1,
    beam_actions_per_policy: int = 0,
    inversion_counts: np.ndarray | None = None,
    beam_potential_weight: float = 0.0,
) -> list[tuple[Network, np.ndarray, list[Network]]]:
    """Complete independent beams while batching every policy forward pass."""

    beams: list[list[tuple[float, Network, np.ndarray]]] = []
    fallbacks: list[tuple[Network, np.ndarray]] = []
    captures: list[list[Network]] = [[] for _prefix in prefixes]
    results: list[
        tuple[Network, np.ndarray, list[Network]] | None
    ] = [None for _prefix in prefixes]
    for prefix in prefixes:
        state = initial_state
        effective_prefix = []
        for comparator in prefix:
            next_state = apply_comparator(state, comparator)
            if not np.array_equal(next_state, state):
                effective_prefix.append(comparator)
                state = next_state
        network = tuple(effective_prefix)
        beams.append([(0.0, network, state)])
        fallbacks.append((network, state))

    while any(result is None for result in results):
        state_batch = []
        slices: list[tuple[int, int, int]] = []
        for episode, beam in enumerate(beams):
            if results[episode] is not None:
                continue
            if not beam:
                network, state = fallbacks[episode]
                results[episode] = (
                    network,
                    state,
                    captures[episode],
                )
                continue
            if len(beam[0][1]) >= max_steps:
                best = beam[0]
                results[episode] = (
                    best[1],
                    best[2],
                    captures[episode],
                )
                continue
            begin = len(state_batch)
            state_batch.extend(item[2] for item in beam)
            slices.append((episode, begin, len(state_batch)))
        if not state_batch:
            break

        policy_output = batch_policy_values(
            models,
            state_batch,
            device,
            ensemble_normalization,
            ensemble_disagreement_weight,
            return_member_values=beam_actions_per_policy > 0,
        )
        if beam_actions_per_policy > 0:
            values_batch, member_values_batch = policy_output
        else:
            all_values = policy_output
            all_member_values = None
        if beam_actions_per_policy > 0:
            all_values = values_batch
            all_member_values = member_values_batch

        for episode, begin, end in slices:
            beam = beams[episode]
            episode_values = all_values[begin:end]
            episode_member_values = (
                None
                if all_member_values is None
                else all_member_values[:, begin:end, :]
            )
            expanded: dict[
                bytes,
                dict[
                    Network,
                    tuple[float, Network, np.ndarray],
                ],
            ] = {}
            completed = []
            for beam_index, (
                (score, network, state),
                values,
            ) in enumerate(zip(beam, episode_values)):
                current_potential = (
                    state_inversion_potential(state, inversion_counts)
                    if inversion_counts is not None
                    and beam_potential_weight
                    else 0.0
                )
                member_values = (
                    None
                    if episode_member_values is None
                    else episode_member_values[:, beam_index, :]
                )
                top_actions = select_beam_actions(
                    values,
                    member_values,
                    beam_actions,
                    beam_actions_per_policy,
                    effective_action_mask(state, comparators),
                )
                if not len(top_actions):
                    continue
                maximum = float(values[top_actions].max())
                for action in top_actions:
                    next_state = apply_comparator(
                        state, comparators[int(action)]
                    )
                    if np.array_equal(next_state, state):
                        continue
                    next_network = network + (
                        comparators[int(action)],
                    )
                    if score_mode == "q-value":
                        # A learned Q(s, a) estimates the complete remaining
                        # return, so compare it directly rather than
                        # accumulating earlier preferences.
                        next_score = float(values[action])
                    else:
                        next_score = (
                            score + float(values[action]) - maximum
                        )
                    if (
                        inversion_counts is not None
                        and beam_potential_weight
                    ):
                        next_score += beam_potential_weight * (
                            state_inversion_potential(
                                next_state, inversion_counts
                            )
                            - current_potential
                        )
                    if sorted_state(models[0].n, next_state):
                        completed.append(
                            (next_score, next_network, next_state)
                        )
                        continue
                    retain_beam_genotype(
                        expanded,
                        next_state.tobytes(),
                        (next_score, next_network, next_state),
                        beam_genotypes_per_state,
                    )
            if completed:
                best = max(completed, key=lambda item: item[0])
                results[episode] = (
                    best[1],
                    best[2],
                    captures[episode],
                )
                beams[episode] = []
                continue
            beam = sorted(
                (
                    candidate
                    for bucket in expanded.values()
                    for candidate in bucket.values()
                ),
                key=lambda item: (-item[0], item[1]),
            )[:beam_width]
            beams[episode] = beam
            if (
                capture_count > 0
                and capture_length is not None
                and beam
                and len(beam[0][1]) == capture_length
            ):
                captures[episode] = [
                    item[1] for item in beam[:capture_count]
                ]
                if stop_at_capture:
                    best = beam[0]
                    results[episode] = (
                        best[1],
                        best[2],
                        captures[episode],
                    )
                    beams[episode] = []

    if any(result is None for result in results):
        raise RuntimeError("batched beam search failed to finalize an episode")
    return [result for result in results if result is not None]


def beam_complete(
    models: Sequence[SetQNetwork],
    initial_state: np.ndarray,
    prefix: Sequence[Comparator],
    comparators: Sequence[Comparator],
    max_steps: int,
    beam_width: int,
    beam_actions: int,
    device: torch.device,
    capture_length: int | None = None,
    capture_count: int = 0,
    stop_at_capture: bool = False,
    score_mode: str = "cumulative-advantage",
    ensemble_normalization: str = "none",
    ensemble_disagreement_weight: float = 0.0,
    beam_genotypes_per_state: int = 1,
    beam_actions_per_policy: int = 0,
    inversion_counts: np.ndarray | None = None,
    beam_potential_weight: float = 0.0,
) -> tuple[Network, np.ndarray, list[Network]]:
    """Complete one beam through the same batched implementation."""

    return beam_complete_batch(
        models,
        initial_state,
        [prefix],
        comparators,
        max_steps,
        beam_width,
        beam_actions,
        device,
        capture_length,
        capture_count,
        stop_at_capture,
        score_mode,
        ensemble_normalization,
        ensemble_disagreement_weight,
        beam_genotypes_per_state,
        beam_actions_per_policy,
        inversion_counts,
        beam_potential_weight,
    )[0]


def sample_policy(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)
    if model.n != args.n:
        raise SystemExit("checkpoint n does not match --n")
    models = [model]
    for path in args.ensemble_checkpoint:
        member, _ = load_model(path, device)
        if (
            member.n != model.n
            or member.embed_dim != model.embed_dim
            or member.hidden_dims != model.hidden_dims
            or member.state_features != model.state_features
            or member.pooling != model.pooling
        ):
            raise SystemExit(
                f"ensemble checkpoint is incompatible: {path}"
            )
        models.append(member)
    inversion_counts = (
        inversion_count_table(args.n)
        if args.beam_potential_weight
        else None
    )
    print(
        "policy_models={} primary={} ensemble={} normalization={} "
        "disagreement_weight={} beam_potential_weight={} "
        "episode_batch_size={}".format(
            len(models),
            args.checkpoint,
            [str(path) for path in args.ensemble_checkpoint],
            args.ensemble_normalization,
            args.ensemble_disagreement_weight,
            args.beam_potential_weight,
            args.episode_batch_size,
        ),
        flush=True,
    )
    parents = verified_parent_networks(
        args.parents,
        args.n,
        args.parent_length,
        args.scalar_parents,
        trusted=args.trusted_parents,
    )
    comparators = tuple(comparator_table(args.n))
    rng = np.random.default_rng(args.seed)
    state_dtype = np.uint16 if args.n <= 15 else np.uint32
    initial = np.arange(1 << args.n, dtype=state_dtype)
    successes: dict[Network, dict] = {}
    best_near = None
    length_histogram: dict[int, int] = {}
    frontier_by_mask: dict[
        int, dict[Network, tuple[tuple[int, int], Network, dict]]
    ] = {}

    def retain_frontier(
        candidate: Network, score: dict
    ) -> None:
        nonlocal best_near
        objective = (
            score["failing_input_count"],
            score["inversion_events"],
        )
        if best_near is None or objective < best_near[0]:
            best_near = (objective, candidate, score)
        failure_mask = score["failure_mask"]
        bucket = frontier_by_mask.setdefault(failure_mask, {})
        old = bucket.get(candidate)
        if old is None or objective < old[0]:
            bucket[candidate] = (
                objective,
                candidate,
                score,
            )
        if len(bucket) > args.frontier_per_mask:
            worst = max(
                bucket,
                key=lambda network: (
                    bucket[network][0],
                    network,
                ),
            )
            del bucket[worst]

    def write_frontier() -> None:
        if not args.frontier_output:
            return
        ordered = sorted(
            (
                entry
                for bucket in frontier_by_mask.values()
                for entry in bucket.values()
            ),
            key=lambda item: (item[0], item[1]),
        )[: args.frontier_limit]
        output = []
        for objective, candidate, score in ordered:
            output.append(
                {
                    "n": args.n,
                    "length": len(candidate),
                    "valid": False,
                    "source": "Q-guided record-length beam frontier",
                    "candidate_sha256": network_sha256(candidate),
                    "failing_input_count": objective[0],
                    "inversion_events": objective[1],
                    "failure_mask_sha256": failure_mask_sha256(
                        score["failure_mask"], args.n
                    ),
                    "actions": [
                        list(action) for action in candidate
                    ],
                }
            )
        args.frontier_output.parent.mkdir(
            parents=True, exist_ok=True
        )
        # Large n=17 frontiers can contain tens of thousands of
        # 70-comparator networks.  Compact JSON cuts checkpoint size by
        # several times, and an atomic replacement prevents readers from
        # observing a partially written snapshot.
        temporary = args.frontier_output.with_name(
            args.frontier_output.name + ".tmp"
        )
        temporary.write_text(
            json.dumps(output, separators=(",", ":")) + "\n"
        )
        temporary.replace(args.frontier_output)

    def episode_batches():
        for batch_begin in range(
            0, args.episodes, args.episode_batch_size
        ):
            entries = []
            batch_end = min(
                args.episodes,
                batch_begin + args.episode_batch_size,
            )
            for local_episode in range(batch_begin, batch_end):
                episode = (
                    args.episode_offset
                    + local_episode * args.episode_stride
                )
                prefix = initial_prefix(
                    episode,
                    args.prefix_mode,
                    len(comparators),
                    parents,
                    comparators,
                    rng,
                    args.prefix_min,
                    args.prefix_max,
                    args.prefix_perturb_probability,
                    args.prefix_perturbations,
                    args.prefix_deletion_probability,
                    args.prefix_deletions,
                    args.parent_commutations,
                )
                entries.append((local_episode, episode, prefix))
            if args.beam_width > 1:
                results = beam_complete_batch(
                    models,
                    initial,
                    [entry[2] for entry in entries],
                    comparators,
                    args.max_steps,
                    args.beam_width,
                    args.beam_actions,
                    device,
                    args.record_length,
                    args.frontier_per_episode,
                    args.stop_at_record_length,
                    args.beam_score_mode,
                    args.ensemble_normalization,
                    args.ensemble_disagreement_weight,
                    args.beam_genotypes_per_state,
                    args.beam_actions_per_policy,
                    inversion_counts,
                    args.beam_potential_weight,
                )
            else:
                results = [None] * len(entries)
            yield from (
                (local_episode, episode, prefix, result)
                for (local_episode, episode, prefix), result
                in zip(entries, results)
            )

    for local_episode, episode, prefix, beam_result in episode_batches():
        if args.beam_width > 1:
            if beam_result is None:
                raise RuntimeError("batched beam search returned no result")
            network, state, captured = beam_result
            for frontier_candidate in captured:
                frontier_score = score_bit_parallel(
                    args.n, frontier_candidate
                )
                if not frontier_score["valid"]:
                    retain_frontier(
                        frontier_candidate, frontier_score
                    )
        else:
            network = []
            state = initial
            for comparator in prefix:
                next_state = apply_comparator(state, comparator)
                if not np.array_equal(next_state, state):
                    network.append(comparator)
                    state = next_state
            while (
                len(network) < args.max_steps
                and not sorted_state(args.n, state)
            ):
                values = policy_values(
                    models,
                    state,
                    device,
                    args.ensemble_normalization,
                    args.ensemble_disagreement_weight,
                )
                values[
                    ~effective_action_mask(state, comparators)
                ] = -np.inf
                tried = set()
                while True:
                    action = choose_action(
                        values,
                        rng,
                        args.epsilon,
                        args.temperature,
                        min(args.top_k, len(values)),
                    )
                    if action in tried:
                        values[action] = -np.inf
                        continue
                    tried.add(action)
                    next_state = apply_comparator(
                        state, comparators[action]
                    )
                    if (
                        not np.array_equal(next_state, state)
                        or len(tried) == len(values)
                    ):
                        break
                    values[action] = -np.inf
                network.append(comparators[action])
                state = next_state

        candidate = tuple(network)
        if sorted_state(args.n, state):
            scalar = verify_scalar(args.n, candidate)
            if not scalar["valid"]:
                raise RuntimeError("policy/environment verifier disagreement")
            successes.setdefault(
                candidate,
                {
                    "n": args.n,
                    "length": len(candidate),
                    "valid": True,
                    "source": "Q-policy completion",
                    "candidate_sha256": network_sha256(candidate),
                    "actions": [list(action) for action in candidate],
                },
            )
            length_histogram[len(candidate)] = (
                length_histogram.get(len(candidate), 0) + 1
            )
            if len(candidate) <= args.record_length:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    json.dumps(
                        sorted(
                            successes.values(),
                            key=lambda item: (
                                item["length"],
                                item["actions"],
                            ),
                        ),
                        indent=2,
                    )
                    + "\n"
                )
                write_frontier()
                print(
                    f"RECORD CANDIDATE FOUND episode={episode} "
                    f"length={len(candidate)} hash={network_sha256(candidate)}",
                    flush=True,
                )
                return 10
        else:
            score = score_bit_parallel(args.n, candidate)
            retain_frontier(candidate, score)
        if (local_episode + 1) % args.log_every == 0:
            print(
                "episode={} shard_progress={} unique_successes={} "
                "lengths={} frontier_masks={} frontier_candidates={} "
                "best_near={}".format(
                    episode + 1,
                    local_episode + 1,
                    len(successes),
                    sorted(length_histogram.items()),
                    len(frontier_by_mask),
                    sum(
                        len(bucket)
                        for bucket in frontier_by_mask.values()
                    ),
                    None if best_near is None else best_near[0],
                ),
                flush=True,
            )
            if (
                args.frontier_save_every > 0
                and (local_episode + 1)
                % args.frontier_save_every
                == 0
            ):
                write_frontier()

    output = sorted(
        successes.values(),
        key=lambda item: (item["length"], item["actions"]),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    write_frontier()
    if best_near is not None and args.near_output:
        objective, candidate, score = best_near
        args.near_output.parent.mkdir(parents=True, exist_ok=True)
        args.near_output.write_text(
            json.dumps(
                {
                    "n": args.n,
                    "length": len(candidate),
                    "valid": False,
                    "source": "best Q-policy incomplete rollout",
                    "candidate_sha256": network_sha256(candidate),
                    "failing_inputs": verify_scalar(
                        args.n, candidate
                    )["failing_inputs"],
                    "inversion_events": score["inversion_events"],
                    "actions": [list(action) for action in candidate],
                },
                indent=2,
            )
            + "\n"
        )
    print(
        "episodes={} episode_offset={} episode_stride={} "
        "unique_successes={} lengths={} frontier_masks={} "
        "frontier_candidates={} best_near={} output={}".format(
            args.episodes,
            args.episode_offset,
            args.episode_stride,
            len(successes),
            sorted(length_histogram.items()),
            len(frontier_by_mask),
            sum(
                len(bucket) for bucket in frontier_by_mask.values()
            ),
            None if best_near is None else best_near[0],
            args.output,
        ),
        flush=True,
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-demonstrations")
    build.add_argument("output", type=Path)
    build.add_argument("parents", nargs="+", type=Path)
    build.add_argument("--n", type=int, required=True)
    build.add_argument("--parent-length", type=int, required=True)
    build.add_argument("--commuted-variants", type=int, default=3)
    build.add_argument("--commutation-attempts", type=int, default=256)
    build.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel deterministic trajectory-replay processes",
    )
    build.add_argument(
        "--trajectory-batch-size",
        type=int,
        default=1,
        help=(
            "sorted networks replayed together so their exact common-prefix "
            "states can be reused"
        ),
    )
    build.add_argument(
        "--minimum-position",
        type=int,
        default=0,
        help="omit demonstration transitions before this comparator index",
    )
    build.add_argument(
        "--source-count",
        type=int,
        help="optional deterministic limit for smoke tests",
    )
    build.add_argument(
        "--deduplicate-states",
        action="store_true",
        help=(
            "store each exact reachable-state set once, retaining every "
            "demonstrated action and the shortest demonstrated return"
        ),
    )
    build.add_argument("--scalar-parents", action="store_true")
    build.add_argument(
        "--trusted-parents",
        action="store_true",
        help=(
            "skip repeated exact scoring only for a corpus already produced "
            "by the independently verified parent pipeline"
        ),
    )
    build.add_argument("--seed", type=int, default=20260723)
    build.set_defaults(function=build_demonstrations)

    train = subparsers.add_parser("train")
    train.add_argument("dataset", type=Path)
    train.add_argument("output_dir", type=Path)
    train.add_argument("--device", default="cuda")
    train.add_argument("--embed-dim", type=int, default=384)
    train.add_argument("--hidden-dims", default="512,512")
    train.add_argument(
        "--state-features",
        default="",
        help=(
            "comma-separated exact summaries appended after set pooling: "
            "cardinality,inversion"
        ),
    )
    train.add_argument(
        "--pooling",
        choices=SetQNetwork.supported_pooling,
        default="mean",
        help=(
            "permutation-invariant state pooling; attention is the "
            "thesis's larger-n single-query encoder"
        ),
    )
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--save-every", type=int, default=5)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--policy-weight", type=float, default=1.0)
    train.add_argument(
        "--validation-fraction",
        type=float,
        default=0.0,
        help=(
            "deterministic fraction of unique states held out from updates; "
            "the best acceptable-action checkpoint is saved separately"
        ),
    )
    train.add_argument("--grad-clip", type=float, default=10.0)
    train.add_argument("--resume", type=Path)
    train.add_argument("--seed", type=int, default=20260723)
    train.set_defaults(function=train_policy)

    sample = subparsers.add_parser("sample")
    sample.add_argument("checkpoint", type=Path)
    sample.add_argument("output", type=Path)
    sample.add_argument("parents", nargs="+", type=Path)
    sample.add_argument("--near-output", type=Path)
    sample.add_argument(
        "--ensemble-checkpoint",
        action="append",
        type=Path,
        default=[],
    )
    sample.add_argument(
        "--ensemble-normalization",
        choices=("none", "zscore"),
        default="none",
        help=(
            "optionally normalize each checkpoint's Q-values across actions "
            "before combining independently calibrated policies"
        ),
    )
    sample.add_argument(
        "--ensemble-disagreement-weight",
        type=float,
        default=0.0,
        help=(
            "nonnegative optimistic bonus applied to cross-policy Q-value "
            "standard deviation after optional normalization"
        ),
    )
    sample.add_argument("--frontier-output", type=Path)
    sample.add_argument("--n", type=int, required=True)
    sample.add_argument("--parent-length", type=int, required=True)
    sample.add_argument("--scalar-parents", action="store_true")
    sample.add_argument(
        "--trusted-parents",
        action="store_true",
        help=(
            "skip repeated sorter verification for a previously "
            "independently verified parent corpus"
        ),
    )
    sample.add_argument("--record-length", type=int, required=True)
    sample.add_argument("--episodes", type=int, default=1024)
    sample.add_argument(
        "--episode-offset",
        type=int,
        default=0,
        help="zero-based global episode assigned to this sampler first",
    )
    sample.add_argument(
        "--episode-stride",
        type=int,
        default=1,
        help="distance between global episode indices for sharded sampling",
    )
    sample.add_argument("--max-steps", type=int, default=56)
    sample.add_argument(
        "--prefix-mode",
        choices=("fixed2", "parent", "parent-grid", "random", "mixed"),
        default="mixed",
    )
    sample.add_argument("--prefix-min", type=int, default=0)
    sample.add_argument("--prefix-max", type=int, default=12)
    sample.add_argument(
        "--prefix-perturb-probability",
        type=float,
        default=0.75,
    )
    sample.add_argument("--prefix-perturbations", type=int, default=1)
    sample.add_argument(
        "--prefix-deletion-probability",
        type=float,
        default=0.0,
    )
    sample.add_argument("--prefix-deletions", type=int, default=1)
    sample.add_argument("--parent-commutations", type=int, default=0)
    sample.add_argument("--epsilon", type=float, default=0.05)
    sample.add_argument("--temperature", type=float, default=0.15)
    sample.add_argument("--top-k", type=int, default=8)
    sample.add_argument("--beam-width", type=int, default=1)
    sample.add_argument("--beam-actions", type=int, default=4)
    sample.add_argument(
        "--episode-batch-size",
        type=int,
        default=1,
        help=(
            "number of independent beam episodes whose policy states are "
            "combined into each GPU forward pass"
        ),
    )
    sample.add_argument(
        "--beam-actions-per-policy",
        type=int,
        default=0,
        help=(
            "also expand this many top actions from each individual "
            "ensemble member before ranking paths by the combined score"
        ),
    )
    sample.add_argument(
        "--beam-genotypes-per-state",
        type=int,
        default=1,
        help=(
            "retain this many structurally distinct beam paths for one "
            "exact reachable-state set"
        ),
    )
    sample.add_argument(
        "--beam-score-mode",
        choices=("cumulative-advantage", "q-value"),
        default="cumulative-advantage",
        help=(
            "rank beam paths by accumulated local Q advantages or by the "
            "current Bellman Q estimate"
        ),
    )
    sample.add_argument(
        "--beam-potential-weight",
        type=float,
        default=0.0,
        help=(
            "nonnegative weight for the thesis inversion-potential gain "
            "used to shape Q-beam path ranking"
        ),
    )
    sample.add_argument("--frontier-per-episode", type=int, default=0)
    sample.add_argument(
        "--frontier-per-mask",
        type=int,
        default=1,
        help=(
            "retain this many distinct network genotypes for each exact "
            "failure mask"
        ),
    )
    sample.add_argument("--frontier-limit", type=int, default=4096)
    sample.add_argument("--frontier-save-every", type=int, default=0)
    sample.add_argument("--stop-at-record-length", action="store_true")
    sample.add_argument("--device", default="cuda")
    sample.add_argument("--log-every", type=int, default=25)
    sample.add_argument("--seed", type=int, default=20260723)
    sample.set_defaults(function=sample_policy)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if (
        arguments.command == "build-demonstrations"
        and not 0 <= arguments.minimum_position < arguments.parent_length
    ):
        raise SystemExit(
            "--minimum-position must lie in [0, parent-length)"
        )
    if (
        arguments.command == "build-demonstrations"
        and (
            arguments.workers < 1
            or arguments.trajectory_batch_size < 1
        )
    ):
        raise SystemExit(
            "--workers and --trajectory-batch-size must be positive"
        )
    if (
        arguments.command == "sample"
        and (
            arguments.prefix_min < 0
            or arguments.prefix_min > arguments.prefix_max
        )
    ):
        raise SystemExit("--prefix-min must be between zero and --prefix-max")
    if arguments.command == "sample" and not (
        0.0 <= arguments.prefix_perturb_probability <= 1.0
        and 0.0 <= arguments.prefix_deletion_probability <= 1.0
    ):
        raise SystemExit("prefix probabilities must lie in [0, 1]")
    if arguments.command == "sample" and (
        arguments.prefix_perturbations < 0
        or arguments.prefix_deletions < 0
        or arguments.parent_commutations < 0
    ):
        raise SystemExit("prefix mutation counts must be nonnegative")
    if arguments.command == "sample" and (
        arguments.episodes < 0
        or arguments.episode_offset < 0
        or arguments.episode_stride < 1
    ):
        raise SystemExit(
            "episodes/episode offset must be nonnegative and "
            "episode stride must be positive"
        )
    if arguments.command == "sample" and (
        arguments.frontier_per_mask < 1
        or arguments.frontier_limit < 1
        or arguments.episode_batch_size < 1
        or arguments.beam_genotypes_per_state < 1
        or arguments.beam_actions < 1
        or arguments.beam_actions_per_policy < 0
    ):
        raise SystemExit(
            "frontier, episode-batch, beam-action, and per-state capacities "
            "must be positive; per-policy actions may be zero"
        )
    if (
        arguments.command == "sample"
        and (
            not math.isfinite(arguments.ensemble_disagreement_weight)
            or arguments.ensemble_disagreement_weight < 0
        )
    ):
        raise SystemExit(
            "--ensemble-disagreement-weight must be finite and nonnegative"
        )
    if (
        arguments.command == "sample"
        and (
            not math.isfinite(arguments.beam_potential_weight)
            or arguments.beam_potential_weight < 0
        )
    ):
        raise SystemExit(
            "--beam-potential-weight must be finite and nonnegative"
        )
    raise SystemExit(arguments.function(arguments))
