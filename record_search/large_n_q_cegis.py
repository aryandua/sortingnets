#!/usr/bin/env python3
"""Factorized Double-DQN plus exact SAT CEGIS for large sorting networks.

The search keeps every candidate at the target record length.  CUDA scores a
population on an explicit pool of SAT counterexamples, while a factorized Q
network selects a comparator position and replacement.  Periodic exact SAT
checks either prove a record or add fresh counterexamples to the GPU pool.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from large_n_gpu_evaluator import evaluate, input_tensor


def comparator_table(n: int) -> tuple[np.ndarray, dict[tuple[int, int], int]]:
    comparators = np.asarray(
        [
            (left, right)
            for left in range(n)
            for right in range(left + 1, n)
        ],
        dtype=np.uint8,
    )
    identifiers = {
        (int(left), int(right)): index
        for index, (left, right) in enumerate(comparators)
    }
    return comparators, identifiers


def load_seed(path: Path) -> tuple[int, list[tuple[int, int]], dict[str, Any]]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or "n" not in value:
        raise ValueError("seed must be an object with an n field")
    n = int(value["n"])
    if "layers" in value:
        actions = [
            tuple(map(int, comparator))
            for layer in value["layers"]
            for comparator in layer
        ]
    else:
        actions = [
            tuple(map(int, comparator))
            for comparator in value.get("actions", value.get("network", []))
        ]
    if len(actions) != int(value.get("size", len(actions))):
        raise ValueError("seed size does not match its comparator list")
    for left, right in actions:
        if not 0 <= left < right < n:
            raise ValueError("seed contains an invalid comparator")
    return n, actions, value


def network_sha256(actions: Sequence[Sequence[int]]) -> str:
    encoded = json.dumps(
        [[int(left), int(right)] for left, right in actions],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, separators=(",", ":")) + "\n"
    )
    temporary.replace(path)


def append_jsonl(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as output:
        output.write(json.dumps(value, separators=(",", ":")) + "\n")


def historical_anchor_sample(
    master_counterexamples: set[int],
    base_counterexamples: set[int],
    recent_counterexamples: Sequence[int],
    count: int,
    seed: int,
) -> set[int]:
    """Choose a deterministic, persistent sample of older SAT attacks."""
    if count <= 0:
        return set()
    excluded = base_counterexamples | {
        int(value) for value in recent_counterexamples
    }
    available = np.asarray(
        sorted(master_counterexamples - excluded), dtype=np.uint64
    )
    if count >= len(available):
        return {int(value) for value in available}
    anchor_rng = np.random.default_rng(seed ^ 0xA64CE615)
    indices = anchor_rng.choice(len(available), size=count, replace=False)
    return {int(value) for value in available[indices]}


def score_features(
    scores: np.ndarray, n: int, input_count: int
) -> np.ndarray:
    bad_masks = scores[:, 2].astype(np.int64, copy=False).view(np.uint64)
    shifts = np.arange(n - 1, dtype=np.uint64)
    bad_bits = (
        (bad_masks[:, None] >> shifts[None, :]) & np.uint64(1)
    ).astype(np.float32)
    failures = (
        np.log1p(scores[:, 0].astype(np.float64))
        / max(1.0, math.log1p(input_count))
    ).astype(np.float32)
    maximum_inversions = max(1, input_count * math.comb(n, 2))
    inversions = (
        np.log1p(scores[:, 1].astype(np.float64))
        / math.log1p(maximum_inversions)
    ).astype(np.float32)
    return np.concatenate(
        (bad_bits, failures[:, None], inversions[:, None]), axis=1
    )


class FactorizedMutationQ(nn.Module):
    """Score position and comparator choices without a 2**n token table."""

    def __init__(
        self,
        n: int,
        network_length: int,
        comparators: np.ndarray,
        wire_dim: int = 24,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.n = n
        self.network_length = network_length
        self.hidden_dim = hidden_dim
        self.wire_embedding = nn.Embedding(n, wire_dim)
        self.position_embedding = nn.Embedding(network_length, hidden_dim)
        self.comparator_encoder = nn.Sequential(
            nn.Linear(wire_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(n + 1, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.network_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.position_norm = nn.LayerNorm(hidden_dim)
        self.register_buffer(
            "comparator_left",
            torch.as_tensor(comparators[:, 0], dtype=torch.long),
        )
        self.register_buffer(
            "comparator_right",
            torch.as_tensor(comparators[:, 1], dtype=torch.long),
        )

    def comparator_descriptions(self) -> torch.Tensor:
        left = self.wire_embedding(self.comparator_left)
        right = self.wire_embedding(self.comparator_right)
        return self.comparator_encoder(
            torch.cat((left, right, torch.abs(left - right)), dim=1)
        )

    def encode(
        self, candidates: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        comparator_descriptions = self.comparator_descriptions()
        current = comparator_descriptions[candidates]
        position_descriptions = self.position_norm(
            current + self.position_embedding.weight.unsqueeze(0)
        )
        context = self.context_norm(
            self.state_encoder(features)
            + self.network_encoder(current.mean(dim=1))
        )
        return context, position_descriptions, comparator_descriptions

    def position_values(
        self, candidates: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        context, positions, comparators = self.encode(candidates, features)
        values = torch.einsum(
            "bd,bld->bl", context, positions
        ) / math.sqrt(self.hidden_dim)
        return values, context, positions

    def comparator_values(
        self,
        context: torch.Tensor,
        position_descriptions: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        selected = position_descriptions[
            torch.arange(len(positions), device=positions.device), positions
        ]
        action_context = self.context_norm(context + selected)
        comparators = self.comparator_descriptions()
        return (
            action_context @ comparators.T / math.sqrt(self.hidden_dim)
        )

    def action_values(
        self,
        candidates: torch.Tensor,
        features: torch.Tensor,
        positions: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        position_values, context, descriptions = self.position_values(
            candidates, features
        )
        comparator_values = self.comparator_values(
            context, descriptions, positions
        )
        rows = torch.arange(len(positions), device=positions.device)
        return (
            position_values[rows, positions]
            + comparator_values[rows, actions]
        )

    def maximum_values(
        self, candidates: torch.Tensor, features: torch.Tensor
    ) -> torch.Tensor:
        positions, actions = self.greedy_actions(candidates, features)
        return self.action_values(
            candidates, features, positions, actions
        )

    def greedy_actions(
        self, candidates: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        position_values, context, descriptions = self.position_values(
            candidates, features
        )
        positions = position_values.argmax(dim=1)
        comparator_values = self.comparator_values(
            context, descriptions, positions
        )
        rows = torch.arange(len(positions), device=positions.device)
        old_actions = candidates[rows, positions]
        comparator_values[rows, old_actions] = -torch.inf
        return positions, comparator_values.argmax(dim=1)


class TransitionReplay:
    """Preallocated ring buffer for large fixed-length network transitions."""

    def __init__(
        self, capacity: int, network_length: int, feature_count: int
    ) -> None:
        self.capacity = capacity
        self.network_length = network_length
        self.feature_count = feature_count
        self.states = np.empty(
            (capacity, network_length), dtype=np.uint16
        )
        self.next_states = np.empty_like(self.states)
        self.features = np.empty(
            (capacity, feature_count), dtype=np.float16
        )
        self.next_features = np.empty_like(self.features)
        self.positions = np.empty(capacity, dtype=np.uint16)
        self.actions = np.empty(capacity, dtype=np.uint16)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.size = 0
        self.position = 0

    def add_batch(
        self,
        states: np.ndarray,
        features: np.ndarray,
        positions: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        next_features: np.ndarray,
    ) -> None:
        count = len(states)
        if count > self.capacity:
            start = count - self.capacity
            states = states[start:]
            features = features[start:]
            positions = positions[start:]
            actions = actions[start:]
            rewards = rewards[start:]
            next_states = next_states[start:]
            next_features = next_features[start:]
            count = self.capacity
        indices = (
            np.arange(count, dtype=np.int64) + self.position
        ) % self.capacity
        self.states[indices] = states
        self.features[indices] = features
        self.positions[indices] = positions
        self.actions[indices] = actions
        self.rewards[indices] = rewards
        self.next_states[indices] = next_states
        self.next_features[indices] = next_features
        self.position = (self.position + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, ...]:
        indices = rng.integers(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.features[indices],
            self.positions[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.next_features[indices],
        )


def select_elites(scores: np.ndarray, count: int) -> np.ndarray:
    order = np.lexsort(
        (
            np.arange(len(scores)),
            scores[:, 1],
            scores[:, 0],
        )
    )
    selected: list[int] = []
    seen_masks: set[int] = set()
    for index in order:
        mask = int(scores[index, 2])
        if mask in seen_masks:
            continue
        seen_masks.add(mask)
        selected.append(int(index))
        if len(selected) == count:
            return np.asarray(selected, dtype=np.int64)
    selected_set = set(selected)
    for index in order:
        if int(index) not in selected_set:
            selected.append(int(index))
            if len(selected) == count:
                break
    return np.asarray(selected, dtype=np.int64)


@torch.no_grad()
def propose_mutations(
    model: FactorizedMutationQ,
    parents: np.ndarray,
    features: np.ndarray,
    offspring_count: int,
    action_count: int,
    epsilon: float,
    temperature: float,
    exploration_top_k: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    parent_count = len(parents)
    parent_indices = np.arange(
        offspring_count, dtype=np.int64
    ) % parent_count
    rng.shuffle(parent_indices)
    parent_tensor = torch.as_tensor(
        parents, device=device, dtype=torch.long
    )
    feature_tensor = torch.as_tensor(
        features, device=device, dtype=torch.float32
    )
    position_values, contexts, descriptions = model.position_values(
        parent_tensor, feature_tensor
    )
    position_probabilities = torch.softmax(
        position_values / temperature, dim=1
    )
    repeats = math.ceil(offspring_count / parent_count)
    sampled_positions = torch.multinomial(
        position_probabilities,
        num_samples=repeats,
        replacement=True,
    ).cpu().numpy()
    per_parent_offsets = np.zeros(parent_count, dtype=np.int64)
    positions = np.empty(offspring_count, dtype=np.int64)
    for child, parent in enumerate(parent_indices):
        offset = per_parent_offsets[parent] % repeats
        positions[child] = sampled_positions[parent, offset]
        per_parent_offsets[parent] += 1

    parent_indices_tensor = torch.as_tensor(
        parent_indices, device=device, dtype=torch.long
    )
    positions_tensor = torch.as_tensor(
        positions, device=device, dtype=torch.long
    )
    selected_descriptions = descriptions[
        parent_indices_tensor, positions_tensor
    ]
    action_context = model.context_norm(
        contexts[parent_indices_tensor] + selected_descriptions
    )
    comparator_values = (
        action_context @ model.comparator_descriptions().T
        / math.sqrt(model.hidden_dim)
    )
    old_actions = parent_tensor[
        parent_indices_tensor, positions_tensor
    ]
    rows = torch.arange(offspring_count, device=device)
    comparator_values[rows, old_actions] = -torch.inf
    top_k = min(exploration_top_k, action_count - 1)
    top_values, top_actions = torch.topk(
        comparator_values, k=top_k, dim=1
    )
    top_probabilities = torch.softmax(
        top_values / temperature, dim=1
    )
    top_choice = torch.multinomial(
        top_probabilities, num_samples=1
    ).squeeze(1)
    actions = top_actions[rows, top_choice].cpu().numpy()

    explore = rng.random(offspring_count) < epsilon
    random_actions = rng.integers(
        0, action_count, size=offspring_count, dtype=np.int64
    )
    old_actions_numpy = old_actions.cpu().numpy()
    conflicts = random_actions == old_actions_numpy
    random_actions[conflicts] = (
        random_actions[conflicts] + 1
    ) % action_count
    actions[explore] = random_actions[explore]

    children = parents[parent_indices].copy()
    children[np.arange(offspring_count), positions] = actions
    return children, parent_indices, positions, actions


def evaluate_population(
    candidates: np.ndarray,
    comparators: np.ndarray,
    inputs: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    endpoints = comparators[candidates].astype(np.uint8, copy=False)
    candidate_endpoints = torch.as_tensor(
        endpoints, device=device, dtype=torch.uint8
    )
    return evaluate(candidate_endpoints, inputs).cpu().numpy()


def reward_values(
    parent_scores: np.ndarray, child_scores: np.ndarray
) -> np.ndarray:
    failure_reward = np.log1p(parent_scores[:, 0]) - np.log1p(
        child_scores[:, 0]
    )
    inversion_reward = 0.1 * (
        np.log1p(parent_scores[:, 1])
        - np.log1p(child_scores[:, 1])
    )
    reward = failure_reward + inversion_reward
    reward += (child_scores[:, 0] == 0) * 8.0
    return np.clip(reward, -10.0, 10.0).astype(np.float32)


def known_failing_inputs(
    n: int,
    candidate: np.ndarray,
    comparators: np.ndarray,
    inputs: Sequence[int],
) -> list[int]:
    """Return explicit pool inputs failed by one candidate using NumPy."""

    original = np.asarray(inputs, dtype=np.uint64)
    values = original.copy()
    for action in candidate:
        left, right = comparators[int(action)]
        left_mask = np.uint64(1) << np.uint64(left)
        right_mask = np.uint64(1) << np.uint64(right)
        swap = ((values & left_mask) == 0) & (
            (values & right_mask) != 0
        )
        values[swap] ^= left_mask | right_mask
    successors = np.add(values, np.uint64(1), dtype=np.uint64)
    failing = (values & successors) != 0
    return [int(value) for value in original[failing]]


def train_q(
    online: FactorizedMutationQ,
    target: FactorizedMutationQ,
    replay: TransitionReplay,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    gamma: float,
    updates: int,
    rng: np.random.Generator,
    device: torch.device,
) -> float:
    losses: list[float] = []
    online.train()
    for _ in range(updates):
        (
            states,
            features,
            positions,
            actions,
            rewards,
            next_states,
            next_features,
        ) = replay.sample(batch_size, rng)
        state_tensor = torch.as_tensor(
            states, device=device, dtype=torch.long
        )
        feature_tensor = torch.as_tensor(
            features, device=device, dtype=torch.float32
        )
        position_tensor = torch.as_tensor(
            positions, device=device, dtype=torch.long
        )
        action_tensor = torch.as_tensor(
            actions, device=device, dtype=torch.long
        )
        reward_tensor = torch.as_tensor(
            rewards, device=device, dtype=torch.float32
        )
        next_state_tensor = torch.as_tensor(
            next_states, device=device, dtype=torch.long
        )
        next_feature_tensor = torch.as_tensor(
            next_features, device=device, dtype=torch.float32
        )
        predicted = online.action_values(
            state_tensor,
            feature_tensor,
            position_tensor,
            action_tensor,
        )
        with torch.no_grad():
            next_positions, next_actions = online.greedy_actions(
                next_state_tensor, next_feature_tensor
            )
            targets = reward_tensor + gamma * target.action_values(
                next_state_tensor,
                next_feature_tensor,
                next_positions,
                next_actions,
            )
        loss = nn.functional.smooth_l1_loss(predicted, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    online.eval()
    return float(np.mean(losses)) if losses else math.nan


def exact_sat_check(
    n: int,
    candidate: np.ndarray,
    comparators: np.ndarray,
    solver_name: str,
    counterexample_limit: int,
    output_dir: Path,
    blocked_inputs: Sequence[int] = (),
) -> dict[str, Any]:
    actions = comparators[candidate]
    candidate_hash = network_sha256(actions)
    verifier = Path(__file__).resolve().parent / "fixed_network_sat.py"
    repository = Path(__file__).resolve().parent.parent
    sat_python = repository / ".venv-sat" / "bin" / "python"
    if not sat_python.exists():
        raise RuntimeError(f"SAT Python environment is missing: {sat_python}")
    with tempfile.TemporaryDirectory(prefix="sortingnets-n64-sat-") as temp:
        candidate_path = Path(temp) / "candidate.json"
        candidate_path.write_text(
            json.dumps(
                {
                    "n": n,
                    "length": len(candidate),
                    "network_sha256": candidate_hash,
                    "actions": actions.tolist(),
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        block_path = Path(temp) / "blocked_inputs.json"
        if blocked_inputs:
            block_path.write_text(
                json.dumps(list(map(int, blocked_inputs))) + "\n"
            )
        command = [
            str(sat_python),
            str(verifier),
            str(candidate_path),
            "--solver",
            solver_name,
            "--counterexamples",
            str(counterexample_limit),
        ]
        if blocked_inputs:
            command.extend(("--block-inputs", str(block_path)))
        completed = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    if completed.returncode not in (0, 1):
        raise RuntimeError(
            "SAT verifier failed with status {}: {}".format(
                completed.returncode, completed.stderr.strip()
            )
        )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("SAT verifier produced no result")
    result = json.loads(lines[-1])
    if result["network_sha256"] != candidate_hash:
        raise RuntimeError("SAT verifier hash does not match candidate")
    if result["valid"]:
        report_path = (
            output_dir
            / f"record_{candidate_hash}_{solver_name}_verification.json"
        )
        atomic_json(report_path, result)
    return result


def save_checkpoint(
    output_dir: Path,
    generation: int,
    n: int,
    candidates: np.ndarray,
    scores: np.ndarray,
    comparators: np.ndarray,
    counterexamples: Sequence[int],
    master_counterexamples: set[int],
    anchor_counterexamples: set[int],
    learned_counterexample_order: Sequence[int],
    online: FactorizedMutationQ,
    target: FactorizedMutationQ,
    optimizer: torch.optim.Optimizer,
    rng: np.random.Generator,
    metadata: dict[str, Any],
) -> None:
    order = np.lexsort(
        (np.arange(len(scores)), scores[:, 1], scores[:, 0])
    )
    frontier = []
    seen: set[str] = set()
    for index in order:
        actions = comparators[candidates[index]]
        candidate_hash = network_sha256(actions)
        if candidate_hash in seen:
            continue
        seen.add(candidate_hash)
        frontier.append(
            {
                "generation": generation,
                "n": n,
                "length": len(candidates[index]),
                "failing_counterexamples": int(scores[index, 0]),
                "inversion_events": int(scores[index, 1]),
                "bad_channel_mask": int(scores[index, 2]),
                "network_sha256": candidate_hash,
                "actions": actions.tolist(),
            }
        )
        if len(frontier) == 256:
            break
    atomic_json(output_dir / "frontier.json", frontier)
    atomic_json(
        output_dir / "counterexamples.json",
        {
            "n": n,
            "count": len(counterexamples),
            "inputs": list(map(int, counterexamples)),
        },
    )
    checkpoint = {
        "generation": generation,
        "model": online.state_dict(),
        "target_model": target.state_dict(),
        "optimizer": optimizer.state_dict(),
        "population": torch.from_numpy(candidates.copy()),
        "scores": torch.from_numpy(scores.copy()),
        "counterexamples": list(map(int, counterexamples)),
        "master_counterexamples": sorted(
            map(int, master_counterexamples)
        ),
        "anchor_counterexamples": sorted(
            map(int, anchor_counterexamples)
        ),
        "learned_counterexample_order": list(
            map(int, learned_counterexample_order)
        ),
        "numpy_rng_state": rng.bit_generator.state,
        "metadata": metadata,
    }
    temporary = output_dir / "latest.pt.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(output_dir / "latest.pt")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("deletion_census", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--population", type=int, default=4096)
    parser.add_argument("--elites", type=int, default=128)
    parser.add_argument("--generations", type=int, default=2000)
    parser.add_argument("--replay-capacity", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--updates-per-generation", type=int, default=4)
    parser.add_argument("--target-update-every", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.90)
    parser.add_argument("--epsilon-start", type=float, default=0.30)
    parser.add_argument("--epsilon-end", type=float, default=0.03)
    parser.add_argument("--temperature-start", type=float, default=1.5)
    parser.add_argument("--temperature-end", type=float, default=0.35)
    parser.add_argument("--exploration-top-k", type=int, default=64)
    parser.add_argument(
        "--macro-mutation-fraction",
        type=float,
        default=0.20,
        help="fraction of children receiving additional Q-guided mutations",
    )
    parser.add_argument(
        "--macro-mutations",
        type=int,
        default=3,
        help="total mutations applied to macro children",
    )
    parser.add_argument("--sat-every", type=int, default=10)
    parser.add_argument("--sat-candidates", type=int, default=8)
    parser.add_argument("--sat-counterexamples", type=int, default=16)
    parser.add_argument(
        "--counterexample-capacity",
        type=int,
        default=65536,
        help="maximum explicit adversarial inputs retained on the GPU",
    )
    parser.add_argument(
        "--anchor-counterexamples",
        type=int,
        default=0,
        help=(
            "persistent historical SAT counterexamples retained alongside "
            "the deletion census and rolling recent attacks"
        ),
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--solver", default="cadical195")
    parser.add_argument("--verification-solver", default="kissat404")
    parser.add_argument("--seed-value", type=int, default=6400521)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume model, population, and CEGIS pool from a checkpoint",
    )
    args = parser.parse_args()
    if args.population < 2 or args.elites < 1:
        raise SystemExit("population and elites must be positive")
    if args.elites >= args.population:
        raise SystemExit("--elites must be smaller than --population")
    if args.generations < 1:
        raise SystemExit("--generations must be positive")
    if not 0.0 <= args.macro_mutation_fraction <= 1.0:
        raise SystemExit("--macro-mutation-fraction must be in [0, 1]")
    if args.macro_mutations < 1:
        raise SystemExit("--macro-mutations must be positive")
    if args.anchor_counterexamples < 0:
        raise SystemExit("--anchor-counterexamples cannot be negative")

    random.seed(args.seed_value)
    np.random.seed(args.seed_value)
    torch.manual_seed(args.seed_value)
    rng = np.random.default_rng(args.seed_value)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")

    n, seed_network, seed_metadata = load_seed(args.seed)
    source_length = len(seed_network)
    target_length = source_length - 1
    comparators, pair_to_id = comparator_table(n)
    seed_ids = np.asarray(
        [pair_to_id[comparator] for comparator in seed_network],
        dtype=np.uint16,
    )
    base_candidates = np.stack(
        [
            np.concatenate((seed_ids[:deleted], seed_ids[deleted + 1 :]))
            for deleted in range(source_length)
        ]
    )
    census = json.loads(args.deletion_census.read_text())
    if (
        int(census["n"]) != n
        or int(census["source_length"]) != source_length
        or int(census["target_length"]) != target_length
    ):
        raise SystemExit("deletion census does not match the seed")
    source_hash = network_sha256(seed_network)
    if census["source_sha256"] != source_hash:
        raise SystemExit("deletion census source hash does not match the seed")
    base_counterexample_set = {
        int(value) for value in census["counterexample_pool"]
    }
    if args.counterexample_capacity < len(base_counterexample_set):
        raise SystemExit(
            "--counterexample-capacity cannot be smaller than the "
            "single-deletion census"
        )
    if (
        len(base_counterexample_set) + args.anchor_counterexamples
        > args.counterexample_capacity
    ):
        raise SystemExit(
            "--counterexample-capacity cannot hold the deletion census "
            "and requested historical anchors"
        )
    model = FactorizedMutationQ(
        n, target_length, comparators
    ).to(device)
    target_model = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-5
    )
    replay = TransitionReplay(
        args.replay_capacity, target_length, n + 1
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "n": n,
        "source_length": source_length,
        "target_length": target_length,
        "source_sha256": source_hash,
        "public_source": seed_metadata.get("source"),
        "seed": args.seed_value,
        "method": "factorized-double-dqn-sat-cegis",
        "counterexample_capacity": args.counterexample_capacity,
        "anchor_counterexamples": args.anchor_counterexamples,
        "macro_mutation_fraction": args.macro_mutation_fraction,
        "macro_mutations": args.macro_mutations,
    }
    atomic_json(args.output_dir / "manifest.json", metadata)
    start_generation = 1
    if args.resume is not None:
        checkpoint = torch.load(
            args.resume, map_location=device, weights_only=False
        )
        saved_metadata = checkpoint["metadata"]
        if (
            int(saved_metadata["n"]) != n
            or int(saved_metadata["target_length"]) != target_length
            or saved_metadata["source_sha256"] != source_hash
        ):
            raise SystemExit("checkpoint does not match the n=64 seed")
        model.load_state_dict(checkpoint["model"])
        target_model.load_state_dict(checkpoint["target_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        population = checkpoint["population"].cpu().numpy().astype(
            np.uint16, copy=False
        )
        counterexamples = sorted(
            {int(value) for value in checkpoint["counterexamples"]}
        )
        active_counterexample_set = set(counterexamples)
        master_counterexample_set = {
            int(value)
            for value in checkpoint.get(
                "master_counterexamples", counterexamples
            )
        }
        saved_anchors = {
            int(value)
            for value in checkpoint.get("anchor_counterexamples", [])
            if int(value) not in base_counterexample_set
        }
        learned_counterexample_order = [
            int(value)
            for value in checkpoint.get(
                "learned_counterexample_order",
                [
                    value
                    for value in counterexamples
                    if value not in base_counterexample_set
                ],
            )
            if (
                int(value) not in base_counterexample_set
                and int(value) not in saved_anchors
            )
        ]
        if len(saved_anchors) > args.anchor_counterexamples:
            saved_anchors = set(
                sorted(saved_anchors)[: args.anchor_counterexamples]
            )
        missing_anchors = args.anchor_counterexamples - len(saved_anchors)
        if missing_anchors:
            saved_anchors.update(
                historical_anchor_sample(
                    master_counterexample_set,
                    base_counterexample_set | saved_anchors,
                    learned_counterexample_order,
                    missing_anchors,
                    args.seed_value,
                )
            )
        anchor_counterexample_set = saved_anchors
        learned_counterexample_order = [
            value
            for value in learned_counterexample_order
            if value not in anchor_counterexample_set
        ]
        recent_capacity = (
            args.counterexample_capacity
            - len(base_counterexample_set)
            - len(anchor_counterexample_set)
        )
        learned_counterexample_order = (
            learned_counterexample_order[-recent_capacity:]
            if recent_capacity
            else []
        )
        master_counterexample_set.update(base_counterexample_set)
        master_counterexample_set.update(anchor_counterexample_set)
        active_counterexample_set = (
            base_counterexample_set
            | anchor_counterexample_set
            | set(learned_counterexample_order)
        )
        counterexamples = sorted(active_counterexample_set)
        rng.bit_generator.state = checkpoint["numpy_rng_state"]
        start_generation = int(checkpoint["generation"]) + 1
        print(
            "resumed_generation={} population={} counterexamples={}".format(
                start_generation - 1,
                len(population),
                len(counterexamples),
            ),
            flush=True,
        )
    else:
        active_counterexample_set = set(base_counterexample_set)
        master_counterexample_set = set(base_counterexample_set)
        anchor_counterexample_set: set[int] = set()
        learned_counterexample_order: list[int] = []
        counterexamples = sorted(active_counterexample_set)
        population = base_candidates.copy()
        if len(population) < args.population:
            parent_indices = rng.integers(
                0,
                len(base_candidates),
                size=args.population - len(population),
            )
            extra = base_candidates[parent_indices].copy()
            mutations = rng.integers(1, 4, size=len(extra))
            for row, mutation_count in enumerate(mutations):
                for _ in range(int(mutation_count)):
                    position = int(rng.integers(0, target_length))
                    old = int(extra[row, position])
                    action = int(
                        rng.integers(0, len(comparators) - 1)
                    )
                    if action >= old:
                        action += 1
                    extra[row, position] = action
            population = np.concatenate((population, extra), axis=0)
        population = population[: args.population]

    input_gpu = input_tensor(counterexamples, device)
    scores = evaluate_population(
        population, comparators, input_gpu, device
    )
    features = score_features(scores, n, len(counterexamples))
    base_scores = evaluate_population(
        base_candidates, comparators, input_gpu, device
    )
    base_features = score_features(
        base_scores, n, len(counterexamples)
    )
    started = time.perf_counter()
    best_seen = (int(scores[:, 0].min()), int(scores[:, 1].min()))

    schedule_start_generation = start_generation
    for generation in range(start_generation, args.generations + 1):
        progress = (
            (generation - schedule_start_generation)
            / max(1, args.generations - schedule_start_generation)
        )
        epsilon = args.epsilon_start + progress * (
            args.epsilon_end - args.epsilon_start
        )
        temperature = args.temperature_start + progress * (
            args.temperature_end - args.temperature_start
        )
        elite_indices = select_elites(scores, args.elites)
        elites = population[elite_indices]
        elite_features = features[elite_indices]
        elite_scores = scores[elite_indices]
        (
            children,
            parent_indices,
            positions,
            actions,
        ) = propose_mutations(
            model,
            elites,
            elite_features,
            args.population,
            len(comparators),
            epsilon,
            temperature,
            args.exploration_top_k,
            rng,
            device,
        )

        # A minority of children make deeper Q-guided jumps so the search can
        # cross score valleys that no single replacement improves.
        macro_count = round(
            args.population * args.macro_mutation_fraction
        )
        macro_rows = np.asarray([], dtype=np.int64)
        if macro_count and args.macro_mutations > 1:
            macro_rows = rng.choice(
                args.population, size=macro_count, replace=False
            )
            macro_children = children[macro_rows]
            macro_features = elite_features[
                parent_indices[macro_rows]
            ]
            for _ in range(args.macro_mutations - 1):
                (
                    macro_children,
                    macro_parent_indices,
                    _,
                    _,
                ) = propose_mutations(
                    model,
                    macro_children,
                    macro_features,
                    macro_count,
                    len(comparators),
                    epsilon,
                    temperature,
                    args.exploration_top_k,
                    rng,
                    device,
                )
                macro_features = macro_features[macro_parent_indices]
            children[macro_rows] = macro_children

        # Keep ten percent of each generation tied to fresh deletion basins.
        restart_count = max(1, args.population // 10)
        restart_rows = rng.choice(
            args.population, size=restart_count, replace=False
        )
        restart_sources = rng.integers(
            0, len(base_candidates), size=restart_count
        )
        children[restart_rows] = base_candidates[restart_sources]
        for row in restart_rows:
            position = int(rng.integers(0, target_length))
            old = int(children[row, position])
            action = int(rng.integers(0, len(comparators) - 1))
            if action >= old:
                action += 1
            children[row, position] = action

        child_scores = evaluate_population(
            children, comparators, input_gpu, device
        )
        child_features = score_features(
            child_scores, n, len(counterexamples)
        )
        parent_scores = elite_scores[parent_indices]
        parent_features = elite_features[parent_indices]
        parent_states = elites[parent_indices]
        rewards = reward_values(parent_scores, child_scores)
        replay_rows = np.ones(args.population, dtype=bool)
        replay_rows[restart_rows] = False
        replay_rows[macro_rows] = False
        replay.add_batch(
            parent_states[replay_rows],
            parent_features[replay_rows],
            positions[replay_rows],
            actions[replay_rows],
            rewards[replay_rows],
            children[replay_rows],
            child_features[replay_rows],
        )

        loss = math.nan
        if replay.size >= args.batch_size:
            loss = train_q(
                model,
                target_model,
                replay,
                optimizer,
                args.batch_size,
                args.gamma,
                args.updates_per_generation,
                rng,
                device,
            )
        if generation % args.target_update_every == 0:
            target_model.load_state_dict(model.state_dict())

        combined = np.concatenate(
            (base_candidates, elites, children), axis=0
        )
        combined_scores = np.concatenate(
            (base_scores, elite_scores, child_scores), axis=0
        )
        combined_features = np.concatenate(
            (base_features, elite_features, child_features), axis=0
        )
        unique, unique_indices = np.unique(
            combined, axis=0, return_index=True
        )
        unique_scores = combined_scores[unique_indices]
        unique_features = combined_features[unique_indices]
        order = np.lexsort(
            (
                np.arange(len(unique_scores)),
                unique_scores[:, 1],
                unique_scores[:, 0],
            )
        )[: args.population]
        population = unique[order]
        scores = unique_scores[order]
        features = unique_features[order]
        if len(population) < args.population:
            missing = args.population - len(population)
            fill_indices = rng.integers(
                0, len(base_candidates), size=missing
            )
            fill = base_candidates[fill_indices].copy()
            for row in range(missing):
                position = int(rng.integers(0, target_length))
                old = int(fill[row, position])
                action = int(rng.integers(0, len(comparators) - 1))
                if action >= old:
                    action += 1
                fill[row, position] = action
            fill_scores = evaluate_population(
                fill, comparators, input_gpu, device
            )
            population = np.concatenate((population, fill), axis=0)
            scores = np.concatenate((scores, fill_scores), axis=0)
            features = np.concatenate(
                (
                    features,
                    score_features(
                        fill_scores, n, len(counterexamples)
                    ),
                ),
                axis=0,
            )

        new_counterexamples: set[int] = set()
        if generation % args.sat_every == 0:
            sat_order = np.lexsort(
                (
                    np.arange(len(scores)),
                    scores[:, 1],
                    scores[:, 0],
                )
            )
            checked_hashes: set[str] = set()
            checked = 0
            for index in sat_order:
                candidate = population[index]
                candidate_hash = network_sha256(comparators[candidate])
                if candidate_hash in checked_hashes:
                    continue
                checked_hashes.add(candidate_hash)
                known_failures = known_failing_inputs(
                    n, candidate, comparators, counterexamples
                )
                if len(known_failures) != int(scores[index, 0]):
                    raise RuntimeError(
                        "NumPy and CUDA failure counts disagree: "
                        f"{len(known_failures)} != {int(scores[index, 0])}"
                    )
                result = exact_sat_check(
                    n,
                    candidate,
                    comparators,
                    args.solver,
                    args.sat_counterexamples,
                    args.output_dir,
                    known_failures,
                )
                checked += 1
                if checked == 1:
                    append_jsonl(
                        args.output_dir / "sat_best_archive.jsonl",
                        {
                            "generation": generation,
                            "n": n,
                            "length": target_length,
                            "failing_counterexamples": int(
                                scores[index, 0]
                            ),
                            "inversion_events": int(scores[index, 1]),
                            "bad_channel_mask": int(scores[index, 2]),
                            "network_sha256": candidate_hash,
                            "actions": comparators[candidate].tolist(),
                            "primary_verification": result,
                        },
                    )
                if result["valid"]:
                    confirmation = exact_sat_check(
                        n,
                        candidate,
                        comparators,
                        args.verification_solver,
                        1,
                        args.output_dir,
                    )
                    if not confirmation["valid"]:
                        raise RuntimeError(
                            "independent SAT solvers disagree on a record"
                        )
                    record = {
                        "n": n,
                        "length": target_length,
                        "valid": True,
                        "method": metadata["method"],
                        "source_sha256": source_hash,
                        "network_sha256": candidate_hash,
                        "generation": generation,
                        "actions": comparators[candidate].tolist(),
                        "primary_verification": result,
                        "independent_verification": confirmation,
                    }
                    atomic_json(args.output_dir / "RECORD.json", record)
                    print(
                        "LARGE-N RECORD CANDIDATE FOUND "
                        f"n={n} length={target_length} "
                        f"generation={generation} hash={candidate_hash}",
                        flush=True,
                    )
                    return 10
                new_counterexamples.update(
                    int(value) for value in result["counterexamples"]
                )
                if checked == args.sat_candidates:
                    break
            returned_counterexamples = set(new_counterexamples)
            master_counterexample_set.update(returned_counterexamples)
            new_counterexamples = (
                returned_counterexamples - active_counterexample_set
            )
            if new_counterexamples:
                for value in sorted(new_counterexamples):
                    if value not in base_counterexample_set:
                        learned_counterexample_order.append(value)
                recent_capacity = (
                    args.counterexample_capacity
                    - len(base_counterexample_set)
                    - len(anchor_counterexample_set)
                )
                learned_counterexample_order = (
                    learned_counterexample_order[-recent_capacity:]
                    if recent_capacity
                    else []
                )
                active_counterexample_set = (
                    base_counterexample_set
                    | anchor_counterexample_set
                    | set(learned_counterexample_order)
                )
                counterexamples = sorted(active_counterexample_set)
                input_gpu = input_tensor(counterexamples, device)
                scores = evaluate_population(
                    population, comparators, input_gpu, device
                )
                features = score_features(
                    scores, n, len(counterexamples)
                )
                base_scores = evaluate_population(
                    base_candidates, comparators, input_gpu, device
                )
                base_features = score_features(
                    base_scores, n, len(counterexamples)
                )

        current_best = (
            int(scores[:, 0].min()),
            int(scores[
                np.argmin(scores[:, 0]), 1
            ]),
        )
        best_seen = min(best_seen, current_best)
        if generation % args.log_every == 0:
            best_index = int(
                np.lexsort(
                    (
                        np.arange(len(scores)),
                        scores[:, 1],
                        scores[:, 0],
                    )
                )[0]
            )
            base_best_index = int(
                np.lexsort(
                    (
                        np.arange(len(base_scores)),
                        base_scores[:, 1],
                        base_scores[:, 0],
                    )
                )[0]
            )
            print(
                "generation={} population={} counterexamples={} "
                "best=({}, {}) baseline=({}, {}) bad_mask={} replay={} "
                "epsilon={:.4f} temperature={:.4f} loss={:.6f} "
                "sat_added={} elapsed={:.1f}".format(
                    generation,
                    len(population),
                    len(counterexamples),
                    int(scores[best_index, 0]),
                    int(scores[best_index, 1]),
                    int(base_scores[base_best_index, 0]),
                    int(base_scores[base_best_index, 1]),
                    int(scores[best_index, 2]),
                    replay.size,
                    epsilon,
                    temperature,
                    loss,
                    len(new_counterexamples),
                    time.perf_counter() - started,
                ),
                flush=True,
            )
        if generation % args.save_every == 0:
            save_checkpoint(
                args.output_dir,
                generation,
                n,
                population,
                scores,
                comparators,
                counterexamples,
                master_counterexample_set,
                anchor_counterexample_set,
                learned_counterexample_order,
                model,
                target_model,
                optimizer,
                rng,
                metadata,
            )

    save_checkpoint(
        args.output_dir,
        args.generations,
        n,
        population,
        scores,
        comparators,
        counterexamples,
        master_counterexample_set,
        anchor_counterexample_set,
        learned_counterexample_order,
        model,
        target_model,
        optimizer,
        rng,
        metadata,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
