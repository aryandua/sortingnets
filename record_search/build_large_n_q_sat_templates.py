#!/usr/bin/env python3
"""Turn a large-n Q checkpoint into bounded symbolic SAT repair templates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from large_n_q_cegis import (
    FactorizedMutationQ,
    atomic_json,
    comparator_table,
    known_failing_inputs,
    load_seed,
    network_sha256,
    score_features,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("seed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--templates", type=int, default=32)
    parser.add_argument("--positions", type=int, default=12)
    parser.add_argument("--actions-per-position", type=int, default=24)
    parser.add_argument("--initial-counterexamples", type=int, default=64)
    parser.add_argument(
        "--mutable-start",
        type=int,
        default=240,
        help="do not synthesize comparators before this target position",
    )
    args = parser.parse_args()

    n, seed_network, _ = load_seed(args.seed)
    comparators, _ = comparator_table(n)
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    metadata = checkpoint["metadata"]
    target_length = len(seed_network) - 1
    if (
        int(metadata["n"]) != n
        or int(metadata["target_length"]) != target_length
        or metadata["source_sha256"] != network_sha256(seed_network)
    ):
        raise SystemExit("checkpoint does not match the supplied seed")
    if not 0 <= args.mutable_start < target_length:
        raise SystemExit("--mutable-start is outside the target network")

    population = checkpoint["population"].cpu().numpy().astype(
        np.uint16, copy=False
    )
    scores = checkpoint["scores"].cpu().numpy().astype(
        np.int64, copy=False
    )
    counterexamples = [
        int(value) for value in checkpoint["counterexamples"]
    ]
    features = score_features(scores, n, len(counterexamples))
    order = np.lexsort(
        (np.arange(len(scores)), scores[:, 1], scores[:, 0])
    )
    chosen: list[int] = []
    seen_hashes: set[str] = set()
    for index in order:
        candidate_hash = network_sha256(comparators[population[index]])
        if candidate_hash in seen_hashes:
            continue
        seen_hashes.add(candidate_hash)
        chosen.append(int(index))
        if len(chosen) == args.templates:
            break
    if not chosen:
        raise SystemExit("checkpoint contains no candidates")

    model = FactorizedMutationQ(n, target_length, comparators)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    candidate_tensor = torch.as_tensor(
        population[chosen], dtype=torch.long
    )
    feature_tensor = torch.as_tensor(
        features[chosen], dtype=torch.float32
    )
    with torch.no_grad():
        position_values, contexts, descriptions = model.position_values(
            candidate_tensor, feature_tensor
        )
        position_values[:, : args.mutable_start] = -torch.inf
        selected_positions = torch.topk(
            position_values,
            k=min(args.positions, target_length - args.mutable_start),
            dim=1,
        ).indices

    templates = []
    for row, population_index in enumerate(chosen):
        candidate = population[population_index]
        pools: dict[str, list[list[int]]] = {}
        for position_tensor in selected_positions[row]:
            position = int(position_tensor)
            with torch.no_grad():
                action_values = model.comparator_values(
                    contexts[row : row + 1],
                    descriptions[row : row + 1],
                    torch.as_tensor([position], dtype=torch.long),
                )[0]
            action_count = min(
                args.actions_per_position, len(comparators)
            )
            actions = torch.topk(
                action_values, k=action_count
            ).indices.tolist()
            old_action = int(candidate[position])
            actions = [old_action] + [
                int(action) for action in actions if int(action) != old_action
            ]
            pools[str(position)] = comparators[
                np.asarray(actions[:action_count], dtype=np.int64)
            ].tolist()

        known_failures = known_failing_inputs(
            n, candidate, comparators, counterexamples
        )
        if len(known_failures) != int(scores[population_index, 0]):
            raise RuntimeError(
                "checkpoint score disagrees with NumPy verification"
            )
        templates.append(
            {
                "template_index": row,
                "checkpoint_population_index": population_index,
                "checkpoint_generation": int(checkpoint["generation"]),
                "n": n,
                "length": target_length,
                "snapshot_failing_counterexamples": int(
                    scores[population_index, 0]
                ),
                "snapshot_inversion_events": int(
                    scores[population_index, 1]
                ),
                "candidate_sha256": network_sha256(
                    comparators[candidate]
                ),
                "actions": comparators[candidate].tolist(),
                "initial_counterexamples": known_failures[
                    : args.initial_counterexamples
                ],
                "mutable_action_pools": pools,
            }
        )

    output = {
        "n": n,
        "length": target_length,
        "source_sha256": metadata["source_sha256"],
        "checkpoint_generation": int(checkpoint["generation"]),
        "checkpoint_counterexamples": len(counterexamples),
        "template_count": len(templates),
        "mutable_start": args.mutable_start,
        "positions_per_template": args.positions,
        "actions_per_position": args.actions_per_position,
        "templates": templates,
    }
    atomic_json(args.output, output)
    print(
        "templates={} generation={} counterexamples={} output={}".format(
            len(templates),
            checkpoint["generation"],
            len(counterexamples),
            args.output,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
