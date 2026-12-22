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
    evaluate_population,
    known_failing_inputs,
    load_seed,
    network_sha256,
    score_features,
)
from large_n_gpu_evaluator import input_tensor


def load_archived_candidate(
    path: Path,
    candidate_sha256: str | None,
    n: int,
    target_length: int,
    pair_to_id: dict[tuple[int, int], int],
) -> tuple[np.ndarray, dict]:
    candidates: list[dict] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if int(item["n"]) != n or int(item["length"]) != target_length:
            continue
        if (
            candidate_sha256 is not None
            and item["network_sha256"] != candidate_sha256
        ):
            continue
        candidates.append(item)
    if not candidates:
        raise ValueError("candidate archive contains no matching network")
    if candidate_sha256 is None:
        candidates.sort(
            key=lambda item: (
                int(item["failing_counterexamples"]),
                int(item["inversion_events"]),
                int(item["generation"]),
            )
        )
    selected = candidates[0]
    actions = [tuple(map(int, action)) for action in selected["actions"]]
    if len(actions) != target_length:
        raise ValueError("archived candidate has the wrong length")
    try:
        identifiers = np.asarray(
            [pair_to_id[action] for action in actions], dtype=np.uint16
        )
    except KeyError as error:
        raise ValueError(
            "archived candidate contains an invalid comparator"
        ) from error
    if network_sha256(actions) != selected["network_sha256"]:
        raise ValueError("archived candidate hash does not match its actions")
    return identifiers, selected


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
    parser.add_argument(
        "--candidate-archive",
        type=Path,
        help="JSONL SAT-best archive to use instead of checkpoint population",
    )
    parser.add_argument(
        "--candidate-sha256",
        help="specific network hash to select from --candidate-archive",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="device used to rescore an archived candidate",
    )
    args = parser.parse_args()
    if args.candidate_sha256 and args.candidate_archive is None:
        raise SystemExit("--candidate-sha256 requires --candidate-archive")

    n, seed_network, _ = load_seed(args.seed)
    comparators, pair_to_id = comparator_table(n)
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

    counterexamples = [
        int(value) for value in checkpoint["counterexamples"]
    ]
    archive_entry = None
    if args.candidate_archive is None:
        population = checkpoint["population"].cpu().numpy().astype(
            np.uint16, copy=False
        )
        scores = checkpoint["scores"].cpu().numpy().astype(
            np.int64, copy=False
        )
    else:
        candidate, archive_entry = load_archived_candidate(
            args.candidate_archive,
            args.candidate_sha256,
            n,
            target_length,
            pair_to_id,
        )
        population = candidate[None, :]
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA was requested but is unavailable")
        scores = evaluate_population(
            population,
            comparators,
            input_tensor(counterexamples, device),
            device,
        )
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
                "archive_generation": (
                    int(archive_entry["generation"])
                    if archive_entry is not None
                    else None
                ),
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
        "candidate_archive": (
            str(args.candidate_archive)
            if args.candidate_archive is not None
            else None
        ),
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
