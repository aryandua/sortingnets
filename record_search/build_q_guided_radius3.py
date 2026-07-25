#!/usr/bin/env python3
"""Build compact learned action pools for exact Q-guided GPU search."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import torch

from q_policy_search import (
    apply_comparator,
    batch_policy_values,
    comparator_table,
    load_model,
    network_sha256,
)
from verifier import load_networks, score_bit_parallel


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def source_metadata(path: Path, count: int) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if (
        isinstance(value, list)
        and len(value) == count
        and all(isinstance(item, dict) for item in value)
    ):
        return value
    return [{} for _ in range(count)]


def effective_action_pool(
    state: np.ndarray,
    values: np.ndarray,
    comparators: list[tuple[int, int]],
    original_action: int,
    count: int,
) -> list[int]:
    pool = []
    for action in np.argsort(values)[::-1]:
        action_id = int(action)
        if action_id == original_action:
            continue
        next_state = apply_comparator(state, comparators[action_id])
        if np.array_equal(next_state, state):
            continue
        pool.append(action_id)
        if len(pool) == count:
            return pool
    return pool


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pool_dir", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--positions", type=int, default=12)
    parser.add_argument(
        "--radius",
        type=int,
        default=3,
        help="number of positions replaced by the consuming exact search",
    )
    parser.add_argument("--exact-positions", type=int, default=6)
    parser.add_argument("--actions", type=int, default=16)
    parser.add_argument(
        "--exact-actions",
        type=int,
        default=8,
        help=(
            "seed each pool with retained exact replacement actions "
            "before filling it by Q-value"
        ),
    )
    parser.add_argument("--minimum-position", type=int, default=24)
    parser.add_argument("--source-count", type=int)
    parser.add_argument(
        "--ensemble-checkpoint",
        action="append",
        default=[],
        type=Path,
        help="additional compatible Q checkpoint; may be repeated",
    )
    parser.add_argument(
        "--ensemble-normalization",
        choices=("none", "zscore"),
        default="none",
    )
    parser.add_argument(
        "--ensemble-disagreement-weight",
        type=float,
        default=0.0,
        help="optimistic standard-deviation bonus across Q checkpoints",
    )
    parser.add_argument(
        "--exclude-candidates",
        action="append",
        default=[],
        type=Path,
        help=(
            "omit source genotypes present in this corpus; may be repeated"
        ),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.radius < 1:
        raise SystemExit("--radius must be positive")
    if args.positions < args.radius or args.positions > args.length:
        raise SystemExit("--positions must lie in [radius, length]")
    if not 0 <= args.exact_positions <= args.positions:
        raise SystemExit("--exact-positions must lie in [0, positions]")
    if args.actions < 1:
        raise SystemExit("--actions must be positive")
    if not 0 <= args.exact_actions <= args.actions:
        raise SystemExit("--exact-actions must lie in [0, actions]")
    if not 0 <= args.minimum_position < args.length:
        raise SystemExit("--minimum-position is outside the network")
    if args.ensemble_disagreement_weight < 0:
        raise SystemExit(
            "--ensemble-disagreement-weight must be nonnegative"
        )

    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    if model.n != args.n:
        raise SystemExit("checkpoint n does not match --n")
    models = [model]
    checkpoints = [(args.checkpoint, checkpoint)]
    for path in args.ensemble_checkpoint:
        member, member_checkpoint = load_model(path, device)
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
        checkpoints.append((path, member_checkpoint))
    networks = list(load_networks(args.candidates, args.n))
    metadata = source_metadata(args.candidates, len(networks))
    excluded_hashes = {
        network_sha256(network)
        for path in args.exclude_candidates
        for network in load_networks(path, args.n)
    }
    if excluded_hashes:
        retained = [
            (network, item_metadata)
            for network, item_metadata in zip(networks, metadata)
            if network_sha256(network) not in excluded_hashes
        ]
        excluded_source_candidates = len(networks) - len(retained)
        networks = [network for network, _metadata in retained]
        metadata = [
            item_metadata for _network, item_metadata in retained
        ]
    else:
        excluded_source_candidates = 0
    if args.source_count is not None:
        networks = networks[: args.source_count]
        metadata = metadata[: args.source_count]
    if not networks:
        raise SystemExit("no source candidates remain after filtering")
    comparators = comparator_table(args.n)
    action_ids = {
        comparator: index
        for index, comparator in enumerate(comparators)
    }
    state_dtype = np.uint16 if args.n <= 15 else np.uint32
    initial = np.arange(1 << args.n, dtype=state_dtype)

    args.pool_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for candidate_index, (network, item_metadata) in enumerate(
        zip(networks, metadata)
    ):
        if len(network) != args.length:
            raise RuntimeError("candidate has unexpected length")
        score = score_bit_parallel(args.n, network)
        if score["valid"]:
            raise RuntimeError("exact-search source is already valid")

        states = []
        state = initial
        for comparator in network:
            states.append(state)
            state = apply_comparator(state, comparator)
        values_by_position = batch_policy_values(
            models,
            states,
            device,
            args.ensemble_normalization,
            args.ensemble_disagreement_weight,
        )

        q_rows = []
        pools_by_position: dict[int, list[int]] = {}
        for position, (state, comparator, values) in enumerate(
            zip(states, network, values_by_position)
        ):
            original_action = action_ids[comparator]
            pool = effective_action_pool(
                state,
                values,
                comparators,
                original_action,
                args.actions,
            )
            row = {
                "position": position,
                "original_action": original_action,
                "original_q": float(values[original_action]),
                "effective_alternative_count": len(pool),
            }
            if pool:
                pools_by_position[position] = pool
                row.update(
                    {
                        "best_alternative_action": pool[0],
                        "best_alternative_q": float(values[pool[0]]),
                        "alternative_advantage": float(
                            values[pool[0]]
                            - values[original_action]
                        ),
                    }
                )
            q_rows.append(row)

        ranked_q_positions = [
            row["position"]
            for row in sorted(
                (
                    row
                    for row in q_rows[args.minimum_position :]
                    if row["effective_alternative_count"] > 0
                ),
                key=lambda row: (
                    -row["alternative_advantage"],
                    row["position"],
                ),
            )
        ]
        ranked_exact_positions = [
            int(position)
            for position in item_metadata.get(
                "ranked_positions", []
            )
        ]
        selected: list[int] = []
        exact_positions_added = 0
        for position in (
            ranked_exact_positions if args.exact_positions else []
        ):
            if (
                position in pools_by_position
                and position not in selected
            ):
                selected.append(position)
                exact_positions_added += 1
                if exact_positions_added == args.exact_positions:
                    break
        for position in ranked_q_positions:
            if position not in selected:
                selected.append(position)
            if len(selected) == args.positions:
                break
        if len(selected) < args.positions:
            for row in sorted(
                (
                    row
                    for row in q_rows
                    if row["effective_alternative_count"] > 0
                ),
                key=lambda row: (
                    -row["alternative_advantage"],
                    row["position"],
                ),
            ):
                position = int(row["position"])
                if position not in selected:
                    selected.append(position)
                if len(selected) == args.positions:
                    break
        if len(selected) < args.positions:
            raise RuntimeError(
                "candidate has too few positions with effective "
                "alternative actions"
            )
        selected.sort()

        exact_actions_by_position = {}
        for row in item_metadata.get("position_scores", []):
            exact_actions_by_position[int(row["position"])] = [
                int(replacement["action_id"])
                for replacement in row.get(
                    "ranked_replacements", []
                )
            ]
        combined_pools = {}
        exact_action_counts = {}
        for position in selected:
            combined = []
            for action in exact_actions_by_position.get(
                position, []
            )[: args.exact_actions]:
                if action in combined:
                    continue
                next_state = apply_comparator(
                    states[position], comparators[action]
                )
                if np.array_equal(next_state, states[position]):
                    continue
                combined.append(action)
            exact_action_counts[position] = len(combined)
            for action in pools_by_position[position]:
                if action not in combined:
                    combined.append(action)
                if len(combined) == args.actions:
                    break
            combined_pools[position] = combined

        pool_path = args.pool_dir / f"template{candidate_index}.pool"
        with pool_path.open("w") as output:
            output.write(
                "# position followed by comparator action ids; "
                "ids use lexicographic (left,right) order\n"
            )
            output.write(
                f"# candidate_sha256={network_sha256(network)}\n"
            )
            for position in selected:
                output.write(
                    "{} {}\n".format(
                        position,
                        " ".join(
                            str(action)
                            for action in combined_pools[position]
                        ),
                    )
                )

        selected_rows = {
            int(row["position"]): row for row in q_rows
        }
        results.append(
            {
                "n": args.n,
                "length": len(network),
                "source_candidate_index": candidate_index,
                "candidate_sha256": network_sha256(network),
                "failing_input_count": score["failing_input_count"],
                "inversion_events": score["inversion_events"],
                "checkpoint": str(args.checkpoint),
                "checkpoint_epoch": int(
                    checkpoint.get("epoch", 0)
                ),
                "ensemble_checkpoints": [
                    str(path)
                    for path in args.ensemble_checkpoint
                ],
                "ensemble_normalization": (
                    args.ensemble_normalization
                ),
                "ensemble_disagreement_weight": (
                    args.ensemble_disagreement_weight
                ),
                "pool_file": pool_path.name,
                "mutable_positions": selected,
                "q_action_pools": [
                    {
                        **selected_rows[position],
                        "exact_seeded_actions": exact_action_counts[
                            position
                        ],
                        "action_ids": combined_pools[position],
                        "comparators": [
                            list(comparators[action])
                            for action in combined_pools[position]
                        ],
                    }
                    for position in selected
                ],
                "ranked_q_positions": ranked_q_positions,
                "ranked_exact_positions": ranked_exact_positions,
                "actions": [
                    list(comparator) for comparator in network
                ],
            }
        )
        print(
            "candidate={} score=({},{}) positions={} combinations={}".format(
                candidate_index,
                score["failing_input_count"],
                score["inversion_events"],
                ",".join(str(position) for position in selected),
                sum(
                    prod(
                        len(combined_pools[position])
                        for position in selected_positions
                    )
                    for selected_positions in combinations(
                        selected, args.radius
                    )
                ),
            ),
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    manifest = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
        "checkpoints": [
            {
                "path": str(path),
                "sha256": file_sha256(path),
                "epoch": int(item.get("epoch", 0)),
                "training_mode": item.get("training_mode"),
            }
            for path, item in checkpoints
        ],
        "ensemble_normalization": args.ensemble_normalization,
        "ensemble_disagreement_weight": (
            args.ensemble_disagreement_weight
        ),
        "source": str(args.candidates),
        "source_sha256": file_sha256(args.candidates),
        "excluded_corpora": [
            {
                "path": str(path),
                "sha256": file_sha256(path),
            }
            for path in args.exclude_candidates
        ],
        "excluded_source_candidates": excluded_source_candidates,
        "templates": len(results),
        "search_radius": args.radius,
        "positions_per_template": args.positions,
        "exact_positions_per_template": args.exact_positions,
        "actions_per_position": args.actions,
        "exact_actions_per_position": args.exact_actions,
        "minimum_q_position": args.minimum_position,
        "output": str(args.output),
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"templates={len(results)} output={args.output} "
        f"manifest={manifest_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
