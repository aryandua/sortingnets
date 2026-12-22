#!/usr/bin/env python3
"""Merge diverse populations from compatible GPU V3 checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence, Tuple


def load_checkpoint(
    path: Path, network_length: int
) -> Tuple[int, str, List[Tuple[Tuple[int, ...], str]]]:
    lines = path.read_text().splitlines()
    if len(lines) < 4 or lines[0] != "SORTINGNETS_CHECKPOINT_V3":
        raise ValueError("{} is not a V3 checkpoint".format(path))
    generation = int(lines[1])
    population_size = int(lines[3])
    if len(lines) != population_size + 4:
        raise ValueError("{} is truncated".format(path))
    parsed = []
    for line in lines[4:]:
        fields = tuple(int(field) for field in line.split())
        if len(fields) != 7 + network_length:
            raise ValueError(
                "{} has an incompatible network length".format(path)
            )
        parsed.append((fields, line))
    return generation, lines[2], parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--population", type=int, default=8192)
    args = parser.parse_args()
    if args.population < len(args.inputs):
        raise SystemExit("population is smaller than input count")

    loaded = [
        load_checkpoint(path, args.length) for path in args.inputs
    ]
    generations = [item[0] for item in loaded]
    rng_state = loaded[0][1]
    populations = [item[2] for item in loaded]

    selected: List[Tuple[Tuple[int, ...], str]] = []
    seen_networks = set()
    offsets = [0] * len(populations)
    while len(selected) < args.population:
        progress = False
        for population_index, population in enumerate(populations):
            while offsets[population_index] < len(population):
                item = population[offsets[population_index]]
                offsets[population_index] += 1
                network = item[0][7:]
                if network in seen_networks:
                    continue
                seen_networks.add(network)
                selected.append(item)
                progress = True
                break
            if len(selected) == args.population:
                break
        if not progress:
            break
    if len(selected) < args.population:
        raise RuntimeError(
            "only {} unique candidates for population {}".format(
                len(selected), args.population
            )
        )

    # Checkpoint populations are individually sorted. Restore the global
    # failures/inversions ordering expected by parent tournament selection.
    selected.sort(key=lambda item: (item[0][0], item[0][1]))
    output_lines: Sequence[str] = [
        "SORTINGNETS_CHECKPOINT_V3",
        str(max(generations)),
        rng_state,
        str(len(selected)),
    ] + [item[1] for item in selected]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(output_lines) + "\n")
    print(
        "inputs={} unique_selected={} generation={} output={}".format(
            len(args.inputs),
            len(selected),
            max(generations),
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
