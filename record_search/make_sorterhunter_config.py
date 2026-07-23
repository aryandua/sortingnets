#!/usr/bin/env python3
"""Create a SorterHunter configuration from a JSON candidate plus repairs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

from verifier import load_networks, verify_scalar

Comparator = Tuple[int, int]


def parse_comparator(value: str) -> Comparator:
    fields = value.split(",")
    if len(fields) != 2:
        raise argparse.ArgumentTypeError("use LEFT,RIGHT")
    left, right = int(fields[0]), int(fields[1])
    if left > right:
        left, right = right, left
    return left, right


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=14)
    parser.add_argument(
        "--append",
        type=parse_comparator,
        action="append",
        default=[],
        help="repair comparator LEFT,RIGHT; may be repeated",
    )
    parser.add_argument(
        "--network-index",
        type=int,
        default=0,
        help="zero-based network to select when the candidate file is a corpus",
    )
    parser.add_argument("--escape-rate", type=int, default=1000)
    parser.add_argument("--max-mutations", type=int, default=3)
    parser.add_argument("--restart-rate", type=int, default=10000000)
    parser.add_argument(
        "--snapshot-rate",
        type=int,
        default=100000,
        help="report every N accepted valid networks; zero disables",
    )
    parser.add_argument(
        "--snapshot-max-size",
        type=int,
        help="largest periodic snapshot to report; defaults to seed size",
    )
    parser.add_argument(
        "--mutation-profile",
        choices=("removal", "balanced"),
        default="removal",
    )
    parser.add_argument("--seed", type=int, default=20260723)
    args = parser.parse_args()

    networks = load_networks(args.candidate, args.n)
    if args.network_index < 0 or args.network_index >= len(networks):
        raise SystemExit(
            "network index {} is outside corpus of size {}".format(
                args.network_index, len(networks)
            )
        )
    network: List[Comparator] = list(networks[args.network_index])
    network.extend(args.append)
    verification = verify_scalar(args.n, network)
    if not verification["valid"]:
        raise SystemExit(
            "repaired network is not valid ({} failing inputs)".format(
                verification["failing_input_count"]
            )
        )

    serialized = ",".join(
        "({},{})".format(left, right) for left, right in network
    )
    if min(
        args.escape_rate,
        args.max_mutations,
        args.restart_rate,
        args.snapshot_rate,
    ) < 0:
        raise SystemExit("rates and maximum mutations must be non-negative")
    if args.max_mutations == 0:
        raise SystemExit("maximum mutations must be positive")
    if args.mutation_profile == "balanced":
        weights = (1, 1, 0, 1, 1, 1)
    else:
        weights = (8, 4, 1, 2, 4, 2)
    snapshot_max_size = (
        len(network)
        if args.snapshot_max_size is None
        else args.snapshot_max_size
    )
    if snapshot_max_size < 0:
        raise SystemExit("snapshot maximum size must be non-negative")
    config = """\
Ninputs={n}
Symmetric=0
RandomSeed={seed}
EscapeRate={escape_rate}
ForceValidUphillStep=1
MaxMutations={max_mutations}
WeigthRemovePair={remove_weight}
WeigthSwapPairs={swap_weight}
WeigthReplacePair={replace_weight}
WeightCrossPairs={cross_weight}
WeightSwapIntersectingPairs={intersect_weight}
WeightReplaceHalfPair={half_weight}
PrefixType=0
InitialNetwork={network}
RestartRate={restart_rate}
SnapshotRate={snapshot_rate}
SnapshotMaxSize={snapshot_max_size}
Verbosity=2
""".format(
        n=args.n,
        seed=args.seed,
        escape_rate=args.escape_rate,
        max_mutations=args.max_mutations,
        remove_weight=weights[0],
        swap_weight=weights[1],
        replace_weight=weights[2],
        cross_weight=weights[3],
        intersect_weight=weights[4],
        half_weight=weights[5],
        network=serialized,
        restart_rate=args.restart_rate,
        snapshot_rate=args.snapshot_rate,
        snapshot_max_size=snapshot_max_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(config)
    print(
        "wrote {}-input, {}-comparator valid seed to {}".format(
            args.n, len(network), args.output
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
