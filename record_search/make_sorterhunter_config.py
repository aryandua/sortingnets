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
    config = """\
Ninputs={n}
Symmetric=0
RandomSeed={seed}
EscapeRate=1000
ForceValidUphillStep=1
MaxMutations=3
WeigthRemovePair=8
WeigthSwapPairs=4
WeigthReplacePair=1
WeightCrossPairs=2
WeightSwapIntersectingPairs=4
WeightReplaceHalfPair=2
PrefixType=0
InitialNetwork={network}
RestartRate=10000000
Verbosity=2
""".format(
        n=args.n, seed=args.seed, network=serialized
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
