#!/usr/bin/env python3
"""Independent exhaustive verifier for zero-one sorting networks.

The thesis code numbers wires from the least-significant bit upward and sends
the larger bit to the lower-numbered wire.  A sorted output is consequently of
the form 00..0011..11 when viewed as an integer, or 11..1100..00 when wires are
listed from 0 upward.

This module deliberately has no dependency on PyTorch or the GPU search code.
It provides three implementations:

* ``verify_scalar`` simulates every one of the 2**n Boolean inputs directly.
* ``verify_vectorized_inputs`` simulates the same independent inputs in a
  NumPy array.
* ``score_bit_parallel`` represents all inputs as bits in Python integers.

Agreement between them is useful when independently checking a candidate that
would improve a published upper bound.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

Comparator = Tuple[int, int]
Network = List[Comparator]


def _popcount(value: int) -> int:
    """Work on the repository's Python 3.9 as well as newer interpreters."""

    bit_count = getattr(int, "bit_count", None)
    if bit_count is not None:
        return value.bit_count()
    return bin(value).count("1")


def normalize_network(actions: Iterable[Sequence[int]], n: int) -> Network:
    network: Network = []
    for position, pair in enumerate(actions):
        if len(pair) != 2:
            raise ValueError("comparator {} does not have two endpoints".format(position))
        left, right = int(pair[0]), int(pair[1])
        if left == right:
            raise ValueError("comparator {} joins a wire to itself".format(position))
        if left > right:
            left, right = right, left
        if left < 0 or right >= n:
            raise ValueError(
                "comparator {} has endpoints outside [0, {}]".format(position, n - 1)
            )
        network.append((left, right))
    return network


def _network_from_object(value: Any, n: int) -> Network:
    if isinstance(value, dict):
        for key in ("actions", "network", "comparators"):
            if key in value:
                return normalize_network(value[key], n)
        raise ValueError("object has no actions/network/comparators field")
    return normalize_network(value, n)


def load_networks(path: Path, n: int) -> List[Network]:
    """Load either a single candidate or a list of thesis result objects."""

    value = json.loads(path.read_text())
    if isinstance(value, dict):
        return [_network_from_object(value, n)]
    if not isinstance(value, list):
        raise ValueError("top-level JSON value must be an object or list")
    if not value:
        return []

    first = value[0]
    if isinstance(first, dict):
        return [_network_from_object(item, n) for item in value]

    # A list of pairs is one network; a list whose first element contains
    # another list is a list of networks.
    if (
        isinstance(first, list)
        and len(first) == 2
        and all(isinstance(endpoint, int) for endpoint in first)
    ):
        return [normalize_network(value, n)]
    return [normalize_network(item, n) for item in value]


def apply_scalar(value: int, network: Sequence[Comparator]) -> int:
    """Apply a network using exactly the convention in sorting_network_env.py."""

    for left, right in network:
        if ((value >> left) & 1) == 0 and ((value >> right) & 1) == 1:
            value ^= (1 << left) | (1 << right)
    return value


def is_sorted_value(value: int) -> bool:
    """True for 0, 1, 3, 7, ... (ones on lower-numbered wires)."""

    return (value & (value + 1)) == 0


def verify_scalar(n: int, network: Sequence[Comparator]) -> Dict[str, Any]:
    failing_inputs: List[int] = []
    for value in range(1 << n):
        if not is_sorted_value(apply_scalar(value, network)):
            failing_inputs.append(value)
    return {
        "valid": not failing_inputs,
        "failing_input_count": len(failing_inputs),
        "failing_inputs": failing_inputs,
    }


def verify_vectorized_inputs(
    n: int, network: Sequence[Comparator]
) -> Dict[str, Any]:
    """Exhaustively verify concrete inputs without bit-sliced wire sets.

    This implements the same per-input transition as ``verify_scalar`` while
    using NumPy only to execute independent inputs in parallel. It remains
    structurally independent of ``score_bit_parallel`` and is fast enough to
    cross-check large generated parent corpora.
    """

    dtype = np.uint32 if n <= 31 else np.uint64
    values = np.arange(1 << n, dtype=dtype)
    for left, right in network:
        left_mask = dtype(1 << left)
        right_mask = dtype(1 << right)
        swap = (
            (values & left_mask) == 0
        ) & ((values & right_mask) != 0)
        values[swap] ^= left_mask | right_mask
    failing = np.flatnonzero(
        (values & (values + dtype(1))) != 0
    )
    failing_inputs = [int(value) for value in failing]
    return {
        "valid": not failing_inputs,
        "failing_input_count": len(failing_inputs),
        "failing_inputs": failing_inputs,
    }


@lru_cache(maxsize=None)
def _initial_wire_bitsets(n: int) -> Tuple[Tuple[int, ...], int]:
    input_count = 1 << n
    all_inputs_mask = (1 << input_count) - 1
    wires: List[int] = []
    for wire in range(n):
        bits = 0
        for value in range(input_count):
            if (value >> wire) & 1:
                bits |= 1 << value
        wires.append(bits)
    return tuple(wires), all_inputs_mask


def bit_parallel_prefix_states(
    n: int, network: Sequence[Comparator]
) -> Tuple[Tuple[int, ...], ...]:
    """Return exact wire bitsets before each comparator and after the network."""

    initial_wires, _ = _initial_wire_bitsets(n)
    wires = list(initial_wires)
    states = [tuple(wires)]
    for left, right in network:
        old_left = wires[left]
        old_right = wires[right]
        wires[left] = old_left | old_right
        wires[right] = old_left & old_right
        states.append(tuple(wires))
    return tuple(states)


def score_bit_parallel_from_state(
    n: int,
    wire_state: Sequence[int],
    network: Iterable[Comparator],
) -> Dict[str, Any]:
    """Score a suffix from an exact bit-parallel wire state."""

    if len(wire_state) != n:
        raise ValueError("wire state length does not match n")
    _, all_inputs_mask = _initial_wire_bitsets(n)
    wires = list(wire_state)
    for left, right in network:
        old_left = wires[left]
        old_right = wires[right]
        wires[left] = old_left | old_right
        wires[right] = old_left & old_right

    failure_mask = 0
    adjacent_events = 0
    inversion_events = 0
    for left in range(n - 1):
        adjacent_bad = ((~wires[left]) & all_inputs_mask) & wires[left + 1]
        failure_mask |= adjacent_bad
        adjacent_events += _popcount(adjacent_bad)
        for right in range(left + 1, n):
            inversion_events += _popcount(
                ((~wires[left]) & all_inputs_mask) & wires[right]
            )

    return {
        "valid": failure_mask == 0,
        "failing_input_count": _popcount(failure_mask),
        "adjacent_events": adjacent_events,
        "inversion_events": inversion_events,
        "failure_mask": failure_mask,
    }


def score_bit_parallel(n: int, network: Sequence[Comparator]) -> Dict[str, Any]:
    """Exhaustively score a network with all 2**n inputs in parallel.

    ``inversion_events`` counts every inverted output-wire pair across every
    input and provides a smoother search objective. ``adjacent_events`` is the
    corresponding count for adjacent wires only. ``failing_input_count`` counts
    each unsorted input once.
    """

    initial_wires, _ = _initial_wire_bitsets(n)
    return score_bit_parallel_from_state(n, initial_wires, network)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="candidate or network-list JSON")
    parser.add_argument("--n", type=int, default=14)
    parser.add_argument("--expect-length", type=int)
    parser.add_argument(
        "--scalar",
        action="store_true",
        help="also run the slower, structurally independent scalar verifier",
    )
    args = parser.parse_args()

    networks = load_networks(args.path, args.n)
    if not networks:
        raise SystemExit("no networks found")

    invalid = 0
    for index, network in enumerate(networks):
        if args.expect_length is not None and len(network) != args.expect_length:
            raise SystemExit(
                "network {} has length {}, expected {}".format(
                    index, len(network), args.expect_length
                )
            )
        score = score_bit_parallel(args.n, network)
        if args.scalar:
            scalar = verify_scalar(args.n, network)
            if scalar["valid"] != score["valid"]:
                raise AssertionError("scalar and bit-parallel verifiers disagree")
            if scalar["failing_input_count"] != score["failing_input_count"]:
                raise AssertionError("verifiers disagree on failing-input count")
        if not score["valid"]:
            invalid += 1
        print(
            "network={} length={} valid={} failing_inputs={} "
            "adjacent_events={} inversion_events={}".format(
                index,
                len(network),
                score["valid"],
                score["failing_input_count"],
                score["adjacent_events"],
                score["inversion_events"],
            )
        )

    print(
        "checked={} valid={} invalid={}".format(
            len(networks), len(networks) - invalid, invalid
        )
    )
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
