#!/usr/bin/env python3
"""Exactly verify a fixed zero-one sorting network with SAT.

Unlike the exhaustive verifier, this module scales past n=20.  It asks whether
there exists one Boolean input whose network output contains an adjacent
inversion.  SAT means the network is invalid and supplies a counterexample;
UNSAT proves that the network sorts every zero-one input and, by the zero-one
principle, every totally ordered input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence

from pysat.formula import IDPool
from pysat.solvers import Solver

from verifier import (
    Comparator,
    Network,
    apply_scalar,
    is_sorted_value,
    normalize_network,
)


def flatten_network(value: Any, n: int) -> Network:
    """Load a flat network or the layered format used by public record tables."""

    if isinstance(value, dict) and "layers" in value:
        layers = value["layers"]
        if not isinstance(layers, list):
            raise ValueError("layers must be a list")
        actions = [
            comparator for layer in layers for comparator in layer
        ]
        network = normalize_network(actions, n)
        declared_size = value.get("size")
        if declared_size is not None and int(declared_size) != len(network):
            raise ValueError("declared size does not match flattened layers")
        declared_depth = value.get("depth")
        if declared_depth is not None and int(declared_depth) != len(layers):
            raise ValueError("declared depth does not match layer count")
        for layer_index, layer in enumerate(layers):
            touched: set[int] = set()
            for left, right in normalize_network(layer, n):
                if left in touched or right in touched:
                    raise ValueError(
                        f"layer {layer_index} uses a wire more than once"
                    )
                touched.update((left, right))
        return network
    if isinstance(value, dict):
        for key in ("actions", "network", "comparators"):
            if key in value:
                return normalize_network(value[key], n)
        raise ValueError("object has no layers/actions/network/comparators")
    return normalize_network(value, n)


def load_fixed_network(path: Path, n: int | None = None) -> tuple[int, Network]:
    value = json.loads(path.read_text())
    if n is None:
        if not isinstance(value, dict) or "n" not in value:
            raise ValueError("--n is required when the input has no n field")
        n = int(value["n"])
    if n < 2:
        raise ValueError("n must be at least two")
    return n, flatten_network(value, n)


def canonical_network_sha256(network: Sequence[Comparator]) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


class FixedNetworkSat:
    """CNF encoding of one symbolic input through a fixed network."""

    def __init__(
        self,
        n: int,
        network: Sequence[Comparator],
        solver_name: str = "cadical195",
    ) -> None:
        self.n = n
        self.network = normalize_network(network, n)
        self.pool = IDPool(start_from=1)
        self.solver = Solver(name=solver_name)
        self.clause_count = 0
        self.preblocked_input_count = 0
        self.input_variables = [
            self.pool.id(("input", wire)) for wire in range(n)
        ]
        current = list(self.input_variables)

        for position, (left, right) in enumerate(self.network):
            old_left = current[left]
            old_right = current[right]
            new_left = self.pool.id(("state", position + 1, left))
            new_right = self.pool.id(("state", position + 1, right))
            self._add_or(old_left, old_right, new_left)
            self._add_and(old_left, old_right, new_right)
            current[left] = new_left
            current[right] = new_right

        bad_outputs: list[int] = []
        for left in range(n - 1):
            bad = self.pool.id(("bad_output", left))
            # bad <-> ((not output[left]) and output[left + 1])
            self._add_clause([-bad, -current[left]])
            self._add_clause([-bad, current[left + 1]])
            self._add_clause(
                [current[left], -current[left + 1], bad]
            )
            bad_outputs.append(bad)
        self._add_clause(bad_outputs)

    def _add_clause(self, clause: Sequence[int]) -> None:
        self.solver.add_clause(list(clause))
        self.clause_count += 1

    def _add_or(self, left: int, right: int, output: int) -> None:
        self._add_clause([-left, output])
        self._add_clause([-right, output])
        self._add_clause([left, right, -output])

    def _add_and(self, left: int, right: int, output: int) -> None:
        self._add_clause([left, -output])
        self._add_clause([right, -output])
        self._add_clause([-left, -right, output])

    def _model_counterexample(self) -> tuple[int, int]:
        positive = {
            literal for literal in self.solver.get_model() if literal > 0
        }
        counterexample = sum(
            1 << wire
            for wire, variable in enumerate(self.input_variables)
            if variable in positive
        )
        output = apply_scalar(counterexample, self.network)
        if is_sorted_value(output):
            raise RuntimeError("SAT model did not produce an unsorted output")
        return counterexample, output

    def _block_input(self, value: int, preblocked: bool = False) -> None:
        self._add_clause(
            [
                -variable if (value >> wire) & 1 else variable
                for wire, variable in enumerate(self.input_variables)
            ]
        )
        if preblocked:
            self.preblocked_input_count += 1

    def block_inputs(self, values: Sequence[int]) -> None:
        seen: set[int] = set()
        for value in values:
            value = int(value)
            if value in seen:
                continue
            if value < 0 or value >= 1 << self.n:
                raise ValueError("blocked input is outside the n-bit domain")
            seen.add(value)
            self._block_input(value, preblocked=True)

    def verify(
        self, solver_name: str, counterexample_limit: int = 1
    ) -> dict[str, Any]:
        if counterexample_limit < 1:
            raise ValueError("counterexample_limit must be positive")
        started = time.perf_counter()
        counterexamples: list[int] = []
        counterexample_outputs: list[int] = []
        exhausted = False
        for _ in range(counterexample_limit):
            if not self.solver.solve():
                exhausted = True
                break
            counterexample, output = self._model_counterexample()
            counterexamples.append(counterexample)
            counterexample_outputs.append(output)
            self._block_input(counterexample)
        elapsed = time.perf_counter() - started
        valid = (
            exhausted
            and not counterexamples
            and self.preblocked_input_count == 0
        )
        return {
            "n": self.n,
            "length": len(self.network),
            "valid": valid,
            "method": f"fixed-network-cnf-{solver_name}",
            "network_sha256": canonical_network_sha256(self.network),
            "counterexample": (
                counterexamples[0] if counterexamples else None
            ),
            "counterexample_output": (
                counterexample_outputs[0]
                if counterexample_outputs
                else None
            ),
            "counterexamples": counterexamples,
            "counterexample_outputs": counterexample_outputs,
            "counterexamples_exhausted": exhausted,
            "preblocked_input_count": self.preblocked_input_count,
            "variables": self.pool.top,
            "clauses": self.clause_count,
            "solve_seconds": elapsed,
        }

    def close(self) -> None:
        self.solver.delete()

    def __enter__(self) -> "FixedNetworkSat":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def verify_fixed_network(
    n: int,
    network: Sequence[Comparator],
    solver_name: str = "cadical195",
    counterexample_limit: int = 1,
    blocked_inputs: Sequence[int] = (),
) -> dict[str, Any]:
    with FixedNetworkSat(n, network, solver_name) as problem:
        problem.block_inputs(blocked_inputs)
        return problem.verify(solver_name, counterexample_limit)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", type=Path)
    parser.add_argument("--n", type=int)
    parser.add_argument("--solver", default="cadical195")
    parser.add_argument("--counterexamples", type=int, default=1)
    parser.add_argument(
        "--block-inputs",
        type=Path,
        help=(
            "JSON list (or object with inputs/counterexamples) of known "
            "failures to exclude while harvesting fresh counterexamples"
        ),
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    n, network = load_fixed_network(args.network, args.n)
    blocked_inputs: Sequence[int] = ()
    if args.block_inputs is not None:
        blocked_value = json.loads(args.block_inputs.read_text())
        if isinstance(blocked_value, dict):
            for key in ("inputs", "counterexamples"):
                if key in blocked_value:
                    blocked_value = blocked_value[key]
                    break
        if not isinstance(blocked_value, list):
            raise SystemExit("--block-inputs JSON must contain a list")
        blocked_inputs = [int(value) for value in blocked_value]
    result = verify_fixed_network(
        n,
        network,
        args.solver,
        args.counterexamples,
        blocked_inputs,
    )
    encoded = json.dumps(result, sort_keys=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(encoded + "\n")
        temporary.replace(args.report)
    print(encoded, flush=True)
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
