#!/usr/bin/env python3
"""Exact CEGIS repair of a near-sorting network with Z3.

Comparator endpoints are symbolic, but a cardinality constraint limits how
many positions may differ from the supplied candidate. Each model is checked
against all 2**n inputs by the independent scalar verifier. Failed inputs are
added to the SMT instance and solving resumes incrementally.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple

import z3

from verifier import Comparator, Network, load_networks, verify_scalar


class RepairProblem:
    def __init__(
        self,
        n: int,
        original: Sequence[Comparator],
        max_changes: int,
        mutable_start: int,
        timeout_ms: int,
    ) -> None:
        self.n = n
        self.original = list(original)
        self.index_bits = max(1, n.bit_length())
        self.solver = z3.SolverFor("QF_BV")
        if timeout_ms:
            self.solver.set(timeout=timeout_ms)

        self.left = [
            z3.BitVec("left_{}".format(position), self.index_bits)
            for position in range(len(original))
        ]
        self.right = [
            z3.BitVec("right_{}".format(position), self.index_bits)
            for position in range(len(original))
        ]
        changes = []
        for position, (old_left, old_right) in enumerate(original):
            left = self.left[position]
            right = self.right[position]
            if position < mutable_start:
                self.solver.add(left == old_left, right == old_right)
            else:
                self.solver.add(
                    z3.ULT(left, right),
                    z3.ULT(
                        right,
                        z3.BitVecVal(n, self.index_bits),
                    ),
                )
                changes.append(
                    z3.Or(left != old_left, right != old_right)
                )
        if changes:
            self.solver.add(
                z3.PbLe(
                    [(change, 1) for change in changes],
                    max_changes,
                )
            )
        self.constrained_inputs: Set[int] = set()

    def _select(self, bits: Sequence[z3.BoolRef], index: z3.BitVecRef):
        return z3.Or(
            [
                z3.And(
                    index == z3.BitVecVal(wire, self.index_bits),
                    bits[wire],
                )
                for wire in range(self.n)
            ]
        )

    def add_input(self, value: int) -> None:
        if value in self.constrained_inputs:
            return
        self.constrained_inputs.add(value)
        bits: List[z3.BoolRef] = [
            z3.BoolVal(bool((value >> wire) & 1))
            for wire in range(self.n)
        ]
        for left, right in zip(self.left, self.right):
            old_left = self._select(bits, left)
            old_right = self._select(bits, right)
            low_output = z3.Or(old_left, old_right)
            high_output = z3.And(old_left, old_right)
            bits = [
                z3.If(
                    left == wire,
                    low_output,
                    z3.If(right == wire, high_output, bits[wire]),
                )
                for wire in range(self.n)
            ]
        # Wires are sorted descending from index 0 upward: forbid 0,1.
        self.solver.add(
            *[
                z3.Or(bits[wire], z3.Not(bits[wire + 1]))
                for wire in range(self.n - 1)
            ]
        )

    def solve(self) -> Tuple[str, Network]:
        result = self.solver.check()
        if result != z3.sat:
            return str(result), []
        model = self.solver.model()
        network = [
            (
                model.eval(left).as_long(),
                model.eval(right).as_long(),
            )
            for left, right in zip(self.left, self.right)
        ]
        return "sat", network


def diverse_counterexamples(
    failing_inputs: Iterable[int], limit: int
) -> List[int]:
    # Round-robin over Hamming weights prevents a large weight class from
    # monopolizing an incremental batch.
    by_weight = {}
    for value in failing_inputs:
        by_weight.setdefault(bin(value).count("1"), []).append(value)
    selected = []
    while len(selected) < limit and by_weight:
        for weight in sorted(list(by_weight)):
            values = by_weight[weight]
            selected.append(values.pop(0))
            if not values:
                del by_weight[weight]
            if len(selected) == limit:
                break
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=14)
    parser.add_argument("--max-changes", type=int, default=3)
    parser.add_argument("--mutable-start", type=int, default=0)
    parser.add_argument("--counterexamples", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=0,
        help="Z3 timeout per check; zero means unlimited",
    )
    args = parser.parse_args()

    original = load_networks(args.candidate, args.n)[0]
    initial = verify_scalar(args.n, original)
    if initial["valid"]:
        raise SystemExit("candidate is already valid")

    problem = RepairProblem(
        args.n,
        original,
        args.max_changes,
        args.mutable_start,
        args.timeout_ms,
    )
    for value in diverse_counterexamples(
        initial["failing_inputs"], args.counterexamples
    ):
        problem.add_input(value)

    for iteration in range(1, args.iterations + 1):
        result, network = problem.solve()
        if result != "sat":
            print(
                "iteration={} result={} constrained_inputs={}".format(
                    iteration, result, len(problem.constrained_inputs)
                ),
                flush=True,
            )
            return 2 if result == "unknown" else 1

        verification = verify_scalar(args.n, network)
        changes = [
            position
            for position, (old, new) in enumerate(zip(original, network))
            if old != new
        ]
        print(
            "iteration={} changes={} failing_inputs={} constrained={}".format(
                iteration,
                changes,
                verification["failing_input_count"],
                len(problem.constrained_inputs),
            ),
            flush=True,
        )
        if verification["valid"]:
            output = {
                "n": args.n,
                "length": len(network),
                "valid": True,
                "method": "z3-cegis",
                "max_changes": args.max_changes,
                "changed_positions": changes,
                "actions": [list(comparator) for comparator in network],
            }
            args.output.write_text(json.dumps(output, indent=2) + "\n")
            print("VALID NETWORK WRITTEN TO {}".format(args.output), flush=True)
            return 0

        added = 0
        for value in diverse_counterexamples(
            verification["failing_inputs"], args.counterexamples
        ):
            if value not in problem.constrained_inputs:
                problem.add_input(value)
                added += 1
        if added == 0:
            raise RuntimeError("CEGIS made no progress")

    print("iteration limit reached", flush=True)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
