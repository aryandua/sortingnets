#!/usr/bin/env python3
"""Exact CNF/CEGIS repair of a near-sorting network.

Each mutable comparator position is a one-hot choice. Comparator semantics are
encoded directly as conditional CNF gates for only the zero-one inputs
currently in the counterexample set. Every satisfying model is checked over
all 2**n inputs by the independent scalar verifier, and newly failing inputs
are added to the same incremental SAT instance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pysat.card import CardEnc, EncType
from pysat.formula import IDPool
from pysat.solvers import Solver, SolverNames

from verifier import (
    Comparator,
    Network,
    apply_scalar,
    load_networks,
    score_bit_parallel,
    verify_scalar,
)


def comparator_table(n: int) -> Tuple[List[Comparator], Dict[Comparator, int]]:
    comparators = [
        (left, right)
        for left in range(n)
        for right in range(left + 1, n)
    ]
    return comparators, {
        comparator: identifier
        for identifier, comparator in enumerate(comparators)
    }


def diverse_counterexamples(
    failing_inputs: Iterable[int], limit: int
) -> List[int]:
    by_weight: Dict[int, List[int]] = {}
    for value in failing_inputs:
        by_weight.setdefault(bin(value).count("1"), []).append(value)
    selected: List[int] = []
    while len(selected) < limit and by_weight:
        for weight in sorted(list(by_weight)):
            values = by_weight[weight]
            selected.append(values.pop(0))
            if not values:
                del by_weight[weight]
            if len(selected) == limit:
                break
    return selected


class SatRepairProblem:
    def __init__(
        self,
        n: int,
        original: Sequence[Comparator],
        max_changes: int,
        mutable_start: int,
        mutable_stop: int,
        mutable_positions: Optional[Sequence[int]],
        solver_name: str,
    ) -> None:
        if mutable_positions is None:
            if (
                mutable_start < 0
                or mutable_stop < mutable_start
                or mutable_stop > len(original)
            ):
                raise ValueError("mutable range is outside the network")
            selected_positions = tuple(range(mutable_start, mutable_stop))
        else:
            selected_positions = tuple(sorted(set(mutable_positions)))
            if (
                len(selected_positions) != len(mutable_positions)
                or not selected_positions
                or selected_positions[0] < 0
                or selected_positions[-1] >= len(original)
            ):
                raise ValueError("mutable positions are invalid")
            mutable_start = selected_positions[0]
            mutable_stop = selected_positions[-1] + 1
        self.n = n
        self.original = list(original)
        self.mutable_start = mutable_start
        self.mutable_stop = mutable_stop
        self.mutable_positions = selected_positions
        self.comparators, pair_to_id = comparator_table(n)
        self.pool = IDPool(start_from=1)
        self.solver = Solver(name=solver_name)
        self.selections: Dict[int, List[int]] = {}
        self.constrained_inputs: Set[int] = set()

        changed_literals: List[int] = []
        for position in selected_positions:
            choices = [
                self.pool.id(("select", position, comparator))
                for comparator in range(len(self.comparators))
            ]
            self.selections[position] = choices
            self.solver.append_formula(
                CardEnc.equals(
                    lits=choices,
                    bound=1,
                    encoding=EncType.seqcounter,
                    vpool=self.pool,
                ).clauses
            )
            old_identifier = pair_to_id[original[position]]
            changed_literals.append(-choices[old_identifier])

        if changed_literals and max_changes < len(changed_literals):
            self.solver.append_formula(
                CardEnc.atmost(
                    lits=changed_literals,
                    bound=max_changes,
                    encoding=EncType.seqcounter,
                    vpool=self.pool,
                ).clauses
            )

    def close(self) -> None:
        self.solver.delete()

    def _new_state(self, input_value: int, position: int) -> List[int]:
        return [
            self.pool.id(("state", input_value, position, wire))
            for wire in range(self.n)
        ]

    def _add_conditional_or(
        self, selection: int, left: int, right: int, output: int
    ) -> None:
        # selection -> (output <-> (left OR right))
        self.solver.add_clause([-selection, -left, output])
        self.solver.add_clause([-selection, -right, output])
        self.solver.add_clause([-selection, left, right, -output])

    def _add_conditional_and(
        self, selection: int, left: int, right: int, output: int
    ) -> None:
        # selection -> (output <-> (left AND right))
        self.solver.add_clause([-selection, left, -output])
        self.solver.add_clause([-selection, right, -output])
        self.solver.add_clause([-selection, -left, -right, output])

    def _add_or(self, left: int, right: int, output: int) -> None:
        self.solver.add_clause([-left, output])
        self.solver.add_clause([-right, output])
        self.solver.add_clause([left, right, -output])

    def _add_and(self, left: int, right: int, output: int) -> None:
        self.solver.add_clause([left, -output])
        self.solver.add_clause([right, -output])
        self.solver.add_clause([-left, -right, output])

    def add_input(self, value: int) -> None:
        if value in self.constrained_inputs:
            return
        self.constrained_inputs.add(value)

        prefix_output = apply_scalar(
            value, self.original[: self.mutable_start]
        )
        current = self._new_state(value, self.mutable_start)
        for wire, variable in enumerate(current):
            self.solver.add_clause(
                [variable if (prefix_output >> wire) & 1 else -variable]
            )

        for position in range(self.mutable_start, len(self.original)):
            output = self._new_state(value, position + 1)
            if position in self.selections:
                choices = self.selections[position]
                for wire in range(self.n):
                    incident_choices: List[int] = []
                    for comparator, (left, right) in enumerate(
                        self.comparators
                    ):
                        if wire != left and wire != right:
                            continue
                        selection = choices[comparator]
                        incident_choices.append(selection)
                        if wire == left:
                            self._add_conditional_or(
                                selection,
                                current[left],
                                current[right],
                                output[wire],
                            )
                        else:
                            self._add_conditional_and(
                                selection,
                                current[left],
                                current[right],
                                output[wire],
                            )

                    # If the selected comparator does not touch this wire, its
                    # value passes through unchanged. Exactly-one selection
                    # makes incident_choices the "touched" disjunction.
                    self.solver.add_clause(
                        incident_choices + [-current[wire], output[wire]]
                    )
                    self.solver.add_clause(
                        incident_choices + [current[wire], -output[wire]]
                    )
            else:
                left, right = self.original[position]
                for wire in range(self.n):
                    if wire == left:
                        self._add_or(
                            current[left],
                            current[right],
                            output[wire],
                        )
                    elif wire == right:
                        self._add_and(
                            current[left],
                            current[right],
                            output[wire],
                        )
                    else:
                        self.solver.add_clause(
                            [-current[wire], output[wire]]
                        )
                        self.solver.add_clause(
                            [current[wire], -output[wire]]
                        )
            current = output

        # Wires are sorted descending from index 0 upward: forbid 0,1.
        for wire in range(self.n - 1):
            self.solver.add_clause([current[wire], -current[wire + 1]])

    def solve(self) -> Tuple[str, Network]:
        if not self.solver.solve():
            return "unsat", []
        model = set(literal for literal in self.solver.get_model() if literal > 0)
        network = list(self.original)
        for position in self.mutable_positions:
            choices = self.selections[position]
            selected = [
                identifier
                for identifier, variable in enumerate(choices)
                if variable in model
            ]
            if len(selected) != 1:
                raise RuntimeError(
                    "position {} has {} selected comparators".format(
                        position, len(selected)
                    )
                )
            network[position] = self.comparators[selected[0]]
        return "sat", network


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=14)
    parser.add_argument(
        "--network-index",
        type=int,
        default=0,
        help="zero-based network in a candidate corpus",
    )
    parser.add_argument("--max-changes", type=int, default=3)
    parser.add_argument("--mutable-start", type=int, default=0)
    parser.add_argument(
        "--mutable-stop",
        type=int,
        help="exclusive end of mutable range; defaults to network length",
    )
    parser.add_argument(
        "--mutable-positions",
        help="comma-separated positions; overrides the contiguous range",
    )
    parser.add_argument("--counterexamples", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--solver", default="cadical195")
    parser.add_argument(
        "--rebuild-each-iteration",
        action="store_true",
        help=(
            "rebuild the accumulated CNF before every solve; this enables "
            "high-performance nonincremental solvers such as Kissat"
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="optional machine-readable SAT/UNSAT run report",
    )
    parser.add_argument(
        "--best-effort-output",
        type=Path,
        help="persist the best exhaustively scored intermediate model",
    )
    args = parser.parse_args()
    if (
        args.solver.lower() in SolverNames.kissat404
        and not args.rebuild_each_iteration
    ):
        raise SystemExit(
            "Kissat requires --rebuild-each-iteration because it does not "
            "support incremental clause addition"
        )
    method = "cnf-cegis-{}".format(args.solver)
    if args.rebuild_each_iteration:
        method += "-rebuild"

    networks = load_networks(args.candidate, args.n)
    if args.network_index < 0 or args.network_index >= len(networks):
        raise SystemExit(
            "--network-index {} is outside corpus of size {}".format(
                args.network_index, len(networks)
            )
        )
    original = networks[args.network_index]
    mutable_positions = None
    if args.mutable_positions is not None:
        try:
            mutable_positions = [
                int(field) for field in args.mutable_positions.split(",")
            ]
        except ValueError as error:
            raise SystemExit(
                "--mutable-positions must contain integers"
            ) from error
    mutable_stop = (
        len(original) if args.mutable_stop is None else args.mutable_stop
    )
    mutable_start = args.mutable_start
    if mutable_positions:
        mutable_start = min(mutable_positions)
        mutable_stop = max(mutable_positions) + 1
    initial = verify_scalar(args.n, original)
    if initial["valid"]:
        raise SystemExit("candidate is already valid")
    canonical_network = json.dumps(
        [list(comparator) for comparator in original],
        separators=(",", ":"),
    ).encode()
    best_effort_score = (
        1 << args.n,
        (1 << args.n) * args.n * args.n,
    )

    def write_best_effort(
        network: Network,
        iteration: int,
        changes: Sequence[int],
        score: Tuple[int, int],
    ) -> None:
        if args.best_effort_output is None:
            return
        output = {
            "n": args.n,
            "length": len(network),
            "valid": score[0] == 0,
            "method": method + "-intermediate",
            "source_candidate_sha256": hashlib.sha256(
                canonical_network
            ).hexdigest(),
            "iteration": iteration,
            "max_changes": args.max_changes,
            "changed_positions": list(changes),
            "failing_input_count": score[0],
            "inversion_events": score[1],
            "actions": [
                list(comparator) for comparator in network
            ],
        }
        args.best_effort_output.parent.mkdir(
            parents=True, exist_ok=True
        )
        args.best_effort_output.write_text(
            json.dumps(output, indent=2) + "\n"
        )

    def write_report(result: str, iteration: int, constrained: int) -> None:
        if args.report is None:
            return
        report = {
            "n": args.n,
            "length": len(original),
            "network_index": args.network_index,
            "result": result,
            "method": method,
            "candidate_sha256": hashlib.sha256(
                canonical_network
            ).hexdigest(),
            "initial_failing_input_count": initial[
                "failing_input_count"
            ],
            "max_changes": args.max_changes,
            "mutable_start": mutable_start,
            "mutable_stop": mutable_stop,
            "mutable_positions": mutable_positions,
            "iterations": iteration,
            "constrained_input_count": constrained,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")

    constrained_order = diverse_counterexamples(
        initial["failing_inputs"], args.counterexamples
    )
    constrained_inputs = set(constrained_order)

    def build_problem() -> SatRepairProblem:
        instance = SatRepairProblem(
            args.n,
            original,
            args.max_changes,
            mutable_start,
            mutable_stop,
            mutable_positions,
            args.solver,
        )
        for value in constrained_order:
            instance.add_input(value)
        return instance

    problem: Optional[SatRepairProblem] = build_problem()
    try:
        for iteration in range(1, args.iterations + 1):
            assert problem is not None
            result, network = problem.solve()
            if result != "sat":
                write_report(
                    result,
                    iteration,
                    len(constrained_inputs),
                )
                print(
                    "iteration={} result={} constrained_inputs={}".format(
                        iteration, result, len(constrained_inputs)
                    ),
                    flush=True,
                )
                return 1

            verification = verify_scalar(args.n, network)
            exact_score = score_bit_parallel(args.n, network)
            score_pair = (
                exact_score["failing_input_count"],
                exact_score["inversion_events"],
            )
            changes = [
                position
                for position, (old, new) in enumerate(
                    zip(original, network)
                )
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
            if score_pair < best_effort_score:
                best_effort_score = score_pair
                write_best_effort(
                    network, iteration, changes, score_pair
                )
            if verification["valid"]:
                output = {
                    "n": args.n,
                    "length": len(network),
                    "valid": True,
                    "method": method,
                    "max_changes": args.max_changes,
                    "changed_positions": changes,
                    "actions": [
                        list(comparator) for comparator in network
                    ],
                }
                args.output.write_text(json.dumps(output, indent=2) + "\n")
                write_report(
                    "valid",
                    iteration,
                    len(constrained_inputs),
                )
                print(
                    "VALID NETWORK WRITTEN TO {}".format(args.output),
                    flush=True,
                )
                return 0

            added_values = [
                value
                for value in diverse_counterexamples(
                    verification["failing_inputs"],
                    args.counterexamples,
                )
                if value not in constrained_inputs
            ]
            if not added_values:
                raise RuntimeError("CEGIS made no progress")
            constrained_order.extend(added_values)
            constrained_inputs.update(added_values)
            if args.rebuild_each_iteration:
                problem.close()
                problem = None
                problem = build_problem()
            else:
                for value in added_values:
                    problem.add_input(value)
    finally:
        if problem is not None:
            problem.close()

    write_report(
        "iteration-limit",
        args.iterations,
        len(constrained_inputs),
    )
    print("iteration limit reached", flush=True)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
