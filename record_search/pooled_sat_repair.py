#!/usr/bin/env python3
"""Exact CEGIS repair over Q-selected positions and comparator action pools."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import time
from pathlib import Path
from typing import Any, Sequence

from pysat.card import CardEnc, EncType
from pysat.formula import IDPool
from pysat.solvers import Solver

from fixed_network_sat import verify_fixed_network
from verifier import Comparator, apply_scalar, normalize_network


def network_sha256(network: Sequence[Comparator]) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, separators=(",", ":")) + "\n"
    )
    temporary.replace(path)


class PooledSatRepairProblem:
    """Incremental symbolic network with small per-position action pools."""

    def __init__(
        self,
        n: int,
        original: Sequence[Comparator],
        action_pools: dict[int, Sequence[Comparator]],
        max_changes: int,
        solver_name: str,
    ) -> None:
        self.n = n
        self.original = normalize_network(original, n)
        self.action_pools: dict[int, list[Comparator]] = {}
        for position, actions in action_pools.items():
            if not 0 <= position < len(self.original):
                raise ValueError("mutable position is outside the network")
            normalized = normalize_network(actions, n)
            unique = list(dict.fromkeys(normalized))
            if self.original[position] not in unique:
                unique.insert(0, self.original[position])
            self.action_pools[position] = unique
        if not self.action_pools:
            raise ValueError("at least one mutable action pool is required")
        if not 0 <= max_changes <= len(self.action_pools):
            raise ValueError("max_changes is outside the mutable position set")
        self.mutable_start = min(self.action_pools)
        self.pool = IDPool(start_from=1)
        self.solver = Solver(name=solver_name)
        self.selections: dict[int, list[int]] = {}
        self.constrained_inputs: set[int] = set()

        change_literals: list[int] = []
        for position, actions in sorted(self.action_pools.items()):
            selections = [
                self.pool.id(("select", position, action_index))
                for action_index in range(len(actions))
            ]
            self.selections[position] = selections
            self.solver.append_formula(
                CardEnc.equals(
                    lits=selections,
                    bound=1,
                    encoding=EncType.seqcounter,
                    vpool=self.pool,
                ).clauses
            )
            old_index = actions.index(self.original[position])
            change_literals.append(-selections[old_index])
        if max_changes < len(change_literals):
            self.solver.append_formula(
                CardEnc.atmost(
                    lits=change_literals,
                    bound=max_changes,
                    encoding=EncType.seqcounter,
                    vpool=self.pool,
                ).clauses
            )

    def _variable(self, *name: object) -> int:
        return self.pool.id(name)

    def _add_or(self, left: int, right: int, output: int) -> None:
        self.solver.add_clause([-left, output])
        self.solver.add_clause([-right, output])
        self.solver.add_clause([left, right, -output])

    def _add_and(self, left: int, right: int, output: int) -> None:
        self.solver.add_clause([left, -output])
        self.solver.add_clause([right, -output])
        self.solver.add_clause([-left, -right, output])

    def _add_conditional_or(
        self, selection: int, left: int, right: int, output: int
    ) -> None:
        self.solver.add_clause([-selection, -left, output])
        self.solver.add_clause([-selection, -right, output])
        self.solver.add_clause(
            [-selection, left, right, -output]
        )

    def _add_conditional_and(
        self, selection: int, left: int, right: int, output: int
    ) -> None:
        self.solver.add_clause([-selection, left, -output])
        self.solver.add_clause([-selection, right, -output])
        self.solver.add_clause(
            [-selection, -left, -right, output]
        )

    def add_input(self, value: int) -> None:
        value = int(value)
        if value in self.constrained_inputs:
            return
        if value < 0 or value >= 1 << self.n:
            raise ValueError("counterexample is outside the n-bit domain")
        self.constrained_inputs.add(value)
        prefix = apply_scalar(value, self.original[: self.mutable_start])
        current = [
            self._variable("input", value, wire)
            for wire in range(self.n)
        ]
        for wire, variable in enumerate(current):
            self.solver.add_clause(
                [variable if (prefix >> wire) & 1 else -variable]
            )

        for position in range(self.mutable_start, len(self.original)):
            if position not in self.action_pools:
                left, right = self.original[position]
                output = list(current)
                output[left] = self._variable(
                    "state", value, position + 1, left
                )
                output[right] = self._variable(
                    "state", value, position + 1, right
                )
                self._add_or(
                    current[left], current[right], output[left]
                )
                self._add_and(
                    current[left], current[right], output[right]
                )
                current = output
                continue

            actions = self.action_pools[position]
            selections = self.selections[position]
            affected = {
                wire for action in actions for wire in action
            }
            output = list(current)
            for wire in affected:
                output[wire] = self._variable(
                    "state", value, position + 1, wire
                )
                incident: list[int] = []
                for selection, (left, right) in zip(
                    selections, actions
                ):
                    if wire == left:
                        incident.append(selection)
                        self._add_conditional_or(
                            selection,
                            current[left],
                            current[right],
                            output[wire],
                        )
                    elif wire == right:
                        incident.append(selection)
                        self._add_conditional_and(
                            selection,
                            current[left],
                            current[right],
                            output[wire],
                        )
                # If a nonincident action is selected, this wire passes.
                self.solver.add_clause(
                    incident + [-current[wire], output[wire]]
                )
                self.solver.add_clause(
                    incident + [current[wire], -output[wire]]
                )
            current = output

        for left in range(self.n - 1):
            self.solver.add_clause([current[left], -current[left + 1]])

    def solve(self) -> tuple[str, list[Comparator] | None]:
        if not self.solver.solve():
            return "unsat", None
        positive = {
            literal for literal in self.solver.get_model() if literal > 0
        }
        network = list(self.original)
        for position, selections in self.selections.items():
            selected = [
                index
                for index, literal in enumerate(selections)
                if literal in positive
            ]
            if len(selected) != 1:
                raise RuntimeError(
                    "SAT model violates an exactly-one action pool"
                )
            network[position] = self.action_pools[position][selected[0]]
        return "sat", network

    def close(self) -> None:
        self.solver.delete()


def repair_template(
    task: tuple[
        dict[str, Any], str, int, int, str, str
    ]
) -> dict[str, Any]:
    (
        template,
        output_directory,
        max_changes,
        iterations,
        solver_name,
        verification_solver,
    ) = task
    output_dir = Path(output_directory)
    template_index = int(template["template_index"])
    n = int(template["n"])
    original = normalize_network(template["actions"], n)
    action_pools = {
        int(position): normalize_network(actions, n)
        for position, actions in template["mutable_action_pools"].items()
    }
    report_path = output_dir / f"template{template_index:03d}.json"
    started = time.perf_counter()
    history: list[dict[str, Any]] = []
    problem = PooledSatRepairProblem(
        n, original, action_pools, max_changes, solver_name
    )
    try:
        initial = [
            int(value)
            for value in template.get("initial_counterexamples", [])
        ]
        if not initial:
            verification = verify_fixed_network(
                n, original, solver_name, counterexample_limit=32
            )
            if verification["valid"]:
                result = {
                    "template_index": template_index,
                    "status": "record",
                    "candidate_sha256": network_sha256(original),
                    "actions": [list(action) for action in original],
                    "primary_verification": verification,
                }
                atomic_json(report_path, result)
                return result
            initial = verification["counterexamples"]
        for value in initial:
            problem.add_input(value)

        for iteration in range(1, iterations + 1):
            status, candidate = problem.solve()
            if status == "unsat":
                result = {
                    "template_index": template_index,
                    "status": "unsat",
                    "iterations": iteration - 1,
                    "constrained_inputs": len(
                        problem.constrained_inputs
                    ),
                    "elapsed_seconds": time.perf_counter() - started,
                    "history": history,
                }
                atomic_json(report_path, result)
                return result
            assert candidate is not None
            verification = verify_fixed_network(
                n,
                candidate,
                solver_name,
                counterexample_limit=32,
            )
            candidate_hash = network_sha256(candidate)
            changes = [
                position
                for position, (old, new) in enumerate(
                    zip(original, candidate)
                )
                if old != new
            ]
            history.append(
                {
                    "iteration": iteration,
                    "candidate_sha256": candidate_hash,
                    "changed_positions": changes,
                    "new_counterexamples": len(
                        verification["counterexamples"]
                    ),
                    "solve_seconds": verification["solve_seconds"],
                }
            )
            if verification["valid"]:
                confirmation = verify_fixed_network(
                    n,
                    candidate,
                    verification_solver,
                    counterexample_limit=1,
                )
                if not confirmation["valid"]:
                    raise RuntimeError(
                        "independent SAT solvers disagree on a record"
                    )
                result = {
                    "template_index": template_index,
                    "status": "record",
                    "iterations": iteration,
                    "constrained_inputs": len(
                        problem.constrained_inputs
                    ),
                    "elapsed_seconds": time.perf_counter() - started,
                    "candidate_sha256": candidate_hash,
                    "changed_positions": changes,
                    "actions": [list(action) for action in candidate],
                    "primary_verification": verification,
                    "independent_verification": confirmation,
                    "history": history,
                }
                atomic_json(report_path, result)
                return result
            old_count = len(problem.constrained_inputs)
            for value in verification["counterexamples"]:
                problem.add_input(value)
            if len(problem.constrained_inputs) == old_count:
                raise RuntimeError(
                    "exact verifier returned no fresh counterexample"
                )

        result = {
            "template_index": template_index,
            "status": "iteration_limit",
            "iterations": iterations,
            "constrained_inputs": len(problem.constrained_inputs),
            "elapsed_seconds": time.perf_counter() - started,
            "history": history,
        }
        atomic_json(report_path, result)
        return result
    finally:
        problem.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("templates", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-changes", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--solver", default="cadical195")
    parser.add_argument("--verification-solver", default="kissat404")
    args = parser.parse_args()
    if args.workers < 1 or args.iterations < 1:
        raise SystemExit("workers and iterations must be positive")

    corpus = json.loads(args.templates.read_text())
    templates = corpus["templates"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.output_dir / "manifest.json",
        {
            "method": "q-pooled-symbolic-sat-cegis",
            "source_templates": str(args.templates),
            "source_sha256": corpus["source_sha256"],
            "n": corpus["n"],
            "length": corpus["length"],
            "template_count": len(templates),
            "max_changes": args.max_changes,
            "iterations": args.iterations,
            "solver": args.solver,
            "verification_solver": args.verification_solver,
        },
    )
    tasks = [
        (
            template,
            str(args.output_dir),
            args.max_changes,
            args.iterations,
            args.solver,
            args.verification_solver,
        )
        for template in templates
    ]
    records: list[dict[str, Any]] = []
    statuses: dict[str, int] = {}
    if args.workers == 1:
        results = map(repair_template, tasks)
        for result in results:
            status = result["status"]
            statuses[status] = statuses.get(status, 0) + 1
            print(
                f"template={result['template_index']} status={status}",
                flush=True,
            )
            if status == "record":
                records.append(result)
                break
    else:
        with multiprocessing.Pool(args.workers) as pool:
            for result in pool.imap_unordered(repair_template, tasks):
                status = result["status"]
                statuses[status] = statuses.get(status, 0) + 1
                print(
                    f"template={result['template_index']} status={status}",
                    flush=True,
                )
                if status == "record":
                    records.append(result)
                    pool.terminate()
                    break
    summary = {
        "template_count": len(templates),
        "completed": sum(statuses.values()),
        "statuses": statuses,
        "record_count": len(records),
    }
    atomic_json(args.output_dir / "summary.json", summary)
    if records:
        atomic_json(args.output_dir / "RECORD.json", records[0])
        print(
            "POOLED SAT RECORD CANDIDATE FOUND "
            f"hash={records[0]['candidate_sha256']}",
            flush=True,
        )
        return 10
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
