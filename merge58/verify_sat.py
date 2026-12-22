# /// script
# requires-python = ">=3.10"
# dependencies = ["python-sat==1.9.dev26"]
# ///
"""Check full {N, L, D, nw} sorting networks without assuming any structure.

Usage: uv run merge58/verify_sat.py NETWORK.json [NETWORK.json ...]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pathlib


def counterexample(record: dict) -> list[int] | None:
    """Return a failing binary input, or None if none exists."""
    from pysat.solvers import Solver

    n, net = record["N"], record["nw"]
    if type(n) is not int or n < 2:
        raise ValueError("expected at least two inputs")
    wire = list(range(1, n + 1))
    depth = [0] * n
    fresh = n + 1
    with Solver(name="cadical195") as solver:
        for a, b in net:
            if type(a) is not int or type(b) is not int or not 0 <= a < b < n:
                raise ValueError(f"invalid comparator {(a, b)} on {n} wires")
            left, right = wire[a], wire[b]
            lo, hi = fresh, fresh + 1
            fresh += 2
            # lo <=> left AND right, hi <=> left OR right.
            solver.append_formula(
                [
                    [-lo, left],
                    [-lo, right],
                    [lo, -left, -right],
                    [hi, -left],
                    [hi, -right],
                    [-hi, left, right],
                ]
            )
            wire[a], wire[b] = lo, hi
            depth[a] = depth[b] = max(depth[a], depth[b]) + 1
        if len(net) != record["L"] or max(depth) != record["D"]:
            raise ValueError("incorrect comparator count or depth")

        # Ask whether an adjacent output can be 1 followed by 0.
        inversions = []
        for left, right in itertools.pairwise(wire):
            inversions.append(fresh)
            solver.add_clause([-fresh, left])
            solver.add_clause([-fresh, -right])
            fresh += 1
        solver.add_clause(inversions)
        result = solver.solve()
        if result is False:
            return None
        if result is not True:
            raise RuntimeError("solver returned no decision")
        model = set(solver.get_model())
        return [int(i in model) for i in range(1, n + 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=pathlib.Path, nargs="+")
    for path in parser.parse_args().files:
        raw = path.read_bytes()
        record = json.loads(raw)
        example = counterexample(record)
        if example is not None:
            raise SystemExit(f"{path}: SAT, failing binary input {example}")
        print(
            f"{path}: UNSAT N={record['N']} L={record['L']} D={record['D']} "
            f"sha256={hashlib.sha256(raw).hexdigest()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
