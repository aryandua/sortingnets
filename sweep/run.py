"""Exhaust the same size-reducing local edits on full sorters of widths 32–64."""

import argparse
import csv
import hashlib
import json
import pathlib
import re
import subprocess
import sys

from merge58 import verify_sat

ROOT = pathlib.Path(__file__).resolve().parents[1]
REVISION = "94a27c5c4a75c7719c2acb247e42fc91c3af6c56"
WIDTHS = range(32, 65)


def seeds(repo, widths):
    # Read the immutable objects even if the clone has a dirty working tree.
    git = ["git", "-C", str(repo)]
    tree = f"{REVISION}:Networks/Sorters"
    paths = subprocess.check_output([*git, "ls-tree", "--name-only", tree], text=True)
    choices = {}
    for path in paths.splitlines():
        match = re.fullmatch(r"Sort_(\d+)_(\d+)_(\d+)\.json", path)
        if match:
            n, size, depth = map(int, match.groups())
            choices.setdefault(n, []).append((size, depth, path))
    for n in widths:
        if n == 58:
            raw = (ROOT / "merge58" / "Sort_58_463_21.json").read_bytes()
            size, depth = 463, 21
        else:
            size, depth, path = min(choices[n])
            raw = subprocess.check_output([*git, "show", f"{tree}/{path}"])
        item = json.loads(raw)
        if (item["N"], item["L"], item["D"]) != (n, size, depth):
            raise ValueError(f"invalid seed for width {n}")
        yield item, hashlib.sha256(raw).hexdigest()


def record(n, gates):
    depth = [0] * n
    for a, b in gates:
        depth[a] = depth[b] = max(depth[a], depth[b]) + 1
    return {"N": n, "L": len(gates), "D": max(depth), "nw": gates}


def edits(gates):
    """Yield each deletion and each two-gate bypass, labeled by gate indices."""
    previous = {}
    for j, gate in enumerate(gates):
        yield (j,), gates[:j] + gates[j + 1 :]
        for shared in gate:
            i = previous.get(shared)
            previous[shared] = j
            if i is None or gates[i] == gate:
                continue
            # Move descendants of gate i behind gate j and all other
            # intervening gates ahead of i, commuting only disjoint gates.
            touched = set(gates[i])
            before, after = [], []
            for pair in gates[i + 1 : j]:
                if touched.isdisjoint(pair):
                    before.append(pair)
                else:
                    after.append(pair)
                    touched.update(pair)
            if set(gate) <= touched:
                continue  # An indirect dependency also joins i to j.
            a, b = sorted(set(gates[i]) ^ set(gate))
            yield (i, j), gates[:i] + before + [(a, b)] + after + gates[j + 1 :]


def rejects(gates, examples):
    """Each bit of the packed wires is a concrete input to the full network."""
    out = examples[:]
    for a, b in gates:
        out[a], out[b] = out[a] & out[b], out[a] | out[b]
    return any(out[i] & ~out[i + 1] for i in range(len(out) - 1))


def initial_cases(n):
    # All contiguous runs of ones and their complements.
    wires = [0] * n
    for low in range(n):
        for high in range(low + 1, n + 1):
            for i in range(n):
                wires[i] = (wires[i] << 2) | (1 if low <= i < high else 2)
    return wires


def scan(item):
    n = item["N"]
    gates = [tuple(g) for g in item["nw"]]
    if verify_sat.counterexample(item) is not None:
        raise ValueError(f"invalid seed for {n} wires")
    examples = initial_cases(n)
    counts = [0, 0]
    accepted = []
    for tag, trial in edits(gates):
        counts[len(tag) - 1] += 1
        if rejects(trial, examples):
            continue
        case = verify_sat.counterexample(record(n, trial))
        if case is None:
            accepted.append("-".join(map(str, tag)))
        else:
            if not rejects(trial, case):
                raise ValueError("solver returned a non-failing example")
            examples = [(x << 1) | y for x, y in zip(examples, case)]
    return [n, len(gates), item["D"], *counts, len(accepted), " ".join(accepted)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sorterhunter", type=pathlib.Path, help="local SorterHunter clone"
    )
    parser.add_argument("--width", type=int, choices=WIDTHS, action="append")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "n",
            "size",
            "depth",
            "deletions",
            "bypasses",
            "accepted",
            "sites",
            "seed_sha256",
        ]
    )
    for item, digest in seeds(args.sorterhunter, args.width or WIDTHS):
        writer.writerow([*scan(item), digest])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
