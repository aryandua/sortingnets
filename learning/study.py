"""Verify the 57-input result, replay its discovery, or rerun the paired study."""

import argparse
import csv
import functools
import itertools
import json
import pathlib
import subprocess
import tempfile

from merge58 import reproduce

HERE = pathlib.Path(__file__).resolve().parent
RECORD = HERE / "Sort_57_455_20.json"
# Starting circuit, group widths, goal depth, merge budget with the smallest leaves.
CASES = {
    364: ("Sort_49_364_21", (12, 12, 12, 13), 19, 203),
    410: ("Sort_53_410_22", (13, 13, 13, 14), 20, 225),
    453: ("Sort_57_453_22", (16, 16, 13, 12), 20, 251),
    463: ("Sort_58_463_21", (16, 16, 13, 13), 20, 256),
    464: ("Sort_58_464_21", (16, 16, 13, 13), 20, 256),
}
LEAVES = {
    12: ("Sort_12_39_9", "Sort_12_40_8"),
    13: ("Sort_13_45_10", "Sort_13_46_9"),
    14: ("Sort_14_51_10", "Sort_14_52_9"),
    16: ("Sort_16_60_10", "Sort_16_61_9"),
}
COUNTS = (
    "valid_edits",
    "accepted",
    "shrinks",
    "score_improvements",
    "best_score",
    "size_hit",
    "depth_hit",
)


def verify(record):
    """Check the actual gates of each prefix sorter and every reachable merge input."""
    network = record["nw"]
    widths = record["widths"]
    sizes = record["sizes"]
    measured = sum(widths), len(network), max(reproduce.finish_times(sum(widths), network))
    if measured != (record["N"], record["L"], record["D"]) or measured != (57, 455, 20):
        raise ValueError(f"Incorrect width, length or depth: {measured}")
    if widths != [16, 16, 13, 12] or sizes != [60, 60, 46, 39]:
        raise ValueError("Unexpected group boundaries")
    wire = gate = 0
    for width, size in zip(widths, sizes):
        group = [(a - wire, b - wire) for a, b in network[gate : gate + size]]
        reproduce.check_product([1] * width, group)
        wire += width
        gate += size
    reproduce.check_product(widths, network[gate:])


@functools.lru_cache(None)
def read(name):
    for directory in (HERE / "upstream", reproduce.HERE, reproduce.HERE / "upstream"):
        path = directory / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text())["nw"]
    raise FileNotFoundError(name)


@functools.lru_cache(None)
def prepare(start):
    name, widths, depth, budget = CASES[start]
    fields = [depth, budget, *widths]
    remaining = []
    for extra in (0, 1):
        for width in widths:
            gates = read(LEAVES[width][extra])
            reproduce.check_product([1] * width, gates)
            fields.extend(reproduce.finish_times(width, gates))
            if not extra:
                remaining.append(len(gates))
    prefix_size = sum(remaining)
    groups = [i for i, w in enumerate(widths) for _ in range(w)]
    touched = set()
    tail = []
    for a, b in read(name):
        group = groups[a]
        if group == groups[b] and remaining[group]:
            if touched.intersection((a, b)):
                raise ValueError("A group sorter overlaps the merge")
            remaining[group] -= 1
        else:
            touched.update((a, b))
            tail.append((a, b))
    if any(remaining) or len(tail) + prefix_size != start:
        raise ValueError("Unexpected source circuit")
    reproduce.check_product(widths, tail)
    fields.extend(itertools.chain.from_iterable(tail))
    return " ".join(map(str, fields)), prefix_size


def assemble(start, tail):
    """Select the shortest feasible prefix, breaking ties by depth then gate order."""
    _, widths, target, budget = CASES[start]
    reproduce.check_product(widths, tail)
    variants = []
    offset = 0
    for w in widths:
        group = []
        for name in LEAVES[w]:
            gates = read(name)
            group.append([(offset + a, offset + b) for a, b in gates])
            group.append([(offset + w - b - 1, offset + w - a - 1) for a, b in gates])
        variants.append(group)
        offset += w
    limit = budget + sum(len(v[0]) for v in variants)
    candidates = []
    for groups in itertools.product(*variants):
        network = [*itertools.chain.from_iterable(groups), *tail]
        depth = max(reproduce.finish_times(offset, network))
        if len(network) <= limit and depth <= target:
            candidates.append((len(network), depth, network))
    if not candidates:
        raise ValueError("No group sorters meet the size and depth budget")
    return [list(pair) for pair in min(candidates)[2]]


def trial(exe, start, seed, mode, epochs):
    data, prefix_size = prepare(start)
    _, widths, _, _ = CASES[start]
    rows = subprocess.check_output(
        [exe, str(seed), str(epochs), mode], input=data, text=True
    ).splitlines()
    counts = list(map(int, rows[0].split()))
    if len(counts) != len(COUNTS):
        raise ValueError("Incomplete trial output")
    split = rows.index("")
    tail = [tuple(map(int, line.split())) for line in rows[1:split]]
    reproduce.check_product(widths, tail)
    stats = dict(
        inputs=sum(widths),
        start=start,
        seed=seed,
        mode=mode,
        attempts=2000 * epochs,
        size=prefix_size + len(tail),
        **dict(zip(COUNTS, counts)),
    )
    traced = [tuple(map(int, line.split())) for line in rows[split + 1 :]]
    if bool(traced) != bool(stats["depth_hit"]):
        raise ValueError("Inconsistent depth witness")
    witness = assemble(start, traced) if traced else None
    return stats, witness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Rediscover all 455 gates")
    mode.add_argument("--trials", action="store_true", help="Rerun and compare the saved trials")
    parser.add_argument("--start", type=int, choices=CASES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mode", choices=("uniform", "immediate", "delayed"))
    args = parser.parse_args()
    filters = {
        k: getattr(args, k) for k in ("start", "seed", "mode") if getattr(args, k) is not None
    }
    if filters and not args.trials:
        parser.error("--start, --seed and --mode require --trials")
    record = json.loads(RECORD.read_text())
    verify(record)
    print("Verified 455 comparisons in 20 layers on 57 inputs.")
    if not args.replay and not args.trials:
        return
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "search"
        subprocess.run(
            ["c++", "-std=c++17", "-O3", "-march=native", HERE / "search.cpp", "-o", exe],
            check=True,
        )
        if args.replay:
            stats, gates = trial(exe, 453, 4, "immediate", 47)
            if stats["depth_hit"] != 93967 or gates != record["nw"]:
                raise ValueError("Search did not reproduce the archived circuit")
            print("Proposal 93,967 reproduced every archived comparator.")
            return
        with (HERE / "trials.csv").open() as file:
            rows = list(csv.DictReader(file))
        selected = [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]
        if not selected:
            parser.error("No saved trials match these filters")
        for row in selected:
            start, seed, epochs = int(row["start"]), int(row["seed"]), int(row["attempts"]) // 2000
            stats, _ = trial(exe, start, seed, row["mode"], epochs)
            if {key: str(value) for key, value in stats.items()} != row:
                raise ValueError(f"Trial differs from retained data: {stats}")
            print(f"Replayed start {start}, seed {seed}, mode {row['mode']}.", flush=True)


if __name__ == "__main__":
    main()
