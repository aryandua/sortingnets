"""Verify the full 59-input circuit, or rediscover it via three CPU searches."""

import argparse
import itertools
import json
import math
import pathlib
import subprocess
import tempfile

from merge58.reproduce import UPSTREAM, check_product, finish_times, packed_product
from mesh.records import dual, split

HERE = pathlib.Path(__file__).resolve().parent
WIDTHS = (11, 16, 16, 16)
SIZES = (35, 60, 60, 60)
PATH = HERE / "Sort_59_475_23.json"


def verify(item):
    gates = item["nw"]
    size = len(gates)
    depth = max(finish_times(59, gates))
    if (item["N"], item["L"], item["D"]) != (59, size, depth) or (size, depth) != (
        475,
        23,
    ):
        raise ValueError("incorrect width, size or depth")
    offset = 0
    for width, count in zip(WIDTHS, SIZES):
        block = [(i - offset, j - offset) for i, j in gates[:count]]
        check_product([1] * width, block)
        gates = gates[count:]
        offset += width
    check_product(WIDTHS, gates)


def interleave(widths, even, odd):
    """Merge four sorted groups by taking each group's even and odd entries.

    Apply two smaller mergers, then compare the odd stream to the even one
    at gaps 2 and 1. Track the output permutation of any reversed comparator.
    """
    n = sum(widths)
    offsets = list(itertools.accumulate((0, *widths)))
    net = []

    def append(wires, gates):
        for i, j in gates:
            a, b = wires[i], wires[j]
            if a > b:
                wires[i], wires[j] = b, a
                a, b = b, a
            net.append((a, b))

    parts = []
    for parity, gates in enumerate((even, odd)):
        wires = [
            i for lo, w in zip(offsets, widths) for i in range(lo + parity, lo + w, 2)
        ]
        append(wires, gates)
        parts.append(wires)
    # Here at most one group has odd length.
    if len(parts[0]) - len(parts[1]) not in (0, 1):
        raise ValueError("expected at most one odd group")
    wires = [parts[i % 2][i // 2] for i in range(n)]
    append(
        wires,
        ((2 * i + 1, 2 * (i + d)) for d in (2, 1) for i in range(len(parts[0]) - d)),
    )
    if wires != list(range(n)):
        raise ValueError("output wire order changed")
    return net


def projection(widths, fixed, k):
    """Unique k-wire words after the fixed prefix, from every sorted group tuple."""
    bits = list(packed_product(widths))
    for a, b in fixed:
        bits[a], bits[b] = bits[a] & bits[b], bits[a] | bits[b]
    buckets = {0: (1 << math.prod(w + 1 for w in widths)) - 1}
    for i, wire in enumerate(bits[:k]):
        new = {}
        for value, mask in buckets.items():
            if mask & wire:
                new[value | (1 << i)] = mask & wire
            if mask & ~wire:
                new[value] = mask & ~wire
        buckets = new
    return sorted(buckets)


def search(exe, n, seed, deadline, steps, gates, words):
    values = [n, seed, deadline, steps, len(gates), len(words)]
    values.extend(itertools.chain.from_iterable(gates))
    values.extend(words)
    pairs = subprocess.check_output([exe], input=" ".join(map(str, values)), text=True)
    return [tuple(map(int, row.split())) for row in pairs.splitlines()]


def discover(exe):
    a, b = [json.loads((HERE / "data" / f"{n}.json").read_text()) for n in (14, 15)]
    check_product([2, 4, 4, 4], a)
    check_product([3, 4, 4, 4], b)
    even = interleave((6, 8, 8, 8), b, b)
    widths = (5, 8, 8, 8)
    start = interleave(widths, b, a)
    odd = search(exe, 29, 1, 9, 274603, start, projection(widths, [], 29))
    merge = interleave(WIDTHS, even, odd)

    # The two terminal regions use at most 30 wires each. Check that the
    # actual low-end gates avoid the shared center wire, including after search.
    first, left = split(merge, 30)
    middle, right = split(dual(first, 59), 30)
    low_words = projection(WIDTHS, first, 30)
    high_words = projection(WIDTHS[::-1], middle, 30)
    shorter_left = search(exe, 30, 7, 14, 137, left, low_words)
    shorter_right = search(exe, 30, 7, 14, 10, right, high_words)
    if any(b >= 29 for a, b in left + shorter_left):
        raise ValueError("terminal regions overlap")
    tail = dual(middle, 59) + shorter_left + dual(shorter_right, 59)
    small = json.loads((HERE / "data/Sort_11_35_8.json").read_text())["nw"]
    large = json.loads((UPSTREAM / "Sort_16_60_10.json").read_text())["nw"]
    prefix = small + [[i + a, i + b] for i in (11, 27, 43) for a, b in large]
    return prefix + [list(pair) for pair in tail]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    record = json.loads(PATH.read_text())
    verify(record)
    print(
        "Verified all four group sorters and 58,956 merge inputs. Size 475, depth 23."
    )
    if args.search:
        with tempfile.TemporaryDirectory() as tmp:
            exe = pathlib.Path(tmp) / "search"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O3",
                    "-march=native",
                    HERE / "search.cpp",
                    "-o",
                    exe,
                ],
                check=True,
            )
            result = discover(exe)
        if result != record["nw"]:
            raise ValueError("different comparator sequence after replay")
        print("Reproduced all 475 archived comparators in order.")


if __name__ == "__main__":
    main()
