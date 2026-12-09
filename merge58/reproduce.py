"""Verify the 58-input network. With --search, rediscover every comparator."""

import argparse
import itertools
import json
import math
import pathlib
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
RECORD = HERE / "Sort_58_463_21.json"
UPSTREAM = HERE / "upstream"
WIDTHS = (16, 16, 13, 13)
SIZES = (60, 60, 45, 45)


def finish_times(n, network):
    times = [0] * n
    for i, j in network:
        if type(i) is not int or type(j) is not int or not 0 <= i < j < n:
            raise ValueError(f"Invalid comparator {(i, j)} on {n} wires")
        times[i] = times[j] = 1 + max(times[i], times[j])
    return times


def packed_product(widths):
    """One bit per tuple of zero counts. Group zero varies fastest."""
    cases = math.prod(w + 1 for w in widths)
    ones = (1 << cases) - 1
    stride = 1
    for w in widths:
        period = (w + 1) * stride
        repeat = ones // ((1 << period) - 1)
        for j in range(w):
            # In a sorted binary group, wire j is one iff the zero count is <= j.
            yield repeat * ((1 << ((j + 1) * stride)) - 1)
        stride = period


def check_product(widths, network):
    finish_times(sum(widths), network)
    bits = list(packed_product(widths))
    for a, b in network:
        bits[a], bits[b] = bits[a] & bits[b], bits[a] | bits[b]
    for i in range(len(bits) - 1):
        bad = bits[i] & ~bits[i + 1]
        if bad:
            case = (bad & -bad).bit_length() - 1
            raise ValueError(f"Inversion at output {i} in case {case} for widths {widths}")


def verify(record):
    """Verify the archived gates themselves, including group boundaries and depth."""
    network = record["nw"]
    dimensions = (sum(WIDTHS), len(network), max(finish_times(sum(WIDTHS), network)))
    if dimensions != (record["N"], record["L"], record["D"]) or dimensions != (58, 463, 21):
        raise ValueError(f"Incorrect width, size or depth: {dimensions}")
    start = wire = 0
    for w, size in zip(WIDTHS, SIZES):
        group = [(a - wire, b - wire) for a, b in network[start : start + size]]
        # A Cartesian product of width-one groups gives the full Boolean cube.
        check_product([1] * w, group)
        wire += w
        start += size
    check_product(WIDTHS, network[start:])


def initial_merge():
    """Separate the group sorters from Pursley's layer-ordered network."""
    record = json.loads((UPSTREAM / "Sort_58_464_21.json").read_text())
    groups = [i for i, w in enumerate(WIDTHS) for _ in range(w)]
    remaining = list(SIZES)
    merge = []
    touched = set()
    for a, b in record["nw"]:
        g = groups[a]
        if g == groups[b] and remaining[g]:
            if a in touched or b in touched:
                raise ValueError("A prefix gate cannot commute past an earlier merge gate")
            remaining[g] -= 1
        else:
            touched.update((a, b))
            merge.append((a, b))
    if any(remaining) or len(merge) != 254:
        raise ValueError("Unexpected source network")
    check_product(WIDTHS, merge)
    return merge


def rediscover():
    prefix = []
    fields = []
    for extra in (0, 1):
        wire = 0
        for w, size in zip(WIDTHS, SIZES):
            filename = f"Sort_{w}_{size + extra}_{10 - extra}.json"
            sorter = json.loads((UPSTREAM / filename).read_text())["nw"]
            fields.extend(finish_times(w, sorter))
            if not extra:
                if w == 13:
                    sorter = [(w - 1 - j, w - 1 - i) for i, j in sorter]
                prefix.extend([wire + a, wire + b] for a, b in sorter)
            wire += w
    fields.extend(itertools.chain.from_iterable(initial_merge()))
    with tempfile.TemporaryDirectory() as directory:
        exe = pathlib.Path(directory) / "search"
        subprocess.run(
            ["c++", "-std=c++17", "-O3", "-march=native", HERE / "search.cpp", "-o", exe],
            check=True,
        )
        lines = subprocess.check_output(
            [exe], text=True, input=" ".join(map(str, fields))
        ).splitlines()
    return prefix + [list(map(int, line.split())) for line in lines]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    record = json.loads(RECORD.read_text())
    verify(record)
    print("Verified four group sorters and all 56,644 merge inputs. Size 463, depth 21.")
    if args.search:
        if rediscover() != record["nw"]:
            raise SystemExit("Search did not reproduce the archived comparator list")
        print("Reproduced all 463 archived comparators in order.")


if __name__ == "__main__":
    main()
