"""Rediscover the archived rewrites from their seeds on a CPU."""

import argparse
import itertools
import json
import pathlib
import subprocess
import tempfile

from . import quarter

HERE = pathlib.Path(__file__).resolve().parent


def kernel_cases(height):
    # Ones occupy a suffix of each row. Their counts increase down the mesh.
    for counts in itertools.combinations_with_replacement(range(9), height):
        yield sum(((1 << k) - 1) << (8 * (r + 1) - k) for r, k in enumerate(counts))


def initial():
    # Extract the even-wire subproblem from the historical 1,411-gate mesh.
    path = HERE.parent / "dqn-128-1409/data/mesh128-1974-1411.json"
    net = json.loads(path.read_text())["comparators"][784:]
    return [(a // 2, b // 2) for a, b in net if a % 2 == b % 2 == 0]


def search(exe, width, seed, focus, steps, depth, net, cases):
    fields = [width, focus, seed, steps, int(depth), len(net), len(cases)]
    fields.extend(itertools.chain.from_iterable(net))
    fields.extend(cases)
    result = subprocess.run(
        [exe],
        input=" ".join(map(str, fields)),
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    )
    return [tuple(map(int, line.split())) for line in result.stdout.splitlines()]


def compare(net, name):
    if net != quarter._pairs(quarter.DATA / (name + ".json")):
        raise ValueError(f"{name} differs from the archived comparator list")
    print(f"Reproduced {name}, {len(net)} comparators", flush=True)


def kernel(exe):
    cases = list(kernel_cases(8))
    small = search(exe, 64, 4, 30, 3663845, False, initial(), cases)
    net = search(exe, 64, 44, 64, 789937, True, small, cases)
    compare(net, "young_8x8")


def corner(exe, n):
    from . import records

    k, focus, steps = records.CORNERS[n]
    parent, prefix = records.parent(n)
    first, tail = records.split(parent["nw"][prefix:], k)
    cases = records.reachable(n, first, k)
    net = search(exe, k, 1, focus, steps, False, tail, cases)
    compare(net, f"corner_{n}")


def main():
    from . import records

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", choices=records.WIDTHS, type=int, action="append")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        exe = pathlib.Path(directory) / "search"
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
        kernel(exe)
        for n in args.width or records.WIDTHS:
            corner(exe, n)


if __name__ == "__main__":
    main()
