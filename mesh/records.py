"""Reconstruct the 128- and 256-input mesh sorters and verify the exact released gate lists."""

import argparse
import hashlib
import itertools
import json
import pathlib
import subprocess
import tempfile

from . import quarter

HERE = pathlib.Path(__file__).resolve().parent
DQN = HERE.parent / "dqn-128-1409"
WIDTHS = (128, 256)
# Size of the output region, focus width, and number of search steps.
CORNERS = {128: (26, 20, 2776160), 256: (36, 36, 19428)}


def dual(net, n):
    """Reflect wire order and complement values. The low wire still gets min."""
    return [(n - 1 - b, n - 1 - a) for a, b in net]


def split(net, k):
    """Commute the terminal comparisons within wires 0..k-1 to the end."""
    first, tail = [], []
    free = set(range(k))
    for a, b in reversed(net):
        if a in free and b in free:
            tail.append((a, b))
        else:
            free.discard(a)
            free.discard(b)
            first.append((a, b))
    return first[::-1], tail[::-1]


def record(n, gates):
    return {"N": n, "L": len(gates), "D": len(quarter._layers(n, gates)), "nw": gates}


def parent(n):
    """Return the sorter before optimizing its ends and its prefix length."""
    if n not in WIDTHS:
        raise ValueError(f"unsupported width {n}")
    if n == 128:
        path = DQN / "sorting_network_128_1409_dqn.json"
        net = [tuple(p) for p in json.loads(path.read_text())["comparators"][:784]]
        part = quarter._pairs(quarter.DATA / "young_8x8.json")
        net.extend((2 * a, 2 * b) for a, b in part)
        net.extend((2 * a + 1, 2 * b + 1) for a, b in dual(part, 64))
        # The even stream has between 0 and 8 more zeros than the odd stream.
        for gap in (4, 2, 1):
            net.extend((2 * i + 1, 2 * (i + gap)) for i in range(64 - gap))
        return record(n, net), 784

    return record(n, quarter.parent_gates()), 1920


def ends(n):
    k = CORNERS[n][0]
    part = quarter._pairs(quarter.DATA / f"corner_{n}.json")
    quarter._layers(k, part)
    return k, part, part


def build(n):
    base, start = parent(n)
    k, left, right = ends(n)
    first, _ = split(base["nw"][start:], k)
    middle, _ = split(dual(first, n), k)
    gates = base["nw"][:start] + dual(middle, n) + left + dual(right, n)
    return record(n, gates)


def small_shapes(rows, limit):
    """All sorted row zero counts of total strictly less than limit."""

    def visit(counts, maximum, remaining):
        yield counts + (0,) * (rows - len(counts))
        if len(counts) < rows:
            for zeros in range(1, min(maximum, remaining) + 1):
                yield from visit(counts + (zeros,), zeros, remaining - zeros)

    return visit((), 16, limit - 1)


def reachable(n, first, k, *, high=False):
    """Project the cases still requiring work onto the k terminal wires.

    The parent sorts. With k or more zeros, these outputs are all zero. The
    removed terminal gates preserve their zero count, so the inputs to them
    must already be all zero. At the high end apply the same argument to ones.
    """
    h = n // 16
    rows = (
        [list(range(i, i + 16)) for i in range(0, n, 16)]
        if n == 128
        else quarter._mesh()
    )
    if high:
        rows = [[n - 1 - i for i in reversed(row)] for row in reversed(rows)]

    # Only simulate gates that can influence the selected outputs.
    live = set(range(k))
    cone = []
    for a, b in reversed(first):
        if a in live or b in live:
            live.update((a, b))
            cone.append((a, b))

    seen = set()
    shapes = small_shapes(h, k)
    while True:
        batch = list(itertools.islice(shapes, 4096))
        if not batch:
            break
        bits = quarter._sorted_inputs(rows, batch)
        for a, b in reversed(cone):
            bits[a], bits[b] = bits[a] & bits[b], bits[a] | bits[b]
        # Partition the packed inputs by output value, from wire 0 upwards.
        words = {0: (1 << len(batch)) - 1}
        for i, wire in enumerate(bits[:k]):
            next_words = {}
            for value, tests in words.items():
                on = tests & wire
                off = tests ^ on
                if on:
                    next_words[value | (1 << i)] = on
                if off:
                    next_words[value] = off
            words = next_words
        seen.update(words)
    if n == 128:
        # This search run included the trivial all-zero case as well.
        seen.add(0)
    return sorted(seen)


def verify_128(gates):
    """Use the thesis repository's independent, exhaustive 8×16 verifier."""
    with tempfile.TemporaryDirectory() as directory:
        binary = pathlib.Path(directory) / "verify"
        path = pathlib.Path(directory) / "pairs.txt"
        path.write_text("n: 128\n" + "".join(f"{a},{b}\n" for a, b in gates))
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                DQN / "verify_sorting_network_128.cpp",
                "-o",
                binary,
            ],
            check=True,
        )
        subprocess.run([binary, path], check=True)


def verify(item):
    n = item["N"]
    gates = [tuple(pair) for pair in item["nw"]]
    if {**item, "nw": gates} != build(n):
        raise ValueError("serialized circuit does not match the construction")
    if n == 128:
        verify_128(gates)
        return

    # Establish the parent first. Then both disjoint terminal rewrites need
    # only sort their projected inputs to produce exactly the parent's output.
    base, start = parent(n)
    quarter.verify(base)
    k, left, right = ends(n)
    cleanup = base["nw"][start:]
    for high, original, tail in [
        (False, cleanup, left),
        (True, dual(cleanup, n), right),
    ]:
        first, _ = split(original, k)
        cases = reachable(n, first, k, high=high)
        bits = [sum(((x >> i) & 1) << j for j, x in enumerate(cases)) for i in range(k)]
        quarter._check_patterns(tail, bits, "terminal rewrite")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", choices=WIDTHS, type=int, action="append")
    args = parser.parse_args()
    for n in args.width or WIDTHS:
        path = HERE / "networks" / f"{n}.json"
        data = path.read_bytes()
        item = json.loads(data)
        if item["N"] != n:
            raise ValueError(f"incorrect wire count in {path}")
        verify(item)
        print(
            f"N={n} size={item['L']} depth={item['D']} sha256={hashlib.sha256(data).hexdigest()}"
        )


if __name__ == "__main__":
    main()
