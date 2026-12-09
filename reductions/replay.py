"""Reconstruct and verify the 43-input sorter using only the standard library."""

import argparse
import hashlib
import itertools
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE / "upstream" / "Sort_44_309_19.json"
CIRCUIT = HERE / "Sort_43_302_19.json"


def prune(gates):
    """Fix input 16 high, remove its path, and untangle reversed comparators."""
    # Label 43 represents the sentinel, larger than all remaining inputs.
    labels = list(range(43))
    labels.insert(16, 43)
    net = []
    for a, b in gates:
        low, high = sorted((labels[a], labels[b]))
        labels[a], labels[b] = low, high
        if high != 43:
            net.append((low, high))
    if labels != list(range(44)) or len(net) != 304:
        raise ValueError("unexpected sentinel path or output permutation")
    # Wires 15 and 42 are compared twice with neither touched in between.
    if net[97] != (15, 42) or net[124] != (15, 42):
        raise ValueError("unexpected repeated comparator")
    if any(15 in gate or 42 in gate for gate in net[98:124]):
        raise ValueError("intervening comparator")
    del net[124]
    return net


# Zero-based indices in the 303-comparator circuit, before any edits.
SITES = (173, 193, 219, 221, 232, 235, 247, 259)
REPLACEMENTS = ((41, 42), (38, 41), (34, 38), (36, 37), (36, 38), (37, 39), (39, 40))


def rewrite(net, patch=REPLACEMENTS):
    """Replace two gates with two, then six gates with five."""
    insert = {173: patch[:2], 219: patch[2:3], 247: patch[3:]}
    out = []
    start = 0
    for index in SITES:
        out.extend(net[start:index])
        out.extend(insert.get(index, ()))
        start = index + 1
    return out + net[start:]


def depth(n, gates):
    available = [0] * n
    for a, b in gates:
        if type(a) is not int or type(b) is not int or not 0 <= a < b < n:
            raise ValueError(f"invalid gate {(a, b)}")
        available[a] = available[b] = 1 + max(available[a], available[b])
    return max(available)


def build():
    source = json.loads(SOURCE.read_text())
    net = rewrite(prune(source["nw"]))
    return {"N": 43, "L": len(net), "D": depth(43, net), "nw": [list(g) for g in net]}


def _run(gates, data):
    data = data[:]
    for a, b in gates:
        data[a], data[b] = data[a] & data[b], data[a] | data[b]
    return data


def _images(gates):
    # Decode two independent groups up to their first crossing.
    inside = range(16, 27)
    outside = [*range(16), *range(27, 43)]
    outer = []
    middle = set(range(1 << 11))
    start = 0
    for a, b in gates:
        if a in inside and b in inside:
            low, high = 1 << (a - 16), 1 << (b - 16)
            middle = {x + high - low if x & low and not x & high else x for x in middle}
        elif a not in inside and b not in inside:
            outer.append((outside.index(a), outside.index(b)))
        else:
            break
        start += 1

    # At each stride, compare corresponding wires of two independent
    # blocks. Every pair of their prior output patterns is reachable.
    strides = (1, 2, 4, 8, 16)
    expected = [(i, i + d) for d in strides for i in range(32) if not i & d]
    if outer != expected:
        raise ValueError("unexpected outer prefix")
    masks = {0, 1}
    for d in strides:
        masks = {(a & b) | ((a | b) << d) for a in masks for b in masks}

    # One bit position per outer case. Loop over every middle case.
    all_ones = (1 << len(masks)) - 1
    patterns = sorted(masks)
    bits = [0] * 43
    for i, wire in enumerate(outside):
        bits[wire] = sum(1 << j for j, x in enumerate(patterns) if x & (1 << i))
    for x in sorted(middle):
        data = bits[:]
        for i, wire in enumerate(inside):
            data[wire] = all_ones if x & (1 << i) else 0
        yield _run(gates[start:], data), len(masks)


def _bad(data):
    for i in range(42):
        cases = data[i] & ~data[i + 1]
        if cases:
            return cases & -cases
    return 0


def verify(item):
    """Exhaust the given network without reading the seed or the rewrite."""
    gates = [tuple(gate) for gate in item["nw"]]
    if (item["N"], item["L"], item["D"]) != (43, len(gates), depth(43, gates)):
        raise ValueError("incorrect width, size or depth")
    checked = 0
    for outputs, size in _images(gates):
        if _bad(outputs):
            raise ValueError("unsorted output")
        checked += size
    return checked


def _options(old, length):
    """Ordered distinct gates using at most one new pair on the same wires."""
    pairs = set(old)
    wires = sorted(set(itertools.chain.from_iterable(pairs)))
    yield from itertools.permutations(sorted(pairs), length)
    for extra in sorted(set(itertools.combinations(wires, 2)) - pairs):
        for group in itertools.permutations(sorted(pairs | {extra}), length):
            if extra in group:
                yield group


def discover(net):
    """Search for replacement pairs at fixed sites without using the answer."""
    cut = SITES[0]
    batches = list(_images(net[:cut]))
    witnesses = [0] * 43
    first = _options([net[i] for i in SITES[:2]], 2)
    second = _options([net[i] for i in SITES[2:]], 5)
    for p, q in itertools.product(first, second):
        candidate = rewrite(net, p + q)
        tail = candidate[cut:]
        if _bad(_run(tail, witnesses)):
            continue
        for data, _ in batches:
            bad = _bad(_run(tail, data))
            if bad:
                # Keep this failing input as a fast rejection test.
                witnesses = [(w << 1) | bool(x & bad) for w, x in zip(witnesses, data)]
                break
        else:
            if depth(43, candidate) <= 19:
                return p + q
    raise ValueError("no valid shorter rewrite at these sites")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--search", action="store_true", help="rediscover the local rewrite"
    )
    args = parser.parse_args()
    if args.search:
        seed = prune(json.loads(SOURCE.read_text())["nw"])
        found = discover(seed)
        print(f"Found {found}")
        if found != REPLACEMENTS:
            raise ValueError("found a different rewrite")
    raw = CIRCUIT.read_bytes()
    item = json.loads(raw)
    if item != build():
        raise ValueError("stored circuit differs from reconstruction")
    count = verify(item)
    print(f"Verified N={item['N']} L={item['L']} D={item['D']} cases={count}")
    print(f"SHA256 {hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    main()
