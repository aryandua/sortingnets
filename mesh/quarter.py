"""Build and verify the 16 × 16 parent sorter before shortening its ends."""

import itertools
import json
import pathlib

DATA = pathlib.Path(__file__).parent / "data"
GROUPS = DATA.parents[1] / "merge58" / "upstream"
Comparator = tuple[int, int]


def _pairs(path: pathlib.Path) -> list[Comparator]:
    return [tuple(pair) for pair in json.loads(path.read_text())]


def _layers(n: int, net: list[Comparator]) -> list[list[Comparator]]:
    result = []
    available = [0] * n
    for a, b in net:
        if type(a) is not int or type(b) is not int or not 0 <= a < b < n:
            raise ValueError(f"invalid comparator {(a, b)} on {n} wires")
        t = max(available[a], available[b])
        if t == len(result):
            result.append([])
        result[t].append((a, b))
        available[a] = available[b] = t + 1
    return result


def _mesh():
    # Interleave pairs of rows so the four parity classes are wires j mod 4.
    return [[32 * (r // 2) + 2 * c + r % 2 for c in range(16)] for r in range(16)]


def _streams(rows: list[list[int]]) -> list[list[int]]:
    return [
        [w for row in rows[pr::2] for w in row[pc::2]]
        for pc in range(2)
        for pr in range(2)
    ]


def parent_gates():
    """Sort both axes, then each parity class, then merge the four streams."""
    rows = _mesh()
    sorter = json.loads((GROUPS / "Sort_16_60_10.json").read_text())["nw"]
    net = []
    for wires in (*zip(*rows), *rows):
        net.extend((wires[a], wires[b]) for a, b in sorter)
    kernel = _pairs(DATA / "young_8x8.json")
    for j, stream in enumerate(_streams(rows)):
        # Reversing both axes and complementing preserves the sorted-mesh domain.
        if j < 2:
            net.extend((stream[a], stream[b]) for a, b in kernel)
        else:
            net.extend((stream[-1 - b], stream[-1 - a]) for a, b in kernel)
    path = DATA / "upstream" / "Young4_16x16_835_10.json"
    merger = json.loads(path.read_text())["nw"]
    net.extend(gate for layer in _layers(256, merger) for gate in sorted(layer))
    return net


def profiles() -> frozenset[tuple[int, int, int, int]]:
    """Enumerate the four zero counts attainable after row and column sorting.

    For each added row the count k of zeros can be any integer from 0 to the
    previous row's count. There are ceil(k/2) zeros in the even columns and
    floor(k/2) in the odd columns, all belonging to this row's parity.
    """
    states = {(16, 0, 0, 0, 0)}
    for row in range(16):
        successors = set()
        for bound, a, b, c, d in states:
            for k in range(bound + 1):
                even, odd = (k + 1) // 2, k // 2
                if row % 2:
                    successors.add((k, a, b + even, c, d + odd))
                else:
                    successors.add((k, a + even, b, c + odd, d))
        states = successors
    return frozenset(q[1:] for q in states)


def _check_patterns(net, bits, label):
    # A bit position is one binary test case. min/max are AND/OR.
    bits = list(bits)
    for a, b in net:
        bits[a], bits[b] = bits[a] & bits[b], bits[a] | bits[b]
    for i in range(len(bits) - 1):
        bad = bits[i] & ~bits[i + 1]
        if bad:
            raise ValueError(
                f"{label} fails at wire {i}, pattern {bad.bit_length() - 1}"
            )


def _all_inputs(n):
    for k in range(n):
        half = 1 << k
        word = ((1 << half) - 1) << half
        for j in range(k + 1, n):
            word |= word << (1 << j)
        yield word


def _sorted_inputs(groups, counts):
    """Pack tests in which each group has the given number of leading zeros."""
    buckets = [[0] * (len(g) + 1) for g in groups]
    for i, profile in enumerate(counts):
        for hist, k in zip(buckets, profile):
            hist[k] |= 1 << i
    words = [0] * sum(map(len, groups))
    for wires, hist in zip(groups, buckets):
        ones = 0
        for k, wire in enumerate(wires):
            ones |= hist[k]
            words[wire] = ones
    return words


def _take_groups(pairs, groups):
    """Decode a stage of the supplied comparator list without reading any seed."""
    positions = {
        w: (g, i) for g, group in enumerate(groups) for i, w in enumerate(group)
    }
    if sorted(positions) != list(range(sum(map(len, groups)))):
        raise ValueError("stage does not partition the wires")
    subnets = [[] for _ in groups]
    for end, (a, b) in enumerate(pairs):
        g, i = positions[a]
        h, j = positions[b]
        if g != h:
            return pairs[end:], subnets
        subnets[g].append((i, j))
    return [], subnets


def verify(record: dict) -> int:
    """Independently check each stage of a serialized sorter. Return profile count.

    The prefix sorts columns and rows, in either order. Sorting the second
    dimension preserves the first order by monotonicity of order statistics.
    Thus every quarter is itself sorted in both dimensions. Check each
    quarter on all such binary matrices and the remaining suffix on all
    attainable four-stream counts. The zero-one principle completes the proof.
    """
    n = record["N"]
    if type(n) is not int or n != 256:
        raise ValueError("expected 256 wires")
    pairs = record["nw"]
    if len(pairs) != record["L"] or len(_layers(n, pairs)) != record["D"]:
        raise ValueError("incorrect comparator count or depth")
    rows = _mesh()
    columns = list(zip(*rows))
    row_first = pairs and any(all(w in row for w in pairs[0]) for row in rows)
    for groups in (rows, columns) if row_first else (columns, rows):
        pairs, subnets = _take_groups(pairs, groups)
        patterns = list(_all_inputs(len(groups[0])))
        for subnet in set(map(tuple, subnets)):
            _check_patterns(subnet, patterns, "row or column sorter")
    streams = _streams(rows)
    pairs, subnets = _take_groups(pairs, streams)
    unique = {(len(s) // 8, tuple(net)) for s, net in zip(streams, subnets)}
    for sub_h, net in unique:
        sub_rows = [range(8 * r, 8 * r + 8) for r in range(sub_h)]
        stairs = itertools.combinations_with_replacement(range(8, -1, -1), sub_h)
        _check_patterns(net, _sorted_inputs(sub_rows, stairs), "quarter sorter")
    counts = sorted(profiles())
    _check_patterns(pairs, _sorted_inputs(streams, counts), "final merger")
    return len(counts)
