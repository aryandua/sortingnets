"""Independent, standard-library-only exhaustive zero-one verifier."""

import argparse
import json
from functools import lru_cache
from pathlib import Path


def layers(width, comparators):
    """Schedule as early as possible while preserving the order on each wire."""
    latest = [-1] * width
    schedule = []
    for pair in comparators:
        i, j = pair
        if type(i) is not int or type(j) is not int or not 0 <= i < j < width:
            raise ValueError(f"invalid comparator {pair} for width {width}")
        layer = max(latest[i], latest[j]) + 1
        if layer == len(schedule):
            schedule.append([])
        schedule[layer].append((i, j))
        latest[i] = latest[j] = layer
    return schedule


@lru_cache(maxsize=14)
def inputs_by_wire(width):
    # Each bit position denotes a distinct input. Build complete wire truth tables.
    return tuple(
        int.from_bytes(bytes(
            sum(((base + lane) >> wire & 1) << lane for lane in range(8))
            for base in range(0, 1 << width, 8)
        ), 'little')
        for wire in range(width)
    )


def verify(width, comparators):
    if type(width) is not int or not 4 <= width <= 14:
        raise ValueError("the verifier supports the thesis widths 4 through 14")
    depth = len(layers(width, comparators))
    wires = list(inputs_by_wire(width))
    for i, j in comparators:
        a, b = wires[i], wires[j]
        wires[i], wires[j] = a & b, a | b
    unsorted = 0
    for left, right in zip(wires, wires[1:]):
        unsorted |= left & ~right
    witness = (unsorted & -unsorted).bit_length() - 1 if unsorted else None
    return {
        'valid': not unsorted,
        'input_count': 1 << width,
        'failed_input_count': unsorted.bit_count(),
        'comparator_count': len(comparators),
        'depth': depth,
        'counterexample': [(witness >> i) & 1 for i in range(width)]
        if witness is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('networks', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = []
    for path in args.networks:
        records = json.loads(path.read_text())
        if isinstance(records, dict):
            records = [records]
        for record in records:
            results.append({**record, **verify(record['width'], record['comparators'])})
    result = json.dumps(results, indent=2) + '\n'
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end='')
    return int(any(not row['valid'] for row in results))


if __name__ == '__main__':
    raise SystemExit(main())
