"""Replay checkpoint discoveries and verify the 128-input result on CPU."""

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from heapq import heapify, heappop, heappush
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import pickle
import shlex
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARCHIVE = DATA / "mesh128-fresh-70241.pt"
PUBLISHED = ROOT.parents[1] / "sorting_network_128_1409_dqn.json"
WINNING_TASKS = (2, 17)
EXPECTED_SHA256 = "fab966ff07129f5fe311377b6876f4bf7a71c0625bfef50187d77e20a7335f17"


def read_json(path):
    return json.loads(path.read_text())


def check_inputs():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        if sha256((DATA / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {filename}")


def ignore_tensor(*_):
    return None


class DiscoveryReader(pickle.Unpickler):
    """Decode the trainer's metadata without loading weights or calling PyTorch."""

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): None,
            ("torch._utils", "_rebuild_tensor_v2"): ignore_tensor,
        }
        try:
            return allowed[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"Unexpected checkpoint global: {module}.{name}") from None

    def persistent_load(self, reference):
        if not isinstance(reference, tuple) or reference[0] != "storage":
            raise pickle.UnpicklingError("Unexpected checkpoint storage reference")
        return None


def read_discoveries(checkpoint):
    with ZipFile(checkpoint) as archive:
        members = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(members) != 1:
            raise ValueError("Expected a single PyTorch checkpoint metadata file")
        payload = archive.read(members[0])
    return DiscoveryReader(BytesIO(payload)).load()["discoveries"]


@dataclass(frozen=True)
class Edit:
    sites: tuple
    program: tuple


def translate(discoveries):
    metadata = read_json(DATA / "mesh128-handoff-reference-gpu.json")
    tasks = read_json(DATA / "mesh128-handoff-reference-language.json")["tasks"]
    by_id = {task["index"]: task for task in tasks}
    # The original task compiler enumerates ascending local pairs in
    # lexicographic order. The .npz bundled for training stores the same pairs.
    actions = tuple(combinations(range(max(len(row["wires"]) for row in metadata)), 2))
    edits = {}
    for index, program in discoveries.items():
        task = by_id[metadata[index]["task_id"]]
        wires = task["ports"]
        sites = tuple(task["sites"])
        gates = tuple((wires[a], wires[b]) for a, b in (actions[move] for move in program))
        if len(gates) < len(sites):
            edits[index] = Edit(sites, gates)
    return edits


def compose(gates, edits):
    """Collapse rewrite regions and topologically order the remaining nodes."""
    owners = list(range(len(gates)))
    for index, edit in enumerate(edits, start=len(gates)):
        for site in edit.sites:
            if owners[site] != site:
                return None
            owners[site] = index

    followers = {node: set() for node in owners}
    incoming = dict.fromkeys(followers, 0)
    last = [None] * 128
    for gate, owner in zip(gates, owners):
        for wire in gate:
            previous = last[wire]
            if previous is not None and previous != owner and owner not in followers[previous]:
                followers[previous].add(owner)
                incoming[owner] += 1
            last[wire] = owner

    queue = [node for node, degree in incoming.items() if degree == 0]
    heapify(queue)
    ordered = []
    while queue:
        node = heappop(queue)
        ordered.append(node)
        for child in followers[node]:
            incoming[child] -= 1
            if incoming[child] == 0:
                heappush(queue, child)
    if len(ordered) != len(incoming):
        return None

    rewritten = []
    for node in ordered:
        if node < len(gates):
            rewritten.append(gates[node])
        else:
            rewritten.extend(edits[node - len(gates)].program)
    return rewritten


def verify(checkpoint, destination):
    check_inputs()
    edits = translate(read_discoveries(checkpoint or ARCHIVE))
    reference = read_json(DATA / "mesh128-1974-1411.json")
    gates = [tuple(pair) for pair in reference["comparators"]]
    start = reference["row_sorter_gates"] + reference["column_sorter_gates"]
    if len(gates) != 1411 or start != 784:
        raise ValueError("Unexpected reference network")
    if checkpoint is None:
        pairs = [WINNING_TASKS]
    else:
        pairs = list(combinations(edits, 2))

    with TemporaryDirectory(prefix="sortingnet-128-") as temp:
        binary = Path(temp) / "verify"
        candidate = Path(temp) / "network.txt"
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run([*compiler, "-O3", "-std=c++17", str(ROOT / "verify_sorting_network_128.cpp"),
                        "-o", str(binary)], check=True)
        for ids in pairs:
            cleanup = compose(gates[start:], [edits[i] for i in ids])
            if cleanup is None or start + len(cleanup) > 1409:
                continue
            network = gates[:start] + cleanup
            payload = ("n: 128\n" + "".join(f"{a},{b}\n" for a, b in network)).encode("ascii")
            digest = sha256(payload).hexdigest()
            if checkpoint is None:
                published = read_json(PUBLISHED)
                if digest != EXPECTED_SHA256 or network != [tuple(pair) for pair in published["comparators"]]:
                    raise ValueError("Replay differs from the published comparator list")
            candidate.write_bytes(payload)
            result = subprocess.run([str(binary), str(candidate)], capture_output=True, text=True, check=False)
            if result.returncode:
                if checkpoint is None:
                    raise ValueError(result.stderr.strip())
                continue
            if destination is not None:
                destination.write_bytes(payload)
            print(result.stdout.strip())
            print(f"SHA-256 {digest}")
            return
    raise ValueError("No pair of checkpoint rewrites produced a verified network within 1,409 comparators")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Try pairs from a freshly trained checkpoint")
    parser.add_argument("--output", type=Path, help="Write the verified comparator text to this path")
    args = parser.parse_args()
    try:
        verify(args.checkpoint, args.output)
    except (ValueError, KeyError, IndexError, OSError, pickle.UnpicklingError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Replay failed: {error}\n")


if __name__ == "__main__":
    main()
