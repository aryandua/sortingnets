#!/usr/bin/env python3
"""Import one published sorting network by its stable HTML anchor."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import urllib.request
from pathlib import Path

from verifier import score_bit_parallel

DEFAULT_URL = "https://bertdobbelaere.github.io/sorting_networks.html"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network_id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()

    identifier = re.fullmatch(
        r"N(?P<n>\d+)L(?P<length>\d+)D(?P<depth>\d+)",
        args.network_id,
    )
    if identifier is None:
        raise SystemExit(
            "network id must have the form N<inputs>L<size>D<depth>"
        )
    n = int(identifier.group("n"))
    expected_length = int(identifier.group("length"))
    depth = int(identifier.group("depth"))

    request = urllib.request.Request(
        args.url,
        headers={"User-Agent": "sortingnets-record-search/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        source = response.read()
    text = source.decode("utf-8")
    match = re.search(
        r'<tr id="{}">.*?<p class="mono">(.*?)</p>'.format(
            re.escape(args.network_id)
        ),
        text,
        flags=re.DOTALL,
    )
    if match is None:
        raise RuntimeError(
            f"network anchor {args.network_id} was not found"
        )
    body = html.unescape(match.group(1))
    actions = [
        (int(left), int(right))
        for left, right in re.findall(r"\((\d+),(\d+)\)", body)
    ]
    if len(actions) != expected_length:
        raise RuntimeError(
            f"anchor contains {len(actions)} comparators, "
            f"expected {expected_length}"
        )
    if any(
        not 0 <= left < right < n for left, right in actions
    ):
        raise RuntimeError("anchor contains an invalid comparator")
    score = score_bit_parallel(n, actions)
    if not score["valid"]:
        raise RuntimeError(
            "published network failed the independent verifier"
        )
    encoded_actions = json.dumps(
        [list(comparator) for comparator in actions],
        separators=(",", ":"),
    ).encode()
    output = {
        "n": n,
        "length": len(actions),
        "depth": depth,
        "valid": True,
        "source": args.url,
        "source_anchor": args.network_id,
        "source_document_sha256": hashlib.sha256(source).hexdigest(),
        "candidate_sha256": hashlib.sha256(
            encoded_actions
        ).hexdigest(),
        "actions": [
            list(comparator) for comparator in actions
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        f"id={args.network_id} n={n} length={len(actions)} "
        f"valid={score['valid']} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
