#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class MergeSeedCorporaTests(unittest.TestCase):
    def test_trusted_and_verified_modes_produce_identical_merge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_a = root / "a.json"
            source_b = root / "b.json"
            verified_output = root / "verified.json"
            trusted_output = root / "trusted.json"
            network = {"n": 2, "length": 1, "actions": [[0, 1]]}
            source_a.write_text(json.dumps([network]) + "\n")
            source_b.write_text(json.dumps([network, network]) + "\n")
            common = [
                sys.executable,
                str(Path(__file__).with_name("merge_seed_corpora.py")),
            ]

            verified = subprocess.run(
                [
                    *common,
                    str(verified_output),
                    str(source_a),
                    str(source_b),
                    "--n",
                    "2",
                    "--length",
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            trusted = subprocess.run(
                [
                    *common,
                    str(trusted_output),
                    str(source_a),
                    str(source_b),
                    "--n",
                    "2",
                    "--length",
                    "1",
                    "--trusted-verified-inputs",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertEqual(
                json.loads(verified_output.read_text()),
                json.loads(trusted_output.read_text()),
            )
            self.assertIn("trusted_inputs=False", verified.stdout)
            self.assertIn("trusted_inputs=True", trusted.stdout)


if __name__ == "__main__":
    unittest.main()
