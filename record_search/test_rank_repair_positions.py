#!/usr/bin/env python3
"""Tests for exact repair-position ranking and record preservation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rank_repair_positions import main
from verifier import verify_scalar


class RankRepairPositionsTest(unittest.TestCase):
    def test_exact_radius_one_record_is_archived(self) -> None:
        near_network = [
            [0, 1],
            [2, 3],
            [0, 2],
            [1, 3],
            [0, 3],
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "near.json"
            output = root / "ranked.json"
            candidates.write_text(
                json.dumps(
                    [
                        {
                            "n": 4,
                            "length": 5,
                            "valid": False,
                            "actions": near_network,
                        }
                    ]
                )
            )
            argv = [
                "rank_repair_positions.py",
                str(candidates),
                str(output),
                "--n",
                "4",
                "--length",
                "5",
                "--top",
                "2",
                "--actions-per-position",
                "1",
            ]
            with patch.object(sys, "argv", argv):
                self.assertEqual(main(), 10)
            record_path = root / "ranked_record_candidate.json"
            record = json.loads(record_path.read_text())
            self.assertEqual(record["replaced_position"], 4)
            self.assertEqual(record["actions"][4], [1, 2])
            self.assertTrue(
                verify_scalar(4, record["actions"])["valid"]
            )


if __name__ == "__main__":
    unittest.main()
