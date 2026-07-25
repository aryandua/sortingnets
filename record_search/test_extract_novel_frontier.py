#!/usr/bin/env python3
"""Tests for verified Q-frontier novelty extraction."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract_novel_frontier
from verifier import score_bit_parallel


class ExtractNovelFrontierTest(unittest.TestCase):
    def test_trusted_scores_prefilter_before_exact_rescoring(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            known = root / "known.json"
            frontier = root / "frontier.json"
            output = root / "output.json"
            known.write_text("[]\n")
            frontier.write_text(
                json.dumps(
                    [
                        {
                            "failing_input_count": 2,
                            "actions": [[0, 2]],
                        },
                        {
                            "failing_input_count": 3,
                            "actions": [[0, 1]],
                        },
                    ]
                )
            )
            arguments = [
                "extract_novel_frontier.py",
                str(output),
                str(frontier),
                "--known",
                str(known),
                "--n",
                "3",
                "--length",
                "1",
                "--failures",
                "2",
                "--trusted-frontier-scores",
                "--workers",
                "1",
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "extract_novel_frontier.score_bit_parallel",
                    wraps=score_bit_parallel,
                ) as scorer,
            ):
                self.assertEqual(extract_novel_frontier.main(), 0)
            self.assertEqual(scorer.call_count, 1)
            result = json.loads(output.read_text())
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["actions"], [[0, 2]])


if __name__ == "__main__":
    unittest.main()
