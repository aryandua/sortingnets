#!/usr/bin/env python3

import unittest

from summarize_q_policy_training import parse_training_log


class TrainingSummaryTest(unittest.TestCase):
    def test_selection_uses_accuracy_then_loss(self):
        report = parse_training_log(
            "\n".join(
                (
                    "training_samples=90 validation_samples=10",
                    "epoch=2 baseline_validation_loss=2.0 "
                    "baseline_validation_demonstration_accuracy=0.2 "
                    "baseline_validation_acceptable_action_accuracy=0.4",
                    "epoch=3 validation_loss=1.8 "
                    "validation_demonstration_accuracy=0.3 "
                    "validation_acceptable_action_accuracy=0.5",
                    "epoch=4 validation_loss=1.7 "
                    "validation_demonstration_accuracy=0.3 "
                    "validation_acceptable_action_accuracy=0.5",
                )
            )
        )
        self.assertEqual(4, report["selected"]["epoch"])
        self.assertEqual(0.1, report["acceptable_accuracy_absolute_gain"])
        self.assertEqual(0.25, report["acceptable_accuracy_relative_gain"])

    def test_missing_baseline_is_rejected(self):
        with self.assertRaises(RuntimeError):
            parse_training_log(
                "training_samples=90 validation_samples=10\n"
                "epoch=3 validation_loss=1.8 "
                "validation_demonstration_accuracy=0.3 "
                "validation_acceptable_action_accuracy=0.5"
            )


if __name__ == "__main__":
    unittest.main()
