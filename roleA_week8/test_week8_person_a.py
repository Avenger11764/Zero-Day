"""
Unit tests verifying Role A (Data & Capture) deliverables for Week 8.
Stdlib-only so they run in minimal review environments without numpy/torch.
"""

import json
import unittest
from pathlib import Path

from detection.d1_comparison_protocol import (
    EXPECTED_FAMILIES,
    SEEDS,
    WEEK8_UNIGRAM_GATE_AUROC,
    build_d1_comparison_manifest,
    evaluate_week8_gate,
    verify_split_contract,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Week8PersonATests(unittest.TestCase):
    def test_01_split_contract_matches_manifest_and_labels(self):
        info = verify_split_contract()
        self.assertEqual(info["train_benign_count"], 833)
        self.assertEqual(info["val_benign_count"], 2186)
        self.assertEqual(info["test_total_count"], 2932)
        self.assertEqual(info["test_benign_count"], 2186)
        self.assertEqual(info["test_attack_count"], 746)
        self.assertEqual(info["attack_families"], EXPECTED_FAMILIES)

    def test_02_d1_manifest_published_and_valid(self):
        manifest_path = PROJECT_ROOT / "data" / "splits" / "d1_comparison_manifest.json"
        self.assertTrue(manifest_path.exists(), "Missing data/splits/d1_comparison_manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["seeds"], SEEDS)
        self.assertEqual(data["gate_threshold_macro_auroc"], WEEK8_UNIGRAM_GATE_AUROC)
        self.assertFalse(
            data["options"]["option_b_syscall_token_stream"]["prior_non_comparable_reference"]["comparable_to_held_out_protocol"]
        )

    def test_03_week8_gate_evaluator(self):
        self.assertFalse(evaluate_week8_gate(0.7525)["passed"])
        self.assertFalse(evaluate_week8_gate(0.787)["passed"])
        self.assertTrue(evaluate_week8_gate(0.795)["passed"])

    def test_04_live_build_matches_published_manifest(self):
        built = build_d1_comparison_manifest()
        self.assertEqual(built["seeds"], [0, 1, 2, 3])
        self.assertEqual(built["split_contract"]["test_attack_count"], 746)


if __name__ == "__main__":
    unittest.main()
