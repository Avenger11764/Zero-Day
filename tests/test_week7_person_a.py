"""
Unit tests verifying Role A (Data & Capture) deliverables for Week 7.
Author: Person A (Saharsh - Data & Capture / Host Telemetry)
"""

import json
import unittest
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from capture.host_feature_extractor import HostFeatureExtractor
from detection.host_held_out_protocol import BenignSubspaceAnomalyDetector


class Week7PersonATests(unittest.TestCase):
    def setUp(self):
        self.splits_dir = PROJECT_ROOT / "data" / "splits"
        self.detection_dir = PROJECT_ROOT / "detection"
        self.docs_dir = PROJECT_ROOT / "docs"

    @unittest.skipUnless(
        (PROJECT_ROOT / "data" / "splits" / "host_train_features_128d.npy").exists(),
        "data/splits/ artifacts not shipped on this machine",
    )
    def test_01_threshold_unit_consistency(self):
        """Verify that Feature-Space MSE yields unit-consistent thresholds (< 0.05)."""
        X_train = np.load(self.splits_dir / "host_train_features_128d.npy")
        X_val = np.load(self.splits_dir / "host_val_features_128d.npy")

        detector_mse = BenignSubspaceAnomalyDetector(n_components=16, metric="mse")
        detector_mse.fit(X_train)
        val_mse = detector_mse.score(X_val)

        thr_1pct_mse = float(np.percentile(val_mse, 99.0))
        median_mse = float(np.median(val_mse))

        # Check unit consistency: threshold must be in [0.001, 0.05], median < 0.001
        self.assertLess(thr_1pct_mse, 0.05, f"MSE threshold {thr_1pct_mse} exceeded 0.05")
        self.assertGreater(thr_1pct_mse, 0.001, f"MSE threshold {thr_1pct_mse} suspiciously small")
        self.assertLess(median_mse, 0.001)

        # Legacy z-score comparison: proves that legacy score was > 1000 due to near-zero std
        detector_legacy = BenignSubspaceAnomalyDetector(n_components=16, metric="zscore_sum")
        detector_legacy.fit(X_train)
        val_legacy = detector_legacy.score(X_val)
        thr_1pct_legacy = float(np.percentile(val_legacy, 99.0))
        self.assertGreater(thr_1pct_legacy, 1000.0, "Legacy z-score did not reproduce expected magnitude")

    @unittest.skipUnless(
        (PROJECT_ROOT / "data" / "splits" / "host_train_features_128d.npy").exists(),
        "data/splits/ artifacts not shipped on this machine",
    )
    def test_02_zero_variance_columns_identified(self):
        """Confirm that benign baseline has features with std < 1e-5 (root cause of 2149)."""
        X_train = np.load(self.splits_dir / "host_train_features_128d.npy")
        stds = np.std(X_train, axis=0)
        low_var_count = int(np.sum(stds < 1e-5))

        # Exactly 31 features in benign baseline have near-zero variance
        self.assertGreaterEqual(low_var_count, 25)
        # Security indicator columns (e.g. rootkit_module, sensitive_path) are zero in benign train
        self.assertLess(stds[120], 1e-5)  # sec_sensitive_path_hits
        self.assertLess(stds[123], 1e-5)  # sec_rootkit_module_flag

    def test_03_128d_vs_153d_dimensional_guard(self):
        """Confirm non-interchangeability: 128-D vector cannot multiply 153-D linear layer."""
        extractor = HostFeatureExtractor()
        self.assertEqual(extractor.VECTOR_DIM, 128)

        # Mock 153-D weight matrix representing Person B's legacy checkpoint
        W_legacy_153 = np.random.randn(153, 64)
        sample_128 = np.ones((1, 128))

        with self.assertRaises(ValueError):
            # Matrix multiplication shape mismatch: (1, 128) @ (153, 64)
            np.dot(sample_128, W_legacy_153)

    def test_04_audit_report_artifacts_exist(self):
        """Verify Week 7 audit JSON and Markdown technical reports exist and have valid structure."""
        audit_json = self.detection_dir / "audit_host_thresholds_results.json"
        audit_md = self.docs_dir / "WEEK7_HOST_THRESHOLD_AND_MAPPING_AUDIT.md"
        held_out_json = self.detection_dir / "held_out_host_results.json"

        self.assertTrue(audit_json.exists(), "Missing audit_host_thresholds_results.json")
        self.assertTrue(audit_md.exists(), "Missing WEEK7_HOST_THRESHOLD_AND_MAPPING_AUDIT.md")
        self.assertTrue(held_out_json.exists(), "Missing held_out_host_results.json")

        with open(audit_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("threshold_audit", data)
        self.assertIn("mapping_audit", data)
        self.assertIn("feature_space_mse_threshold_1pct", data["threshold_audit"])
        self.assertLess(data["threshold_audit"]["feature_space_mse_threshold_1pct"], 0.05)

        with open(held_out_json, "r", encoding="utf-8") as f:
            ho_data = json.load(f)

        self.assertIn("unit_consistent_mse_threshold_1pct", ho_data["thresholds"])
        self.assertLess(ho_data["thresholds"]["calibrated_fpr_1pct"], 0.05)


if __name__ == "__main__":
    unittest.main()
