"""Host-pillar M6-equivalent drift wiring tests.

No model or dataset is required: the host monitor is exercised directly with
synthetic benign/stream scores, mirroring tests/test_week7_drift.py.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

_DETECTION = Path(__file__).resolve().parents[1] / "detection"
if str(_DETECTION) not in sys.path:
    sys.path.insert(0, str(_DETECTION))

from detection.host_drift_monitor import (
    HostDriftMonitor,
    calibrate_host_monitor,
    HOST_DRIFT_THRESHOLD,
)


class HostDriftTests(unittest.TestCase):
    def test_calibration_uses_benign_scores(self):
        rng = np.random.default_rng(0)
        benign = rng.normal(0.20, 0.01, 500)
        mon = calibrate_host_monitor(benign, score_name="host_sae_mse")
        self.assertEqual(mon.score_name, "host_sae_mse")
        self.assertAlmostEqual(mon.baseline_mean, float(benign.mean()), places=9)
        self.assertAlmostEqual(mon.baseline_std, float(benign.std()), places=9)

    def test_empty_baseline_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_host_monitor([])

    def test_insufficient_stream_is_not_drift(self):
        mon = HostDriftMonitor()
        mon.set_baseline([0.20] * 500)
        for _ in range(50):
            mon.add_score(0.60)
        rep = mon.check_drift()
        self.assertEqual(rep["status"], "insufficient_data")
        self.assertFalse(rep["drift_detected"])

    def test_stable_stream(self):
        rng = np.random.default_rng(1)
        benign = rng.normal(0.20, 0.01, 500)
        mon = calibrate_host_monitor(benign)
        for s in rng.normal(0.20, 0.01, 300):
            mon.add_score(float(s))
        rep = mon.check_drift()
        self.assertEqual(rep["status"], "stable")
        self.assertFalse(rep["drift_detected"])

    def test_shifted_stream_alarms(self):
        rng = np.random.default_rng(2)
        benign = rng.normal(0.20, 0.01, 500)
        mon = calibrate_host_monitor(benign)
        for s in rng.normal(0.20 + HOST_DRIFT_THRESHOLD + 0.02, 0.01, 300):
            mon.add_score(float(s))
        rep = mon.check_drift()
        self.assertEqual(rep["status"], "drift_detected")
        self.assertTrue(rep["drift_detected"])
        self.assertGreater(rep["drift_amount"], HOST_DRIFT_THRESHOLD)
        self.assertEqual(rep["score_name"], "host_sae_mse")

    def test_no_baseline_reports_no_baseline(self):
        mon = HostDriftMonitor()
        for _ in range(200):
            mon.add_score(0.3)
        rep = mon.check_drift()
        self.assertEqual(rep["status"], "no_baseline")
        self.assertFalse(rep["drift_detected"])


if __name__ == "__main__":
    unittest.main()
