"""Week 7 (Person B): M6 drift-monitor baseline wiring and alarm behaviour.

These tests cover the defects found in the Week 7 integration run:
  * the fused stream could not be baselined through init_drift_monitors(), so
    check_all() always reported {"status": "no_baseline"} for it;
  * the integration test passed the relational score list twice, so per_flow
    watched the wrong distribution.

No model or dataset is required — the monitors are exercised directly.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

# alert_pipeline imports sibling detection modules by bare name (the way every
# detection/ script runs), so the tests must put detection/ on sys.path first.
_DETECTION = Path(__file__).resolve().parents[1] / "detection"
if str(_DETECTION) not in sys.path:
    sys.path.insert(0, str(_DETECTION))

from detection.drift_monitor import DetectorDriftMonitors, DriftMonitor
from detection.alert_pipeline import init_drift_monitors


def _feed(monitors, rel, flow, fused):
    for r, f, u in zip(rel, flow, fused):
        monitors.add(float(r), float(f), float(u))


class CalibrationTests(unittest.TestCase):
    def test_calibration_sets_all_three_baselines(self):
        monitors = DetectorDriftMonitors()
        monitors.begin_calibration()
        self.assertTrue(monitors.calibrating)

        rng = np.random.default_rng(0)
        rel = rng.normal(0.001, 0.0002, 400)
        flow = rng.normal(0.02, 0.004, 400)
        fused = rng.normal(0.05, 0.01, 400)
        _feed(monitors, rel, flow, fused)

        self.assertTrue(monitors.end_calibration())
        self.assertFalse(monitors.calibrating)

        self.assertAlmostEqual(monitors.relational.baseline_mean, float(rel.mean()), places=9)
        self.assertAlmostEqual(monitors.per_flow.baseline_mean, float(flow.mean()), places=9)
        self.assertAlmostEqual(monitors.fused.baseline_mean, float(fused.mean()), places=9)

    def test_end_calibration_without_capture_is_false(self):
        monitors = DetectorDriftMonitors()
        self.assertFalse(monitors.end_calibration())

    def test_calibration_does_not_leak_into_baseline_of_other_streams(self):
        """per_flow must not inherit the relational distribution (the old bug)."""
        monitors = DetectorDriftMonitors()
        monitors.begin_calibration()
        _feed(monitors, [0.001] * 50, [0.5] * 50, [0.9] * 50)
        monitors.end_calibration()

        self.assertNotAlmostEqual(
            monitors.per_flow.baseline_mean, monitors.relational.baseline_mean, places=3
        )
        self.assertAlmostEqual(monitors.per_flow.baseline_mean, 0.5, places=9)


class PublicInitialiserTests(unittest.TestCase):
    def test_fused_baseline_reaches_check_all(self):
        rng = np.random.default_rng(1)
        rel = rng.normal(0.001, 0.0002, 300)
        flow = rng.normal(0.02, 0.004, 300)
        fused = rng.normal(0.05, 0.01, 300)

        monitors = init_drift_monitors(rel, flow, fused)
        # warm the windows so check_drift has enough data
        _feed(monitors, rel, flow, fused)
        report = monitors.check_all()

        self.assertNotEqual(report["fused"].get("status"), "no_baseline")
        self.assertNotEqual(report["per_flow"].get("status"), "no_baseline")
        self.assertEqual(report["fused"]["baseline_mean"], round(float(fused.mean()), 6))


class AlarmBehaviourTests(unittest.TestCase):
    def _calibrated(self, size=1200):
        monitors = DetectorDriftMonitors(window_size=1000, drift_threshold=0.05)
        monitors.begin_calibration()
        rng = np.random.default_rng(2)
        _feed(monitors,
              rng.normal(0.001, 0.0002, size),
              rng.normal(0.02, 0.004, size),
              rng.normal(0.05, 0.01, size))
        monitors.end_calibration()
        return monitors

    def test_stable_traffic_stays_stable(self):
        monitors = self._calibrated()
        rng = np.random.default_rng(3)
        _feed(monitors,
              rng.normal(0.001, 0.0002, 400),
              rng.normal(0.02, 0.004, 400),
              rng.normal(0.05, 0.01, 400))

        report = monitors.check_all()
        for stream in ("relational", "per_flow", "fused"):
            self.assertEqual(report[stream]["status"], "stable", stream)
            self.assertFalse(report[stream]["drift_detected"], stream)

    def test_injected_drift_fires_and_recommends_retrain(self):
        monitors = self._calibrated()
        rng = np.random.default_rng(4)
        _feed(monitors,
              rng.normal(0.001, 0.0002, 400),
              rng.normal(0.02, 0.004, 400),
              rng.normal(0.35, 0.02, 400))  # fused mean rose by +0.30

        report = monitors.check_all()
        self.assertTrue(report["fused"]["drift_detected"])
        self.assertEqual(report["fused"]["status"], "drift_detected")
        self.assertEqual(report["fused"]["recommendation"], "retrain model")
        self.assertGreater(report["fused"]["drift_amount"], 0.05)
        # the untouched streams must not raise false alarms
        self.assertFalse(report["relational"]["drift_detected"])

    def test_insufficient_data_is_reported_not_guessed(self):
        monitor = DriftMonitor(window_size=1000, drift_threshold=0.05)
        monitor.set_baseline([0.01] * 100)
        monitor.add_score(0.5)
        report = monitor.check_drift()
        self.assertEqual(report["status"], "insufficient_data")
        self.assertFalse(report["drift_detected"])


if __name__ == "__main__":
    unittest.main()
