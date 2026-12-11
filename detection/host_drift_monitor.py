"""Host-pillar M6-equivalent drift monitor.

The network pillar (M6) tracks three score streams (relational / per_flow /
fused) and alarms when a rolling mean rises by more than ``0.05``. The host
pillar was previously single-shot: each trace got a score, but no windowed
drift tracking existed. This module wires the same alarm rule to host anomaly
scores, so a sustained rise in the host detector's output (e.g. after a benign
environment change) triggers ``drift_detected`` and recommends retraining.

Host scores are reconstruction MSE (128-D SAE) or CE (sequence AE), both on a
different scale from the fused network score. The default threshold is still
``0.05`` because it is the project-wide alarm rule; callers can override it and
should state which score scale they are watching.
"""
from __future__ import annotations

from detection.drift_monitor import DriftMonitor

HOST_DRIFT_THRESHOLD = 0.05
HOST_MIN_SAMPLES = 100


class HostDriftMonitor(DriftMonitor):
    """Drift monitor specialised for a host anomaly-score stream.

    Identical semantics to :class:`detection.drift_monitor.DriftMonitor`, with
    host defaults and an explicit ``score_name`` for reports.
    """

    def __init__(
        self,
        score_name: str = "host_sae_mse",
        window_size: int = 1000,
        drift_threshold: float = HOST_DRIFT_THRESHOLD,
        min_samples: int = HOST_MIN_SAMPLES,
    ):
        super().__init__(window_size=window_size, drift_threshold=drift_threshold)
        self.score_name = score_name
        self.min_samples = min_samples

    def check_drift(self) -> dict:
        report = super().check_drift()
        report["score_name"] = self.score_name
        return report


def calibrate_host_monitor(
    benign_scores,
    score_name: str = "host_sae_mse",
    window_size: int = 1000,
    drift_threshold: float = HOST_DRIFT_THRESHOLD,
) -> HostDriftMonitor:
    """Build a monitor whose baseline is the supplied benign score stream.

    The caller must pass benign-only scores (never attack data); this mirrors
    the network rule that baselines are self-calibrated on benign traffic.
    """
    import numpy as np

    scores = [float(s) for s in benign_scores]
    if not scores:
        raise ValueError("benign_scores is empty; cannot calibrate a host drift baseline")
    monitor = HostDriftMonitor(
        score_name=score_name,
        window_size=window_size,
        drift_threshold=drift_threshold,
    )
    monitor.set_baseline(scores)
    return monitor
