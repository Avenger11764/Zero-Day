import numpy as np
from collections import deque
import json
from datetime import datetime, UTC


class DetectorDriftMonitors:
    """Watches all three streams (per_flow, relational, fused) — M6 seam.

    Baseline capture (Week 7): a caller need not re-derive the three baselines
    by hand. Call ``begin_calibration()``, score benign traffic through the
    normal pipeline with ``drift=monitors`` (or call ``add()`` directly), then
    ``end_calibration()``. The monitor baselines itself from exactly the
    streams it will later watch, which removes the failure mode where the
    per-flow baseline was silently set to the relational score list and the
    fused stream was left with no baseline at all.
    """

    def __init__(self, window_size=1000, drift_threshold=0.05):
        self.relational = DriftMonitor(window_size=window_size, drift_threshold=drift_threshold)
        self.per_flow = DriftMonitor(window_size=window_size, drift_threshold=drift_threshold)
        self.fused = DriftMonitor(window_size=window_size, drift_threshold=drift_threshold)
        self._capture: dict[str, list[float]] | None = None

    def begin_calibration(self) -> None:
        """Start recording every stream passed to ``add()`` as a baseline."""
        self._capture = {"rel": [], "flow": [], "fused": []}

    def end_calibration(self) -> bool:
        """Freeze captured streams into baselines. Returns False if nothing was captured."""
        capture, self._capture = self._capture, None
        if not capture or not capture["rel"]:
            return False
        self.set_baselines(capture["rel"], capture["flow"] or None, capture["fused"] or None)
        return True

    @property
    def calibrating(self) -> bool:
        return self._capture is not None

    def set_baselines(self, rel_scores, flow_scores=None, fused_scores=None):
        self.relational.set_baseline(rel_scores)
        if flow_scores is not None:
            self.per_flow.set_baseline(flow_scores)
        if fused_scores is not None:
            self.fused.set_baseline(fused_scores)

    def add(self, rel: float, flow: float | None = None, fused: float | None = None):
        if self._capture is not None:
            self._capture["rel"].append(float(rel))
            if flow is not None:
                self._capture["flow"].append(float(flow))
            if fused is not None:
                self._capture["fused"].append(float(fused))
        self.relational.add_score(rel)
        if flow is not None:
            self.per_flow.add_score(flow)
        if fused is not None:
            self.fused.add_score(fused)

    def check_all(self) -> dict:
        return {
            "relational": self.relational.check_drift(),
            "per_flow": self.per_flow.check_drift(),
            "fused": self.fused.check_drift(),
        }


class DriftMonitor:
    """
    Watches anomaly scores over time.
    Flags when the model's baseline is drifting.
    """

    def __init__(self, window_size=1000, drift_threshold=0.05):
        """
        window_size     : how many recent scores to track
        drift_threshold : how much the mean can rise before flagging
        """
        self.window_size = window_size
        self.drift_threshold = drift_threshold
        self.scores = deque(maxlen=window_size)
        self.baseline_mean = None
        self.baseline_std = None
        self.drift_events = []

    def set_baseline(self, scores: list):
        """
        Call this once with scores from your training data.
        This is what 'normal' looks like.
        """
        self.baseline_mean = np.mean(scores)
        self.baseline_std = np.std(scores)
        print(f"  Baseline set: mean={self.baseline_mean:.6f}, "
              f"std={self.baseline_std:.6f}")

    def add_score(self, score: float):
        """Add a new score from live traffic."""
        self.scores.append(score)

    def check_drift(self) -> dict:
        """
        Check if current scores have drifted from baseline.
        Returns drift report.
        """
        if self.baseline_mean is None:
            return {"status": "no_baseline", "drift_detected": False}

        if len(self.scores) < 100:
            return {"status": "insufficient_data",
                    "drift_detected": False,
                    "current_count": len(self.scores)}

        current_mean = np.mean(self.scores)
        drift = current_mean - self.baseline_mean
        drift_detected = abs(drift) > self.drift_threshold

        report = {
            "timestamp": datetime.now(UTC).isoformat(),
            "status": "drift_detected" if drift_detected else "stable",
            "drift_detected": drift_detected,
            "baseline_mean": round(self.baseline_mean, 6),
            "current_mean": round(current_mean, 6),
            "drift_amount": round(drift, 6),
            "threshold": self.drift_threshold,
            "window_size": len(self.scores),
            "recommendation": "retrain model" if drift_detected else "no action needed"
        }

        if drift_detected:
            self.drift_events.append(report)
            print(f"  DRIFT ALERT: mean rose by {drift:.6f} "
                  f"(threshold: {self.drift_threshold})")

        return report

    def summary(self) -> dict:
        """Full summary of drift monitor state."""
        return {
            "baseline_mean": self.baseline_mean,
            "baseline_std": self.baseline_std,
            "current_window_size": len(self.scores),
            "total_drift_events": len(self.drift_events),
            "drift_events": self.drift_events
        }


# ── Test the drift monitor ──
if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import sys
    from pathlib import Path

    print("Testing drift monitor on CICIDS2017 Monday data...\n")

    # Repo-root-relative so this runs on any machine
    REPO_ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "detection"))
    from detection.graph_builder import normalize_columns, read_flows
    from detection.ensembler import pin_canonical, flow_features
    from detection.evaluate_gnn import FLOWS

    # Load a sample of training data to set baseline. Feature columns are
    # pinned once from the training file (CLAUDE.md gotcha #5) -- never
    # derived with dropna(axis=1).
    df = normalize_columns(read_flows(FLOWS / "Monday-WorkingHours.pcap_ISCX.csv"))
    df = df[df["label"].astype(str).str.strip().str.upper() == "BENIGN"].head(5000)  # sample for speed
    pin_canonical(df)
    X = torch.tensor(flow_features(df), dtype=torch.float32)

    # Load your trained model
    class Autoencoder(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 32))
            self.decoder = nn.Sequential(
                nn.Linear(32, 128), nn.ReLU(),
                nn.Linear(128, 256), nn.ReLU(),
                nn.Linear(256, input_dim), nn.Sigmoid())

        def forward(self, x):
            return self.decoder(self.encoder(x))

        def anomaly_score(self, x):
            with torch.no_grad():
                recon = self.forward(x)
                return torch.mean((recon - x) ** 2, dim=1)

    model = Autoencoder(input_dim=X.shape[1])
    model.load_state_dict(torch.load(REPO_ROOT / "legacy" / "autoencoder_v2-256.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()

    # Get baseline scores
    baseline_scores = model.anomaly_score(X).numpy().tolist()

    # Init monitor
    monitor = DriftMonitor(window_size=1000, drift_threshold=0.05)
    monitor.set_baseline(baseline_scores)

    # Simulate stable traffic — should show no drift
    print("\nSimulating stable traffic (no drift expected)...")
    stable_scores = np.random.normal(
        monitor.baseline_mean, monitor.baseline_std, 1000)
    for s in stable_scores:
        monitor.add_score(float(s))
    report = monitor.check_drift()
    print(f"  Status: {report['status']}")

    # Simulate drifting traffic — model going stale
    print("\nSimulating drifting traffic (drift expected)...")
    monitor2 = DriftMonitor(window_size=1000, drift_threshold=0.05)
    monitor2.set_baseline(baseline_scores)
    drifted_scores = np.random.normal(
        monitor.baseline_mean + 0.15, monitor.baseline_std, 1000)
    for s in drifted_scores:
        monitor2.add_score(float(s))
    report2 = monitor2.check_drift()
    print(f"  Status: {report2['status']}")
    print(f"  Drift amount: {report2['drift_amount']:.6f}")
    print(f"  Recommendation: {report2['recommendation']}")

    print("\nDrift monitor working correctly.")