"""E103: archive the host M6-equivalent drift wiring test with raw JSON.

Calls ``harness.host_drift_smoke.run_experiment`` (which writes the shared
``harness/results/host_drift_results.{json,md}`` outputs), then stores the exact
same result dict as a raw archive copy at
``experiments/E103_host_drift_monitor/exp_e103_host_drift.json``.

Baseline is E96 ``split_traces`` val_b benign scores; the benign stream is the
disjoint test_b split, the attack stream is all 746 attack traces (not concept
drift), and only the labelled synthetic +0.06 stream is expected to alarm.

    python experiments/E103_host_drift_monitor/exp_e103_host_drift.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from harness.host_drift_smoke import dumps_results, run_experiment  # noqa: E402

OUT = Path(__file__).resolve().parent


def main():
    results = run_experiment(
        out_json=REPO / "harness" / "results" / "host_drift_results.json",
        out_md=REPO / "harness" / "results" / "host_drift_results.md",
        write_outputs=True,
    )
    archive = OUT / "exp_e103_host_drift.json"
    archive.write_text(dumps_results(results), encoding="utf-8")
    for key, r in results["streams"].items():
        print(f"{key}: {r['status']} (alarm={r['drift_detected']})")
    print(f"wrote archive JSON -> {archive}")


if __name__ == "__main__":
    main()
