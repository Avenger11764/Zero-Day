"""E100: per-trace row-z host normalisation experiment wrapper.

Runs both HostScaler arms (log=True and log=False) with seeds 0..3,
split_seed=0, 40 epochs, patience=8, writing the full metrics JSON to
experiments/E100_host_row_normalisation/exp_e100_row_normalisation.json.

    python experiments/E100_host_row_normalisation/exp_e100_row_normalisation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from detection.exp_host_row_normalisation import run_experiment  # noqa: E402

OUT = Path(__file__).resolve().parent


def main():
    out_json = OUT / "exp_e100_row_normalisation.json"
    run_experiment(
        seeds=(0, 1, 2, 3),
        split_seed=0,
        epochs=40,
        patience=8,
        out_json=out_json,
    )
    print(f"wrote JSON -> {out_json}")


if __name__ == "__main__":
    main()
