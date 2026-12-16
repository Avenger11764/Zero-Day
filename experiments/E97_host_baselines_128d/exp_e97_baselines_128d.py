"""E97 wrapper: IsolationForest / OneClassSVM baselines on 128-D ADFA-LD host features."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from detection.exp_host_detectors import run_experiment

OUT = Path(__file__).resolve().parent


def main():
    run_experiment(out_json=OUT / "exp_e97_baselines_128d.json")


if __name__ == "__main__":
    main()
