"""E99: reproducible scoring variants on the 4 canonical E96 bottleneck-4 checkpoints.

    python experiments/E99_host_scoring_variants/exp_e99_scoring_variants.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from detection.exp_host_scoring_variants import run_experiment  # noqa: E402

OUT = Path(__file__).resolve().parent


def main():
    out_json = OUT / "exp_e99_scoring_variants.json"
    run_experiment(out_json=out_json)


if __name__ == "__main__":
    main()
