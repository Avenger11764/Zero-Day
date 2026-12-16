"""E96: reproducible 4-seed, multi-bottleneck 128-D host SAE on ADFA-LD.

Runs bottlenecks 4 and 8 with seeds 0..3 (split_seed=0, 40 epochs, patience=8),
writing per-seed checkpoints for the canonical bottleneck (4), the canonical
seed-0 checkpoint at detection/host_autoencoder_128d.pt, and the full metrics
JSON at experiments/E96_host_sae_128d/exp_e96_sae_128d.json.

    python experiments/E96_host_sae_128d/exp_e96_sae_128d.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from detection.train_host_128d import run_experiment  # noqa: E402

OUT = Path(__file__).resolve().parent


def main():
    out_json = OUT / "exp_e96_sae_128d.json"
    canonical_ckpt = REPO / "detection" / "host_autoencoder_128d.pt"
    run_experiment(
        seeds=(0, 1, 2, 3),
        bottlenecks=(4, 8),
        split_seed=0,
        epochs=40,
        patience=8,
        out_json=out_json,
        ckpt_dir=OUT,
        canonical_ckpt=canonical_ckpt,
        canonical_bottleneck=4,
    )
    print(f"wrote JSON -> {out_json}")
    print(f"wrote per-seed checkpoints -> {OUT / 'ckpt_b4_seed{0,1,2,3}.pt'}")
    print(f"wrote canonical checkpoint -> {canonical_ckpt}")


if __name__ == "__main__":
    main()
