"""E101: reproducible 4-seed LSTM-VAE on ADFA-LD syscall-name sequences.

Runs seeds 0..3 (split_seed=0, 30 epochs, max_len=200, beta_max=0.5), writing
per-seed checkpoints, the canonical seed-0 checkpoint at
detection/host_lstm_vae.pt, and the full metrics JSON at
experiments/E101_host_lstm_vae/exp_e101_lstm_vae.json.

    python experiments/E101_host_lstm_vae/exp_e101_lstm_vae.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from detection.exp_host_lstm_vae import run_experiment  # noqa: E402

OUT = Path(__file__).resolve().parent


def main():
    out_json = OUT / "exp_e101_lstm_vae.json"
    canonical_ckpt = REPO / "detection" / "host_lstm_vae.pt"
    run_experiment(
        seeds=(0, 1, 2, 3),
        split_seed=0,
        epochs=30,
        max_len=200,
        batch=32,
        lr=1e-3,
        beta_max=0.5,
        out_json=out_json,
        ckpt_dir=OUT,
        canonical_ckpt=canonical_ckpt,
    )
    print(f"wrote JSON -> {out_json}")
    print(f"wrote per-seed checkpoints -> {OUT / 'ckpt_seed{0,1,2,3}.pt'}")
    print(f"wrote canonical checkpoint -> {canonical_ckpt}")


if __name__ == "__main__":
    main()
