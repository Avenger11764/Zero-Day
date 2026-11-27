"""Train a 128-D host autoencoder (SAE) on ADFA-LD, calibrate threshold, save checkpoint.

Pillar 3 (host) integrity work, mirroring the network pillar (M5b/M6):
  * benign-only training (zero-day)
  * vocab pinned from benign-train only
  * val threshold calibrated on benign val (99th percentile of MSE)
  * checkpoint carries model + scaler + threshold + vocab + bigram_vocab + n_dim=128
  * so harness/run_host_evasion.py (Case A) can score the mock kill-chain + variants

Usage:
    python detection/train_host_128d.py                # 1 seed, 60 epochs
    python detection/train_host_128d.py --quick       # smoke: 1 seed, 10 epochs
    python detection/train_host_128d.py --seeds 0 1 2 3 --epochs 60
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

# Allow running from repo root
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_ae import HostAutoencoder, HostScaler, set_seed, train as train_ae
from capture.host_feature_extractor import HostFeatureExtractor

OUT_CKPT = Path(__file__).resolve().parent / "host_autoencoder_128d.pt"


def build_vectors(traces, nr, extractor):
    """Return (X 128-D array, list of traces) for the given trace subset."""
    X = np.stack([extractor.extract_from_trace_numbers(t["seq"], nr) for t in traces])
    return X.astype(np.float32), traces


def split_traces(traces, seed):
    rng = np.random.default_rng(seed)
    benign = [t for t in traces if t["split"] == "val_benign"]
    attacks = [t for t in traces if t["split"] == "attack"]
    perm_b = rng.permutation(len(benign))
    hb = len(benign) // 2
    val_b = [benign[i] for i in perm_b[:hb]]
    test_b = [benign[i] for i in perm_b[hb:]]
    val_a, test_a = [], []
    by_fam = {}
    for t in attacks:
        by_fam.setdefault(t["family"], []).append(t)
    for fam, lst in by_fam.items():
        perm = rng.permutation(len(lst))
        h = len(lst) // 2
        val_a += [lst[i] for i in perm[:h]]
        test_a += [lst[i] for i in perm[h:]]
    return val_b, test_b, val_a, test_a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="1 seed, 10 epochs (smoke)")
    args = ap.parse_args()
    if args.quick:
        args.seeds = [0]
        args.epochs = 10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}")

    root = DATA_ROOT
    nr = load_nr_map(root / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(root)
    tr = [t for t in traces if t["split"] == "train"]
    print(f"traces: {len(traces)} (train benign {len(tr)}, val benign {sum(1 for t in traces if t['split']=='val_benign')}, attack {sum(1 for t in traces if t['split']=='attack')})")

    # Fit vocab on benign-train syscall-name sequences
    train_seqs = [[nr.get(s, f"nr_{s}") for s in t["seq"]] for t in tr]
    extractor = HostFeatureExtractor()
    extractor.fit_vocab(train_seqs, top_k_unigrams=49, top_k_bigrams=20)
    print(f"vocab V={len(extractor.vocab)} bigram={len(extractor.bigram_vocab)}")

    Xtr, _ = build_vectors(tr, nr, extractor)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    print(f"train matrix {tuple(Xtr_t.shape)}")

    val_b, test_b, val_a, test_a = split_traces(traces, args.split_seed)
    Xval_b, _ = build_vectors(val_b, nr, extractor)
    Xval_a, _ = build_vectors(val_a, nr, extractor)
    Xtest_b, _ = build_vectors(test_b, nr, extractor)
    Xtest_a, _ = build_vectors(test_a, nr, extractor)
    Xval_b_t = torch.tensor(Xval_b, dtype=torch.float32)
    Xval_a_t = torch.tensor(Xval_a, dtype=torch.float32)
    print(f"val {len(val_b)}b+{len(val_a)}a | test {len(test_b)}b+{len(test_a)}a")

    # Train on first seed (primary), keep the checkpoint from seed 0
    seed = args.seeds[0]
    set_seed(seed)
    model, scaler, losses = train_ae(Xtr_t, epochs=args.epochs, seed=seed, device=device, quiet=False)
    print(f"final loss {losses[-1]:.6f}")

    # Calibrate threshold on benign val (99th percentile of MSE scores)
    with torch.no_grad():
        val_b_scores = model.anomaly_score(scaler.transform(Xval_b_t).to(device)).cpu().numpy()
        val_a_scores = model.anomaly_score(scaler.transform(Xval_a_t).to(device)).cpu().numpy()
    threshold = float(np.percentile(val_b_scores, 99))
    from sklearn.metrics import roc_auc_score
    yv = np.array([0]*len(val_b_scores) + [1]*len(val_a_scores))
    sv = np.concatenate([val_b_scores, val_a_scores])
    val_auc = float(roc_auc_score(yv, sv))
    print(f"val AUC={val_auc:.4f} | threshold (99th pct benign val)={threshold:.6f}")
    print(f"  benign val score: mean={val_b_scores.mean():.6f} max={val_b_scores.max():.6f}")
    print(f"  attack val score: mean={val_a_scores.mean():.6f} max={val_a_scores.max():.6f}")

    # Save checkpoint
    ckpt = {
        "model": model.state_dict(),
        "scaler": scaler.state_dict(),
        "n_dim": 128,
        "threshold": threshold,
        "threshold_source": "99th percentile of benign val scores",
        "val_auc": val_auc,
        "vocab": dict(extractor.vocab),
        "bigram_vocab": dict(extractor.bigram_vocab),
        "seed": seed,
        "epochs": args.epochs,
    }
    torch.save(ckpt, OUT_CKPT)
    print(f"saved -> {OUT_CKPT.name}")

    # Quick test-set report
    with torch.no_grad():
        test_b_scores = model.anomaly_score(scaler.transform(torch.tensor(Xtest_b, dtype=torch.float32)).to(device)).cpu().numpy()
        test_a_scores = model.anomaly_score(scaler.transform(torch.tensor(Xtest_a, dtype=torch.float32)).to(device)).cpu().numpy()
    yt = np.array([0]*len(test_b_scores) + [1]*len(test_a_scores))
    st = np.concatenate([test_b_scores, test_a_scores])
    test_auc = float(roc_auc_score(yt, st))
    flagged_b = int((test_b_scores > threshold).sum())
    flagged_a = int((test_a_scores > threshold).sum())
    print(f"test AUC={test_auc:.4f} | flagged benign={flagged_b}/{len(test_b_scores)} attack={flagged_a}/{len(test_a_scores)}")


if __name__ == "__main__":
    main()
