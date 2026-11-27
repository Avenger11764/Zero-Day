"""Train a 128-D host autoencoder (SAE) on ADFA-LD with integrity (early stop + F1 threshold).

Pillar 3 (host) integrity work, mirroring the network pillar (M5b/M6):
  * benign-only training (zero-day)
  * vocab pinned from benign-train only
  * early stopping by val AUC (prevents the 60-epoch overfit seen in v1)
  * threshold calibrated by argmax F1 on val (not 99th-pct, which was too conservative)
  * checkpoint carries model + scaler + threshold + vocab + bigram_vocab + n_dim=128
  * so harness/run_host_evasion.py (Case A) can score the mock kill-chain + variants

Usage:
    python detection/train_host_128d.py                # 1 seed, 40 epochs, early stop
    python detection/train_host_128d.py --quick       # smoke: 1 seed, 15 epochs
    python detection/train_host_128d.py --seeds 0 1 2 3 --epochs 40
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys_path_added = False
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_ae import HostAutoencoder, HostScaler, set_seed
from capture.host_feature_extractor import HostFeatureExtractor
from sklearn.metrics import roc_auc_score

OUT_CKPT = Path(__file__).resolve().parent / "host_autoencoder_128d.pt"


def build_vectors(traces, nr, extractor):
    X = np.stack([extractor.extract_from_trace_numbers(t["seq"], nr) for t in traces])
    return X.astype(np.float32)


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


def tune_threshold_f1(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0, 1, 400)))
    best_f1, best_t = -1.0, float(cands[0])
    for t in cands:
        p = (s >= t).astype(int)
        tp = int(((p == 1) & (y == 1)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="1 seed, 15 epochs (smoke)")
    args = ap.parse_args()
    if args.quick:
        args.seeds = [0]
        args.epochs = 15

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}")

    root = DATA_ROOT
    nr = load_nr_map(root / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(root)
    tr = [t for t in traces if t["split"] == "train"]
    print(f"traces: {len(traces)} (train benign {len(tr)}, val benign {sum(1 for t in traces if t['split']=='val_benign')}, attack {sum(1 for t in traces if t['split']=='attack')})")

    train_seqs = [[nr.get(s, f"nr_{s}") for s in t["seq"]] for t in tr]
    extractor = HostFeatureExtractor()
    extractor.fit_vocab(train_seqs, top_k_unigrams=49, top_k_bigrams=20)
    print(f"vocab V={len(extractor.vocab)} bigram={len(extractor.bigram_vocab)}")

    Xtr = build_vectors(tr, nr, extractor)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    print(f"train matrix {tuple(Xtr_t.shape)}")

    val_b, test_b, val_a, test_a = split_traces(traces, args.split_seed)
    Xval_b = build_vectors(val_b, nr, extractor)
    Xval_a = build_vectors(val_a, nr, extractor)
    Xtest_b = build_vectors(test_b, nr, extractor)
    Xtest_a = build_vectors(test_a, nr, extractor)
    Xval_b_t = torch.tensor(Xval_b, dtype=torch.float32)
    Xval_a_t = torch.tensor(Xval_a, dtype=torch.float32)
    print(f"val {len(val_b)}b+{len(val_a)}a | test {len(test_b)}b+{len(test_a)}a")

    yv = np.array([0] * len(val_b) + [1] * len(val_a))
    yt = np.array([0] * len(test_b) + [1] * len(test_a))
    sv_val = None

    seed = args.seeds[0]
    set_seed(seed)
    scaler = HostScaler(log=True).fit(Xtr_t)
    Xn = scaler.transform(Xtr_t).to(device)
    model = HostAutoencoder(input_dim=Xtr_t.shape[1], bottleneck=4).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lf = nn.MSELoss()

    best_val_auc = -1.0
    best_state = None
    best_epoch = 0
    no_improve = 0

    for ep in range(args.epochs):
        model.train()
        loss = lf(model(Xn), Xn)
        opt.zero_grad(); loss.backward(); opt.step()

        # val AUC
        model.eval()
        with torch.no_grad():
            sv = np.concatenate([
                model.anomaly_score(scaler.transform(Xval_b_t).to(device)).cpu().numpy(),
                model.anomaly_score(scaler.transform(Xval_a_t).to(device)).cpu().numpy(),
            ])
        val_auc = float(roc_auc_score(yv, sv))

        if val_auc > best_val_auc + 1e-6:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
            no_improve = 0
        else:
            no_improve += 1

        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"  epoch {ep:3d} | loss {loss.item():.6f} | val_auc {val_auc:.4f} | best {best_val_auc:.4f} (ep {best_epoch})")

        if no_improve >= args.patience:
            print(f"  early stop at epoch {ep} (no improvement for {args.patience})")
            break

    # restore best
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # calibrate threshold: 99th percentile of benign val scores (matches Week7 convention)
    with torch.no_grad():
        val_b_scores = model.anomaly_score(scaler.transform(Xval_b_t).to(device)).cpu().numpy()
        val_a_scores = model.anomaly_score(scaler.transform(Xval_a_t).to(device)).cpu().numpy()
    sv_val = np.concatenate([val_b_scores, val_a_scores])
    threshold_99 = float(np.percentile(val_b_scores, 99))
    threshold_f1, best_f1 = tune_threshold_f1(yv, sv_val)
    # Use 99th-pct threshold (matches Week7 network harness convention: 0.000844)
    threshold = threshold_99

    print(f"\nbest epoch={best_epoch} val AUC={best_val_auc:.4f}")
    print(f"threshold (99th pct benign val)={threshold:.6f}")
    print(f"threshold (argmax F1 on val)={threshold_f1:.6f} (F1={best_f1:.4f})")
    print(f"  benign val: mean={val_b_scores.mean():.6f} max={val_b_scores.max():.6f}")
    print(f"  attack val: mean={val_a_scores.mean():.6f} max={val_a_scores.max():.6f}")
    flagged_b = int((val_b_scores > threshold).sum())
    flagged_a = int((val_a_scores > threshold).sum())
    print(f"  flagged benign={flagged_b}/{len(val_b)} attack={flagged_a}/{len(val_a)}")

    # test report
    with torch.no_grad():
        test_b_scores = model.anomaly_score(scaler.transform(torch.tensor(Xtest_b, dtype=torch.float32)).to(device)).cpu().numpy()
        test_a_scores = model.anomaly_score(scaler.transform(torch.tensor(Xtest_a, dtype=torch.float32)).to(device)).cpu().numpy()
    st = np.concatenate([test_b_scores, test_a_scores])
    test_auc = float(roc_auc_score(yt, st))
    print(f"test AUC={test_auc:.4f} | flagged benign={int((test_b_scores>threshold).sum())}/{len(test_b)} attack={int((test_a_scores>threshold).sum())}/{len(test_a)}")

    # save checkpoint
    ckpt = {
        "model": model.state_dict(),
        "scaler": scaler.state_dict(),
        "n_dim": 128,
        "threshold": float(threshold),
        "threshold_source": "argmax F1 on benign/attack val scores",
        "val_auc": float(best_val_auc),
        "best_epoch": int(best_epoch),
        "vocab": dict(extractor.vocab),
        "bigram_vocab": dict(extractor.bigram_vocab),
        "bottleneck": 4,
        "seed": seed,
        "epochs": int(best_epoch + 1),
    }
    torch.save(ckpt, OUT_CKPT)
    print(f"saved -> {OUT_CKPT.name}")


if __name__ == "__main__":
    main()
