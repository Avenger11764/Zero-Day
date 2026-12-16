"""Train a 128-D host autoencoder (SAE) on ADFA-LD with integrity.

Protocol:
  * benign-only training (zero-day)
  * vocab pinned from benign-train only
  * early stopping on validation ROC-AUC (tie keeps earlier epoch)
  * threshold = 99th percentile of benign validation scores (strict >)
  * checkpoint carries model + scaler + threshold + vocab + bigram_vocab + n_dim=128
  * reusable run_experiment() for multi-seed / multi-bottleneck experiments (E96)

Usage:
    python detection/train_host_128d.py                # seed 0, bottleneck 4, 40 epochs
    python detection/train_host_128d.py --quick       # smoke: 15 epochs, patience 3
    python detection/train_host_128d.py --seeds 0 1 2 3 --bottlenecks 4 8 --no-canonical
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_ae import HostAutoencoder, HostScaler, set_seed
from capture.host_feature_extractor import HostFeatureExtractor

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_CKPT = Path(__file__).resolve().parent / "host_autoencoder_128d.pt"
THRESHOLD_SOURCE = "99th percentile of benign validation scores"
DEFAULT_CANONICAL_REL = "detection/host_autoencoder_128d.pt"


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


def _mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(np.std(arr, ddof=0))


def _canonical_rel_path(canonical_ckpt):
    if canonical_ckpt is None:
        return DEFAULT_CANONICAL_REL
    try:
        return Path(canonical_ckpt).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(canonical_ckpt).as_posix()


def run_experiment(seeds=(0, 1, 2, 3), bottlenecks=(4, 8), split_seed=0,
                   epochs=40, patience=8, out_json=None, ckpt_dir=None,
                   canonical_ckpt=None, canonical_bottleneck=4, verbose=True):
    """Train/evaluate the 128-D host SAE across seeds and bottlenecks.

    Returns the JSON-serializable result dict and writes `out_json` if given.
    Checkpoints are written only for `canonical_bottleneck`: per-seed files
    `ckpt_b{bottleneck}_seed{seed}.pt` in `ckpt_dir`, and seed 0 to
    `canonical_ckpt` when both paths are provided.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"device={device} torch={torch.__version__}")

    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    tr = [t for t in traces if t["split"] == "train"]

    train_seqs = [[nr.get(s, f"nr_{s}") for s in t["seq"]] for t in tr]
    extractor = HostFeatureExtractor()
    extractor.fit_vocab(train_seqs, top_k_unigrams=49, top_k_bigrams=20)

    Xtr = build_vectors(tr, nr, extractor)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    val_b, test_b, val_a, test_a = split_traces(traces, split_seed)
    Xval_b_t = torch.tensor(build_vectors(val_b, nr, extractor), dtype=torch.float32)
    Xval_a_t = torch.tensor(build_vectors(val_a, nr, extractor), dtype=torch.float32)
    Xtest_b_t = torch.tensor(build_vectors(test_b, nr, extractor), dtype=torch.float32)
    Xtest_a_t = torch.tensor(build_vectors(test_a, nr, extractor), dtype=torch.float32)

    counts = {
        "n_traces": int(len(traces)),
        "n_train": int(len(tr)),
        "n_val_benign": int(len(val_b)),
        "n_val_attack": int(len(val_a)),
        "n_test_benign": int(len(test_b)),
        "n_test_attack": int(len(test_a)),
        "n_val_benign_pool": int(sum(1 for t in traces if t["split"] == "val_benign")),
        "n_attack_total": int(sum(1 for t in traces if t["split"] == "attack")),
    }
    if verbose:
        print(f"traces: {len(traces)} (train benign {len(tr)}, val benign {counts['n_val_benign_pool']}, attack {counts['n_attack_total']})")
        print(f"vocab V={len(extractor.vocab)} bigram={len(extractor.bigram_vocab)}")
        print(f"train matrix {tuple(Xtr_t.shape)}")
        print(f"val {len(val_b)}b+{len(val_a)}a | test {len(test_b)}b+{len(test_a)}a")

    yv = np.array([0] * len(val_b) + [1] * len(val_a))
    yt = np.array([0] * len(test_b) + [1] * len(test_a))

    configs = {}
    for bottleneck in sorted(bottlenecks):
        b = int(bottleneck)
        per_seed = []
        for seed in seeds:
            sd = int(seed)
            set_seed(sd)
            scaler = HostScaler(log=True).fit(Xtr_t)
            Xn = scaler.transform(Xtr_t).to(device)
            model = HostAutoencoder(input_dim=128, bottleneck=b).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            lf = nn.MSELoss()

            best_val_auc = -1.0
            best_state = None
            best_epoch = 0
            no_improve = 0
            final_loss = float("nan")
            epochs_run = 0

            if verbose:
                print(f"\n[bottleneck={b} seed={sd}] training up to {epochs} epochs (patience={patience})")

            for ep in range(int(epochs)):
                model.train()
                opt.zero_grad()
                loss = lf(model(Xn), Xn)
                loss.backward()
                opt.step()
                final_loss = float(loss.item())
                epochs_run = ep + 1

                model.eval()
                with torch.no_grad():
                    sv = np.concatenate([
                        model.anomaly_score(scaler.transform(Xval_b_t).to(device)).cpu().numpy(),
                        model.anomaly_score(scaler.transform(Xval_a_t).to(device)).cpu().numpy(),
                    ])
                val_auc_ep = float(roc_auc_score(yv, sv))

                if val_auc_ep > best_val_auc + 1e-6:
                    best_val_auc = val_auc_ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_epoch = ep
                    no_improve = 0
                else:
                    no_improve += 1

                if verbose and (ep % 5 == 0 or ep == int(epochs) - 1):
                    print(f"  epoch {ep:3d} | loss {final_loss:.6f} | val_auc {val_auc_ep:.4f} | best {best_val_auc:.4f} (ep {best_epoch})")

                if no_improve >= int(patience):
                    if verbose:
                        print(f"  early stop at epoch {ep} (no improvement for {patience})")
                    break

            if best_state is None:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()

            with torch.no_grad():
                val_b_scores = model.anomaly_score(scaler.transform(Xval_b_t).to(device)).cpu().numpy()
                val_a_scores = model.anomaly_score(scaler.transform(Xval_a_t).to(device)).cpu().numpy()
                test_b_scores = model.anomaly_score(scaler.transform(Xtest_b_t).to(device)).cpu().numpy()
                test_a_scores = model.anomaly_score(scaler.transform(Xtest_a_t).to(device)).cpu().numpy()

            threshold = float(np.percentile(val_b_scores, 99))
            val_auc = float(roc_auc_score(yv, np.concatenate([val_b_scores, val_a_scores])))
            test_auc = float(roc_auc_score(yt, np.concatenate([test_b_scores, test_a_scores])))
            test_benign_fpr = float(np.mean(test_b_scores > threshold))
            test_attack_recall = float(np.mean(test_a_scores > threshold))
            test_benign_flagged = int(np.sum(test_b_scores > threshold))
            test_attack_flagged = int(np.sum(test_a_scores > threshold))

            if verbose:
                print(f"best epoch={best_epoch} epochs_run={epochs_run} final_loss={final_loss:.6f}")
                print(f"threshold (99th pct benign val)={threshold:.6f}")
                print(f"val AUC={val_auc:.4f} test AUC={test_auc:.4f}")
                print(f"  val benign flagged={int(np.sum(val_b_scores > threshold))}/{len(val_b)} attack flagged={int(np.sum(val_a_scores > threshold))}/{len(val_a)}")
                print(f"  test benign flagged={test_benign_flagged}/{len(test_b)} attack flagged={test_attack_flagged}/{len(test_a)}")
                print(f"  test benign FPR={test_benign_fpr:.4f} attack recall={test_attack_recall:.4f}")

            model_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            scaler_state = scaler.state_dict()
            scaler_cpu = {
                k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
                for k, v in scaler_state.items()
            }
            ckpt = {
                "model": model_cpu,
                "scaler": scaler_cpu,
                "n_dim": 128,
                "threshold": threshold,
                "threshold_source": THRESHOLD_SOURCE,
                "val_auc": val_auc,
                "test_auc": test_auc,
                "best_epoch": int(best_epoch),
                "vocab": dict(extractor.vocab),
                "bigram_vocab": dict(extractor.bigram_vocab),
                "bottleneck": b,
                "seed": sd,
                "split_seed": int(split_seed),
                "epochs_requested": int(epochs),
                "epochs_run": int(epochs_run),
                "patience": int(patience),
                "device": str(device),
            }

            if b == int(canonical_bottleneck) and ckpt_dir is not None:
                ckpt_dir_p = Path(ckpt_dir)
                ckpt_dir_p.mkdir(parents=True, exist_ok=True)
                ckpt_path = ckpt_dir_p / f"ckpt_b{b}_seed{sd}.pt"
                torch.save(ckpt, ckpt_path)
                if verbose:
                    print(f"saved checkpoint -> {ckpt_path}")

            if b == int(canonical_bottleneck) and sd == 0 and canonical_ckpt is not None:
                canon_path = Path(canonical_ckpt)
                canon_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(ckpt, canon_path)
                if verbose:
                    print(f"saved canonical checkpoint -> {canon_path}")

            per_seed.append({
                "seed": sd,
                "bottleneck": b,
                "best_epoch": int(best_epoch),
                "epochs_run": int(epochs_run),
                "final_loss": float(final_loss),
                "val_auc": float(val_auc),
                "test_auc": float(test_auc),
                "threshold": float(threshold),
                "threshold_source": THRESHOLD_SOURCE,
                "n_train": int(len(tr)),
                "n_val_benign": int(len(val_b)),
                "n_val_attack": int(len(val_a)),
                "n_test_benign": int(len(test_b)),
                "n_test_attack": int(len(test_a)),
                "test_benign_fpr": float(test_benign_fpr),
                "test_attack_recall": float(test_attack_recall),
                "test_benign_flagged": int(test_benign_flagged),
                "test_attack_flagged": int(test_attack_flagged),
                "ben_val_max": float(val_b_scores.max()),
                "ben_val_mean": float(val_b_scores.mean()),
                "atk_val_mean": float(val_a_scores.mean()),
                "atk_val_max": float(val_a_scores.max()),
                "ben_test_mean": float(test_b_scores.mean()),
                "ben_test_max": float(test_b_scores.max()),
                "atk_test_mean": float(test_a_scores.mean()),
                "atk_test_max": float(test_a_scores.max()),
                "val_benign_flagged": int(np.sum(val_b_scores > threshold)),
                "val_attack_flagged": int(np.sum(val_a_scores > threshold)),
            })

        val_auc_mean, val_auc_std = _mean_std([r["val_auc"] for r in per_seed])
        test_auc_mean, test_auc_std = _mean_std([r["test_auc"] for r in per_seed])
        threshold_mean, threshold_std = _mean_std([r["threshold"] for r in per_seed])
        recall_mean, recall_std = _mean_std([r["test_attack_recall"] for r in per_seed])
        fpr_mean, fpr_std = _mean_std([r["test_benign_fpr"] for r in per_seed])
        configs[f"bottleneck_{b}"] = {
            "bottleneck": b,
            "per_seed": per_seed,
            "summary": {
                "val_auc_mean": val_auc_mean,
                "val_auc_std": val_auc_std,
                "test_auc_mean": test_auc_mean,
                "test_auc_std": test_auc_std,
                "threshold_mean": threshold_mean,
                "threshold_std": threshold_std,
                "test_attack_recall_mean": recall_mean,
                "test_attack_recall_std": recall_std,
                "test_benign_fpr_mean": fpr_mean,
                "test_benign_fpr_std": fpr_std,
            },
        }

    result = {
        "experiment": "E96_host_sae_128d",
        "description": "128-D host syscall SAE (HostAutoencoder) on ADFA-LD: multi-seed, multi-bottleneck evaluation with validation-AUC early stopping and 99th-percentile benign-validation threshold.",
        "dataset": "ADFA-LD",
        "protocol": "benign-only train; val/test 50/50 val_benign and per-family stratified attacks; early stop on val AUC; threshold 99th percentile benign val",
        "threshold_source": THRESHOLD_SOURCE,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "epochs_max": int(epochs),
        "patience": int(patience),
        "split_seed": int(split_seed),
        "summary_std_ddof": 0,
        "features": {
            "n_dim": 128,
            "vocab_size": int(len(extractor.vocab)),
            "bigram_vocab_size": int(len(extractor.bigram_vocab)),
        },
        "counts": counts,
        "configs": configs,
        "canonical_checkpoint": {
            "path": _canonical_rel_path(canonical_ckpt),
            "seed": 0,
            "bottleneck": int(canonical_bottleneck),
        },
    }

    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if verbose:
            print(f"\nwrote JSON -> {out_path}")

    return result


def main():
    ap = argparse.ArgumentParser(
        description="Train the 128-D host SAE on ADFA-LD (early stop on val AUC; 99th-pct benign-val threshold)."
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--bottlenecks", nargs="+", type=int, default=[4])
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--canonical-ckpt", default=str(OUT_CKPT),
                    help="Path for the canonical (bottleneck 4, seed 0) checkpoint.")
    ap.add_argument("--no-canonical", action="store_true",
                    help="Do not write the canonical checkpoint.")
    ap.add_argument("--quick", action="store_true",
                    help="Smoke run: seeds=[0], bottlenecks=[4], epochs=15, patience=3")
    args = ap.parse_args()
    if args.quick:
        args.seeds = [0]
        args.bottlenecks = [4]
        args.epochs = 15
        args.patience = 3

    canonical_ckpt = None if args.no_canonical else args.canonical_ckpt
    run_experiment(
        seeds=args.seeds,
        bottlenecks=args.bottlenecks,
        split_seed=args.split_seed,
        epochs=args.epochs,
        patience=args.patience,
        out_json=args.out_json,
        ckpt_dir=args.ckpt_dir,
        canonical_ckpt=canonical_ckpt,
        canonical_bottleneck=4,
        verbose=True,
    )


if __name__ == "__main__":
    main()
