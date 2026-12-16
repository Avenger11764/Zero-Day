"""Experiment E100: per-trace row z-scoring before global HostScaler.

Reproduces the per-trace row-z experiment with the SAME split, early-stop,
threshold, and 4-seed protocol as E96. Tests two scaler arms to expose the
HostScaler(log=True) clamp caveat:

  row_z(x) = (x - mean(x_i)) / std(x_i)          (per trace)

  1. row_z_log_true:  row_z -> HostScaler(log=True).  HostScaler._prep does
     log1p(clamp(x, min=0)), so every negative row-z entry is silently
     clipped to 0 before log1p. This is the original branch code path.
  2. row_z_log_false: row_z -> HostScaler(log=False). Proper min-max scaling
     of row-z values with no log/clamp.

Trains HostAutoencoder(128, bottleneck=4), early-stops on benign-validation
ROC-AUC (strict > + 1e-6 tie rule, keep earlier epoch), restores best state,
thresholds at the 99th percentile of benign-validation scores (strict >),
and scores the mock kill-chain + evasion variants.

Usage:
    python detection/exp_host_row_normalisation.py
    python experiments/E100_host_row_normalisation/exp_e100_row_normalisation.py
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
from detection.train_host_128d import split_traces, build_vectors
from capture.host_feature_extractor import HostFeatureExtractor, SyscallRecord

REPO = Path(__file__).resolve().parent.parent
TRACE = REPO / "harness" / "results" / "host_attack_story_trace.jsonl"
PAD_V = REPO / "harness" / "results" / "evasion_variants" / "variant_padding.jsonl"
TIME_V = REPO / "harness" / "results" / "evasion_variants" / "variant_timing.jsonl"
SAE_REF_JSON = REPO / "experiments" / "E96_host_sae_128d" / "exp_e96_sae_128d.json"
THRESHOLD_SOURCE = "99th percentile of benign validation scores"

MOCK_TRACE_FILES = {
    "original_kill_chain": TRACE,
    "feature_padding_variant": PAD_V,
    "timing_morph_variant": TIME_V,
}


def row_z(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return (X - mu) / sd


def load_records(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def trace_vec(path, ext):
    recs = load_records(path)
    sr = [SyscallRecord(timestamp=r["timestamp"], pid=r.get("pid", 1000), ppid=r.get("ppid", 1),
                        uid=r.get("uid", 1000), comm=r.get("comm", "unknown"), syscall=r["syscall"],
                        args=r.get("args", {}), ret=r.get("ret", 0)) for r in recs]
    return ext.extract_from_records(sr)


def _mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(np.std(arr, ddof=0))


def _load_sae_reference():
    if not SAE_REF_JSON.exists():
        return None
    try:
        data = json.loads(SAE_REF_JSON.read_text(encoding="utf-8"))
        return data["configs"]["bottleneck_4"]["summary"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_experiment(seeds=(0, 1, 2, 3), split_seed=0, epochs=40, patience=8,
                   out_json=None, verbose=True):
    """Run both row-z scaler arms across seeds using the E96 protocol."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_list = [int(s) for s in seeds]
    if verbose:
        print(f"device={device} torch={torch.__version__}")
        print(f"seeds={seed_list} split_seed={split_seed} epochs={epochs} patience={patience}")

    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    tr = [t for t in traces if t["split"] == "train"]

    train_seqs = [[nr.get(s, f"nr_{s}") for s in t["seq"]] for t in tr]
    extractor = HostFeatureExtractor()
    extractor.fit_vocab(train_seqs, top_k_unigrams=49, top_k_bigrams=20)

    val_b, test_b, val_a, test_a = split_traces(traces, split_seed)

    # Raw 128-D vectors then per-trace row z-scoring for each split.
    Xtr = row_z(build_vectors(tr, nr, extractor))
    Xvb = row_z(build_vectors(val_b, nr, extractor))
    Xva = row_z(build_vectors(val_a, nr, extractor))
    Xtb = row_z(build_vectors(test_b, nr, extractor))
    Xta = row_z(build_vectors(test_a, nr, extractor))

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xvb_t = torch.tensor(Xvb, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Xtb_t = torch.tensor(Xtb, dtype=torch.float32)
    Xta_t = torch.tensor(Xta, dtype=torch.float32)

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
        print(f"traces={len(traces)} train={len(tr)} val={len(val_b)}b+{len(val_a)}a "
              f"test={len(test_b)}b+{len(test_a)}a vocab={len(extractor.vocab)} "
              f"bigrams={len(extractor.bigram_vocab)}")

    yv = np.array([0] * len(val_b) + [1] * len(val_a))
    yt = np.array([0] * len(test_b) + [1] * len(test_a))

    # Prepare mock trace row-z vectors with the train-fitted extractor.
    if not PAD_V.exists() or not TIME_V.exists():
        from harness.host_evasion_variants import generate_variants
        generate_variants(str(TRACE), str(PAD_V.parent))

    mock_data = {}
    for name, path in MOCK_TRACE_FILES.items():
        if not path.exists():
            mock_data[name] = None
            if verbose:
                print(f"warning: missing mock trace file {path}")
            continue
        recs = load_records(path)
        raw = trace_vec(path, extractor).reshape(1, -1)
        mock_data[name] = (row_z(raw), len(recs))

    arm_specs = [
        (
            "row_z_log_true",
            True,
            "row_z then HostScaler(log=True); negative row-z entries are clamped to 0 by log1p(clamp(min=0))",
        ),
        (
            "row_z_log_false",
            False,
            "row_z then HostScaler(log=False); no log/clamp",
        ),
    ]

    arms_out = {}
    for arm_name, use_log, arm_desc in arm_specs:
        if verbose:
            print(f"\n=== arm {arm_name} (HostScaler log={use_log}) ===")

        # Fit scaler on benign-train row-z matrix only.
        scaler = HostScaler(log=use_log).fit(Xtr_t)
        Xn = scaler.transform(Xtr_t).to(device)
        Xvb_n = scaler.transform(Xvb_t).to(device)
        Xva_n = scaler.transform(Xva_t).to(device)
        Xtb_n = scaler.transform(Xtb_t).to(device)
        Xta_n = scaler.transform(Xta_t).to(device)

        arm_rows = []
        mock_rows = {name: [] for name in MOCK_TRACE_FILES}

        for seed in seed_list:
            sd = int(seed)
            set_seed(sd)
            model = HostAutoencoder(input_dim=128, bottleneck=4).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            lf = nn.MSELoss()

            best_val_auc = -1.0
            best_state = None
            best_epoch = 0
            no_improve = 0
            final_loss = float("nan")
            epochs_run = 0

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
                        model.anomaly_score(Xvb_n).cpu().numpy(),
                        model.anomaly_score(Xva_n).cpu().numpy(),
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
                    print(f"  [{arm_name} seed={sd}] ep {ep:3d} loss {final_loss:.6f} "
                          f"val_auc {val_auc_ep:.4f} best {best_val_auc:.4f}@{best_epoch}")

                if no_improve >= int(patience):
                    break

            if best_state is None:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()

            with torch.no_grad():
                val_b_scores = model.anomaly_score(Xvb_n).cpu().numpy()
                val_a_scores = model.anomaly_score(Xva_n).cpu().numpy()
                test_b_scores = model.anomaly_score(Xtb_n).cpu().numpy()
                test_a_scores = model.anomaly_score(Xta_n).cpu().numpy()

            threshold = float(np.percentile(val_b_scores, 99))
            val_auc = float(roc_auc_score(yv, np.concatenate([val_b_scores, val_a_scores])))
            test_auc = float(roc_auc_score(yt, np.concatenate([test_b_scores, test_a_scores])))
            test_benign_fpr = float(np.mean(test_b_scores > threshold))
            test_attack_recall = float(np.mean(test_a_scores > threshold))
            test_benign_flagged = int(np.sum(test_b_scores > threshold))
            test_attack_flagged = int(np.sum(test_a_scores > threshold))
            val_benign_flagged = int(np.sum(val_b_scores > threshold))
            val_attack_flagged = int(np.sum(val_a_scores > threshold))

            row = {
                "seed": sd,
                "arm": arm_name,
                "best_epoch": int(best_epoch),
                "epochs_run": int(epochs_run),
                "final_loss": float(final_loss),
                "val_auc": float(val_auc),
                "test_auc": float(test_auc),
                "threshold": float(threshold),
                "threshold_source": THRESHOLD_SOURCE,
                "test_benign_fpr": float(test_benign_fpr),
                "test_attack_recall": float(test_attack_recall),
                "test_benign_flagged": int(test_benign_flagged),
                "test_attack_flagged": int(test_attack_flagged),
                "val_benign_flagged": int(val_benign_flagged),
                "val_attack_flagged": int(val_attack_flagged),
                "n_train": int(len(tr)),
                "n_val_benign": int(len(val_b)),
                "n_val_attack": int(len(val_a)),
                "n_test_benign": int(len(test_b)),
                "n_test_attack": int(len(test_a)),
                "ben_val_max": float(val_b_scores.max()),
                "ben_val_mean": float(val_b_scores.mean()),
                "atk_val_mean": float(val_a_scores.mean()),
                "atk_val_max": float(val_a_scores.max()),
                "ben_test_mean": float(test_b_scores.mean()),
                "ben_test_max": float(test_b_scores.max()),
                "atk_test_mean": float(test_a_scores.mean()),
                "atk_test_max": float(test_a_scores.max()),
            }
            arm_rows.append(row)

            if verbose:
                print(f"  -> [{arm_name} seed={sd}] best_ep={best_epoch} epochs_run={epochs_run} "
                      f"valAUC={val_auc:.4f} testAUC={test_auc:.4f} thr={threshold:.6f} "
                      f"FPR={test_benign_fpr:.4f} recall={test_attack_recall:.4f}")

            # Score mock trace + variants with this seed's model/scaler/threshold.
            for name, payload in mock_data.items():
                if payload is None:
                    mock_rows[name].append({
                        "seed": sd,
                        "score": None,
                        "threshold": float(threshold),
                        "flagged": None,
                        "n_records": 0,
                        "error": f"missing file: {MOCK_TRACE_FILES[name]}",
                    })
                    continue
                Xz, nrec = payload
                x_mock = torch.tensor(Xz, dtype=torch.float32)
                with torch.no_grad():
                    s = float(model.anomaly_score(
                        scaler.transform(x_mock).to(device)).cpu().numpy()[0])
                flagged = bool(s > threshold)
                mock_rows[name].append({
                    "seed": sd,
                    "score": float(s),
                    "threshold": float(threshold),
                    "flagged": flagged,
                    "n_records": int(nrec),
                })
                if verbose:
                    print(f"     mock {name}: score={s:.6f} vs thr {threshold:.6f} "
                          f"-> {'FLAGGED' if flagged else 'not flagged'}")

        variants_out = {}
        for name, rows in mock_rows.items():
            scores = [r["score"] for r in rows if r.get("score") is not None]
            scores_mean, scores_std = _mean_std(scores) if scores else (float("nan"), float("nan"))
            thresholds = [r["threshold"] for r in rows]
            threshold_mean = float(np.mean(thresholds)) if thresholds else float("nan")
            flagged_count = int(sum(1 for r in rows if r.get("flagged")))
            variants_out[name] = {
                "per_seed": rows,
                "scores": [float(s) for s in scores],
                "scores_mean": float(scores_mean),
                "scores_std": float(scores_std),
                "threshold_mean": float(threshold_mean),
                "flagged_count": flagged_count,
                "n_seeds": int(len(rows)),
            }

        val_auc_mean, val_auc_std = _mean_std([r["val_auc"] for r in arm_rows])
        test_auc_mean, test_auc_std = _mean_std([r["test_auc"] for r in arm_rows])
        threshold_mean, threshold_std = _mean_std([r["threshold"] for r in arm_rows])
        fpr_mean, fpr_std = _mean_std([r["test_benign_fpr"] for r in arm_rows])
        recall_mean, recall_std = _mean_std([r["test_attack_recall"] for r in arm_rows])

        summary = {
            "val_auc_mean": val_auc_mean,
            "val_auc_std": val_auc_std,
            "test_auc_mean": test_auc_mean,
            "test_auc_std": test_auc_std,
            "threshold_mean": threshold_mean,
            "threshold_std": threshold_std,
            "test_benign_fpr_mean": fpr_mean,
            "test_benign_fpr_std": fpr_std,
            "test_attack_recall_mean": recall_mean,
            "test_attack_recall_std": recall_std,
        }

        arms_out[arm_name] = {
            "description": arm_desc,
            "per_seed": arm_rows,
            "summary": summary,
            "mock_transfer": {"variants": variants_out},
        }

    result = {
        "experiment": "E100_host_row_normalisation",
        "description": "Per-trace row z-scoring before global HostScaler; two scaler arms expose the HostScaler(log=True) clamp-at-zero caveat on negative row-z values.",
        "dataset": "ADFA-LD",
        "protocol": "same split/early-stop/threshold protocol as E96; benign-only train; 4 seeds; 99th pct benign-val threshold; strict >",
        "split_seed": int(split_seed),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "summary_std_ddof": 0,
        "epochs_max": int(epochs),
        "patience": int(patience),
        "counts": counts,
        "sae_reference_summary": _load_sae_reference(),
        "arms": arms_out,
    }

    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if verbose:
            print(f"\nwrote JSON -> {out_path}")

    if verbose:
        print("\n=== E100 summary ===")
        for arm_name, arm in arms_out.items():
            s = arm["summary"]
            print(f"{arm_name}: valAUC {s['val_auc_mean']:.4f}+/-{s['val_auc_std']:.4f} | "
                  f"testAUC {s['test_auc_mean']:.4f}+/-{s['test_auc_std']:.4f} | "
                  f"threshold {s['threshold_mean']:.6f} | "
                  f"FPR {s['test_benign_fpr_mean']:.4f}+/-{s['test_benign_fpr_std']:.4f} | "
                  f"recall {s['test_attack_recall_mean']:.4f}+/-{s['test_attack_recall_std']:.4f}")
            for vname, v in arm["mock_transfer"]["variants"].items():
                print(f"  {vname}: mean={v['scores_mean']:.6f} std={v['scores_std']:.6f} "
                      f"thr_mean={v['threshold_mean']:.6f} flagged={v['flagged_count']}/{v['n_seeds']}")

    return result


def main():
    ap = argparse.ArgumentParser(
        description="E100: per-trace row-z host normalisation, two HostScaler arms (E96 protocol)."
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--quick", action="store_true",
                    help="Smoke run: seeds=[0], epochs=5, patience=2")
    args = ap.parse_args()
    if args.quick:
        args.seeds = [0]
        args.epochs = 5
        args.patience = 2
    run_experiment(
        seeds=tuple(args.seeds),
        split_seed=args.split_seed,
        epochs=args.epochs,
        patience=args.patience,
        out_json=args.out_json,
        verbose=True,
    )


if __name__ == "__main__":
    main()
