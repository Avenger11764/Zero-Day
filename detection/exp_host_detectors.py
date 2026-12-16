"""Experiment E97: IsolationForest / OneClassSVM baselines on 128-D host features.

Evaluates IsolationForest and OneClassSVM on the SAME 128-D ADFA-LD train/val/test
split as E96 (benign-only train, validation/test 50/50 benign + per-family
stratified attacks), under two shared preprocessing modes:
  * raw: no scaling
  * logged_minmax: HostScaler(log=True) fitted on benign train only

Threshold = 99th percentile of benign validation anomaly scores, flagged if >.

Usage: python detection/exp_host_detectors.py [--out-json PATH] [--split-seed 0]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_ae import HostScaler
from detection.train_host_128d import split_traces, build_vectors
from capture.host_feature_extractor import HostFeatureExtractor

REPO_ROOT = Path(__file__).resolve().parent.parent
E96_JSON = REPO_ROOT / "experiments" / "E96_host_sae_128d" / "exp_e96_sae_128d.json"

SCALERS = {
    "raw": "no scaling",
    "logged_minmax": "HostScaler(log=True) fitted on benign train only",
}

MODEL_GRIDS = {
    "isolation_forest": ("contamination", (0.01, 0.05, 0.1)),
    "one_class_svm": ("nu", (0.01, 0.05, 0.1)),
}


def _mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(np.std(arr, ddof=0))


def _load_sae_reference_summary():
    """Read the E96 SAE bottleneck_4 summary as a reference note, if present."""
    if not E96_JSON.exists():
        return None
    try:
        data = json.loads(E96_JSON.read_text(encoding="utf-8"))
        return copy.deepcopy(data["configs"]["bottleneck_4"]["summary"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None


def run_experiment(split_seed=0, seeds=(0, 1, 2, 3), out_json=None):
    """Run E97 and return the JSON-serializable result dict.

    Fits vectorizer vocabulary, scaler(s), and detectors on benign train only.
    The same split construction as E96 (`split_traces`) is used; no val/test leak.
    """
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    tr = [t for t in traces if t["split"] == "train"]

    train_seqs = [[nr.get(s, f"nr_{s}") for s in t["seq"]] for t in tr]
    ext = HostFeatureExtractor()
    ext.fit_vocab(train_seqs, top_k_unigrams=49, top_k_bigrams=20)

    Xtr = build_vectors(tr, nr, ext)
    val_b, test_b, val_a, test_a = split_traces(traces, seed=int(split_seed))
    Xval_b = build_vectors(val_b, nr, ext)
    Xval_a = build_vectors(val_a, nr, ext)
    Xtest_b = build_vectors(test_b, nr, ext)
    Xtest_a = build_vectors(test_a, nr, ext)

    yv = np.array([0] * len(val_b) + [1] * len(val_a))
    yt = np.array([0] * len(test_b) + [1] * len(test_a))

    # Shared preprocessing fitted on benign train only.
    tr_t = torch.tensor(Xtr, dtype=torch.float32)
    val_b_t = torch.tensor(Xval_b, dtype=torch.float32)
    val_a_t = torch.tensor(Xval_a, dtype=torch.float32)
    test_b_t = torch.tensor(Xtest_b, dtype=torch.float32)
    test_a_t = torch.tensor(Xtest_a, dtype=torch.float32)
    scaler = HostScaler(log=True).fit(tr_t)

    features = {
        "raw": {
            "train": Xtr,
            "val_b": Xval_b,
            "val_a": Xval_a,
            "test_b": Xtest_b,
            "test_a": Xtest_a,
        },
        "logged_minmax": {
            "train": scaler.transform(tr_t).cpu().numpy(),
            "val_b": scaler.transform(val_b_t).cpu().numpy(),
            "val_a": scaler.transform(val_a_t).cpu().numpy(),
            "test_b": scaler.transform(test_b_t).cpu().numpy(),
            "test_a": scaler.transform(test_a_t).cpu().numpy(),
        },
    }

    counts = {
        "n_train": int(len(tr)),
        "n_val_benign": int(len(val_b)),
        "n_val_attack": int(len(val_a)),
        "n_test_benign": int(len(test_b)),
        "n_test_attack": int(len(test_a)),
    }

    configs = {}
    for model_name, (param_name, param_values) in MODEL_GRIDS.items():
        model_config = {}
        for scaling_name in ("raw", "logged_minmax"):
            Xs = features[scaling_name]
            by_param = {}
            for value in param_values:
                per_seed = []
                for seed in seeds:
                    sd = int(seed)
                    if model_name == "isolation_forest":
                        model = IsolationForest(
                            contamination=value,
                            random_state=sd,
                            n_estimators=200,
                        )
                        model.fit(Xs["train"])
                        score = lambda X, m=model: -m.score_samples(X)
                    else:
                        model = OneClassSVM(
                            nu=value,
                            kernel="rbf",
                            gamma="scale",
                        )
                        model.fit(Xs["train"])
                        score = lambda X, m=model: -m.decision_function(X)

                    val_b_scores = score(Xs["val_b"])
                    val_a_scores = score(Xs["val_a"])
                    test_b_scores = score(Xs["test_b"])
                    test_a_scores = score(Xs["test_a"])

                    val_auc = float(
                        roc_auc_score(yv, np.concatenate([val_b_scores, val_a_scores]))
                    )
                    test_auc = float(
                        roc_auc_score(yt, np.concatenate([test_b_scores, test_a_scores]))
                    )
                    threshold = float(np.percentile(val_b_scores, 99))
                    test_benign_fpr = float(np.mean(test_b_scores > threshold))
                    test_attack_recall = float(np.mean(test_a_scores > threshold))
                    test_benign_flagged = int(np.sum(test_b_scores > threshold))
                    test_attack_flagged = int(np.sum(test_a_scores > threshold))
                    val_benign_flagged = int(np.sum(val_b_scores > threshold))
                    val_attack_flagged = int(np.sum(val_a_scores > threshold))

                    per_seed.append({
                        "seed": sd,
                        "param": param_name,
                        "value": float(value),
                        "scaling": scaling_name,
                        "val_auc": val_auc,
                        "test_auc": test_auc,
                        "threshold": threshold,
                        "test_benign_fpr": test_benign_fpr,
                        "test_attack_recall": test_attack_recall,
                        "test_benign_flagged": test_benign_flagged,
                        "test_attack_flagged": test_attack_flagged,
                        "val_benign_flagged": val_benign_flagged,
                        "val_attack_flagged": val_attack_flagged,
                    })

                val_auc_mean, val_auc_std = _mean_std([r["val_auc"] for r in per_seed])
                test_auc_mean, test_auc_std = _mean_std([r["test_auc"] for r in per_seed])
                threshold_mean, threshold_std = _mean_std([r["threshold"] for r in per_seed])
                fpr_mean, fpr_std = _mean_std([r["test_benign_fpr"] for r in per_seed])
                recall_mean, recall_std = _mean_std([r["test_attack_recall"] for r in per_seed])

                by_param[str(float(value))] = {
                    "param": param_name,
                    "value": float(value),
                    "per_seed": per_seed,
                    "summary": {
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
                    },
                }
            model_config[scaling_name] = by_param
        configs[model_name] = model_config

    result = {
        "experiment": "E97_host_baselines_128d",
        "description": (
            "IsolationForest and OneClassSVM baselines on 128-D ADFA-LD host features "
            "using the same split and benign-only fitting protocol as E96, with raw and "
            "logged-minmax (HostScaler) preprocessing and 99th-percentile benign-val threshold."
        ),
        "dataset": "ADFA-LD",
        "protocol": (
            "same split as E96: benign-only train; val/test 50/50 val_benign + "
            "per-family stratified attacks; threshold 99th pct benign val; strict >; "
            "no val/test leak"
        ),
        "split_seed": int(split_seed),
        "summary_std_ddof": 0,
        "counts": counts,
        "scalers": dict(SCALERS),
        "sae_reference_summary": _load_sae_reference_summary(),
        "configs": configs,
    }

    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Evaluate IsolationForest and OneClassSVM on 128-D ADFA-LD host features "
            "(same split/protocol as E96)."
        )
    )
    ap.add_argument("--out-json", default=None,
                    help="Optional path to write the JSON result.")
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args()

    result = run_experiment(split_seed=args.split_seed, out_json=args.out_json)
    counts = result["counts"]
    print(
        f"E97 host baselines | split_seed={result['split_seed']} | "
        f"train={counts['n_train']} "
        f"val={counts['n_val_benign']}b+{counts['n_val_attack']}a "
        f"test={counts['n_test_benign']}b+{counts['n_test_attack']}a"
    )
    for model_name in ("isolation_forest", "one_class_svm"):
        for scaling_name in ("raw", "logged_minmax"):
            for entry in result["configs"][model_name][scaling_name].values():
                s = entry["summary"]
                print(
                    f"{scaling_name:13s} {model_name:16s} "
                    f"{entry['param']}={entry['value']}: "
                    f"val AUC={s['val_auc_mean']:.4f}+/-{s['val_auc_std']:.4f} "
                    f"test AUC={s['test_auc_mean']:.4f}+/-{s['test_auc_std']:.4f} "
                    f"recall={s['test_attack_recall_mean']:.4f}+/-{s['test_attack_recall_std']:.4f}"
                )


if __name__ == "__main__":
    main()
