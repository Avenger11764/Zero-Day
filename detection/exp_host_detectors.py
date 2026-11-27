"""Experiment: try alternative detectors on the 128-D host features (ADFA-LD).

Compares IsolationForest and OneClassSVM against the HostAutoencoder (SAE)
on the same 128-D ADFA-LD features, using the same train/val/test split.
Reports val AUC and attack detection rate at 1% FPR.

Usage: python detection/exp_host_detectors.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from capture.host_feature_extractor import HostFeatureExtractor

root = DATA_ROOT
nr = load_nr_map(root / "ADFA-LD+Syscall+List.txt")
traces = load_adfa(root)
tr = [t for t in traces if t["split"] == "train"]
val_b = [t for t in traces if t["split"] == "val_benign"]
val_a_list = [t for t in traces if t["split"] == "attack"]

train_seqs = [[nr.get(s, f"nr_{s}") for s in t["seq"]] for t in tr]
ext = HostFeatureExtractor()
ext.fit_vocab(train_seqs, top_k_unigrams=49, top_k_bigrams=20)

def extract(ts):
    return np.stack([ext.extract_from_trace_numbers(t["seq"], nr) for t in ts])

Xtr = extract(tr)
Xval_b = extract(val_b)
# stratified attack split (same as train_host_128d)
import numpy as np
rng = np.random.default_rng(0)
perm = rng.permutation(len(val_a_list))
half = len(val_a_list) // 2
val_a = [val_a_list[i] for i in perm[:half]]
test_a = [val_a_list[i] for i in perm[half:]]
Xval_a = extract(val_a)
Xtest_b = extract(val_b[len(val_b)//2:])  # second half as test benign
Xtest_a = extract(test_a)

yv = np.array([0]*len(Xval_b) + [1]*len(Xval_a))
yt = np.array([0]*len(Xtest_b) + [1]*len(Xtest_a))
Xv = np.vstack([Xval_b, Xval_a])
Xt = np.vstack([Xtest_b, Xtest_a])

print(f"train {Xtr.shape} | val {Xv.shape} | test {Xt.shape}")

# IsolationForest
print("\n=== IsolationForest ===")
for cont in (0.01, 0.05, 0.1):
    iso = IsolationForest(contamination=cont, random_state=0, n_estimators=200)
    iso.fit(Xtr)
    # score_samples: higher = more normal; negate for anomaly
    sv = -iso.score_samples(Xv)
    st = -iso.score_samples(Xt)
    auc_v = roc_auc_score(yv, sv)
    auc_t = roc_auc_score(yt, st)
    # threshold at 99th pct of benign val scores
    thr = np.percentile(sv[:len(Xval_b)], 99)
    fb = int((sv[:len(Xval_b)] > thr).sum())
    fa = int((sv[len(Xval_b):] > thr).sum())
    print(f"  cont={cont}: val AUC={auc_v:.4f} test AUC={auc_t:.4f} thr99={thr:.4f} flagged_b={fb}/{len(Xval_b)} flagged_a={fa}/{len(Xval_a)}")

# OneClassSVM
print("\n=== OneClassSVM ===")
for nu in (0.01, 0.05, 0.1):
    oc = OneClassSVM(nu=nu, kernel="rbf", gamma="scale")
    oc.fit(Xtr)
    sv = -oc.decision_function(Xv)
    st = -oc.decision_function(Xt)
    auc_v = roc_auc_score(yv, sv)
    auc_t = roc_auc_score(yt, st)
    thr = np.percentile(sv[:len(Xval_b)], 99)
    fb = int((sv[:len(Xval_b)] > thr).sum())
    fa = int((sv[len(Xval_b):] > thr).sum())
    print(f"  nu={nu}: val AUC={auc_v:.4f} test AUC={auc_t:.4f} thr99={thr:.4f} flagged_b={fb}/{len(Xval_b)} flagged_a={fa}/{len(Xval_a)}")

print("\nDone.")