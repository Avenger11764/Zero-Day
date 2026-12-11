"""Experiment: per-trace normalisation to fix host calibration transfer.

The SAE is trained on raw 128-D count vectors (then a global log/min-max scaler).
A mock trace can score *lower* than ADFA-LD benign because its overall magnitude
differs, even if its shape is anomalous. This tests row-wise z-scoring before the
global scaler:

  x_norm = (x - mean(x_i)) / std(x_i)          (per trace)

If the calibration-transfer failure is a magnitude/offset problem, row-z should
narrow the ADFA-LD <-> mock gap. Trains the same HostAutoencoder(128, b=4) and
scores the mock + variants. Honest reporting: no score invented.

Usage: python detection/exp_host_row_normalisation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_ae import HostAutoencoder, HostScaler, set_seed
from detection.train_host_128d import split_traces, build_vectors, tune_threshold_f1
from capture.host_feature_extractor import HostFeatureExtractor, SyscallRecord
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
TRACE = REPO / "harness" / "results" / "host_attack_story_trace.jsonl"
PAD_V = REPO / "harness" / "results" / "evasion_variants" / "variant_padding.jsonl"
TIME_V = REPO / "harness" / "results" / "evasion_variants" / "variant_timing.jsonl"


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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    tr = [t for t in traces if t["split"] == "train"]
    train_seqs = [[nr.get(s, f"nr_{s}") for s in t["seq"]] for t in tr]
    ext = HostFeatureExtractor()
    ext.fit_vocab(train_seqs, 49, 20)
    Xtr = row_z(build_vectors(tr, nr, ext))
    val_b, test_b, val_a, test_a = split_traces(traces, 0)
    f = lambda ts: row_z(build_vectors(ts, nr, ext))
    Xvb, Xva, Xtb, Xta = f(val_b), f(val_a), f(test_b), f(test_a)

    set_seed(0)
    scaler = HostScaler(log=True).fit(torch.tensor(Xtr))
    Xn = scaler.transform(torch.tensor(Xtr)).to(device)
    model = HostAutoencoder(input_dim=128, bottleneck=4).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lf = nn.MSELoss()
    yv = np.array([0] * len(Xvb) + [1] * len(Xva))
    best_auc, best_state, best_ep = 0.0, None, 0
    for ep in range(40):
        model.train(); loss = lf(model(Xn), Xn); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            sv = np.concatenate([
                model.anomaly_score(scaler.transform(torch.tensor(Xvb)).to(device)).cpu().numpy(),
                model.anomaly_score(scaler.transform(torch.tensor(Xva)).to(device)).cpu().numpy(),
            ])
        auc = float(roc_auc_score(yv, sv))
        if auc > best_auc:
            best_auc, best_ep = auc, ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}); model.eval()

    def score(X):
        with torch.no_grad():
            return model.anomaly_score(scaler.transform(torch.tensor(X)).to(device)).cpu().numpy()

    svb, sva = score(Xvb), score(Xva)
    stb, sta = score(Xtb), score(Xta)
    thr = float(np.percentile(svb, 99))
    test_auc = float(roc_auc_score(np.array([0] * len(stb) + [1] * len(sta)), np.concatenate([stb, sta])))
    print(f"row-z SAE: best ep {best_ep} valAUC {best_auc:.4f} testAUC {test_auc:.4f} thr99 {thr:.6f}")
    print(f"  benign val mean {svb.mean():.6f} | attack val mean {sva.mean():.6f} | flag benign {int((svb>thr).sum())}/{len(svb)} attack {int((sva>thr).sum())}/{len(sva)}")

    if not PAD_V.exists():
        from harness.host_evasion_variants import generate_variants
        generate_variants(str(TRACE), str(PAD_V.parent))
    for name, p in {"original_kill_chain": TRACE, "feature_padding_variant": PAD_V, "timing_morph_variant": TIME_V}.items():
        if not p.exists():
            continue
        s = float(score(row_z(trace_vec(p, ext).reshape(1, -1)))[0])
        print(f"  {name}: {s:.6f} vs thr {thr:.6f} -> {'FLAGGED' if s > thr else 'not flagged'}")


if __name__ == "__main__":
    main()

