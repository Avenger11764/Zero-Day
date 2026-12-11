"""Experiment: host scoring variants to fix the sparse-flag dilution.

The 128-D SAE scores with mean MSE over all 128 dims. The mock kill-chain's
security flags (dims 120-127) are sparse (6 dims), so their reconstruction error
is diluted 1/128 and the trace scores like benign. This tests alternative
scorers on the SAME checkpoint:

  * mean MSE (baseline, current harness)
  * max per-dim squared error
  * top-k mean squared error (k=8)
  * security-weighted MSE (dims 120-127 weighted x10)

For each: ADFA-LD val/test AUC, 99th-pct benign threshold, attack flags, and
mock kill-chain + variant scores. Honest reporting: no score is invented.

Usage: python detection/exp_host_scoring_variants.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_ae import HostAutoencoder, HostScaler
from detection.train_host_128d import split_traces, build_vectors
from capture.host_feature_extractor import HostFeatureExtractor, SyscallRecord
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
CKPT = REPO / "detection" / "host_autoencoder_128d.pt"
TRACE = REPO / "harness" / "results" / "host_attack_story_trace.jsonl"
PAD_V = REPO / "harness" / "results" / "evasion_variants" / "variant_padding.jsonl"
TIME_V = REPO / "harness" / "results" / "evasion_variants" / "variant_timing.jsonl"
SEC_DIMS = list(range(120, 128))


def variant_scores(err: np.ndarray) -> dict[str, np.ndarray]:
    """err: (N,128) per-dim squared error -> named score vectors."""
    w = np.ones(err.shape[1], dtype=np.float32)
    w[SEC_DIMS] = 10.0
    return {
        "mean_mse": err.mean(axis=1),
        "max_dim": err.max(axis=1),
        "top8_mean": np.sort(err, axis=1)[:, -8:].mean(axis=1),
        "sec_weighted": (err * w).sum(axis=1) / w.sum(),
    }


def load_records(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def trace_vector(path: Path, ext: HostFeatureExtractor) -> np.ndarray:
    recs = load_records(path)
    sr = [SyscallRecord(timestamp=r["timestamp"], pid=r.get("pid", 1000), ppid=r.get("ppid", 1),
                        uid=r.get("uid", 1000), comm=r.get("comm", "unknown"), syscall=r["syscall"],
                        args=r.get("args", {}), ret=r.get("ret", 0)) for r in recs]
    return ext.extract_from_records(sr)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    tr = [t for t in traces if t["split"] == "train"]

    train_seqs = [[nr.get(s, f"nr_{s}") for s in t["seq"]] for t in tr]
    fit_ext = HostFeatureExtractor()
    fit_ext.fit_vocab(train_seqs, top_k_unigrams=49, top_k_bigrams=20)

    ckpt = torch.load(CKPT, map_location=device)
    ext = HostFeatureExtractor(vocab=dict(ckpt["vocab"]), bigram_vocab=dict(ckpt.get("bigram_vocab") or {}))
    model = HostAutoencoder(input_dim=128, bottleneck=int(ckpt.get("bottleneck", 4))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    scaler = HostScaler(log=True)
    scaler.load_state_dict(ckpt["scaler"])

    def per_dim_err(ts):
        X = torch.tensor(build_vectors(ts, nr, ext), dtype=torch.float32).to(device)
        with torch.no_grad():
            Xn = scaler.transform(X)
            R = model(Xn)
            return ((R - Xn) ** 2).cpu().numpy()

    val_b, test_b, val_a, test_a = split_traces(traces, 0)
    eb_v = per_dim_err(val_b)
    ea_v = per_dim_err(val_a)
    eb_t = per_dim_err(test_b)
    ea_t = per_dim_err(test_a)

    sv = variant_scores(np.vstack([eb_v, ea_v]))
    yv = np.array([0] * len(eb_v) + [1] * len(ea_v))
    st = variant_scores(np.vstack([eb_t, ea_t]))
    yt = np.array([0] * len(eb_t) + [1] * len(ea_t))

    trace_paths = {"original_kill_chain": TRACE, "feature_padding_variant": PAD_V, "timing_morph_variant": TIME_V}
    if not PAD_V.exists():
        from harness.host_evasion_variants import generate_variants
        generate_variants(str(TRACE), str(PAD_V.parent))
    trace_errs = {name: variant_scores(per_dim_err_vec(trace_vector(p, ext), scaler, model, device))
                  for name, p in trace_paths.items() if p.exists()}

    print(f"{'scorer':14s} {'val_auc':>8s} {'test_auc':>8s} {'thr99':>10s} {'flagB':>6s} {'flagA':>6s} | mock scores")
    for name in sv:
        val_auc = float(roc_auc_score(yv, sv[name]))
        test_auc = float(roc_auc_score(yt, st[name]))
        thr = float(np.percentile(sv[name][:len(eb_v)], 99))
        fb = int((sv[name][:len(eb_v)] > thr).sum())
        fa = int((sv[name][len(eb_v):] > thr).sum())
        mock = " ".join(f"{k.split('_')[0]}={float(v[name][0]):.4f}{'*' if float(v[name][0]) > thr else ''}"
                        for k, v in trace_errs.items())
        print(f"{name:14s} {val_auc:8.4f} {test_auc:8.4f} {thr:10.6f} {fb:6d} {fa:6d} | {mock}  (n_b={len(eb_v)}, n_a={len(ea_v)})")
    print("\n* = flagged above that scorer's 99th-pct benign threshold. Mock scored with the checkpoint vocab.")
    return 0


def per_dim_err_vec(vec: np.ndarray, scaler: HostScaler, model: HostAutoencoder, device) -> np.ndarray:
    """Per-dim squared error for a single 128-D vector; returns (1,128)."""
    x = torch.tensor(vec, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        xn = scaler.transform(x)
        r = model(xn)
        return ((r - xn) ** 2).cpu().numpy()


if __name__ == "__main__":
    raise SystemExit(main())
