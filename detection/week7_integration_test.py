"""
Week 7 integration test: end-to-end Pillar 1 pipeline with M6 drift monitor.

Train once on Monday benign, set drift baselines, then run score_window()
on every attack day with live drift tracking. Also runs a 4-seed band to
confirm the headline 0.9980 (4-seed band; 0.9961 single-seed, M5b host-level)
mean AUC is stable (not a single-seed fluke).

Usage:
  python detection/week7_integration_test.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "detection") not in sys.path:
    sys.path.insert(0, str(REPO / "detection"))

from graph_builder import build_graphs, normalize_columns, read_flows
from gnn_model import GraphAutoencoder, NodeScaler, train
from alert_pipeline import score_window, init_drift_monitors

FLOWS = REPO / "data" / "GeneratedLabelledFlows" / "TrafficLabelling"
TRAIN_FILE = "Monday-WorkingHours.pcap_ISCX.csv"
ATTACK_FILES = {
    "PortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "DDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Botnet": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Infiltration": "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "WebAttacks": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Patator (FTP/SSH)": "Tuesday-WorkingHours.pcap_ISCX.csv",
    "DoS / Heartbleed": "Wednesday-workingHours.pcap_ISCX.csv",
}
LIMIT = 150_000
WINDOW = 60


def load(name, limit=LIMIT):
    df = normalize_columns(read_flows(FLOWS / name, limit=limit))
    if "label" in df.columns:
        df["label"] = df["label"].astype(str).str.strip()
    return df


def per_host_scores(model, scaler, graphs):
    """Return dict host -> max relational score across its edges in these graphs."""
    device = next(model.parameters()).device
    host_scores: dict[str, list[float]] = {}
    with torch.no_grad():
        for g in graphs:
            ns = model.node_scores(
                scaler.transform(g.x).to(device), g.edge_index.to(device)
            ).cpu().numpy()
            real_mask = g.edge_attr[:, 0] > 0
            if not real_mask.any():
                continue
            for si, di in zip(g.edge_index[0][real_mask].tolist(),
                              g.edge_index[1][real_mask].tolist()):
                for h in (g.hosts[si], g.hosts[di]):
                    s = float((ns[si] + ns[di]) / 2.0)
                    host_scores.setdefault(h, []).append(s)
    return {h: float(np.max(v)) for h, v in host_scores.items()}


def train_once(seed: int, epochs: int, quiet: bool = False):
    df = load(TRAIN_FILE)
    graphs = build_graphs(df, window_seconds=WINDOW, k=30, feature_set="v2")
    if not graphs:
        raise RuntimeError("no graphs built from Monday")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphAutoencoder(in_dim=graphs[0].x.shape[1]).to(device)
    scaler = NodeScaler(log=True).fit(graphs)
    model, _, _ = train(graphs, epochs=epochs, seed=seed,
                        device=device, quiet=quiet, log_scale=True)
    return model, scaler, graphs


def eval_family(model, scaler, name, file, dm=None, threshold=None):
    df = load(file)
    graphs = build_graphs(df, window_seconds=WINDOW, k=30, feature_set="v2")
    if not graphs:
        return None
    alerts = score_window(df, window_seconds=WINDOW, k=30, feature_set="v2",
                          drift=dm, threshold=threshold)
    host_scores = per_host_scores(model, scaler, graphs)
    df2 = df.copy()
    df2["malicious"] = df2["label"] != "BENIGN"
    host_mal = df2.groupby("src_ip")["malicious"].any()
    hosts = list(host_scores.keys())
    y = np.array([1 if host_mal.get(h, False) else 0 for h in hosts], dtype=int)
    s = np.array([host_scores[h] for h in hosts], dtype=float)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, s) if len(set(y)) > 1 else float("nan")
    n_alerts = len(alerts)
    drift = dm.check_all() if dm else None
    return {"family": name, "n_hosts": len(hosts), "n_alerts": n_alerts,
            "auc": float(auc), "drift": drift}


def seed_band(seeds, epochs):
    """N-seed band: mean AUC per family across seeds."""
    print(f"\n=== {len(seeds)}-seed band ({epochs} epochs each) ===")
    family_aucs: dict[str, list[float]] = {f: [] for f in ATTACK_FILES}
    for seed in seeds:
        model, scaler, _ = train_once(seed, epochs, quiet=True)
        for name, file in ATTACK_FILES.items():
            r = eval_family(model, scaler, name, file)
            if r:
                family_aucs[name].append(r["auc"])
    print(f"{'family':<18} | " + " | ".join(f"s{s}" for s in seeds) + " | mean | std")
    print("-" * 72)
    overall = []
    for fam, aucs in family_aucs.items():
        if aucs:
            m = float(np.mean(aucs)); sd = float(np.std(aucs))
            overall.append(m)
            print(f"{fam:<18} | " + " | ".join(f"{a:.4f}" for a in aucs)
                  + f" | {m:.4f} | {sd:.4f}")
    print(f"{'MEAN':<18} | {'':<{len(seeds)*6}} | {float(np.mean(overall)):.4f}")
    return overall


def main():
    ap = argparse.ArgumentParser(description="Week 7 end-to-end integration test")
    ap.add_argument("--quick", action="store_true",
                    help="2 seeds x 20 epochs band (fast smoke test)")
    ap.add_argument("--out", default="detection/week7_integration_results.json",
                    help="evidence JSON path (relative to repo root)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Train: {TRAIN_FILE} (benign only)")

    # ---- Single full-seed run (seed 0, 60 epochs) with M6 drift monitor ----
    print("\n=== Single-seed run (seed 0, 60 epochs) with M6 drift monitor ===")
    model, scaler, _ = train_once(0, 60, quiet=False)

    # Calibrate M6 on benign Monday traffic through the PRODUCTION path, so each
    # of the three streams gets its own baseline. Previously this block passed
    # the relational score list as BOTH baselines, leaving per_flow watching the
    # wrong distribution and fused permanently at "no_baseline".
    dm = init_drift_monitors(calibrating=True)
    train_df = load(TRAIN_FILE)
    score_window(train_df, window_seconds=WINDOW, k=30, feature_set="v2", drift=dm)
    if not dm.end_calibration():
        raise RuntimeError("drift calibration captured no scores on Monday")
    print("Drift baselines calibrated on Monday traffic: "
          f"rel={dm.relational.baseline_mean:.6f} "
          f"flow={dm.per_flow.baseline_mean:.6f} "
          f"fused={dm.fused.baseline_mean:.6f}")

    results = []
    for name, file in ATTACK_FILES.items():
        r = eval_family(model, scaler, name, file, dm=dm)
        results.append(r)
        d = r["drift"] or {}
        fused_drift = d.get("fused", {})
        print(f"{r['family']:<18} | hosts={r['n_hosts']:>5} | alerts={r['n_alerts']:>4} | "
              f"AUC={r['auc']:.4f} | drift_fused={fused_drift.get('status','?')}")

    mean_auc = float(np.mean([r["auc"] for r in results if r and r["auc"] == r["auc"]]))
    print(f"\nMean ROC-AUC (single seed): {mean_auc:.4f}")

    # ---- Drift check summary ----
    final_drift = dm.check_all()
    print(f"\nDrift monitor final state: {json.dumps(final_drift, default=str)}")

    # ---- Seed band ----
    seeds = [0, 1, 2, 3] if not args.quick else [0, 1]
    epochs = 60 if not args.quick else 20
    band = seed_band(seeds, epochs)

    out = {
        "single_seed_mean_auc": mean_auc,
        "band_mean_auc": float(np.mean(band)) if band else None,
        "drift_final": final_drift,
        "results": results,
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nSaved {out_path}")
    print("\n=== Week 7 integration test complete ===")


if __name__ == "__main__":
    main()
