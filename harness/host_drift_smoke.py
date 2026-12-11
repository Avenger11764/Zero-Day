"""Host drift smoke: wire the M6 alarm rule to 128-D SAE scores.

Baseline: benign ADFA-LD val scores (benign-only, as required).
Streams:
  1. benign test split (expect stable)
  2. attack traces (honest: shift is tiny -> stable if so)
  3. synthetic +0.06 shift (wiring check: must alarm)

Writes harness/results/host_drift_results.{json,md}. No score is invented:
stream 3 is labelled synthetic.

Usage: python harness/host_drift_smoke.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_ae import HostAutoencoder, HostScaler
from detection.host_drift_monitor import HostDriftMonitor, HOST_DRIFT_THRESHOLD
from capture.host_feature_extractor import HostFeatureExtractor

OUT_JSON = REPO / "harness" / "results" / "host_drift_results.json"
OUT_MD = REPO / "harness" / "results" / "host_drift_results.md"


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    tr = [t for t in traces if t["split"] == "train"]
    vb = [t for t in traces if t["split"] == "val_benign"]
    at = [t for t in traces if t["split"] == "attack"]

    train_seqs = [[nr.get(s, f"nr_{s}") for s in t["seq"]] for t in tr]
    ext = HostFeatureExtractor()
    ext.fit_vocab(train_seqs, top_k_unigrams=49, top_k_bigrams=20)

    ckpt = torch.load(REPO / "detection" / "host_autoencoder_128d.pt", map_location=device)
    model = HostAutoencoder(input_dim=128, bottleneck=int(ckpt.get("bottleneck", 4))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    scaler = HostScaler(log=True)
    scaler.load_state_dict(ckpt["scaler"])

    def score(ts):
        X = np.stack([ext.extract_from_trace_numbers(t["seq"], nr) for t in ts]).astype(np.float32)
        with torch.no_grad():
            return model.anomaly_score(scaler.transform(torch.tensor(X).to(device))).cpu().numpy()

    benign = score(vb)
    attacks = score(at)
    # split benign in half: baseline / stream
    h = len(benign) // 2
    base, benign_stream = benign[:h], benign[h:]
    synth = attacks + 0.06  # synthetic shift, labelled

    def run(name, baseline, stream, synthetic=False):
        mon = HostDriftMonitor(score_name=name, drift_threshold=HOST_DRIFT_THRESHOLD)
        mon.set_baseline([float(x) for x in baseline])
        for s in stream:
            mon.add_score(float(s))
        rep = mon.check_drift()
        rep["synthetic"] = synthetic
        rep["stream_n"] = int(len(stream))
        return rep

    results = {
        "generated": datetime.now(UTC).isoformat(),
        "score": "128-D HostAutoencoder reconstruction MSE",
        "checkpoint": "detection/host_autoencoder_128d.pt",
        "threshold_rule": HOST_DRIFT_THRESHOLD,
        "baseline_n": int(len(base)),
        "baseline_mean": round(float(np.mean(base)), 6),
        "baseline_std": round(float(np.std(base)), 6),
        "streams": {
            "benign_test_split": run("host_sae_mse/benign_test", base, benign_stream),
            "attack_traces": run("host_sae_mse/attack", base, attacks),
            "synthetic_plus_0.06": run("host_sae_mse/synthetic", base, synth, synthetic=True),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8",
    )

    lines = [
        "# Host Drift Smoke (M6-equivalent)",
        "",
        f"Generated: {results['generated']}",
        f"Score: {results['score']}",
        f"Alarm rule: rolling-mean rise > {HOST_DRIFT_THRESHOLD} (project-wide M6 rule)",
        f"Baseline: {results['baseline_n']} benign ADFA-LD traces, mean {results['baseline_mean']}, std {results['baseline_std']}",
        "",
        "| Stream | n | baseline mean | current mean | drift | status | synthetic |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, r in results["streams"].items():
        lines.append(
            f"| {key} | {r.get('stream_n', 0)} | {r.get('baseline_mean', 'n/a')} | "
            f"{r.get('current_mean', 'n/a')} | {r.get('drift_amount', 'n/a')} | "
            f"{r.get('status', '?')} | {r.get('synthetic', False)} |"
        )
    lines += [
        "",
        "Honest note: the attack stream is not concept drift; it is included to show the",
        "host score shift is tiny (weak detector). Only the synthetic +0.06 stream is",
        "expected to alarm, and it is labelled synthetic. No real-data drift is claimed.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(results["streams"], indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"wrote {OUT_JSON.name} / {OUT_MD.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
