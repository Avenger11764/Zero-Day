"""E102: host evasion harness against the canonical E96 128-D SAE checkpoint.

Regenerates harness/results/host_evasion_results.{csv,md} from the current
detection/host_autoencoder_128d.pt, calibrates the dim-127 security-indicator
rule on the 4372 ADFA-LD benign validation traces using the checkpoint's own
extractor vocabulary, and writes the summary JSON at
experiments/E102_host_evasion_sae/exp_e102_host_evasion.json.

    python experiments/E102_host_evasion_sae/exp_e102_host_evasion_sae.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from capture.host_feature_extractor import HostFeatureExtractor  # noqa: E402
from detection.host_features import DATA_ROOT, load_adfa, load_nr_map  # noqa: E402
from harness.run_host_evasion import evaluate  # noqa: E402

OUT = Path(__file__).resolve().parent
CKPT_PATH = REPO / "detection" / "host_autoencoder_128d.pt"


def main():
    ev = evaluate(write_outputs=True)

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    extractor = HostFeatureExtractor(
        vocab=dict(ckpt["vocab"]),
        bigram_vocab=dict(ckpt.get("bigram_vocab") or {}),
    )
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    val_benign = [t for t in load_adfa(DATA_ROOT) if t["split"] == "val_benign"]

    dim = int(ev["security_rule_dim"])
    threshold = float(ev["security_rule_threshold"])
    sec_scores = [
        float(extractor.extract_from_trace_numbers(t["seq"], nr)[dim])
        for t in val_benign
    ]
    max_dim127 = max(sec_scores) if sec_scores else None
    n_ge_threshold = sum(1 for s in sec_scores if s >= threshold)

    payload = {
        "experiment": "E102_host_evasion_sae",
        "description": (
            "Host evasion harness on the canonical E96 128-D SAE checkpoint plus "
            "dim-127 security-indicator rule layer."
        ),
        "dataset": "ADFA-LD (model) + mock kill-chain JSONL traces (harness)",
        "method_rule": (
            "Report baseline trace detection before any evasion claim; if baseline "
            "not detected, SAE evasion is not measurable."
        ),
        "canonical_checkpoint": {
            "path": "detection/host_autoencoder_128d.pt",
            "seed": ckpt.get("seed"),
            "bottleneck": ckpt.get("bottleneck"),
            "threshold": ckpt.get("threshold"),
            "threshold_source": ckpt.get("threshold_source"),
            "n_dim": ckpt.get("n_dim"),
        },
        "verdict": ev["verdict"],
        "rows": ev["rows"],
        "security_rule_calibration": {
            "dim": dim,
            "threshold": threshold,
            "n_benign": len(val_benign),
            "max_dim127": max_dim127,
            "n_ge_threshold": n_ge_threshold,
        },
        "outputs": {
            "csv": "harness/results/host_evasion_results.csv",
            "md": "harness/results/host_evasion_results.md",
        },
    }

    out_json = OUT / "exp_e102_host_evasion.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote JSON -> {out_json}")
    print(
        f"security rule calibration: dim={dim} thr={threshold} "
        f"n_benign={len(val_benign)} max={max_dim127} "
        f"n_ge_threshold={n_ge_threshold}"
    )
    print(f"verdict: {ev['verdict']}")


if __name__ == "__main__":
    main()
