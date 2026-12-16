"""Host drift experiment (E103): wire the M6 alarm rule to 128-D SAE scores.

Re-scores ADFA-LD with the canonical 128-D host autoencoder
(``detection/host_autoencoder_128d.pt``) using the checkpoint's stored
unigram/bigram vocab, so the feature dimensions match the E96 training run
exactly (no vocab is re-fitted here).

The benign pool is split with the E96 protocol,
``split_traces(traces, split_seed=0)`` from ``detection.train_host_128d``:

  baseline   : val_b benign traces (2186, benign-only as required)
  stream 1   : test_b benign traces (2186, disjoint from baseline; expect stable)
  stream 2   : all attack traces (746; honest: not concept drift)
  stream 3   : attack scores + 0.06 (synthetic wiring check: must alarm)

Writes ``harness/results/host_drift_results.{json,md}``. No score is invented:
stream 3 is labelled synthetic, and the weak-detector caveat is stated in the
output note.

Usage: python harness/host_drift_smoke.py [--out-json PATH] [--out-md PATH] [--no-write]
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
sys.path.insert(0, str(REPO))

from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_ae import HostAutoencoder, HostScaler
from detection.host_drift_monitor import HostDriftMonitor, HOST_DRIFT_THRESHOLD
from detection.train_host_128d import split_traces
from capture.host_feature_extractor import HostFeatureExtractor

OUT_JSON = REPO / "harness" / "results" / "host_drift_results.json"
OUT_MD = REPO / "harness" / "results" / "host_drift_results.md"
CHECKPOINT_REL = "detection/host_autoencoder_128d.pt"
SPLIT_SEED = 0
SYNTHETIC_SHIFT = 0.06
BASELINE_SOURCE = "E96 split_traces val_b benign traces"

NOTE = (
    "The attack stream is not concept drift; it is included to show the host "
    "score shift is tiny (weak detector). Only the synthetic +0.06 stream is "
    "expected to alarm, and it is labelled synthetic. No real-data drift is claimed."
)


def _json_default(obj):
    return obj.item() if hasattr(obj, "item") else str(obj)


def dumps_results(results: dict) -> str:
    """Serialise a result dict exactly as written to disk (shared with E103)."""
    return json.dumps(results, indent=2, default=_json_default)


def render_markdown(results: dict) -> str:
    lines = [
        "# Host Drift (M6-equivalent, E103)",
        "",
        f"Generated: {results['generated']}",
        f"Score: {results['score']}",
        f"Checkpoint: {results['checkpoint']}",
        f"Checkpoint seed: {results['checkpoint_seed']}",
        f"Checkpoint bottleneck: {results['checkpoint_bottleneck']}",
        f"Checkpoint threshold: {results['checkpoint_threshold']} "
        f"({results['checkpoint_threshold_source']})",
        f"Split seed: {results['split_seed']}",
        f"Alarm rule: rolling-mean rise > {results['threshold_rule']} (project-wide M6 rule)",
        f"Baseline: {results['baseline_n']} benign traces ({results['baseline_source']}), "
        f"mean {results['baseline_mean']}, std {results['baseline_std']}",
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
        f"Honest note: {results['note']}",
        "",
    ]
    return "\n".join(lines)


def run_experiment(out_json=OUT_JSON, out_md=OUT_MD, write_outputs=True, verbose=True) -> dict:
    """Score ADFA-LD streams with the canonical checkpoint and check drift.

    Returns the JSON-serialisable result dict; writes ``out_json``/``out_md``
    when ``write_outputs`` is true and the corresponding path is not None.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(REPO / CHECKPOINT_REL, map_location=device)

    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)

    # Use the checkpoint vocab so the 128-D layout is bit-identical to E96.
    ext = HostFeatureExtractor(
        vocab=dict(ckpt["vocab"]),
        bigram_vocab=dict(ckpt.get("bigram_vocab") or {}),
    )

    model = HostAutoencoder(input_dim=128, bottleneck=int(ckpt.get("bottleneck", 4))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    scaler = HostScaler(log=True)
    scaler.load_state_dict(ckpt["scaler"])

    def score(ts):
        X = np.stack([ext.extract_from_trace_numbers(t["seq"], nr) for t in ts]).astype(np.float32)
        with torch.no_grad():
            return model.anomaly_score(scaler.transform(torch.tensor(X).to(device))).cpu().numpy()

    val_b, test_b, _val_a, _test_a = split_traces(traces, SPLIT_SEED)
    attacks = [t for t in traces if t["split"] == "attack"]

    base = score(val_b)
    benign_stream = score(test_b)
    attack_scores = score(attacks)
    synth = attack_scores + SYNTHETIC_SHIFT  # synthetic shift, labelled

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
        "experiment": "E103_host_drift_monitor",
        "generated": datetime.now(UTC).isoformat(),
        "score": "128-D HostAutoencoder reconstruction MSE",
        "checkpoint": CHECKPOINT_REL,
        "checkpoint_seed": int(ckpt.get("seed", -1)),
        "checkpoint_bottleneck": int(ckpt.get("bottleneck", -1)),
        "checkpoint_threshold": float(ckpt["threshold"]),
        "checkpoint_threshold_source": str(ckpt.get("threshold_source", "")),
        "split_seed": SPLIT_SEED,
        "threshold_rule": HOST_DRIFT_THRESHOLD,
        "baseline_source": BASELINE_SOURCE,
        "baseline_n": int(len(base)),
        "baseline_mean": round(float(np.mean(base)), 6),
        "baseline_std": round(float(np.std(base)), 6),
        "streams": {
            "benign_test_split": run("host_sae_mse/benign_test", base, benign_stream),
            "attack_traces": run("host_sae_mse/attack", base, attack_scores),
            "synthetic_plus_0.06": run("host_sae_mse/synthetic", base, synth, synthetic=True),
        },
        "note": NOTE,
    }

    if write_outputs:
        if out_json is not None:
            out_json = Path(out_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(dumps_results(results), encoding="utf-8")
        if out_md is not None:
            out_md = Path(out_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(render_markdown(results), encoding="utf-8")

    if verbose:
        print(
            f"baseline: n={results['baseline_n']} mean={results['baseline_mean']} "
            f"std={results['baseline_std']} ({results['baseline_source']})"
        )
        for key, r in results["streams"].items():
            print(
                f"  {key}: n={r['stream_n']} status={r['status']} "
                f"baseline_mean={r['baseline_mean']} current_mean={r['current_mean']} "
                f"drift={r['drift_amount']} synthetic={r['synthetic']}"
            )
        if write_outputs:
            print(f"wrote {out_json} / {out_md}")

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="E103 host drift monitor experiment")
    parser.add_argument("--out-json", default=str(OUT_JSON))
    parser.add_argument("--out-md", default=str(OUT_MD))
    parser.add_argument("--no-write", action="store_true", help="compute only, write nothing")
    args = parser.parse_args()

    results = run_experiment(
        out_json=args.out_json,
        out_md=args.out_md,
        write_outputs=not args.no_write,
    )
    for key, r in results["streams"].items():
        print(f"{key}: {r['status']} (alarm={r['drift_detected']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
