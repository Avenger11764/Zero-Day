"""Experiment: host scoring variants on the canonical E96 bottleneck-4 checkpoints.

The 128-D SAE scores with mean MSE over all 128 dims. The mock kill-chain's
security flags (dims 120-127) are sparse (6 dims), so their reconstruction error
is diluted 1/128 and the trace scores like benign. This tests alternative
scorers on the SAME 4 E96 bottleneck-4 checkpoints (seeds 0-3):

  * mean MSE (baseline, current harness)
  * max per-dim squared error
  * top-k mean squared error (k=8)
  * security-weighted MSE (dims 120-127 weighted x10)

For each: ADFA-LD val/test AUC, per-scorer 99th-pct benign-validation threshold,
attack flags, and mock kill-chain + variant scores. Honest reporting: no score
is invented.

Usage: python detection/exp_host_scoring_variants.py [--out-json PATH] [--split-seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_ae import HostAutoencoder, HostScaler
from detection.train_host_128d import split_traces, build_vectors
from capture.host_feature_extractor import HostFeatureExtractor, SyscallRecord

REPO = Path(__file__).resolve().parent.parent
E96_DIR = REPO / "experiments" / "E96_host_sae_128d"
TRACE = REPO / "harness" / "results" / "host_attack_story_trace.jsonl"
PAD_V = REPO / "harness" / "results" / "evasion_variants" / "variant_padding.jsonl"
TIME_V = REPO / "harness" / "results" / "evasion_variants" / "variant_timing.jsonl"
SEC_DIMS = range(120, 128)

MOCK_VARIANTS = {
    "original_kill_chain": TRACE,
    "feature_padding_variant": PAD_V,
    "timing_morph_variant": TIME_V,
}

SCORER_DESCRIPTIONS = {
    "mean_mse": "Mean squared error across all 128 dimensions (baseline harness scorer).",
    "max_dim": "Maximum per-dimension squared error across all 128 dimensions.",
    "top8_mean": "Mean of the 8 largest per-dimension squared errors (k=8).",
    "sec_weighted": "Weighted MSE: all dims weight 1, security dims 120-127 weight 10, normalized by sum of weights.",
}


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


def per_dim_err_vec(vec: np.ndarray, scaler: HostScaler, model: HostAutoencoder, device) -> np.ndarray:
    """Per-dim squared error for a single 128-D vector; returns (1,128)."""
    x = torch.tensor(vec, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        xn = scaler.transform(x)
        r = model(xn)
        return ((r - xn) ** 2).cpu().numpy()


def per_dim_err(X: torch.Tensor, scaler: HostScaler, model: HostAutoencoder, device) -> np.ndarray:
    """Per-dim squared error for a batch tensor; returns (N,128)."""
    X = X.to(device)
    with torch.no_grad():
        Xn = scaler.transform(X)
        R = model(Xn)
        return ((R - Xn) ** 2).cpu().numpy()


def _mean_std(values) -> tuple[float, float]:
    a = np.asarray(values, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=0))


def run_experiment(ckpt_paths=None, split_seed: int = 0, out_json=None, verbose: bool = True):
    if ckpt_paths is None:
        ckpt_paths = [E96_DIR / f"ckpt_b4_seed{s}.pt" for s in (0, 1, 2, 3)]
    ckpt_paths = [Path(p) for p in ckpt_paths]
    if not ckpt_paths:
        raise ValueError("ckpt_paths is empty")
    missing = [str(p) for p in ckpt_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing checkpoint(s): " + ", ".join(missing)
            + " (run experiments/E96_host_sae_128d/exp_e96_sae_128d.py first)"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load ADFA-LD traces / nr map ONCE.
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    val_b, test_b, val_a, test_a = split_traces(traces, split_seed)
    n_train = sum(1 for t in traces if t["split"] == "train")
    counts = {
        "n_traces": int(len(traces)),
        "n_train": int(n_train),
        "n_val_benign": int(len(val_b)),
        "n_val_attack": int(len(val_a)),
        "n_test_benign": int(len(test_b)),
        "n_test_attack": int(len(test_a)),
    }

    # Load all checkpoints up front and verify they share the same feature vocab.
    ckpts = [torch.load(p, map_location=device) for p in ckpt_paths]
    vocab0 = dict(ckpts[0]["vocab"])
    bigram0 = dict(ckpts[0].get("bigram_vocab") or {})
    for path, ckpt in zip(ckpt_paths[1:], ckpts[1:], strict=True):
        vocab = dict(ckpt["vocab"])
        bigram = dict(ckpt.get("bigram_vocab") or {})
        if vocab != vocab0 or bigram != bigram0:
            raise AssertionError(
                f"Checkpoint {path.name} vocab/bigram_vocab differs from {ckpt_paths[0].name}; "
                "cannot share extracted feature vectors."
            )

    ext = HostFeatureExtractor(vocab=dict(vocab0), bigram_vocab=dict(bigram0))

    # Extract ADFA-LD feature vectors ONCE (reused across checkpoints).
    X_val_b = torch.tensor(build_vectors(val_b, nr, ext), dtype=torch.float32)
    X_val_a = torch.tensor(build_vectors(val_a, nr, ext), dtype=torch.float32)
    X_test_b = torch.tensor(build_vectors(test_b, nr, ext), dtype=torch.float32)
    X_test_a = torch.tensor(build_vectors(test_a, nr, ext), dtype=torch.float32)

    # Load mock traces (generate variants if missing), extract with checkpoint vocab.
    if not PAD_V.exists() or not TIME_V.exists():
        from harness.host_evasion_variants import generate_variants
        generate_variants(str(TRACE), str(PAD_V.parent))
    missing_mock = [str(p) for p in MOCK_VARIANTS.values() if not p.exists()]
    if missing_mock:
        raise FileNotFoundError("Missing mock trace(s): " + ", ".join(missing_mock))
    mock_vecs = {name: trace_vector(path, ext) for name, path in MOCK_VARIANTS.items()}

    y_val = np.concatenate([np.zeros(len(val_b), dtype=int), np.ones(len(val_a), dtype=int)])
    y_test = np.concatenate([np.zeros(len(test_b), dtype=int), np.ones(len(test_a), dtype=int)])

    scorer_names = list(variant_scores(np.zeros((1, 128), dtype=np.float32)).keys())
    per_seed_by_scorer: dict[str, list[dict]] = {name: [] for name in scorer_names}
    mock_per_seed: dict[str, dict[str, list[dict]]] = {
        name: {v: [] for v in MOCK_VARIANTS} for name in scorer_names
    }

    for idx, (path, ckpt) in enumerate(zip(ckpt_paths, ckpts)):
        seed = int(ckpt.get("seed", idx))
        model = HostAutoencoder(input_dim=128, bottleneck=int(ckpt.get("bottleneck", 4))).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        scaler = HostScaler(log=True)
        scaler.load_state_dict(ckpt["scaler"])

        eb_v = per_dim_err(X_val_b, scaler, model, device)
        ea_v = per_dim_err(X_val_a, scaler, model, device)
        eb_t = per_dim_err(X_test_b, scaler, model, device)
        ea_t = per_dim_err(X_test_a, scaler, model, device)

        sv_b = variant_scores(eb_v)
        sv_a = variant_scores(ea_v)
        st_b = variant_scores(eb_t)
        st_a = variant_scores(ea_t)
        mock_errs = {
            v: per_dim_err_vec(vec, scaler, model, device) for v, vec in mock_vecs.items()
        }
        mock_scores = {v: variant_scores(err) for v, err in mock_errs.items()}

        for sname in scorer_names:
            bv = sv_b[sname]
            av = sv_a[sname]
            bt = st_b[sname]
            at = st_a[sname]

            val_auc = float(roc_auc_score(y_val, np.concatenate([bv, av])))
            test_auc = float(roc_auc_score(y_test, np.concatenate([bt, at])))
            thr = float(np.percentile(bv, 99))

            test_benign_flagged = int(np.sum(bt > thr))
            test_attack_flagged = int(np.sum(at > thr))
            val_benign_flagged = int(np.sum(bv > thr))
            val_attack_flagged = int(np.sum(av > thr))
            test_benign_fpr = float(np.mean(bt > thr))
            test_attack_recall = float(np.mean(at > thr))

            mock_record = {}
            for v in MOCK_VARIANTS:
                score = float(mock_scores[v][sname][0])
                flagged = bool(score > thr)
                entry = {
                    "score": score,
                    "threshold": thr,
                    "flagged": flagged,
                }
                mock_record[v] = entry
                mock_per_seed[sname][v].append({
                    "seed": seed,
                    "score": score,
                    "threshold": thr,
                    "flagged": flagged,
                })

            per_seed_by_scorer[sname].append({
                "scorer": sname,
                "seed": seed,
                "checkpoint": path.name,
                "val_auc": val_auc,
                "test_auc": test_auc,
                "threshold": thr,
                "test_benign_fpr": test_benign_fpr,
                "test_attack_recall": test_attack_recall,
                "test_benign_flagged": test_benign_flagged,
                "test_attack_flagged": test_attack_flagged,
                "val_benign_flagged": val_benign_flagged,
                "val_attack_flagged": val_attack_flagged,
                "mock": mock_record,
            })

    scorers_out = {}
    for sname in scorer_names:
        recs = per_seed_by_scorer[sname]
        n_seeds = len(recs)
        val_auc_mean, val_auc_std = _mean_std([r["val_auc"] for r in recs])
        test_auc_mean, test_auc_std = _mean_std([r["test_auc"] for r in recs])
        thr_mean, thr_std = _mean_std([r["threshold"] for r in recs])
        fpr_mean, fpr_std = _mean_std([r["test_benign_fpr"] for r in recs])
        rec_mean, rec_std = _mean_std([r["test_attack_recall"] for r in recs])
        tb_mean, tb_std = _mean_std([r["test_benign_flagged"] for r in recs])
        ta_mean, ta_std = _mean_std([r["test_attack_flagged"] for r in recs])
        vb_mean, vb_std = _mean_std([r["val_benign_flagged"] for r in recs])
        va_mean, va_std = _mean_std([r["val_attack_flagged"] for r in recs])

        mock_summary = {}
        for v in MOCK_VARIANTS:
            vrecs = mock_per_seed[sname][v]
            scores_mean, scores_std = _mean_std([r["score"] for r in vrecs])
            vthr_mean, vthr_std = _mean_std([r["threshold"] for r in vrecs])
            flagged_count = int(sum(1 for r in vrecs if r["flagged"]))
            mock_summary[v] = {
                "flagged_count": flagged_count,
                "flagged_fraction": float(flagged_count / len(vrecs)) if vrecs else 0.0,
                "n_seeds": int(len(vrecs)),
                "scores_mean": scores_mean,
                "scores_std": scores_std,
                "threshold_mean": vthr_mean,
                "threshold_std": vthr_std,
                "per_seed": vrecs,
            }

        scorers_out[sname] = {
            "description": SCORER_DESCRIPTIONS[sname],
            "per_seed": recs,
            "summary": {
                "val_auc_mean": val_auc_mean,
                "val_auc_std": val_auc_std,
                "test_auc_mean": test_auc_mean,
                "test_auc_std": test_auc_std,
                "threshold_mean": thr_mean,
                "threshold_std": thr_std,
                "test_benign_fpr_mean": fpr_mean,
                "test_benign_fpr_std": fpr_std,
                "test_attack_recall_mean": rec_mean,
                "test_attack_recall_std": rec_std,
                "test_benign_flagged_mean": tb_mean,
                "test_benign_flagged_std": tb_std,
                "test_attack_flagged_mean": ta_mean,
                "test_attack_flagged_std": ta_std,
                "val_benign_flagged_mean": vb_mean,
                "val_benign_flagged_std": vb_std,
                "val_attack_flagged_mean": va_mean,
                "val_attack_flagged_std": va_std,
            },
            "mock": mock_summary,
        }

    result = {
        "experiment": "E99_host_scoring_variants",
        "description": "Alternative anomaly scorers on the SAME 4 E96 bottleneck-4 checkpoints: mean MSE, max per-dim squared error, top-8 mean squared error, security-weighted MSE (dims 120-127 x10).",
        "dataset": "ADFA-LD",
        "protocol": "E96 split; benign-only train; per-scorer 99th pct benign-val threshold; strict >; 4 checkpoints (seeds 0-3); mock kill-chain + variants scored with checkpoint vocab",
        "split_seed": int(split_seed),
        "summary_std_ddof": 0,
        "checkpoints": [p.name for p in ckpt_paths],
        "counts": counts,
        "scorers": scorers_out,
    }

    if verbose:
        print(f"E99 host scoring variants | split_seed={split_seed} | checkpoints={', '.join(p.name for p in ckpt_paths)}")
        print(f"counts: val_b={counts['n_val_benign']} val_a={counts['n_val_attack']} "
              f"test_b={counts['n_test_benign']} test_a={counts['n_test_attack']}")
        print(f"\n{'scorer':14s} {'val_auc':>15s} {'test_auc':>15s} {'thr99':>15s} "
              f"{'test_FPR':>15s} {'test_recall':>15s} {'test_attack_flagged':>19s}")
        for sname in scorer_names:
            sm = scorers_out[sname]["summary"]
            print(f"{sname:14s} "
                  f"{sm['val_auc_mean']:.4f}+/-{sm['val_auc_std']:.4f} "
                  f"{sm['test_auc_mean']:.4f}+/-{sm['test_auc_std']:.4f} "
                  f"{sm['threshold_mean']:.4f}+/-{sm['threshold_std']:.4f} "
                  f"{sm['test_benign_fpr_mean']:.4f}+/-{sm['test_benign_fpr_std']:.4f} "
                  f"{sm['test_attack_recall_mean']:.4f}+/-{sm['test_attack_recall_std']:.4f} "
                  f"{sm['test_attack_flagged_mean']:.2f}+/-{sm['test_attack_flagged_std']:.2f}")
        print("\nMock scores (mean +/- std over seeds; strict > per-seed 99th-pct threshold):")
        for sname in scorer_names:
            print(f"  {sname}:")
            for v in MOCK_VARIANTS:
                ms = scorers_out[sname]["mock"][v]
                n = ms["n_seeds"]
                print(f"    {v:24s} score={ms['scores_mean']:.6f}+/-{ms['scores_std']:.6f} "
                      f"thr={ms['threshold_mean']:.6f} flagged={ms['flagged_count']}/{n}")

    if out_json is not None:
        outp = Path(out_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        if verbose:
            print(f"wrote JSON -> {outp}")

    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="E99: host anomaly scoring variants on E96 checkpoints")
    ap.add_argument("--out-json", default=None, help="Optional path to write JSON results")
    ap.add_argument("--split-seed", type=int, default=0, help="ADFA-LD split seed (default 0)")
    args = ap.parse_args()
    run_experiment(split_seed=args.split_seed, out_json=args.out_json, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
