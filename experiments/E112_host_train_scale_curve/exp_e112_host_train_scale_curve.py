"""E112: benign-training-size learning curve under the exact clean
E104-E105-E106-E107-E108-E109-E110-E111 held-out-family protocol.

A separate, NEW pre-registered diagnostic experiment (this script does NOT
modify any earlier experiment; no production promotion):

Question: On the same ADFA-LD clean split, is the 833-trace benign training set
a material data bottleneck for the current host ranking arms, or is performance
already saturated before/at 833 traces? This directly tests the open data-
quantity question left after E111's same-split local plateau.

Design (fixed before the formal E112 run):
  * Nested benign-only training subsets of sizes n =
    (104, 208, 417, 625, 833) = 12.5%, 25%, 50%, 75%, 100% of the 833 benign
    train traces. The subset order is a single deterministic permutation
    `np.random.default_rng(0).permutation(833)`; each size uses the prefix
    `[:n]`. The same nested subsets are used for every arm (paired across sizes).
  * Syscall-name vocabulary is pinned ONCE from all 833 benign train traces
    (`pin_vocab`: V=150 names + 1 UNK bin = 151 columns) for every subset size,
    so the feature/input dimension is held fixed and only training-example
    count varies. Benign-only; no attack traces or labels in vocabulary,
    training, subset selection, state selection, fusion fitting or thresholds.
  * All 4,372 val_benign traces remain reserved for benign-only state
    selection (first 2,186), benign-ECDF fusion calibration, 99th-percentile
    thresholds and evaluation; all 746 attacks across six families are used for
    evaluation only. No attack labels are used anywhere in fitting/selection.
  * Arm A (E109 log1p-density subspace): full-vocab counts -> log1p ->
    row-sum normalisation, BenignSubspaceAnomalyDetector(n_components=8) fitted
    on the n benign train subset only; deterministic; score all val_benign and
    attacks; threshold = 99th percentile of all 4,372 benign val scores; flag
    uses `>=`.
  * Arm B (E111-recipe fixed-240-epoch LSTM-VAE): same tokenized syscall-name
    model/recipe as E111 (max_len=200, batch 32, Adam lr=1e-3, beta ramp
    `0.5 * min(1.0, (ep + 1) / 15.0)`, deterministic benign-val CE on the first
    2,186 benign val traces for best-state selection with strict `<`, fixed
    MAX_EPOCHS=240 with NO early stopping, deterministic mu evaluation),
    seeds (0,1,2,3) at every subset size. The fixed-240 budget is the E111
    plateau-verified recipe at full size; every seed runs all 240 epochs.
    Threshold = 99th percentile of all 4,372 benign val scores; flag uses `>=`.
  * Arm C (PRIMARY rank-max fusion): per seed and size, benign-ECDF midranks
    fitted on all 4,372 benign val scores per arm; fusion = max(u_log, u_vae);
    threshold = 99th percentile of fused benign val scores; flag uses `>=`.
    Same pre-registered fusion rule as E111; no fusion-rule or threshold sweep.

Pre-registered saturation hypothesis and verdict rule (fixed before run):
  H_sat: doubling the benign training set from n=417 to n=833 produces a
  material macro-AUROC gain of >= 0.01 (1.0 percentage point) in at least one
  of the three primary ranking endpoints (logdensity subspace, same-run
  standalone 240-epoch VAE mean, rank-max fusion mean). The 0.01 threshold is
  fixed a priori as the minimum material sweep-level effect worth calling
  data-limited (it is ~8x E111's fusion seed std and exceeds earlier fusion
  follow-up gains); it is not tuned on E112 results.
  Verdict:
    PASS    = all three primary arms have delta(833 - 417) < 0.01
              (current 833 benign train traces are data-saturated for the
              tested current arms/family on this split);
    PARTIAL = mixed: 1-2 of the three arms have delta >= 0.01
              (arm-specific residual data limitation);
    NEGATIVE = all three arms have delta >= 0.01
              (data-saturation hypothesis rejected across all tested arms;
              833 traces are materially data-limited).
  Secondary/exploratory diagnostics (never decide the verdict):
    all doubling contrasts (104->208, 208->417, 417->833), last-step
    625->833 deltas, log2-size slopes, PR-AUC/calibrated-TPR curves, and an
    8-draw subspace subset-sampling sensitivity (draw seeds 0..7, nested per
    draw; for VAE/fusion one pre-registered primary draw only because training
    all draws is infeasible and not pre-registered).

Reported per size/arm: 4-seed mean +/- population std (ddof=0) for VAE/fusion;
deterministic subspace value (seed-repeat std zero is determinism, not four
stochastic draws); macro AUROC, macro PR-AUC, macro TPR@1% FPR, macro
calibrated TPR, benign val FPR, threshold, per-family AUROC and full per-family
evaluation; per-seed VAE best epochs/CE checks. No checkpoints are written; no
detection/*.pt or earlier artifact is touched.

Usage (from repo root):
    .\\venv\\Scripts\\python.exe experiments\\E112_host_train_scale_curve\\exp_e112_host_train_scale_curve.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from capture.host_feature_extractor import HostFeatureExtractor
from detection.host_features import load_adfa, load_nr_map, pin_vocab, DATA_ROOT
from detection.host_ae import set_seed
from detection.exp_host_lstm_ae import name_seq, pad_seqs, score_seqs, tokens_to_ids
from detection.exp_host_lstm_vae import LSTMVAE
from detection.host_held_out_protocol import (
    BenignSubspaceAnomalyDetector,
    compute_roc_metrics,
)

OUT_JSON = Path(__file__).resolve().parent / "exp_e112_host_train_scale_curve.json"
E104_JSON = REPO / "experiments" / "E104_host_heldout_gate" / "exp_e104_heldout_gate.json"
E105_JSON = REPO / "experiments" / "E105_host_fusion" / "exp_e105_host_fusion.json"
E106_JSON = REPO / "experiments" / "E106_host_lstm_vae_clean_gate" / "exp_e106_host_lstm_vae_clean_gate.json"
E107_JSON = REPO / "experiments" / "E107_host_lstm_vae_epoch_resolution" / "exp_e107_host_lstm_vae_epoch_resolution.json"
E108_JSON = REPO / "experiments" / "E108_host_fusion_rankmax" / "exp_e108_host_fusion_rankmax.json"
E109_JSON = REPO / "experiments" / "E109_host_logdensity_subspace" / "exp_e109_host_logdensity_subspace.json"
E110_JSON = REPO / "experiments" / "E110_host_fusion_logdensity" / "exp_e110_host_fusion_logdensity.json"
E111_JSON = REPO / "experiments" / "E111_host_vae_budget_plateau" / "exp_e111_host_vae_budget_plateau.json"

N_TRAIN = 833
N_VAL_BENIGN = 4372
N_ATTACK = 746
SEEDS = (0, 1, 2, 3)
SIZES = (104, 208, 417, 625, 833)
SUBSET_SEED = 0
SUBSPACE_DRAW_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
MATERIAL_DELTA = 0.01
PRIMARY_N0 = 417
PRIMARY_N1 = 833

PAD_IDX = 0
MAX_LEN = 200
SELECTION_N = 2186
BATCH = 32
LR = 1e-3
BETA_MAX = 0.5
BETA_RAMP_HALF = 15.0
EMBED_DIM = 32
HIDDEN = 64
LATENT = 16
MAX_EPOCHS = 240
N_COMPONENTS = 8
UNIGRAM_TOL = 1e-5
E109_TOL = 1e-6
E104_UNIGRAM_REF = 0.7948576439762051
E111_VAE_REF = 0.819508558

EXPECTED_FAMILIES = {
    "Adduser": 91,
    "Hydra_FTP": 162,
    "Hydra_SSH": 176,
    "Java_Meterpreter": 124,
    "Meterpreter": 75,
    "Web_Shell": 118,
}


def _to_native(obj):
    """Recursively convert numpy scalars/arrays to native Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.str_,)):
        return str(obj)
    return obj


def evaluate_family_metrics(benign_val_scores, family_scores_by_family, threshold):
    """Per-family macro metrics against ALL benign val scores; flag uses >=."""
    benign_val_scores = np.asarray(benign_val_scores, dtype=np.float64)
    thr = float(threshold)
    by_family = {}
    for fam in sorted(family_scores_by_family.keys()):
        fam_scores = np.asarray(family_scores_by_family[fam], dtype=np.float64)
        y = np.concatenate([
            np.zeros(len(benign_val_scores), dtype=int),
            np.ones(len(fam_scores), dtype=int),
        ])
        scores = np.concatenate([benign_val_scores, fam_scores])
        m = compute_roc_metrics(y, scores)
        flagged = int(np.sum(fam_scores >= thr))
        calibrated_tpr = float(np.mean(fam_scores >= thr)) if len(fam_scores) else 0.0
        by_family[fam] = {
            "trace_count": int(len(fam_scores)),
            "auroc": float(m["auroc"]),
            "pr_auc": float(m.get("pr_auc", 0.0)),
            "tpr_at_1pct_fpr": float(m["tpr_at_1pct_fpr"]),
            "calibrated_tpr_at_threshold": calibrated_tpr,
            "flagged_traces": flagged,
        }

    def _mean(field):
        vals = [by_family[f][field] for f in by_family]
        return float(np.mean(vals)) if vals else float("nan")

    benign_val_fpr = float(np.mean(benign_val_scores >= thr))
    return {
        "threshold": thr,
        "threshold_rule": "99th percentile of benign val scores; detected flag = score >= threshold",
        "benign_val_fpr": benign_val_fpr,
        "benign_val_flagged": int(np.sum(benign_val_scores >= thr)),
        "n_benign_val": int(len(benign_val_scores)),
        "macro_auroc": _mean("auroc"),
        "macro_pr_auc": _mean("pr_auc"),
        "macro_tpr_at_1pct_fpr": _mean("tpr_at_1pct_fpr"),
        "macro_calibrated_tpr": _mean("calibrated_tpr_at_threshold"),
        "by_family": by_family,
    }


def _mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(np.std(arr, ddof=0))


def summarize_per_seed(per_seed, families, fields):
    summary = {}
    for f in fields:
        m, s = _mean_std([r[f] for r in per_seed])
        summary[f"{f}_mean"] = m
        summary[f"{f}_std"] = s
    per_family = {}
    for fam in families:
        vals = [r["by_family"][fam]["auroc"] for r in per_seed]
        m, s = _mean_std(vals)
        per_family[fam] = {"auroc_mean": m, "auroc_std": s}
    summary["per_family_mean_auroc"] = {
        fam: float(per_family[fam]["auroc_mean"]) for fam in families
    }
    summary["per_family_auroc"] = per_family
    summary["n_seeds"] = int(len(per_seed))
    return summary


def _delta_block(values):
    m, s = _mean_std(values)
    return {
        "per_seed": [float(v) for v in values],
        "mean": m,
        "std_ddof0": s,
    }


def ecdf_midranks(benign_scores, x):
    """Benign-empirical-CDF midranks: u = (left + right) / (2n) via searchsorted."""
    s = np.sort(np.asarray(benign_scores, dtype=np.float64))
    n = s.size
    x = np.asarray(x, dtype=np.float64)
    left = np.searchsorted(s, x, side="left")
    right = np.searchsorted(s, x, side="right")
    return (left + right) / (2.0 * n)


def log_density_features(seqs, vocab, V):
    """Count per pinned vocab (+UNK bin), log1p, row-normalise."""
    out = np.zeros((len(seqs), V + 1), dtype=np.float64)
    for i, seq in enumerate(seqs):
        if not seq:
            continue
        ids = np.fromiter((vocab.get(n, V) for n in seq), dtype=np.int64, count=len(seq))
        counts = np.bincount(ids, minlength=V + 1).astype(np.float64)
        logged = np.log1p(counts)
        total = float(logged.sum())
        if total > 0.0:
            out[i] = logged / total
    return out.astype(np.float32)


def train_vae_seed(sd, device, vocab_size, Xtr, Ltr, Xvb_sel, Lvb_sel,
                   Xvb, Lvb, Xfam_seq, Lfam_seq, families):
    """One seed: E111-recipe LSTM-VAE for fixed MAX_EPOCHS=240 (no early stopping)."""
    set_seed(sd)
    train_ds = TensorDataset(
        torch.tensor(Xtr, dtype=torch.long),
        torch.tensor(Ltr, dtype=torch.long),
    )
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    model = LSTMVAE(
        vocab_size=int(vocab_size),
        embed_dim=EMBED_DIM, hidden=HIDDEN, latent=LATENT,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_ce = float("inf")
    best_state = None
    best_epoch = 0
    final_loss = float("nan")
    final_beta = float("nan")
    val_ce_by_epoch = []

    for ep in range(int(MAX_EPOCHS)):
        model.train()
        beta = float(BETA_MAX) * min(1.0, (ep + 1) / BETA_RAMP_HALF)
        total_loss = 0.0
        n_batches = 0
        for xb, lb in train_dl:
            xb, lb = xb.to(device), lb.to(device)
            logits, mu, logvar = model(xb, lb)
            _, _, out_v = logits.shape
            rec = nn.functional.cross_entropy(
                logits.reshape(-1, out_v), xb.reshape(-1),
                reduction="mean", ignore_index=PAD_IDX,
            )
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        final_loss = total_loss / max(n_batches, 1)
        final_beta = beta

        sel_scores = score_seqs(model, Xvb_sel, Lvb_sel, device, batch_size=256)
        val_ce = float(np.mean(sel_scores))
        val_ce_by_epoch.append(val_ce)
        if val_ce < best_val_ce:
            best_val_ce = val_ce
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_epoch = ep

    epochs_run = int(MAX_EPOCHS)
    if best_state is None:
        best_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    benign_val_scores = score_seqs(
        model, Xvb, Lvb, device, batch_size=256
    ).astype(np.float64)
    fam_scores = {
        fam: score_seqs(
            model, Xfam_seq[fam], Lfam_seq[fam], device, batch_size=256
        ).astype(np.float64)
        for fam in families
    }

    return {
        "seed": int(sd),
        "best_epoch": int(best_epoch),
        "epochs_run": epochs_run,
        "best_benign_val_ce": float(best_val_ce),
        "final_train_loss": float(final_loss),
        "final_beta": float(final_beta),
        "val_ce_by_epoch": [float(v) for v in val_ce_by_epoch],
        "benign_val_scores": benign_val_scores,
        "fam_scores": fam_scores,
    }


def fit_eval_subspace(feat_train, log_vb, log_fam, families):
    """Deterministic E109-style k=8 subspace fit on feat_train; eval all val/attacks."""
    det = BenignSubspaceAnomalyDetector(n_components=N_COMPONENTS)
    det.fit(feat_train)
    ben = det.score(log_vb).astype(np.float64)
    fam = {f: det.score(log_fam[f]).astype(np.float64) for f in families}
    thr = float(np.percentile(ben, 99.0))
    ev = evaluate_family_metrics(ben, fam, thr)
    return ben, fam, ev


def curve_delta(curve, arm, n0, n1):
    """Delta macro AUROC from n0 to n1 for one arm; deterministic or 4-seed mean."""
    a = curve[str(n0)]
    b = curve[str(n1)]
    if arm == "logdensity_subspace":
        delta = float(b["arm_logdensity_subspace"]["macro_auroc"] -
                      a["arm_logdensity_subspace"]["macro_auroc"])
        return {
            "delta": delta,
            "per_seed": None,
            "mean": delta,
            "std_ddof0": 0.0,
            "material_gain": bool(delta >= MATERIAL_DELTA),
        }
    key = "standalone_vae" if arm == "standalone_vae" else "fusion_primary_rank_max"
    pa = [float(r["macro_auroc"]) for r in a[key]["per_seed"]]
    pb = [float(r["macro_auroc"]) for r in b[key]["per_seed"]]
    ds = [bb - aa for aa, bb in zip(pa, pb)]
    m, s = _mean_std(ds)
    return {
        "delta": m,
        "per_seed": [float(v) for v in ds],
        "mean": m,
        "std_ddof0": s,
        "material_gain": bool(m >= MATERIAL_DELTA),
    }


def fit_log2_slope(curve, arm):
    sizes = np.asarray(SIZES, dtype=np.float64)
    if arm == "logdensity_subspace":
        ys = np.asarray([
            curve[str(n)]["arm_logdensity_subspace"]["macro_auroc"] for n in SIZES
        ], dtype=np.float64)
    else:
        key = "standalone_vae" if arm == "standalone_vae" else "fusion_primary_rank_max"
        ys = np.asarray([
            curve[str(n)][key]["summary"]["macro_auroc_mean"] for n in SIZES
        ], dtype=np.float64)
    x = np.log2(sizes)
    coef = np.polyfit(x, ys, 1)
    pred = np.polyval(coef, x)
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "slope_macro_auroc_per_doubling": float(coef[0]),
        "intercept": float(coef[1]),
        "r2": float(r2),
        "points": {str(int(n)): float(y) for n, y in zip(SIZES, ys)},
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}")

    # ------------------------------------------------------------------
    # 0. Read-only references: E104-E111
    # ------------------------------------------------------------------
    e104 = json.loads(E104_JSON.read_text(encoding="utf-8"))
    e104_unigram = float(e104["gate"]["unigram_baseline_macro_auroc"])
    e104_gate = bool(e104["gate"]["gate_passed"])

    e105 = json.loads(E105_JSON.read_text(encoding="utf-8"))
    e105_rank_avg = float(
        e105["fusion_rank_average_primary"]["summary"]["macro_auroc_mean"]
    )
    e105_gate = bool(e105["gate"]["gate_passed"])

    e106 = json.loads(E106_JSON.read_text(encoding="utf-8"))
    e106_gate = bool(e106["gate"]["gate_passed"])

    e107 = json.loads(E107_JSON.read_text(encoding="utf-8"))
    e107_vae = float(e107["gate"]["primary_macro_auroc_mean"])
    e107_gate = bool(e107["gate"]["gate_passed"])

    e108 = json.loads(E108_JSON.read_text(encoding="utf-8"))
    e108_fusion = float(e108["gate"]["fusion_primary_macro_auroc_mean"])
    e108_vae = float(e108["gate"]["standalone_vae_macro_auroc_mean"])
    e108_gate = bool(e108["gate"]["gate_passed"])

    e109 = json.loads(E109_JSON.read_text(encoding="utf-8"))
    e109_logdensity = float(
        e109["primary_logdensity_subspace"]["summary"]["macro_auroc_mean"]
    )
    e109_gate = bool(e109["gate"]["gate_passed"])

    e110 = json.loads(E110_JSON.read_text(encoding="utf-8"))
    e110_fusion = float(e110["gate"]["fusion_primary_macro_auroc_mean"])
    e110_vae = float(e110["gate"]["same_run_standalone_vae_macro_auroc_mean"])
    e110_gate = bool(e110["gate"]["gate_passed"])

    e111 = json.loads(E111_JSON.read_text(encoding="utf-8"))
    e111_fusion = float(e111["gate"]["fusion_primary_macro_auroc_mean"])
    e111_vae = float(e111["gate"]["same_run_standalone_vae_macro_auroc_mean"])
    e111_gate = bool(e111["gate"]["gate_passed"])

    print(
        f"  refs: E104 unigram={e104_unigram:.10f} gate={e104_gate}; "
        f"E105 rank-avg={e105_rank_avg:.6f} gate={e105_gate}; "
        f"E106 gate={e106_gate}; E107 VAE={e107_vae:.6f} gate={e107_gate}"
    )
    print(
        f"  refs: E108 fusion={e108_fusion:.10f} VAE={e108_vae:.6f} gate={e108_gate}; "
        f"E109 logdensity={e109_logdensity:.10f} gate={e109_gate}"
    )
    print(
        f"  refs: E110 fusion={e110_fusion:.10f} VAE={e110_vae:.6f} gate={e110_gate}; "
        f"E111 fusion={e111_fusion:.10f} VAE={e111_vae:.6f} gate={e111_gate}"
    )

    # ------------------------------------------------------------------
    # 1. Load traces (exact E104-E111 counts)
    # ------------------------------------------------------------------
    print("\n[1/7] Loading ADFA-LD traces...")
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    train_traces = [t for t in traces if t["split"] == "train"]
    val_b_traces = [t for t in traces if t["split"] == "val_benign"]
    attack_traces = [t for t in traces if t["split"] == "attack"]
    families = sorted(set(t["family"] for t in attack_traces if t["family"] is not None))
    assert len(train_traces) == N_TRAIN, f"expected {N_TRAIN} train, got {len(train_traces)}"
    assert len(val_b_traces) == N_VAL_BENIGN, (
        f"expected {N_VAL_BENIGN} val_benign, got {len(val_b_traces)}"
    )
    assert len(attack_traces) == N_ATTACK, f"expected {N_ATTACK} attack, got {len(attack_traces)}"
    fam_traces = {fam: [t for t in attack_traces if t["family"] == fam] for fam in families}
    counts = {
        "n_train": int(len(train_traces)),
        "n_val_benign": int(len(val_b_traces)),
        "n_attack": int(len(attack_traces)),
        "families": {fam: int(len(fam_traces[fam])) for fam in families},
    }
    assert counts["families"] == EXPECTED_FAMILIES, (
        f"family counts {counts['families']} != pre-registered {EXPECTED_FAMILIES}"
    )
    print(f"  counts: {counts}")

    train_seqs_names = [name_seq(t, nr) for t in train_traces]
    val_seqs_names = [name_seq(t, nr) for t in val_b_traces]
    fam_seqs_names = {fam: [name_seq(t, nr) for t in fam_traces[fam]] for fam in families}

    # ------------------------------------------------------------------
    # 2. Reference fresh unigram baseline (verification)
    # ------------------------------------------------------------------
    print("\n[2/7] Reference fresh unigram baseline (verification)...")
    extractor = HostFeatureExtractor()
    extractor.fit_vocab(train_seqs_names)
    X_train_full = np.stack([
        extractor.extract_from_trace_numbers(t["seq"], nr) for t in train_traces
    ]).astype(np.float32)
    X_val_full = np.stack([
        extractor.extract_from_trace_numbers(t["seq"], nr) for t in val_b_traces
    ]).astype(np.float32)
    X_fam_full = {
        fam: np.stack([
            extractor.extract_from_trace_numbers(t["seq"], nr) for t in fam_traces[fam]
        ]).astype(np.float32)
        for fam in families
    }
    det_uni = BenignSubspaceAnomalyDetector(n_components=N_COMPONENTS)
    det_uni.fit(X_train_full[:, 0:50])
    uni_ben = det_uni.score(X_val_full[:, 0:50]).astype(np.float64)
    uni_fam = {
        fam: det_uni.score(X_fam_full[fam][:, 0:50]).astype(np.float64)
        for fam in families
    }
    uni_thr = float(np.percentile(uni_ben, 99.0))
    uni_ev = evaluate_family_metrics(uni_ben, uni_fam, uni_thr)
    fresh_unigram_macro = float(uni_ev["macro_auroc"])
    unigram_abs_diff = abs(fresh_unigram_macro - e104_unigram)
    unigram_matched = bool(unigram_abs_diff <= UNIGRAM_TOL)
    print(
        f"  fresh unigram macro AUROC={fresh_unigram_macro:.10f} "
        f"(E104 {e104_unigram:.10f}, |diff|={unigram_abs_diff:.2e}, "
        f"matched={unigram_matched})"
    )

    # ------------------------------------------------------------------
    # 3. Pinned features/tokens, subset orders, multi-draw subspaces
    # ------------------------------------------------------------------
    print("\n[3/7] Building pinned full-benign-train features/tokens and subset orders...")
    pin = pin_vocab(train_seqs_names)
    vocab = dict(pin["vocab"])
    V = int(pin["V"])
    unk_idx = int(pin["unk_idx"])
    assert V == 150 and unk_idx == 50, f"expected V=150 unk_idx=50, got V={V} unk_idx={unk_idx}"

    log_tr_full = log_density_features(train_seqs_names, vocab, V)
    log_vb = log_density_features(val_seqs_names, vocab, V)
    log_fam_X = {fam: log_density_features(fam_seqs_names[fam], vocab, V) for fam in families}

    vocab_size = V + 1
    assert vocab_size == 151

    def to_ids(trace):
        return tokens_to_ids(name_seq(trace, nr), vocab, unk_idx)

    train_ids = [to_ids(t) for t in train_traces]
    max_train_id = max(int(a.max()) for a in train_ids if a.size)
    assert max_train_id == V, f"max token id {max_train_id} != V {V}"
    val_ids = [to_ids(t) for t in val_b_traces]
    fam_ids = {fam: [to_ids(t) for t in fam_traces[fam]] for fam in families}
    Xtr_full, Ltr_full = pad_seqs(train_ids, MAX_LEN)
    Xvb, Lvb = pad_seqs(val_ids, MAX_LEN)
    Xfam_seq = {}
    Lfam_seq = {}
    for fam in families:
        Xf, Lf = pad_seqs(fam_ids[fam], MAX_LEN)
        Xfam_seq[fam] = Xf
        Lfam_seq[fam] = Lf
    sel_n = min(SELECTION_N, len(Xvb))
    Xvb_sel = Xvb[:sel_n]
    Lvb_sel = Lvb[:sel_n]
    print(
        f"  vocab: V={V} vocab_size={vocab_size} unk_idx={unk_idx}; "
        f"log_tr_full={log_tr_full.shape}; Xtr_full={Xtr_full.shape}; "
        f"val={Xvb.shape}; selection_n={sel_n}"
    )

    order = np.random.default_rng(SUBSET_SEED).permutation(N_TRAIN)
    assert order.shape == (N_TRAIN,)
    draw_orders = {
        int(d): np.random.default_rng(int(d)).permutation(N_TRAIN)
        for d in SUBSPACE_DRAW_SEEDS
    }
    print(
        f"  primary subset order: np.random.default_rng({SUBSET_SEED}).permutation({N_TRAIN}) "
        f"prefix sizes={list(SIZES)}"
    )

    # Secondary/exploratory subspace subset-sampling sensitivity (8 draws)
    print("\n[4/7] Secondary subspace multi-draw sensitivity (8 draw seeds; non-deciding)...")
    subspace_multidraw = {}
    for n in SIZES:
        vals = []
        for d in SUBSPACE_DRAW_SEEDS:
            idx_d = draw_orders[int(d)][:n]
            _, _, ev_d = fit_eval_subspace(
                log_tr_full[idx_d], log_vb, log_fam_X, families
            )
            vals.append(float(ev_d["macro_auroc"]))
        m, s = _mean_std(vals)
        subspace_multidraw[str(n)] = {
            "n": int(n),
            "fraction": float(n / N_TRAIN),
            "draw_seeds": list(SUBSPACE_DRAW_SEEDS),
            "macro_auroc_by_draw": [float(v) for v in vals],
            "macro_auroc_mean": m,
            "macro_auroc_std_ddof0": s,
            "macro_auroc_min": float(min(vals)),
            "macro_auroc_max": float(max(vals)),
            "note": (
                "Secondary exploratory subset-sampling sensitivity for the "
                "deterministic subspace only; draw seed 0 equals the primary "
                "nested subset order. Does not decide the verdict."
            ),
        }
        print(
            f"  subspace draw n={n:3d}: mean={m:.6f} std={s:.6f} "
            f"min={min(vals):.6f} max={max(vals):.6f}"
        )

    # ------------------------------------------------------------------
    # 4. Main size curve: Arm A subspace + Arm B 240-epoch VAE + Arm C fusion
    # ------------------------------------------------------------------
    print(
        f"\n[5/7] Training size curve: sizes={list(SIZES)}, "
        f"VAE fixed MAX_EPOCHS={MAX_EPOCHS} x {len(SEEDS)} seeds per size..."
    )
    vae_fields = [
        "best_epoch", "epochs_run", "best_benign_val_ce", "final_train_loss",
        "final_beta", "threshold", "benign_val_fpr", "macro_auroc",
        "macro_pr_auc", "macro_tpr_at_1pct_fpr", "macro_calibrated_tpr",
    ]
    core_fields = [
        "threshold", "benign_val_fpr", "macro_auroc", "macro_pr_auc",
        "macro_tpr_at_1pct_fpr", "macro_calibrated_tpr",
    ]

    curve = {}
    ce_check_epochs = [
        ep for ep in (0, 29, 59, 89, 119, 149, 179, 209, MAX_EPOCHS - 1)
        if ep < int(MAX_EPOCHS)
    ]
    for n in SIZES:
        idx = order[:n]
        sz = str(n)
        print(f"\n--- size n={n} ({100.0 * n / N_TRAIN:.1f}% of {N_TRAIN}) ---")
        assert len(np.unique(idx)) == n

        # Arm A: deterministic E109 log1p-density subspace
        log_ben, log_fam_scores, log_ev = fit_eval_subspace(
            log_tr_full[idx], log_vb, log_fam_X, families
        )
        log_macro = float(log_ev["macro_auroc"])
        log_check = {"matched": None, "abs_diff": None}
        if n == N_TRAIN:
            diff = abs(log_macro - e109_logdensity)
            matched = bool(diff <= E109_TOL)
            log_check = {
                "matched": matched,
                "abs_diff": float(diff),
                "e109_reference_macro_auroc": e109_logdensity,
                "tolerance": E109_TOL,
            }
            print(
                f"  [SUBSPACE] full-size match to E109: {log_macro:.10f} vs "
                f"{e109_logdensity:.10f}, |diff|={diff:.2e}, matched={matched}"
            )
        print(
            f"  [SUBSPACE] macro_auc={log_macro:.6f} pr={log_ev['macro_pr_auc']:.6f} "
            f"cal_tpr={log_ev['macro_calibrated_tpr']:.4f} "
            f"fpr={log_ev['benign_val_fpr']:.4f}"
        )

        # Arm B: fixed-240-epoch LSTM-VAE, 4 seeds
        vae_per_seed = []
        vae_scores_by_seed = {}
        for seed in SEEDS:
            sd = int(seed)
            vae_out = train_vae_seed(
                sd, device, vocab_size,
                Xtr_full[idx], Ltr_full[idx],
                Xvb_sel, Lvb_sel, Xvb, Lvb,
                Xfam_seq, Lfam_seq, families,
            )
            vae_ben = vae_out["benign_val_scores"]
            vae_fam = vae_out["fam_scores"]
            vae_scores_by_seed[sd] = (vae_ben, vae_fam)
            vae_threshold = float(np.percentile(vae_ben, 99.0))
            vae_ev = evaluate_family_metrics(vae_ben, vae_fam, vae_threshold)
            edge = bool(vae_out["best_epoch"] == MAX_EPOCHS - 1)
            ce_curve = np.asarray(vae_out["val_ce_by_epoch"], dtype=np.float64)
            assert ce_curve.size == MAX_EPOCHS, (
                f"expected {MAX_EPOCHS} CE entries, got {ce_curve.size}"
            )
            ce_checks = {
                str(ep): float(ce_curve[ep]) for ep in ce_check_epochs
            }
            vae_rec = {
                "seed": sd,
                "best_epoch": int(vae_out["best_epoch"]),
                "epochs_run": int(vae_out["epochs_run"]),
                "budget_completed": bool(vae_out["epochs_run"] == MAX_EPOCHS),
                "best_epoch_at_grid_edge": edge,
                "best_benign_val_ce": float(vae_out["best_benign_val_ce"]),
                "ce_checks_by_epoch": ce_checks,
                "final_train_loss": float(vae_out["final_train_loss"]),
                "final_beta": float(vae_out["final_beta"]),
                "threshold": float(vae_ev["threshold"]),
                "benign_val_fpr": float(vae_ev["benign_val_fpr"]),
                "benign_val_flagged": int(vae_ev["benign_val_flagged"]),
                "macro_auroc": float(vae_ev["macro_auroc"]),
                "macro_pr_auc": float(vae_ev["macro_pr_auc"]),
                "macro_tpr_at_1pct_fpr": float(vae_ev["macro_tpr_at_1pct_fpr"]),
                "macro_calibrated_tpr": float(vae_ev["macro_calibrated_tpr"]),
                "by_family": vae_ev["by_family"],
            }
            vae_per_seed.append(vae_rec)
            print(
                f"    [VAE] seed={sd} best_ep={vae_rec['best_epoch']} "
                f"run={vae_rec['epochs_run']}/{MAX_EPOCHS} edge={edge} "
                f"val_ce={vae_rec['best_benign_val_ce']:.4f} "
                f"macro_auc={vae_rec['macro_auroc']:.4f} "
                f"pr={vae_rec['macro_pr_auc']:.4f} "
                f"cal_tpr={vae_rec['macro_calibrated_tpr']:.4f}"
            )
        vae_summary = summarize_per_seed(vae_per_seed, families, vae_fields)
        print(
            f"  [VAE-mean] macro_auc={vae_summary['macro_auroc_mean']:.6f} "
            f"+/- {vae_summary['macro_auroc_std']:.6f} "
            f"pr={vae_summary['macro_pr_auc_mean']:.6f} "
            f"cal_tpr={vae_summary['macro_calibrated_tpr_mean']:.6f}"
        )

        # Arm C: benign-ECDF rank-max fusion per seed
        fusion_per_seed = []
        for seed in SEEDS:
            sd = int(seed)
            vae_ben, vae_fam = vae_scores_by_seed[sd]
            u_log_ben = ecdf_midranks(log_ben, log_ben)
            u_log_fam = {fam: ecdf_midranks(log_ben, log_fam_scores[fam]) for fam in families}
            u_vae_ben = ecdf_midranks(vae_ben, vae_ben)
            u_vae_fam = {fam: ecdf_midranks(vae_ben, vae_fam[fam]) for fam in families}
            p_ben = np.maximum(u_log_ben, u_vae_ben)
            p_fam = {
                fam: np.maximum(u_log_fam[fam], u_vae_fam[fam]) for fam in families
            }
            p_thr = float(np.percentile(p_ben, 99.0))
            p_ev = evaluate_family_metrics(p_ben, p_fam, p_thr)
            p_rec = {
                "seed": sd,
                "threshold": float(p_ev["threshold"]),
                "benign_val_fpr": float(p_ev["benign_val_fpr"]),
                "benign_val_flagged": int(p_ev["benign_val_flagged"]),
                "macro_auroc": float(p_ev["macro_auroc"]),
                "macro_pr_auc": float(p_ev["macro_pr_auc"]),
                "macro_tpr_at_1pct_fpr": float(p_ev["macro_tpr_at_1pct_fpr"]),
                "macro_calibrated_tpr": float(p_ev["macro_calibrated_tpr"]),
                "by_family": p_ev["by_family"],
            }
            fusion_per_seed.append(p_rec)
            print(
                f"    [FUSION] seed={sd} macro_auc={p_rec['macro_auroc']:.4f} "
                f"pr={p_rec['macro_pr_auc']:.4f} "
                f"cal_tpr={p_rec['macro_calibrated_tpr']:.4f}"
            )
        fusion_summary = summarize_per_seed(fusion_per_seed, families, core_fields)
        print(
            f"  [FUSION-mean] macro_auc={fusion_summary['macro_auroc_mean']:.6f} "
            f"+/- {fusion_summary['macro_auroc_std']:.6f} "
            f"pr={fusion_summary['macro_pr_auc_mean']:.6f} "
            f"cal_tpr={fusion_summary['macro_calibrated_tpr_mean']:.6f}"
        )

        curve[sz] = {
            "n": int(n),
            "fraction_of_train": float(n / N_TRAIN),
            "subset_rule": "nested prefix of np.random.default_rng(0).permutation(833)",
            "arm_logdensity_subspace": {
                "description": (
                    "E109-recipe deterministic log1p-density subspace fitted on "
                    f"the n={n} benign train subset only; full benign-val threshold."
                ),
                "fit_trace_count": int(n),
                "deterministic": True,
                "n_components": int(N_COMPONENTS),
                **log_ev,
                "reproducibility": log_check,
            },
            "standalone_vae": {
                "description": (
                    f"E111-recipe LSTM-VAE fitted on the n={n} benign train "
                    f"subset with fixed MAX_EPOCHS={MAX_EPOCHS} (no early "
                    "stopping), seeds 0-3; deterministic benign-val CE state "
                    "selection on first 2186 benign val traces; mu evaluation."
                ),
                "fit_trace_count": int(n),
                "per_seed": vae_per_seed,
                "summary": vae_summary,
            },
            "fusion_primary_rank_max": {
                "description": (
                    "Primary rank-max benign-ECDF fusion max(u_log, u_vae) of "
                    "the same-size subspace and same-size same-seed VAE; "
                    "threshold = 99th percentile of fused benign val scores; "
                    "flag uses >=; no attack labels in fusion fitting."
                ),
                "fit_trace_count": int(n),
                "per_seed": fusion_per_seed,
                "summary": fusion_summary,
            },
        }

    # ------------------------------------------------------------------
    # 5. Summaries/contrasts and pre-registered verdict
    # ------------------------------------------------------------------
    print("\n[6/7] Building learning-curve contrasts and pre-registered verdict...")
    arms = ("logdensity_subspace", "standalone_vae", "fusion_primary_rank_max")
    primary_contrast_arms = {
        arm: curve_delta(curve, arm, PRIMARY_N0, PRIMARY_N1) for arm in arms
    }
    deltas_by_arm = {
        arm: {str(n): primary_contrast_arms[arm]["material_gain"]}
        for arm in arms
    }
    data_limited_arms = [
        arm for arm in arms if primary_contrast_arms[arm]["material_gain"]
    ]
    saturated_arms = [
        arm for arm in arms if not primary_contrast_arms[arm]["material_gain"]
    ]
    all_saturated = bool(len(data_limited_arms) == 0)
    all_data_limited = bool(len(data_limited_arms) == len(arms))
    mixed = bool(not all_saturated and not all_data_limited)
    if all_saturated:
        verdict = "PASS"
    elif all_data_limited:
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    gate_passed = bool(all_saturated)

    doubling_pairs = ((104, 208), (208, 417), (417, 833))
    doubling_contrasts = []
    for n0, n1 in doubling_pairs:
        item = {"n0": int(n0), "n1": int(n1), "factor": float(n1 / n0), "arms": {}}
        for arm in arms:
            item["arms"][arm] = curve_delta(curve, arm, n0, n1)
        doubling_contrasts.append(item)

    last_step_contrast = {
        "n0": 625,
        "n1": 833,
        "factor": float(833 / 625),
        "arms": {arm: curve_delta(curve, arm, 625, 833) for arm in arms},
    }
    log2_slopes = {arm: fit_log2_slope(curve, arm) for arm in arms}

    summary_table = []
    for n in SIZES:
        c = curve[str(n)]
        summary_table.append({
            "n": int(n),
            "fraction_of_train": float(n / N_TRAIN),
            "logdensity_macro_auroc": float(c["arm_logdensity_subspace"]["macro_auroc"]),
            "logdensity_pr_auc": float(c["arm_logdensity_subspace"]["macro_pr_auc"]),
            "logdensity_calibrated_tpr": float(
                c["arm_logdensity_subspace"]["macro_calibrated_tpr"]
            ),
            "vae_macro_auroc_mean": float(c["standalone_vae"]["summary"]["macro_auroc_mean"]),
            "vae_macro_auroc_std": float(c["standalone_vae"]["summary"]["macro_auroc_std"]),
            "vae_pr_auc_mean": float(c["standalone_vae"]["summary"]["macro_pr_auc_mean"]),
            "vae_calibrated_tpr_mean": float(
                c["standalone_vae"]["summary"]["macro_calibrated_tpr_mean"]
            ),
            "vae_best_epochs": [
                int(r["best_epoch"]) for r in c["standalone_vae"]["per_seed"]
            ],
            "fusion_macro_auroc_mean": float(
                c["fusion_primary_rank_max"]["summary"]["macro_auroc_mean"]
            ),
            "fusion_macro_auroc_std": float(
                c["fusion_primary_rank_max"]["summary"]["macro_auroc_std"]
            ),
            "fusion_pr_auc_mean": float(
                c["fusion_primary_rank_max"]["summary"]["macro_pr_auc_mean"]
            ),
            "fusion_calibrated_tpr_mean": float(
                c["fusion_primary_rank_max"]["summary"]["macro_calibrated_tpr_mean"]
            ),
        })

    # Secondary subspace multi-draw delta 417 -> 833
    md_vals_417 = subspace_multidraw["417"]["macro_auroc_by_draw"]
    md_vals_833 = subspace_multidraw["833"]["macro_auroc_by_draw"]
    md_deltas = [b - a for a, b in zip(md_vals_417, md_vals_833)]
    mdm, mds = _mean_std(md_deltas)
    subspace_multidraw["delta_417_to_833_per_draw"] = [float(v) for v in md_deltas]
    subspace_multidraw["delta_417_to_833_mean"] = mdm
    subspace_multidraw["delta_417_to_833_std_ddof0"] = mds

    def _fmt_arm(arm):
        d = primary_contrast_arms[arm]
        if d["per_seed"] is None:
            return f"{d['delta']:+.6f}"
        return f"{d['mean']:+.6f} +/- {d['std_ddof0']:.6f}"

    print(
        f"  PRIMARY contrast n={PRIMARY_N0}->{PRIMARY_N1} (material threshold "
        f"{MATERIAL_DELTA:.2f}):"
    )
    for arm in arms:
        print(
            f"    {arm}: delta={_fmt_arm(arm)} "
            f"material_gain={primary_contrast_arms[arm]['material_gain']}"
        )
    print(
        f"  data_limited_arms={data_limited_arms}; saturated_arms={saturated_arms}; "
        f"verdict={verdict}; gate_passed={gate_passed}"
    )

    # ------------------------------------------------------------------
    # 6. Assemble JSON
    # ------------------------------------------------------------------
    print("\n[7/7] Writing JSON...")
    wall_time = float(time.time() - t0)
    result = {
        "experiment": "E112_host_train_scale_curve",
        "title": (
            "E112 - benign-training-size learning curve for the clean-protocol "
            "log1p-density subspace, 240-epoch LSTM-VAE and rank-max fusion."
        ),
        "date": "2026-12-18",
        "description": (
            "Pre-registered clean-protocol benign-training-size learning curve "
            "(n=104,208,417,625,833 nested benign-only subsets; vocab pinned "
            "from full 833 benign train; fixed-240-epoch E111-recipe VAE; "
            "E109 subspace; primary rank-max fusion) to test whether 833 "
            "benign train traces are materially data-limited. Separate "
            "experiment; E104-E111 untouched; no promotion."
        ),
        "dataset": "ADFA-LD",
        "protocol": {
            "name": "E104/E105/E106/E107/E108/E109/E110/E111 held-out-family protocol",
            "train_pool": "833 benign train traces only (no attack traces)",
            "val_benign": (
                "all 4372 val_benign traces for benign-only state selection "
                "(first 2186), benign-ECDF fusion calibration, 99th-percentile "
                "thresholds and evaluation"
            ),
            "attacks": (
                "all 746 attacks across six families: Adduser 91, Hydra_FTP 162, "
                "Hydra_SSH 176, Java_Meterpreter 124, Meterpreter 75, Web_Shell 118"
            ),
            "attack_labels": (
                "never used for training, subset selection, state selection, "
                "fusion fitting or thresholds"
            ),
            "subset_sizes": list(SIZES),
            "subset_fractions": [float(n / N_TRAIN) for n in SIZES],
            "subset_rule": (
                "Nested prefixes of np.random.default_rng(0).permutation(833); "
                "the same nested subsets are used for all arms and all seeds. "
                "One primary draw only for VAE/fusion because of training cost; "
                "subspace has a secondary 8-draw sensitivity."
            ),
            "subset_permutation_seed": int(SUBSET_SEED),
            "vocab_rule": (
                "pin_vocab on full 833 benign train traces once; V=150 + UNK=151 "
                "columns held fixed across all subset sizes so only example "
                "count varies; benign-only."
            ),
            "evaluation": (
                "per-family macro AUROC = unweighted mean over six families of "
                "AUROC vs all 4372 benign val scores (compute_roc_metrics); "
                "threshold = 99th percentile of relevant benign val scores per "
                "arm/fusion; detection flag uses >=; summary std ddof=0."
            ),
            "fusion_calibration": (
                "per-arm benign-empirical-CDF midranks fitted on all 4372 benign "
                "val scores; PRIMARY rank-max max(u_log, u_vae); threshold = 99th "
                "percentile of fused benign val scores; flag uses >=."
            ),
            "seeds": list(SEEDS),
            "summary_std_ddof": 0,
            "prior_experiments": "E104-E111 remain untouched; no promotion",
        },
        "device": str(device),
        "torch_version": str(torch.__version__),
        "summary_std_ddof": 0,
        "wall_time_sec": wall_time,
        "counts": counts,
        "refs": {
            "e104_json": "experiments/E104_host_heldout_gate/exp_e104_heldout_gate.json",
            "e104_unigram_baseline_macro_auroc": e104_unigram,
            "e104_gate_passed": e104_gate,
            "e105_json": "experiments/E105_host_fusion/exp_e105_host_fusion.json",
            "e105_rank_average_fusion_macro_auroc_mean": e105_rank_avg,
            "e105_gate_passed": e105_gate,
            "e106_json": "experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.json",
            "e106_gate_passed": e106_gate,
            "e107_json": "experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.json",
            "e107_vae_macro_auroc_mean": e107_vae,
            "e107_gate_passed": e107_gate,
            "e108_json": "experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.json",
            "e108_rank_max_fusion_macro_auroc_mean": e108_fusion,
            "e108_standalone_vae_macro_auroc_mean": e108_vae,
            "e108_gate_passed": e108_gate,
            "e109_json": "experiments/E109_host_logdensity_subspace/exp_e109_host_logdensity_subspace.json",
            "e109_logdensity_macro_auroc_mean": e109_logdensity,
            "e109_gate_passed": e109_gate,
            "e110_json": "experiments/E110_host_fusion_logdensity/exp_e110_host_fusion_logdensity.json",
            "e110_rank_max_fusion_macro_auroc_mean": e110_fusion,
            "e110_standalone_vae_macro_auroc_mean": e110_vae,
            "e110_gate_passed": e110_gate,
            "e111_json": "experiments/E111_host_vae_budget_plateau/exp_e111_host_vae_budget_plateau.json",
            "e111_rank_max_fusion_macro_auroc_mean": e111_fusion,
            "e111_standalone_vae_macro_auroc_mean": e111_vae,
            "e111_gate_passed": e111_gate,
            "note": (
                "All references are read-only; E112 does not modify any earlier "
                "experiment and does not promote anything. E104/E106/E107 remain "
                "gate_passed=false; E105/E108/E109/E110/E111 remain their own "
                "prior results."
            ),
        },
        "hyperparameters": {
            "subset_sizes": list(SIZES),
            "subset_permutation_seed": int(SUBSET_SEED),
            "subset_rule": "nested prefix order[:n] of np.random.default_rng(0).permutation(833)",
            "subset_draws_primary": 1,
            "subset_draws_subspace_secondary": list(SUBSPACE_DRAW_SEEDS),
            "material_delta_threshold": float(MATERIAL_DELTA),
            "primary_contrast": "n=417 -> n=833 (2x benign training traces)",
            "arm1_feature_family": "E109 full-benign-train-vocabulary log1p density",
            "arm1_vocab": "pin_vocab on full benign train syscall names (V=150; +1 UNK -> 151 cols)",
            "arm1_transform": "counts -> log1p -> row-sum normalisation",
            "arm1_detector": "BenignSubspaceAnomalyDetector(n_components=8, metric='mse')",
            "arm1_fit": "subset only (n benign train traces); deterministic",
            "tokens": "syscall names",
            "vocab_source": "pin_vocab on full 833 benign train (pinned across all sizes)",
            "vocab_size": int(vocab_size),
            "V": int(V),
            "unk_idx": int(unk_idx),
            "max_len": MAX_LEN,
            "batch": BATCH,
            "lr": LR,
            "optimizer": "Adam",
            "beta_max": BETA_MAX,
            "beta_ramp": (
                "beta = 0.5 * min(1.0, (ep + 1) / 15.0) FIXED for every epoch "
                "(E106/E107/E108/E110/E111 schedule)"
            ),
            "embed_dim": EMBED_DIM,
            "hidden": HIDDEN,
            "latent": LATENT,
            "model": "LSTMVAE imported from detection.exp_host_lstm_vae",
            "seeds": list(SEEDS),
            "max_epochs": MAX_EPOCHS,
            "early_stopping": False,
            "training_budget": (
                f"fixed MAX_EPOCHS={MAX_EPOCHS}; every seed runs all epochs; "
                "NO early stopping; best state (strict '<' mean benign-val CE on "
                "first 2186 benign val traces) restored before final scoring. "
                "Same epoch budget at every subset size; E111 verified plateau "
                "at 240 epochs for full-size reference, but E112 is a data-size "
                "diagnostic, not a new convergence claim."
            ),
            "selection_benign_val_n": SELECTION_N,
            "eval": "deterministic mu decode (recon_error via score_seqs)",
            "fusion": {
                "primary": (
                    "rank-max: max(u_log, u_vae) elementwise on benign-ECDF "
                    "midranks; threshold = 99th percentile of fused benign val "
                    "scores; flag uses >="
                ),
                "ecdf_fit": "all 4372 benign val scores per arm, per seed",
                "secondary_fusions": "not evaluated in E112; no fusion-rule sweep",
            },
        },
        "subsets": {
            "permutation_seed": int(SUBSET_SEED),
            "permutation_method": "np.random.default_rng(0).permutation(833)",
            "permutation_indices": [int(i) for i in order],
            "sizes": [
                {
                    "n": int(n),
                    "fraction_of_train": float(n / N_TRAIN),
                    "prefix_indices": [int(i) for i in order[:n]],
                }
                for n in SIZES
            ],
            "vocab": {
                "V": int(V),
                "unk_idx": int(unk_idx),
                "vocab_size": int(vocab_size),
                "source": "pin_vocab on full 833 benign train traces; held fixed",
            },
        },
        "reproducibility": {
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "e104_unigram_macro_auroc": e104_unigram,
            "unigram_abs_diff": float(unigram_abs_diff),
            "unigram_tolerance": float(UNIGRAM_TOL),
            "unigram_matched": bool(unigram_matched),
            "full_size_subspace_macro_auroc": float(
                curve["833"]["arm_logdensity_subspace"]["macro_auroc"]
            ),
            "e109_logdensity_macro_auroc": e109_logdensity,
            "full_size_subspace_abs_diff": float(
                abs(curve["833"]["arm_logdensity_subspace"]["macro_auroc"] - e109_logdensity)
            ),
            "full_size_subspace_tolerance": float(E109_TOL),
            "full_size_subspace_matched": bool(
                abs(curve["833"]["arm_logdensity_subspace"]["macro_auroc"] - e109_logdensity)
                <= E109_TOL
            ),
            "full_size_vae_macro_auroc": float(
                curve["833"]["standalone_vae"]["summary"]["macro_auroc_mean"]
            ),
            "e111_full_size_vae_reference": float(e111_vae),
            "full_size_vae_delta_vs_e111_reference": float(
                curve["833"]["standalone_vae"]["summary"]["macro_auroc_mean"] - e111_vae
            ),
            "determinism_note": (
                "CUDA LSTM-VAE training is not bit-reproducible run to run even "
                "with the fixed seed recipe (see E105/E108/E110/E111), so "
                "full-size VAE/fusion values may differ slightly from E111; the "
                "subspace arm is deterministic and the full-size E109 check is "
                "recorded with tolerance 1e-6."
            ),
        },
        "curve_by_size": curve,
        "summary_table": summary_table,
        "learning_curve_contrasts": {
            "primary_contrast_417_to_833": {
                "n0": int(PRIMARY_N0),
                "n1": int(PRIMARY_N1),
                "factor": float(PRIMARY_N1 / PRIMARY_N0),
                "metric": "macro AUROC",
                "material_delta_threshold": float(MATERIAL_DELTA),
                "arms": primary_contrast_arms,
                "data_limited_arms": data_limited_arms,
                "saturated_arms": saturated_arms,
                "n_arms_material_gain": int(len(data_limited_arms)),
                "all_three_arms_saturated": bool(all_saturated),
                "all_three_arms_data_limited": bool(all_data_limited),
                "mixed": bool(mixed),
            },
            "all_doubling_contrasts": doubling_contrasts,
            "last_step_625_to_833": last_step_contrast,
            "log2_size_slopes": log2_slopes,
        },
        "secondary_subspace_multidraw": subspace_multidraw,
        "gate": {
            "hypothesis": (
                "H_sat: doubling benign train data from n=417 to n=833 yields "
                ">= 0.01 macro-AUROC gain in at least one of the three primary "
                "current ranking arms (data-limited); PASS means all three arms "
                "are data-saturated (< 0.01 each)."
            ),
            "metric": "macro AUROC (per-family macro mean vs all 4372 benign val)",
            "primary_contrast": f"n={PRIMARY_N0} -> n={PRIMARY_N1} (2x benign train)",
            "material_delta_threshold": float(MATERIAL_DELTA),
            "saturation_rule": (
                "PASS iff all three primary arms have delta < 0.01; PARTIAL iff "
                "1-2 arms have delta >= 0.01; NEGATIVE iff all three arms have "
                "delta >= 0.01 (saturation hypothesis rejected; data-limited)."
            ),
            "arms_material_gain": {
                arm: bool(primary_contrast_arms[arm]["material_gain"]) for arm in arms
            },
            "data_limited_arms": data_limited_arms,
            "saturated_arms": saturated_arms,
            "all_three_arms_saturated": bool(all_saturated),
            "all_three_arms_data_limited": bool(all_data_limited),
            "mixed": bool(mixed),
            "verdict": verdict,
            "gate_passed": bool(gate_passed),
            "note": (
                "E112 is a pre-registered data-size diagnostic only; no host "
                "model is promoted, no production code changed, and E104-E111 "
                "remain untouched. PASS here means the current 833 benign train "
                "set is data-saturated for the tested arms/family on this same "
                "clean split; PARTIAL means arm-specific residual data benefit; "
                "NEGATIVE means all tested arms still materially benefit from "
                "more benign training data (saturation rejected). Secondary "
                "multi-draw subspace, slopes, PR-AUC/TPR curves and all "
                "contrasts other than the primary 417->833 macro-AUROC rule "
                "never decide the verdict."
            ),
        },
    }

    result = _to_native(result)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("\n" + "=" * 72)
    print("E112 benign-training-size learning curve summary:")
    for row in summary_table:
        print(
            f"  n={row['n']:3d} ({100.0 * row['fraction_of_train']:5.1f}%): "
            f"subspace={row['logdensity_macro_auroc']:.6f} "
            f"VAE={row['vae_macro_auroc_mean']:.6f}+/-{row['vae_macro_auroc_std']:.6f} "
            f"fusion={row['fusion_macro_auroc_mean']:.6f}+/-{row['fusion_macro_auroc_std']:.6f}"
        )
    print(
        f"  primary 417->833 deltas: subspace={_fmt_arm('logdensity_subspace')} "
        f"VAE={_fmt_arm('standalone_vae')} "
        f"fusion={_fmt_arm('fusion_primary_rank_max')}"
    )
    print(
        f"  material_arms={data_limited_arms}; verdict={verdict}; "
        f"gate_passed={gate_passed}; wall={wall_time:.1f}s"
    )
    print(f"  wrote JSON -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    main()
