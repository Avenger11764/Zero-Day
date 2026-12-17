"""E108: benign-calibrated rank-max fusion of unigram + LSTM-VAE under the
clean E104 held-out-family protocol.

A separate, NEW experiment under the EXACT E104/E105/E106/E107 clean protocol
(this script does NOT modify E104, E105, E106 or E107; no promotion):

  * Arm 1 (fresh unigram baseline): identical to E104/E105/E106/E107 — 128-D
    HostFeatureVector (vocab fitted on benign-train syscall names), first 50
    dims, BenignSubspaceAnomalyDetector(n_components=8) fitted on the 833
    benign train traces; score all 4372 benign val + all 746 attacks;
    threshold = 99th percentile of the 4372 benign val scores, flag uses >=.
    Fresh macro AUROC is verified against E104's committed value
    0.7948576439762051 within 1e-5 and `matched` is recorded in the JSON.
  * Arm 2 (standalone LSTM-VAE): identical recipe to E107's PRIMARY arm —
    syscall-name tokens with vocab pinned from benign train (V=150,
    vocab_size=151, PAD=0, unk_idx=50), max_len=200, batch 32, Adam lr=1e-3,
    beta ramp fixed for every epoch `beta = 0.5 * min(1.0, (ep + 1) / 15.0)`,
    deterministic reconstruction CE on the FIRST 2186 benign val traces for
    best-state selection, deterministic mu evaluation (score_seqs /
    model.recon_error), seeds (0,1,2,3), population std ddof=0. CRITICAL
    DIFFERENCE: fixed training budget MAX_EPOCHS=120 with NO early stopping —
    every seed runs all 120 epochs; the best state (strict `<` mean benign-val
    CE over the first 2186 val benign traces; a tie keeps the earlier epoch)
    is restored before final scoring. Best epochs / epochs-run / budget status
    are recorded as DIAGNOSTIC ONLY: the E108 gate has NO VAE convergence
    requirement (E107 remains NEGATIVE, gate_passed=false). Threshold for the
    standalone arm = 99th percentile of all 4372 benign val scores, >=.

Protocol: 833 benign train; all 4372 val_benign for benign-only
selection/calibration/evaluation; all 746 attacks across six families
(Adduser 91, Hydra_FTP 162, Hydra_SSH 176, Java_Meterpreter 124, Meterpreter
75, Web_Shell 118); NO attack labels for training, state selection, fusion
fitting or thresholds.

Fusion (per seed): benign-empirical-CDF midranks (`ecdf_midranks` from E105,
u = (left + right) / (2n) via searchsorted) fitted on all 4372 benign val
scores for each arm; benign val and attack scores transformed per arm.
  * PRIMARY = rank-max: max(u_uni, u_vae) elementwise; threshold = 99th
    percentile of the fused benign val scores; detection flag uses >=.
  * SECONDARY (exploratory only, never decides the verdict): rank-average
    (0.5*u_uni + 0.5*u_vae), noisy-or (a + b - a*b), and Fisher combination of
    benign-empirical p-values (E105 formula: p = 1 - u clipped to
    [0.5/n, 1 - 0.5/n], statistic = -2*(log p_uni + log p_vae)); each with
    threshold = 99th percentile of fused benign val scores, >=.

Pre-registered PRIMARY gate: PASS iff ALL three conditions hold:
  (a) fusion PRIMARY 4-seed mean macro AUROC > fresh unigram baseline
      0.7948576439762051;
  (b) fusion PRIMARY 4-seed mean macro AUROC > same-run standalone LSTM-VAE
      4-seed mean macro AUROC;
  (c) fusion PRIMARY 4-seed mean macro AUROC > E105's committed historical
      rank-average fusion mean (loaded at runtime from
      experiments/E105_host_fusion/exp_e105_host_fusion.json; authoritative
      field fusion_rank_average_primary.summary.macro_auroc_mean; safe
      fallback 0.833466 only if the field is absent; the loaded reference and
      the field used are recorded in the JSON).
Each condition bool and the final gate_passed are recorded.

Reported per arm/fusion: macro AUROC, macro PR-AUC, macro calibrated TPR,
benign val FPR, macro TPR@1% FPR, per-family AUROC and the full
evaluate_family_metrics output; deltas of the PRIMARY fusion vs the fresh
unigram baseline, vs the same-run standalone VAE and vs the E105 historical
rank-average reference; per-seed rows for the PRIMARY fusion and the
standalone VAE.

No checkpoints are written; no detection/*.pt or E101 artifact is touched.

Usage (from repo root):
    .\\venv\\Scripts\\python.exe experiments\\E108_host_fusion_rankmax\\exp_e108_host_fusion_rankmax.py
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

OUT_JSON = Path(__file__).resolve().parent / "exp_e108_host_fusion_rankmax.json"
E104_JSON = REPO / "experiments" / "E104_host_heldout_gate" / "exp_e104_heldout_gate.json"
E105_JSON = REPO / "experiments" / "E105_host_fusion" / "exp_e105_host_fusion.json"
E106_JSON = REPO / "experiments" / "E106_host_lstm_vae_clean_gate" / "exp_e106_host_lstm_vae_clean_gate.json"
E107_JSON = REPO / "experiments" / "E107_host_lstm_vae_epoch_resolution" / "exp_e107_host_lstm_vae_epoch_resolution.json"

SEEDS = (0, 1, 2, 3)
PAD_IDX = 0
MAX_LEN = 200
SELECTION_N = 2186          # first 2186 benign val traces (deterministic slice)
BATCH = 32
LR = 1e-3
BETA_MAX = 0.5
BETA_RAMP_HALF = 15.0       # fixed E106 30-epoch schedule: reaches 0.5 at ep 14
EMBED_DIM = 32
HIDDEN = 64
LATENT = 16
MAX_EPOCHS = 120            # fixed budget; NO early stopping in E108
UNIGRAM_TOL = 1e-5          # platform drift tolerance vs E104 unigram macro AUROC
E104_UNIGRAM_REF = 0.7948576439762051
E105_RANK_AVG_FALLBACK = 0.833466  # only if the E105 field is absent at runtime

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
    """Evaluate each family's attack scores against ALL benign validation scores.

    Same per-family macro approach as E104/E105/E106/E107 (compute_roc_metrics
    per family, mean over the six families); calibrated detection uses
    `score >= threshold`.
    """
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
    """Mean/std (ddof=0) per field across seeds + per-family AUROC mean/std."""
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
    """Per-seed deltas + mean/std(ddof=0) block."""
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


def fisher_stat(u_a, u_b, n):
    """Fisher combination of benign-calibrated p-values (E105 formula)."""
    lo, hi = 0.5 / n, 1.0 - 0.5 / n
    p_a = np.clip(1.0 - np.asarray(u_a, dtype=np.float64), lo, hi)
    p_b = np.clip(1.0 - np.asarray(u_b, dtype=np.float64), lo, hi)
    return -2.0 * (np.log(p_a) + np.log(p_b))


def load_e105_rank_average_ref(e105):
    """Authoritative E105 primary rank-average fusion mean macro AUROC.

    Inspects the committed E105 JSON at runtime; the primary summary field
    `fusion_rank_average_primary.summary.macro_auroc_mean` is authoritative,
    with `gate.primary_fusion_macro_auroc_mean` as a structural fallback.
    0.833466 is used ONLY if neither field is present.
    """
    candidates = [
        (
            "fusion_rank_average_primary.summary.macro_auroc_mean",
            lambda d: d["fusion_rank_average_primary"]["summary"]["macro_auroc_mean"],
        ),
        (
            "gate.primary_fusion_macro_auroc_mean",
            lambda d: d["gate"]["primary_fusion_macro_auroc_mean"],
        ),
    ]
    for field, getter in candidates:
        try:
            return float(getter(e105)), field
        except (KeyError, TypeError, ValueError):
            continue
    return float(E105_RANK_AVG_FALLBACK), "fallback_constant_0.833466 (E105 fields absent)"


def train_vae_seed(sd, device, vocab_size, Xtr, Ltr, Xvb_sel, Lvb_sel,
                   Xvb, Lvb, Xfam_seq, Lfam_seq, families):
    """One seed: E107-recipe LSTM-VAE for the FULL fixed budget (no early
    stopping), then restore best state and score everything.

    Best state = lowest mean deterministic benign-val reconstruction CE over
    the first `sel_n` benign val traces, strict `<` (a tie keeps the earlier
    epoch). No attack labels are used anywhere in training or selection.
    """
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
        # Pre-registered FIXED beta ramp (the E106 30-epoch secondary
        # schedule, not rescaled to MAX_EPOCHS): 0.5 at epoch 15, then 0.5.
        beta = float(BETA_MAX) * min(1.0, (ep + 1) / BETA_RAMP_HALF)
        total_loss = 0.0
        n_batches = 0
        for xb, lb in train_dl:
            xb, lb = xb.to(device), lb.to(device)
            logits, mu, logvar = model(xb, lb)  # sampled z during training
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

        # Benign-only validation reconstruction CE (deterministic mu decode,
        # first 2186 benign val traces only; no attack labels).
        sel_scores = score_seqs(model, Xvb_sel, Lvb_sel, device, batch_size=256)
        val_ce = float(np.mean(sel_scores))
        val_ce_by_epoch.append(val_ce)
        if val_ce < best_val_ce:  # strict '<'; a tie keeps the earlier epoch
            best_val_ce = val_ce
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_epoch = ep

    epochs_run = int(MAX_EPOCHS)  # fixed budget: every seed runs all epochs
    if best_state is None:  # epochs <= 0 (defensive)
        best_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # Score all 4372 benign val + all attacks after restoring best state.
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


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}")

    # ------------------------------------------------------------------
    # 0. Read-only references: E104 / E105 / E106 / E107
    # ------------------------------------------------------------------
    e104 = json.loads(E104_JSON.read_text(encoding="utf-8"))
    e104_unigram = float(e104["gate"]["unigram_baseline_macro_auroc"])
    e104_lstm_mean = float(e104["gate"]["lstm_ae_macro_auroc_mean"])
    e104_gate_passed = bool(e104["gate"]["gate_passed"])

    e105 = json.loads(E105_JSON.read_text(encoding="utf-8"))
    e105_rank_avg, e105_field = load_e105_rank_average_ref(e105)
    e105_fisher_mean = float(
        e105["fusion_fisher_secondary_exploratory"]["summary"]["macro_auroc_mean"]
    )
    e105_gate_passed = bool(e105["gate"]["gate_passed"])

    e106 = json.loads(E106_JSON.read_text(encoding="utf-8"))
    e106_primary_mean = float(e106["gate"]["primary_macro_auroc_mean"])
    e106_secondary_mean = float(e106["gate"]["secondary_macro_auroc_mean"])
    e106_gate_passed = bool(e106["gate"]["gate_passed"])

    e107 = json.loads(E107_JSON.read_text(encoding="utf-8"))
    e107_vae_mean = float(e107["gate"]["primary_macro_auroc_mean"])
    e107_vae_std = float(e107["gate"]["primary_macro_auroc_std"])
    e107_gate_passed = bool(e107["gate"]["gate_passed"])

    print(f"  E104 refs: unigram={e104_unigram:.10f} lstm_mean={e104_lstm_mean:.6f} "
          f"(gate_passed={e104_gate_passed})")
    print(f"  E105 refs: rank-average fusion mean={e105_rank_avg:.10f} "
          f"(field={e105_field}) fisher={e105_fisher_mean:.6f} "
          f"(gate_passed={e105_gate_passed})")
    print(f"  E106 refs: primary 20ep={e106_primary_mean:.6f} "
          f"secondary 30ep={e106_secondary_mean:.6f} (gate_passed={e106_gate_passed})")
    print(f"  E107 refs: VAE mean={e107_vae_mean:.6f}+/-{e107_vae_std:.6f} "
          f"(gate_passed={e107_gate_passed}; E107 remains NEGATIVE)")

    # ------------------------------------------------------------------
    # 1. Load traces (exact E104/E105/E106/E107 counts)
    # ------------------------------------------------------------------
    print("\n[1/5] Loading ADFA-LD traces...")
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    train_traces = [t for t in traces if t["split"] == "train"]
    val_b_traces = [t for t in traces if t["split"] == "val_benign"]
    attack_traces = [t for t in traces if t["split"] == "attack"]
    families = sorted(set(t["family"] for t in attack_traces if t["family"] is not None))

    assert len(train_traces) == 833, f"expected 833 train, got {len(train_traces)}"
    assert len(val_b_traces) == 4372, f"expected 4372 val_benign, got {len(val_b_traces)}"
    assert len(attack_traces) == 746, f"expected 746 attack, got {len(attack_traces)}"

    fam_traces = {
        fam: [t for t in attack_traces if t["family"] == fam] for fam in families
    }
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

    # ------------------------------------------------------------------
    # 2. Arm 1: fresh unigram 50-D subspace baseline (E104/E105 construction)
    # ------------------------------------------------------------------
    print("\n[2/5] Arm 1: fresh unigram 50-D subspace baseline...")
    train_seqs_names = [name_seq(t, nr) for t in train_traces]
    extractor = HostFeatureExtractor()
    extractor.fit_vocab(train_seqs_names)
    X_train = np.stack([
        extractor.extract_from_trace_numbers(t["seq"], nr) for t in train_traces
    ]).astype(np.float32)
    X_val_b = np.stack([
        extractor.extract_from_trace_numbers(t["seq"], nr) for t in val_b_traces
    ]).astype(np.float32)
    X_fam = {
        fam: np.stack([
            extractor.extract_from_trace_numbers(t["seq"], nr) for t in fam_traces[fam]
        ]).astype(np.float32)
        for fam in families
    }
    assert X_train.shape[1] == 128, f"expected 128-D features, got {X_train.shape}"

    Xtr_1g = X_train[:, 0:50]
    Xvb_1g = X_val_b[:, 0:50]
    Xfam_1g = {fam: X_fam[fam][:, 0:50] for fam in families}

    det_1g = BenignSubspaceAnomalyDetector(n_components=8)
    det_1g.fit(Xtr_1g)
    uni_benign_val = det_1g.score(Xvb_1g).astype(np.float64)
    uni_fam_scores = {
        fam: det_1g.score(Xfam_1g[fam]).astype(np.float64) for fam in families
    }
    uni_threshold = float(np.percentile(uni_benign_val, 99.0))
    baseline_ev = evaluate_family_metrics(uni_benign_val, uni_fam_scores, uni_threshold)
    fresh_unigram_macro = float(baseline_ev["macro_auroc"])
    unigram_abs_diff = abs(fresh_unigram_macro - e104_unigram)
    unigram_matched = bool(unigram_abs_diff <= UNIGRAM_TOL)
    print(
        f"  fresh unigram macro AUROC={fresh_unigram_macro:.10f} "
        f"(E104 {e104_unigram:.10f}, |diff|={unigram_abs_diff:.2e}, "
        f"matched={unigram_matched})"
    )
    if not unigram_matched:
        print(
            f"  WARNING: fresh unigram differs from E104 by {unigram_abs_diff:.3e} "
            f"> tolerance {UNIGRAM_TOL:g}; recorded in reproducibility."
        )

    # ------------------------------------------------------------------
    # 3. Tokenisation (syscall names, vocab pinned on benign train)
    # ------------------------------------------------------------------
    print("\n[3/5] Tokenising (syscall names, vocab pinned on benign train)...")
    pin = pin_vocab(train_seqs_names)
    vocab = dict(pin["vocab"])
    V = int(pin["V"])
    unk_idx = int(pin["unk_idx"])
    vocab_size = V + 1  # 0 = PAD, names -> 1..V
    assert V > 0, "empty training vocabulary"
    assert V == 150 and unk_idx == 50 and vocab_size == 151, (
        f"expected V=150 unk_idx=50 vocab_size=151, got V={V} unk_idx={unk_idx} "
        f"vocab_size={vocab_size}"
    )

    def to_ids(trace):
        return tokens_to_ids(name_seq(trace, nr), vocab, unk_idx)

    train_ids = [to_ids(t) for t in train_traces]
    max_train_id = max(int(a.max()) for a in train_ids if a.size)
    assert max_train_id == V, f"max token id {max_train_id} != V {V}"
    val_ids = [to_ids(t) for t in val_b_traces]
    fam_ids = {fam: [to_ids(t) for t in fam_traces[fam]] for fam in families}
    print(
        f"  tokens: vocab V={V} vocab_size={vocab_size} unk_idx={unk_idx} "
        f"n_train_ids={len(train_ids)} n_val_ids={len(val_ids)}"
    )

    # ------------------------------------------------------------------
    # 4. Arm 2 (fixed 120-epoch LSTM-VAE) + per-seed benign-calibrated fusion
    # ------------------------------------------------------------------
    Xtr, Ltr = pad_seqs(train_ids, MAX_LEN)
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
    n_benign = len(Xvb)

    # Unigram ECDF midranks are seed-independent: compute once.
    u_uni_ben = ecdf_midranks(uni_benign_val, uni_benign_val)
    u_uni_fam = {
        fam: ecdf_midranks(uni_benign_val, uni_fam_scores[fam]) for fam in families
    }

    # Fusion rules: PRIMARY decides the verdict; SECONDARY never does.
    FUSION_RULES = [
        ("rank_max", "PRIMARY", lambda a, b: np.maximum(a, b)),
        ("rank_average", "SECONDARY", lambda a, b: 0.5 * a + 0.5 * b),
        ("noisy_or", "SECONDARY", lambda a, b: a + b - a * b),
        ("fisher", "SECONDARY", lambda a, b: fisher_stat(a, b, n_benign)),
    ]

    print(
        f"\n[4/5] Arm 2: LSTM-VAE fixed budget MAX_EPOCHS={MAX_EPOCHS} (NO early "
        f"stopping) + rank-max fusion, {len(SEEDS)} seeds..."
    )
    vae_per_seed = []
    primary_per_seed = []
    secondary_per_seed = {"rank_average": [], "noisy_or": [], "fisher": []}

    for seed in SEEDS:
        sd = int(seed)
        vae_out = train_vae_seed(
            sd, device, vocab_size, Xtr, Ltr, Xvb_sel, Lvb_sel,
            Xvb, Lvb, Xfam_seq, Lfam_seq, families,
        )
        vae_ben = vae_out["benign_val_scores"]
        vae_fam = vae_out["fam_scores"]

        # Standalone threshold: 99th percentile of all 4372 benign val scores.
        vae_threshold = float(np.percentile(vae_ben, 99.0))
        vae_ev = evaluate_family_metrics(vae_ben, vae_fam, vae_threshold)
        edge = bool(vae_out["best_epoch"] == MAX_EPOCHS - 1)
        vae_rec = {
            "seed": sd,
            "best_epoch": vae_out["best_epoch"],
            "epochs_run": vae_out["epochs_run"],
            "budget_completed": bool(vae_out["epochs_run"] == MAX_EPOCHS),
            "best_epoch_at_grid_edge": edge,
            "best_benign_val_ce": vae_out["best_benign_val_ce"],
            "val_ce_by_epoch": vae_out["val_ce_by_epoch"],
            "final_train_loss": vae_out["final_train_loss"],
            "final_beta": vae_out["final_beta"],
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
            f"  [VAE] seed={sd} best_ep={vae_out['best_epoch']} "
            f"run={vae_out['epochs_run']}/{MAX_EPOCHS} edge={edge} "
            f"val_ce={vae_out['best_benign_val_ce']:.4f} "
            f"thr={vae_rec['threshold']:.6f} macro_auc={vae_rec['macro_auroc']:.4f} "
            f"macro_cal_tpr={vae_rec['macro_calibrated_tpr']:.4f}"
        )

        # --------------------------------------------------------------
        # Benign-calibrated fusion for this seed (no attack labels)
        # --------------------------------------------------------------
        u_vae_ben = ecdf_midranks(vae_ben, vae_ben)
        u_vae_fam = {fam: ecdf_midranks(vae_ben, vae_fam[fam]) for fam in families}

        secondary_line = []
        for name, role, fn in FUSION_RULES:
            fused_ben = fn(u_uni_ben, u_vae_ben)
            fused_thr = float(np.percentile(fused_ben, 99.0))
            fused_fam = {
                fam: fn(u_uni_fam[fam], u_vae_fam[fam]) for fam in families
            }
            ev = evaluate_family_metrics(fused_ben, fused_fam, fused_thr)
            rec = {
                "seed": sd,
                "threshold": float(ev["threshold"]),
                "benign_val_fpr": float(ev["benign_val_fpr"]),
                "benign_val_flagged": int(ev["benign_val_flagged"]),
                "macro_auroc": float(ev["macro_auroc"]),
                "macro_pr_auc": float(ev["macro_pr_auc"]),
                "macro_tpr_at_1pct_fpr": float(ev["macro_tpr_at_1pct_fpr"]),
                "macro_calibrated_tpr": float(ev["macro_calibrated_tpr"]),
                "by_family": ev["by_family"],
            }
            if role == "PRIMARY":
                primary_per_seed.append(rec)
                print(
                    f"  [FUSION-PRIMARY] seed={sd} rank-max "
                    f"thr={rec['threshold']:.6f} macro_auc={rec['macro_auroc']:.4f} "
                    f"macro_cal_tpr={rec['macro_calibrated_tpr']:.4f} "
                    f"ben_fpr={rec['benign_val_fpr']:.4f}"
                )
            else:
                secondary_per_seed[name].append(rec)
                secondary_line.append(f"{name}={rec['macro_auroc']:.4f}")
        print(f"  [FUSION-SECONDARY] seed={sd} " + " ".join(secondary_line))

    # ------------------------------------------------------------------
    # 5. Summaries, deltas, pre-registered gate + JSON output
    # ------------------------------------------------------------------
    print("\n[5/5] Summaries, gate and JSON output...")
    vae_fields = [
        "best_epoch", "epochs_run", "best_benign_val_ce", "final_train_loss",
        "final_beta", "threshold", "benign_val_fpr", "macro_auroc",
        "macro_pr_auc", "macro_tpr_at_1pct_fpr", "macro_calibrated_tpr",
    ]
    core_fields = ["threshold", "benign_val_fpr", "macro_auroc", "macro_pr_auc",
                   "macro_tpr_at_1pct_fpr", "macro_calibrated_tpr"]
    vae_summary = summarize_per_seed(vae_per_seed, families, vae_fields)
    primary_summary = summarize_per_seed(primary_per_seed, families, core_fields)
    secondary_summaries = {
        name: summarize_per_seed(secondary_per_seed[name], families, core_fields)
        for name in ("rank_average", "noisy_or", "fisher")
    }

    fusion_mean = float(primary_summary["macro_auroc_mean"])
    fusion_std = float(primary_summary["macro_auroc_std"])
    vae_mean = float(vae_summary["macro_auroc_mean"])
    vae_std = float(vae_summary["macro_auroc_std"])

    # Deltas of the PRIMARY fusion (per seed where applicable).
    fusion_macros = [float(r["macro_auroc"]) for r in primary_per_seed]
    vae_macros = [float(r["macro_auroc"]) for r in vae_per_seed]
    deltas = {
        "vs_fresh_unigram": _delta_block(
            [v - fresh_unigram_macro for v in fusion_macros]
        ),
        "vs_standalone_vae_same_seed": _delta_block(
            [f - v for f, v in zip(fusion_macros, vae_macros)]
        ),
        "vs_e105_rank_average": _delta_block(
            [v - e105_rank_avg for v in fusion_macros]
        ),
    }

    # Budget diagnostics (diagnostic only — NOT part of the gate).
    epochs_run_list = [int(r["epochs_run"]) for r in vae_per_seed]
    best_epochs = [int(r["best_epoch"]) for r in vae_per_seed]
    all_completed = bool(all(r == MAX_EPOCHS for r in epochs_run_list))
    edge_count = int(sum(1 for r in vae_per_seed if r["best_epoch_at_grid_edge"]))
    budget = {
        "max_epochs": MAX_EPOCHS,
        "early_stopping": False,
        "epochs_run": epochs_run_list,
        "best_epochs": best_epochs,
        "all_seeds_completed_fixed_budget": all_completed,
        "best_epoch_at_grid_edge_count": edge_count,
        "note": (
            "Diagnostic only: the E108 gate has NO VAE convergence/budget "
            "requirement. E107 remains NEGATIVE "
            f"(E107 gate_passed={e107_gate_passed})."
        ),
    }

    # ------------------------------------------------------------------
    # Pre-registered PRIMARY gate: ALL three conditions must hold
    # ------------------------------------------------------------------
    cond_a = bool(fusion_mean > E104_UNIGRAM_REF)
    cond_b = bool(fusion_mean > vae_mean)
    cond_c = bool(fusion_mean > e105_rank_avg)
    gate_passed = bool(cond_a and cond_b and cond_c)

    if gate_passed:
        verdict = "PASSES"
    else:
        verdict = "DOES NOT PASS"
    note = (
        f"E108 is a NEW clean-protocol rank-max fusion test under the exact "
        f"E104/E105/E106/E107 held-out-family protocol; it leaves E104, E105, "
        f"E106 and E107 untouched (E104 gate_passed={e104_gate_passed}, E105 "
        f"gate_passed={e105_gate_passed}, E106 gate_passed={e106_gate_passed}, "
        f"E107 gate_passed={e107_gate_passed}) and passing E108 would NOT be "
        f"automatic production promotion. PRIMARY rank-max fusion 4-seed mean "
        f"macro AUROC {fusion_mean:.6f} +/- {fusion_std:.6f}. Condition (a): "
        f"{fusion_mean:.6f} > fresh unigram {E104_UNIGRAM_REF:.10f} -> {cond_a} "
        f"(run value {fresh_unigram_macro:.10f}, matched={unigram_matched}). "
        f"Condition (b): {fusion_mean:.6f} > same-run standalone VAE mean "
        f"{vae_mean:.6f} -> {cond_b}. Condition (c): {fusion_mean:.6f} > E105 "
        f"historical rank-average {e105_rank_avg:.10f} (field {e105_field}) -> "
        f"{cond_c}. gate_passed = a AND b AND c -> {gate_passed} ({verdict}). "
        f"Even a PASS is a complementarity fusion result only, NOT a "
        f"standalone-neural clean-gate pass; the SECONDARY fusions "
        f"(rank-average, noisy-or, Fisher) are exploratory and did not decide "
        f"the verdict."
    )

    wall_time = float(time.time() - t0)
    result = {
        "experiment": "E108_host_fusion_rankmax",
        "title": (
            "E108 — benign-calibrated rank-max fusion of unigram + LSTM-VAE "
            "under the clean E104 held-out-family protocol."
        ),
        "date": "2026-12-17",
        "description": (
            "Pre-registered benign-calibrated RANK-MAX fusion of the fresh "
            "unigram 50-D subspace baseline and the E107-recipe standalone "
            "LSTM-VAE (fixed 120-epoch budget, no early stopping) under the "
            "exact E104 clean held-out-family protocol. Separate experiment; "
            "E104, E105, E106 and E107 are untouched and their historical "
            "results stand; no promotion."
        ),
        "dataset": "ADFA-LD",
        "protocol": {
            "name": "E104/E105/E106/E107 clean held-out-family protocol",
            "train": "833 benign traces only (no attack traces)",
            "val_benign": (
                "all 4372 val_benign traces used for benign-only selection, "
                "calibration and evaluation"
            ),
            "attacks": (
                "all 746 attacks across six families: Adduser 91, Hydra_FTP "
                "162, Hydra_SSH 176, Java_Meterpreter 124, Meterpreter 75, "
                "Web_Shell 118"
            ),
            "attack_labels": (
                "never used for training, state selection, fusion fitting or "
                "thresholds"
            ),
            "vae_state_selection": (
                "deterministic reconstruction CE on the FIRST 2186 benign val "
                "traces; strict '<' keeps the earlier epoch on a tie; best "
                "state restored before final scoring; fixed budget "
                f"MAX_EPOCHS={MAX_EPOCHS} with NO early stopping"
            ),
            "evaluation": (
                "deterministic mu decode via score_seqs/model.recon_error; "
                "per-family macro AUROC = mean over six families of AUROC vs "
                "all 4372 benign val scores (compute_roc_metrics)"
            ),
            "threshold_rule": (
                "99th percentile of benign val scores (per arm / per fused "
                "score); detection flag = score >= threshold"
            ),
            "fusion_calibration": (
                "per-arm benign-empirical-CDF midranks fitted on all 4372 "
                "benign val scores (u = (left + right) / (2n) via searchsorted)"
            ),
            "seeds": list(SEEDS),
            "summary_std_ddof": 0,
            "prior_experiments": (
                "E104/E105/E106/E107 remain untouched; no promotion"
            ),
        },
        "device": str(device),
        "torch_version": str(torch.__version__),
        "summary_std_ddof": 0,
        "wall_time_sec": wall_time,
        "counts": counts,
        "refs": {
            "e104_json": "experiments/E104_host_heldout_gate/exp_e104_heldout_gate.json",
            "e104_unigram_baseline_macro_auroc": e104_unigram,
            "e104_lstm_ae_macro_auroc_mean": e104_lstm_mean,
            "e104_gate_passed": e104_gate_passed,
            "e105_json": "experiments/E105_host_fusion/exp_e105_host_fusion.json",
            "e105_rank_average_primary_macro_auroc_mean": e105_rank_avg,
            "e105_rank_average_reference_field": e105_field,
            "e105_fisher_secondary_macro_auroc_mean": e105_fisher_mean,
            "e105_gate_passed": e105_gate_passed,
            "e106_json": "experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.json",
            "e106_primary_20epoch_macro_auroc_mean": e106_primary_mean,
            "e106_secondary_30epoch_macro_auroc_mean": e106_secondary_mean,
            "e106_gate_passed": e106_gate_passed,
            "e107_json": "experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.json",
            "e107_primary_vae_macro_auroc_mean": e107_vae_mean,
            "e107_primary_vae_macro_auroc_std": e107_vae_std,
            "e107_gate_passed": e107_gate_passed,
            "note": (
                "All references are quoted read-only for comparison; E108 "
                "does not modify E104, E105, E106 or E107 and does not "
                "promote anything. E107 remains NEGATIVE (gate_passed=false)."
            ),
        },
        "hyperparameters": {
            "tokens": "syscall names",
            "vocab_source": "pin_vocab on benign train (pinned)",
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
                "(the E106 30-epoch secondary schedule, NOT rescaled to "
                "MAX_EPOCHS; reaches 0.5 at epoch 15 and stays 0.5)"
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
                "NO early stopping; best state (strict '<' mean benign-val CE "
                "on the first 2186 benign val traces, tie keeps earlier epoch) "
                "restored before final scoring"
            ),
            "selection_benign_val_n": SELECTION_N,
            "eval": "deterministic mu decode (recon_error via score_seqs)",
            "fusion": {
                "primary": (
                    "rank-max: max(u_uni, u_vae) elementwise on benign-ECDF "
                    "midranks; threshold = 99th percentile of fused benign "
                    "val scores; flag uses >="
                ),
                "secondary_exploratory": [
                    "rank_average: 0.5*u_uni + 0.5*u_vae",
                    "noisy_or: a + b - a*b",
                    "fisher: -2*(log p_uni + log p_vae), p = 1 - u clipped to "
                    "[0.5/n, 1 - 0.5/n] (E105 formula)",
                ],
                "ecdf_fit": "all 4372 benign val scores per arm, per seed",
            },
        },
        "baseline_unigram": {
            "description": (
                "Arm 1: fresh unigram 50-D subspace baseline (same "
                "construction as E104/E105/E106/E107): 128-D "
                "HostFeatureVector (vocab fitted on benign-train syscall "
                "names), first 50 dims, BenignSubspaceAnomalyDetector("
                "n_components=8) fitted on benign train; deterministic, "
                "seed-independent; threshold = 99th percentile of all 4372 "
                "benign val scores, flag uses >=."
            ),
            **baseline_ev,
            "reproducibility": {
                "e104_unigram_macro_auroc": e104_unigram,
                "abs_diff": unigram_abs_diff,
                "tolerance": UNIGRAM_TOL,
                "matched": unigram_matched,
            },
        },
        "standalone_vae": {
            "description": (
                "Arm 2 (same-run standalone reference for gate condition b): "
                "LSTMVAE(vocab_size=151, embed_dim=32, hidden=64, latent=16) "
                "with the E107 PRIMARY recipe (fixed beta ramp 0.5 from "
                "epoch 15) but a FIXED training budget MAX_EPOCHS=120 with NO "
                "early stopping; every seed runs all 120 epochs; best state "
                "by strict '<' mean deterministic benign-val CE on the first "
                "2186 benign val traces; deterministic mu evaluation; "
                "threshold = 99th percentile of all 4372 benign val scores; "
                "flag uses >=. Budget behavior is diagnostic only."
            ),
            "per_seed": vae_per_seed,
            "summary": vae_summary,
            "budget": budget,
        },
        "fusion_primary_rank_max": {
            "description": (
                "PRIMARY (decides the verdict): rank-max fusion "
                "max(u_uni, u_vae) of benign-empirical-CDF midranks fitted on "
                "all 4372 benign val scores per arm, per seed; threshold = "
                "99th percentile of the fused benign val scores; flag uses "
                ">=. No attack labels used for fusion fitting or threshold."
            ),
            "per_seed": primary_per_seed,
            "summary": primary_summary,
            "deltas": deltas,
        },
        "secondary_fusions": {
            "note": (
                "SECONDARY exploratory only: reported but can NEVER decide "
                "the E108 verdict; each threshold = 99th percentile of "
                "fused benign val scores, flag uses >=."
            ),
            "rank_average": {
                "description": (
                    "Exploratory: 0.5*u_uni + 0.5*u_vae on benign-ECDF "
                    "midranks (the E105 primary rule, same-split historical "
                    "comparison)."
                ),
                "per_seed": secondary_per_seed["rank_average"],
                "summary": secondary_summaries["rank_average"],
            },
            "noisy_or": {
                "description": (
                    "Exploratory: noisy-or a + b - a*b on benign-ECDF midranks."
                ),
                "per_seed": secondary_per_seed["noisy_or"],
                "summary": secondary_summaries["noisy_or"],
            },
            "fisher": {
                "description": (
                    "Exploratory: Fisher combination of benign-empirical "
                    "p-values p = 1 - u clipped to [0.5/n, 1 - 0.5/n]; "
                    "statistic = -2*(log p_uni + log p_vae) (E105 formula)."
                ),
                "per_seed": secondary_per_seed["fisher"],
                "summary": secondary_summaries["fisher"],
            },
        },
        "gate": {
            "rule": (
                "PASS iff ALL three conditions hold: (a) fusion PRIMARY "
                "4-seed mean macro AUROC > fresh unigram baseline "
                "0.7948576439762051; (b) fusion PRIMARY mean > same-run "
                "standalone LSTM-VAE 4-seed mean macro AUROC; (c) fusion "
                "PRIMARY mean > E105 committed historical rank-average fusion "
                f"mean (loaded field: {e105_field}). SECONDARY fusions "
                "(rank-average, noisy-or, Fisher) are exploratory and cannot "
                "decide the verdict; there is NO VAE convergence/budget "
                "requirement in this gate."
            ),
            "fusion_primary_macro_auroc_mean": fusion_mean,
            "fusion_primary_macro_auroc_std": fusion_std,
            "condition_a_beats_fresh_unigram": cond_a,
            "condition_b_beats_standalone_vae": cond_b,
            "condition_c_beats_e105_rank_average": cond_c,
            "fresh_unigram_macro_auroc_ref": E104_UNIGRAM_REF,
            "fresh_unigram_macro_auroc_run": fresh_unigram_macro,
            "standalone_vae_macro_auroc_mean": vae_mean,
            "standalone_vae_macro_auroc_std": vae_std,
            "e105_rank_average_macro_auroc_mean": e105_rank_avg,
            "e105_rank_average_reference_field": e105_field,
            "gate_passed": gate_passed,
            "note": note,
        },
        "reproducibility": {
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "e104_unigram_macro_auroc": e104_unigram,
            "abs_diff": unigram_abs_diff,
            "tolerance": UNIGRAM_TOL,
            "matched": unigram_matched,
            "e105_rank_average_reference_field": e105_field,
            "e105_rank_average_macro_auroc_mean": e105_rank_avg,
            "e105_rank_average_fallback_constant": E105_RANK_AVG_FALLBACK,
            "determinism_note": (
                "CUDA LSTM training is not bit-reproducible even with the "
                "fixed seed recipe (see E105); exact per-seed values may vary "
                "run to run."
            ),
        },
    }

    result = _to_native(result)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    sec_bits = " ".join(
        f"{name}={float(secondary_summaries[name]['macro_auroc_mean']):.6f}"
        for name in ("rank_average", "noisy_or", "fisher")
    )
    print("\n" + "=" * 72)
    print(f"E108 rank-max fusion: fresh unigram macro AUROC = {fresh_unigram_macro:.6f} "
          f"(matched={unigram_matched})")
    print(
        f"  standalone LSTM-VAE (fixed {MAX_EPOCHS}-epoch budget, no early "
        f"stopping): mean {vae_mean:.6f} +- {vae_std:.6f} "
        f"best_epochs={best_epochs} epochs_run={epochs_run_list}"
    )
    print(
        f"  PRIMARY rank-max fusion: mean {fusion_mean:.6f} +- {fusion_std:.6f} "
        f"(deltas vs unigram {deltas['vs_fresh_unigram']['mean']:+.6f}, "
        f"vs VAE {deltas['vs_standalone_vae_same_seed']['mean']:+.6f}, "
        f"vs E105 {deltas['vs_e105_rank_average']['mean']:+.6f})"
    )
    print(
        f"  gate conditions: (a) vs unigram={cond_a} (b) vs VAE={cond_b} "
        f"(c) vs E105 rank-average={cond_c} -> gate_passed={gate_passed}"
    )
    print(f"  SECONDARY (exploratory, not verdict): {sec_bits}")
    print(f"  wall={wall_time:.1f}s")
    print(f"wrote JSON -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    main()
