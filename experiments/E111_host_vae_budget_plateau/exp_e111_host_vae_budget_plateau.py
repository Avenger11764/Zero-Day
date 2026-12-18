"""E111: 240-epoch fixed-budget LSTM-VAE plateau check and benign-calibrated
rank-max fusion with the E109 log1p-density subspace under the exact clean
E104/E105/E106/E107/E108/E109/E110 held-out-family protocol.

A separate, NEW experiment under the EXACT E104-E110 clean protocol (this
script does NOT modify any earlier experiment; no promotion):

  * Arm 1 (E109-style log1p-density subspace): benign-train pinned full
    syscall-name vocabulary (V=150 plus UNK bin = 151 columns), counts ->
    log1p -> row-sum normalisation, BenignSubspaceAnomalyDetector(
    n_components=8) fitted on 833 benign train traces only. Deterministic;
    evaluated/reproduced against committed E109 macro AUROC
    0.8549288012655353 (tolerance 1e-6) and compared against E104's fresh
    unigram baseline 0.7948576439762051 (tolerance 1e-5).
  * Arm 2 (standalone E108/E110-recipe LSTM-VAE, extended fixed budget):
    identical recipe to E107 PRIMARY / E108 / E110 standalone VAE -
    syscall-name tokens with vocab pinned from benign train (V=150,
    vocab_size=151, PAD=0, unk_idx=50), max_len=200, batch 32, Adam lr=1e-3,
    beta ramp fixed for every epoch `beta = 0.5 * min(1.0, (ep + 1) / 15.0)`,
    deterministic reconstruction CE on the FIRST 2186 benign val traces for
    best-state selection (strict `<`; tie keeps earlier epoch), deterministic
    mu evaluation (score_seqs / model.recon_error), seeds (0,1,2,3), population
    std ddof=0. FIXED training budget MAX_EPOCHS=240 (double E110's 120) with
    NO early stopping - every seed runs all 240 epochs. Pre-registered benign
    plateau criterion: all seeds complete 240/240 AND every seed's best epoch
    lies outside the final 30 epochs (best_epoch <= 209; no new benign-val CE
    minimum in epochs 210-239). E107 remains NEGATIVE (gate_passed=false);
    this is a separate follow-up under the same clean protocol.

Protocol: 833 benign train; all 4372 val_benign for benign-only
selection/calibration/evaluation; all 746 attacks across six families
(Adduser 91, Hydra_FTP 162, Hydra_SSH 176, Java_Meterpreter 124, Meterpreter
75, Web_Shell 118); NO attack labels for training, state selection, fusion
fitting or thresholds.

Fusion (per seed): benign-empirical-CDF midranks (`ecdf_midranks` from E105,
u = (left + right) / (2n) via searchsorted) fitted on all 4372 benign val
scores for each arm; benign val and attack scores transformed per arm.
  * PRIMARY = rank-max: max(u_log, u_vae) elementwise; threshold = 99th
    percentile of fused benign val scores; detection flag uses >=.
  * SECONDARY (exploratory only, never decide the verdict): same five rules
    already reported in E110 (rank-average, noisy-or, weighted-tail 80/20
    and 95/05 Bonferroni min-p, benign standardized raw sum), unchanged.
    Each secondary uses threshold = 99th percentile of its fused benign val
    scores; flag uses >=.

Pre-registered PRIMARY gate: PASS iff ALL FOUR conditions hold:
  (a) fusion PRIMARY 4-seed mean macro AUROC > E110 committed rank-max fusion
      primary macro AUROC 0.864336867360532 (loaded from E110 JSON);
  (b) fusion PRIMARY 4-seed mean macro AUROC > E109 committed logdensity
      subspace macro AUROC 0.8549288012655353 (loaded from E109 JSON);
  (c) fusion PRIMARY 4-seed mean macro AUROC > same-run standalone 240-epoch
      LSTM-VAE 4-seed mean macro AUROC;
  (d) plateau_verified: all seeds complete 240/240 fixed epochs AND every
      seed's best benign-val CE epoch is at least 30 epochs before the ceiling
      (best_epoch <= 209; no new benign-val CE minimum in epochs 210-239).
Each condition bool, plateau diagnostics and the final gate_passed are recorded.
No attack labels are used anywhere in (a)-(d).

Reported per arm/fusion: same metrics and per-family evaluation as E110 plus
per-seed benign-val CE curve checkpoints (epochs 0,29,59,89,119,149,179,209,
239), best epochs, gaps to the ceiling and plateau verification. Deltas of
PRIMARY fusion vs E110, E109, and same-run standalone VAE are recorded.

No checkpoints are written; no detection/*.pt or earlier artifact is touched.

Usage (from repo root):
    .\\venv\\Scripts\\python.exe experiments\\E111_host_vae_budget_plateau\\exp_e111_host_vae_budget_plateau.py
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

OUT_JSON = Path(__file__).resolve().parent / "exp_e111_host_vae_budget_plateau.json"
E104_JSON = REPO / "experiments" / "E104_host_heldout_gate" / "exp_e104_heldout_gate.json"
E105_JSON = REPO / "experiments" / "E105_host_fusion" / "exp_e105_host_fusion.json"
E106_JSON = REPO / "experiments" / "E106_host_lstm_vae_clean_gate" / "exp_e106_host_lstm_vae_clean_gate.json"
E107_JSON = REPO / "experiments" / "E107_host_lstm_vae_epoch_resolution" / "exp_e107_host_lstm_vae_epoch_resolution.json"
E108_JSON = REPO / "experiments" / "E108_host_fusion_rankmax" / "exp_e108_host_fusion_rankmax.json"
E109_JSON = REPO / "experiments" / "E109_host_logdensity_subspace" / "exp_e109_host_logdensity_subspace.json"
E110_JSON = REPO / "experiments" / "E110_host_fusion_logdensity" / "exp_e110_host_fusion_logdensity.json"

SEEDS = (0, 1, 2, 3)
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
PLATEAU_WINDOW = 30
N_COMPONENTS = 8
UNIGRAM_TOL = 1e-5
E104_UNIGRAM_REF = 0.7948576439762051
E109_TOL = 1e-6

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

    Same per-family macro approach as E104/E105/E106/E107/E108/E109
    (compute_roc_metrics per family, mean over six families); calibrated
    detection uses `score >= threshold`.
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
    """One seed: E107/E108-recipe LSTM-VAE for the FULL fixed budget (no early
    stopping), then restore best state and score everything.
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


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}")

    # ------------------------------------------------------------------
    # 0. Read-only references: E104 / E105 / E106 / E107 / E108 / E109 / E110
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

    print(
        f"  E104 unigram={e104_unigram:.10f} gate={e104_gate}; "
        f"E105 rank-avg={e105_rank_avg:.6f} gate={e105_gate}; "
        f"E106 gate={e106_gate}; E107 VAE={e107_vae:.6f} gate={e107_gate}"
    )
    print(
        f"  E108 rank-max fusion={e108_fusion:.10f} standalone VAE={e108_vae:.6f} "
        f"gate={e108_gate}; E109 logdensity={e109_logdensity:.10f} gate={e109_gate}"
    )
    print(
        f"  E110 rank-max fusion={e110_fusion:.10f} standalone VAE={e110_vae:.6f} "
        f"gate={e110_gate}"
    )

    # ------------------------------------------------------------------
    # 1. Load traces (exact E104-E110 counts)
    # ------------------------------------------------------------------
    print("\n[1/6] Loading ADFA-LD traces...")
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    train_traces = [t for t in traces if t["split"] == "train"]
    val_b_traces = [t for t in traces if t["split"] == "val_benign"]
    attack_traces = [t for t in traces if t["split"] == "attack"]
    families = sorted(set(t["family"] for t in attack_traces if t["family"] is not None))
    assert len(train_traces) == 833, f"expected 833 train, got {len(train_traces)}"
    assert len(val_b_traces) == 4372, f"expected 4372 val_benign, got {len(val_b_traces)}"
    assert len(attack_traces) == 746, f"expected 746 attack, got {len(attack_traces)}"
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
    # 2. Reference fresh unigram baseline (verification) + Arm 1 logdensity
    # ------------------------------------------------------------------
    print("\n[2/6] Reference fresh unigram baseline (verification)...")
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
    det_uni = BenignSubspaceAnomalyDetector(n_components=8)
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

    print("\n[3/6] Arm 1: E109 log1p-density subspace (deterministic)...")
    pin = pin_vocab(train_seqs_names)
    vocab = dict(pin["vocab"])
    V = int(pin["V"])
    unk_idx = int(pin["unk_idx"])
    assert V == 150 and unk_idx == 50, f"expected V=150 unk_idx=50, got V={V} unk_idx={unk_idx}"
    log_tr = log_density_features(train_seqs_names, vocab, V)
    log_vb = log_density_features(val_seqs_names, vocab, V)
    log_fam_X = {fam: log_density_features(fam_seqs_names[fam], vocab, V) for fam in families}
    det_log = BenignSubspaceAnomalyDetector(n_components=N_COMPONENTS)
    det_log.fit(log_tr)
    log_ben = det_log.score(log_vb).astype(np.float64)
    log_fam = {fam: det_log.score(log_fam_X[fam]).astype(np.float64) for fam in families}
    log_thr = float(np.percentile(log_ben, 99.0))
    log_ev = evaluate_family_metrics(log_ben, log_fam, log_thr)
    log_macro = float(log_ev["macro_auroc"])
    log_abs_diff = abs(log_macro - e109_logdensity)
    log_matched = bool(log_abs_diff <= E109_TOL)
    print(
        f"  E109-style logdensity macro AUROC={log_macro:.10f} "
        f"(E109 {e109_logdensity:.10f}, |diff|={log_abs_diff:.2e}, "
        f"matched={log_matched}); PR-AUC={log_ev['macro_pr_auc']:.6f} "
        f"cal_tpr={log_ev['macro_calibrated_tpr']:.4f}"
    )

    # ------------------------------------------------------------------
    # 3. Tokenisation for Arm 2 LSTM-VAE (exact E108 recipe)
    # ------------------------------------------------------------------
    print("\n[4/6] Tokenising (syscall names, vocab pinned on benign train)...")
    vocab_size = V + 1  # 0 = PAD, names -> 1..V
    assert vocab_size == 151

    def to_ids(trace):
        return tokens_to_ids(name_seq(trace, nr), vocab, unk_idx)

    train_ids = [to_ids(t) for t in train_traces]
    max_train_id = max(int(a.max()) for a in train_ids if a.size)
    assert max_train_id == V, f"max token id {max_train_id} != V {V}"
    val_ids = [to_ids(t) for t in val_b_traces]
    fam_ids = {fam: [to_ids(t) for t in fam_traces[fam]] for fam in families}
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

    # ------------------------------------------------------------------
    # 4. Arm 2 fixed-240-epoch LSTM-VAE + per-seed benign-calibrated fusions
    # ------------------------------------------------------------------
    print(
        f"\n[5/6] Arm 2: LSTM-VAE fixed budget MAX_EPOCHS={MAX_EPOCHS} "
        f"(no early stopping) + benign-calibrated fusion, {len(SEEDS)} seeds..."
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

    vae_per_seed = []
    primary_per_seed = []
    secondary_per_seed = {
        "rank_average": [],
        "noisy_or": [],
        "weighted_tail_80_20": [],
        "weighted_tail_95_05": [],
        "raw_standardized_sum": [],
    }

    for seed in SEEDS:
        sd = int(seed)
        vae_out = train_vae_seed(
            sd, device, vocab_size, Xtr, Ltr, Xvb_sel, Lvb_sel,
            Xvb, Lvb, Xfam_seq, Lfam_seq, families,
        )
        vae_ben = vae_out["benign_val_scores"]
        vae_fam = vae_out["fam_scores"]

        vae_threshold = float(np.percentile(vae_ben, 99.0))
        vae_ev = evaluate_family_metrics(vae_ben, vae_fam, vae_threshold)
        edge = bool(vae_out["best_epoch"] == MAX_EPOCHS - 1)
        ce_curve = np.asarray(vae_out["val_ce_by_epoch"], dtype=np.float64)
        assert ce_curve.size == MAX_EPOCHS, (
            f"expected {MAX_EPOCHS} benign-val CE entries, got {ce_curve.size}"
        )
        tail_window = ce_curve[-PLATEAU_WINDOW:]
        best_epoch_int = int(vae_out["best_epoch"])
        epoch_gap_to_ceiling = int(MAX_EPOCHS - 1 - best_epoch_int)
        ce_checks = {
            str(ep): float(ce_curve[ep])
            for ep in (0, 29, 59, 89, 119, 149, 179, 209, 239)
        }
        vae_rec = {
            "seed": sd,
            "best_epoch": vae_out["best_epoch"],
            "epochs_run": vae_out["epochs_run"],
            "budget_completed": bool(vae_out["epochs_run"] == MAX_EPOCHS),
            "best_epoch_at_grid_edge": edge,
            "best_epoch_gap_to_ceiling": epoch_gap_to_ceiling,
            "outside_final_plateau_window": bool(epoch_gap_to_ceiling >= PLATEAU_WINDOW),
            "best_benign_val_ce": vae_out["best_benign_val_ce"],
            "tail_window_min_benign_val_ce": float(np.min(tail_window)),
            "tail_window_mean_benign_val_ce": float(np.mean(tail_window)),
            "tail_window_std_benign_val_ce": float(np.std(tail_window, ddof=0)),
            "epoch_120_benign_val_ce": float(ce_curve[119]),
            "ce_checks_by_epoch": ce_checks,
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
            f"gap={epoch_gap_to_ceiling} "
            f"val_ce={vae_out['best_benign_val_ce']:.4f} "
            f"ce120={ce_curve[119]:.4f} ce239={ce_curve[239]:.4f} "
            f"macro_auc={vae_rec['macro_auroc']:.4f} "
            f"cal_tpr={vae_rec['macro_calibrated_tpr']:.4f}"
        )

        # ECDF midranks per arm, seeded by same benign val calibration.
        u_log_ben = ecdf_midranks(log_ben, log_ben)
        u_log_fam = {fam: ecdf_midranks(log_ben, log_fam[fam]) for fam in families}
        u_vae_ben = ecdf_midranks(vae_ben, vae_ben)
        u_vae_fam = {fam: ecdf_midranks(vae_ben, vae_fam[fam]) for fam in families}

        # Raw standardized sum scaling fitted on benign val only (ddof=0).
        log_m, log_s = float(np.mean(log_ben)), float(np.std(log_ben, ddof=0))
        vae_m, vae_s = float(np.mean(vae_ben)), float(np.std(vae_ben, ddof=0))

        def fusion_values(name):
            if name == "primary_rank_max":
                f = lambda a, b: np.maximum(a, b)
                return (
                    f(u_log_ben, u_vae_ben),
                    {fam: f(u_log_fam[fam], u_vae_fam[fam]) for fam in families},
                )
            if name == "rank_average":
                f = lambda a, b: 0.5 * a + 0.5 * b
                return (
                    f(u_log_ben, u_vae_ben),
                    {fam: f(u_log_fam[fam], u_vae_fam[fam]) for fam in families},
                )
            if name == "noisy_or":
                f = lambda a, b: a + b - a * b
                return (
                    f(u_log_ben, u_vae_ben),
                    {fam: f(u_log_fam[fam], u_vae_fam[fam]) for fam in families},
                )
            if name in ("weighted_tail_80_20", "weighted_tail_95_05"):
                if name == "weighted_tail_80_20":
                    w_vae, w_log = 0.80, 0.20
                else:
                    w_vae, w_log = 0.95, 0.05
                def f_tail(p_vae, p_log):
                    return -np.minimum(p_vae / w_vae, p_log / w_log)
                return (
                    f_tail(1.0 - u_vae_ben, 1.0 - u_log_ben),
                    {
                        fam: f_tail(1.0 - u_vae_fam[fam], 1.0 - u_log_fam[fam])
                        for fam in families
                    },
                )
            if name == "raw_standardized_sum":
                ben = (vae_ben - vae_m) / vae_s + (log_ben - log_m) / log_s
                fam_v = {
                    fam: ((vae_fam[fam] - vae_m) / vae_s) + ((log_fam[fam] - log_m) / log_s)
                    for fam in families
                }
                return ben, fam_v
            raise ValueError(name)

        # PRIMARY rank-max
        p_ben, p_fam = fusion_values("primary_rank_max")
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
        primary_per_seed.append(p_rec)
        print(
            f"  [FUSION-PRIMARY] seed={sd} rank-max thr={p_rec['threshold']:.6f} "
            f"macro_auc={p_rec['macro_auroc']:.4f} pr={p_rec['macro_pr_auc']:.4f} "
            f"cal_tpr={p_rec['macro_calibrated_tpr']:.4f} "
            f"ben_fpr={p_rec['benign_val_fpr']:.4f}"
        )

        sec_bits = []
        for name in secondary_per_seed:
            s_ben, s_fam = fusion_values(name)
            s_thr = float(np.percentile(s_ben, 99.0))
            s_ev = evaluate_family_metrics(s_ben, s_fam, s_thr)
            s_rec = {
                "seed": sd,
                "threshold": float(s_ev["threshold"]),
                "benign_val_fpr": float(s_ev["benign_val_fpr"]),
                "benign_val_flagged": int(s_ev["benign_val_flagged"]),
                "macro_auroc": float(s_ev["macro_auroc"]),
                "macro_pr_auc": float(s_ev["macro_pr_auc"]),
                "macro_tpr_at_1pct_fpr": float(s_ev["macro_tpr_at_1pct_fpr"]),
                "macro_calibrated_tpr": float(s_ev["macro_calibrated_tpr"]),
                "by_family": s_ev["by_family"],
            }
            secondary_per_seed[name].append(s_rec)
            sec_bits.append(
                f"{name}={s_rec['macro_auroc']:.4f}/{s_rec['macro_calibrated_tpr']:.4f}"
            )
        print(f"  [FUSION-SECONDARY] seed={sd} " + " ".join(sec_bits))

    # ------------------------------------------------------------------
    # 5. Summaries, deltas, gate, budget diagnostics
    # ------------------------------------------------------------------
    print("\n[6/6] Summaries, gate and JSON output...")
    vae_summary = summarize_per_seed(vae_per_seed, families, vae_fields)
    primary_summary = summarize_per_seed(primary_per_seed, families, core_fields)
    secondary_summaries = {
        name: summarize_per_seed(secondary_per_seed[name], families, core_fields)
        for name in secondary_per_seed
    }

    fusion_mean = float(primary_summary["macro_auroc_mean"])
    fusion_std = float(primary_summary["macro_auroc_std"])
    vae_mean = float(vae_summary["macro_auroc_mean"])
    vae_std = float(vae_summary["macro_auroc_std"])

    fusion_macros = [float(r["macro_auroc"]) for r in primary_per_seed]
    vae_macros = [float(r["macro_auroc"]) for r in vae_per_seed]
    deltas = {
        "vs_e110_rank_max": _delta_block([v - e110_fusion for v in fusion_macros]),
        "vs_e109_logdensity": _delta_block([v - log_macro for v in fusion_macros]),
        "vs_standalone_vae_same_seed": _delta_block(
            [f - v for f, v in zip(fusion_macros, vae_macros)]
        ),
    }

    epochs_run_list = [int(r["epochs_run"]) for r in vae_per_seed]
    best_epochs = [int(r["best_epoch"]) for r in vae_per_seed]
    best_epoch_gaps = [int(MAX_EPOCHS - 1 - b) for b in best_epochs]
    all_completed = bool(all(r == MAX_EPOCHS for r in epochs_run_list))
    edge_count = int(sum(1 for r in vae_per_seed if r["best_epoch_at_grid_edge"]))
    outside_final_window = bool(
        all(gap >= PLATEAU_WINDOW for gap in best_epoch_gaps)
    )
    plateau_verified = bool(all_completed and outside_final_window)
    budget = {
        "max_epochs": MAX_EPOCHS,
        "early_stopping": False,
        "epochs_run": epochs_run_list,
        "best_epochs": best_epochs,
        "best_epoch_gaps_to_ceiling": best_epoch_gaps,
        "all_seeds_completed_fixed_budget": all_completed,
        "best_epoch_at_grid_edge_count": edge_count,
        "plateau_window_epochs": PLATEAU_WINDOW,
        "all_best_epochs_at_least_30_before_ceiling": outside_final_window,
        "plateau_verified": plateau_verified,
        "ce_checks_by_seed": {
            str(r["seed"]): r["ce_checks_by_epoch"] for r in vae_per_seed
        },
        "plateau_criterion": (
            f"Pre-registered benign-only criterion: all seeds complete the fixed "
            f"{MAX_EPOCHS}-epoch budget AND every seed's best benign-val CE epoch "
            f"is at least {PLATEAU_WINDOW} epochs before the ceiling "
            f"(best_epoch <= {MAX_EPOCHS - 1 - PLATEAU_WINDOW}; no new benign-val "
            f"CE minimum in epochs {MAX_EPOCHS - PLATEAU_WINDOW}-{MAX_EPOCHS - 1}). "
            f"Uses only benign val CE; no attack labels."
        ),
        "note": (
            "Part of the E111 pre-registered gate (condition d). E107 remains "
            f"NEGATIVE (gate_passed={e107_gate}); this is a new clean-protocol "
            "test, not a retroactive change to E107."
        ),
    }

    cond_a = bool(fusion_mean > e110_fusion)
    cond_b = bool(fusion_mean > e109_logdensity)
    cond_c = bool(fusion_mean > vae_mean)
    cond_d = bool(plateau_verified)
    fusion_passed = bool(cond_a and cond_b and cond_c)
    gate_passed = bool(fusion_passed and cond_d)
    verdict = "PASSES" if gate_passed else "DOES NOT PASS"
    note = (
        f"E111 is a NEW clean-protocol 240-epoch fixed-budget LSTM-VAE plateau "
        f"and benign-calibrated rank-max fusion test under the exact "
        f"E104/E105/E106/E107/E108/E109/E110 held-out-family protocol; it leaves "
        f"E104-E110 untouched (E104 gate={e104_gate}, E105 gate={e105_gate}, "
        f"E106 gate={e106_gate}, E107 gate={e107_gate}, E108 gate={e108_gate}, "
        f"E109 gate={e109_gate}, E110 gate={e110_gate}) and no production "
        f"promotion follows. PRIMARY rank-max fusion of the E109 log1p-density "
        f"subspace and the fixed 240-epoch E108/E110-recipe LSTM-VAE 4-seed mean "
        f"macro AUROC {fusion_mean:.6f} +/- {fusion_std:.6f}. Condition (a): > "
        f"E110 rank-max fusion {e110_fusion:.10f} -> {cond_a}; (b): > E109 "
        f"standalone {e109_logdensity:.10f} -> {cond_b}; (c): > same-run 240-epoch "
        f"standalone VAE {vae_mean:.6f} -> {cond_c}; (d): plateau_verified="
        f"{plateau_verified} (all 240/240={all_completed}; best epochs "
        f"{best_epochs}; gaps {best_epoch_gaps}; all >= {PLATEAU_WINDOW} epochs "
        f"before ceiling={outside_final_window}) -> {cond_d}. gate_passed = "
        f"a AND b AND c AND d -> {gate_passed} ({verdict}). Even a PASS is a "
        f"fusion/plateau test, not a production promotion; SECONDARY fusions "
        f"are exploratory and never decide the verdict."
    )

    wall_time = float(time.time() - t0)
    result = {
        "experiment": "E111_host_vae_budget_plateau",
        "title": (
            "E111 - 240-epoch fixed-budget LSTM-VAE plateau check and log1p-density "
            "rank-max fusion under the clean protocol."
        ),
        "date": "2026-12-18",
        "description": (
            "Pre-registered clean-protocol follow-up doubling the fixed LSTM-VAE "
            "budget to 240 epochs (no early stopping; every seed 240/240) and "
            "requiring a benign-val CE plateau (no best epoch in the final 30 "
            "epochs) plus rank-max fusion gains over E110, E109, and the same-run "
            "standalone VAE. Separate experiment; E104-E110 are untouched; no "
            "promotion."
        ),
        "dataset": "ADFA-LD",
        "protocol": {
            "name": "E104/E105/E106/E107/E108/E109/E110 held-out-family protocol",
            "train": "833 benign traces only (no attack traces)",
            "val_benign": (
                "all 4372 val_benign traces used for benign-only selection, "
                "calibration and evaluation"
            ),
            "attacks": (
                "all 746 attacks across six families: Adduser 91, Hydra_FTP 162, "
                "Hydra_SSH 176, Java_Meterpreter 124, Meterpreter 75, Web_Shell 118"
            ),
            "attack_labels": (
                "never used for training, state selection, fusion fitting or "
                "thresholds"
            ),
            "vae_state_selection": (
                "deterministic reconstruction CE on the FIRST 2186 benign val "
                "traces; strict '<' keeps earlier epoch on a tie; best state "
                "restored before final scoring; fixed budget MAX_EPOCHS=240 with "
                "NO early stopping"
            ),
            "evaluation": (
                "deterministic mu decode via score_seqs/model.recon_error; "
                "per-family macro AUROC = mean over six families of AUROC vs all "
                "4372 benign val scores (compute_roc_metrics)"
            ),
            "threshold_rule": (
                "99th percentile of benign val scores (per arm / per fused "
                "score); detection flag = score >= threshold"
            ),
            "fusion_calibration": (
                "per-arm benign-empirical-CDF midranks fitted on all 4372 benign "
                "val scores (u = (left + right) / (2n) via searchsorted)"
            ),
            "seeds": list(SEEDS),
            "summary_std_ddof": 0,
            "prior_experiments": "E104-E110 remain untouched; no promotion",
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
            "note": (
                "All references are read-only; E111 does not modify any earlier "
                "experiment and does not promote anything. E104/E106/E107 remain "
                "gate_passed=false; E105/E108/E109/E110 remain their own prior results."
            ),
        },
        "hyperparameters": {
            "arm1_feature_family": "E109 full-benign-train-vocabulary log1p density",
            "arm1_vocab": "pin_vocab on benign-train syscall names (V=150; +1 UNK bin -> 151 cols)",
            "arm1_transform": "counts -> log1p -> row-sum normalisation",
            "arm1_detector": "BenignSubspaceAnomalyDetector(n_components=8, metric='mse')",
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
                "(E106/E107/E108 schedule; reaches 0.5 at epoch 15 and stays 0.5)"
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
                "first 2186 benign val traces) restored before final scoring"
            ),
            "selection_benign_val_n": SELECTION_N,
            "eval": "deterministic mu decode (recon_error via score_seqs)",
            "plateau_criterion": (
                f"all seeds complete {MAX_EPOCHS}/{MAX_EPOCHS} AND every seed "
                f"best_epoch <= {MAX_EPOCHS - 1 - PLATEAU_WINDOW} "
                f"(no new benign-val CE minimum in final {PLATEAU_WINDOW} epochs)"
            ),
            "fusion": {
                "primary": (
                    "rank-max: max(u_log, u_vae) elementwise on benign-ECDF "
                    "midranks; threshold = 99th percentile of fused benign val "
                    "scores; flag uses >="
                ),
                "secondary_exploratory": [
                    "rank_average: 0.5*u_log + 0.5*u_vae",
                    "noisy_or: a + b - a*b",
                    "weighted_tail_80_20: -min((1-u_vae)/0.80, (1-u_log)/0.20)",
                    "weighted_tail_95_05: -min((1-u_vae)/0.95, (1-u_log)/0.05)",
                    "raw_standardized_sum: benign-val z(vae raw) + z(log raw)",
                ],
                "ecdf_fit": "all 4372 benign val scores per arm, per seed",
            },
        },
        "baseline_unigram": {
            "description": (
                "Fresh unigram 50-D subspace baseline (exact E104/E105/E108 "
                "construction); deterministic seed-independent; threshold = 99th "
                "percentile of 4372 benign val scores; flag uses >=."
            ),
            **uni_ev,
            "reproducibility": {
                "e104_unigram_macro_auroc": e104_unigram,
                "abs_diff": unigram_abs_diff,
                "tolerance": UNIGRAM_TOL,
                "matched": unigram_matched,
            },
        },
        "arm_logdensity_subspace": {
            "description": (
                "Arm 1 (exact E109 primary): full benign-train-vocabulary "
                "log1p-density features, BenignSubspaceAnomalyDetector("
                "n_components=8) fitted on 833 benign train traces only; "
                "deterministic seed-independent; threshold = 99th percentile of "
                "4372 benign val scores; flag uses >=."
            ),
            **log_ev,
            "reproducibility": {
                "e109_primary_macro_auroc_mean": e109_logdensity,
                "abs_diff": log_abs_diff,
                "tolerance": E109_TOL,
                "matched": log_matched,
            },
        },
        "standalone_vae": {
            "description": (
                "Arm 2 (same-run standalone 240-epoch reference for gate condition c): "
                "LSTMVAE(vocab_size=151, embed_dim=32, hidden=64, latent=16) "
                "with the E108/E110 recipe (fixed beta ramp 0.5 from epoch 15) but a "
                "FIXED training budget MAX_EPOCHS=240 with NO early stopping; "
                "every seed runs all 240 epochs; best state by strict '<' mean "
                "deterministic benign-val CE on first 2186 benign val traces; "
                "deterministic mu evaluation; threshold = 99th percentile of all "
                "4372 benign val scores; flag uses >=. Plateau diagnostics are "
                "reported and condition d requires best_epoch <= 209 for every seed."
            ),
            "per_seed": vae_per_seed,
            "summary": vae_summary,
            "budget": budget,
        },
        "fusion_primary_rank_max": {
            "description": (
                "PRIMARY (decides the verdict): rank-max fusion max(u_log, u_vae) "
                "of benign-empirical-CDF midranks fitted on all 4372 benign val "
                "scores per arm, per seed; threshold = 99th percentile of fused "
                "benign val scores; flag uses >=. No attack labels used for "
                "fusion fitting or threshold."
            ),
            "per_seed": primary_per_seed,
            "summary": primary_summary,
            "deltas": deltas,
        },
        "secondary_fusions": {
            "note": (
                "SECONDARY exploratory only: reported but can NEVER decide the "
                "E111 verdict; each threshold = 99th percentile of fused benign "
                "val scores, flag uses >=."
            ),
            "rank_average": {
                "description": "Exploratory: 0.5*u_log + 0.5*u_vae on benign-ECDF midranks.",
                "per_seed": secondary_per_seed["rank_average"],
                "summary": secondary_summaries["rank_average"],
            },
            "noisy_or": {
                "description": "Exploratory: noisy-or a + b - a*b on benign-ECDF midranks.",
                "per_seed": secondary_per_seed["noisy_or"],
                "summary": secondary_summaries["noisy_or"],
            },
            "weighted_tail_80_20": {
                "description": (
                    "Exploratory: fixed 80%/20% benign-tail budget Bonferroni "
                    "min-p fusion -min((1-u_vae)/0.80, (1-u_log)/0.20)."
                ),
                "per_seed": secondary_per_seed["weighted_tail_80_20"],
                "summary": secondary_summaries["weighted_tail_80_20"],
            },
            "weighted_tail_95_05": {
                "description": (
                    "Exploratory: fixed 95%/5% benign-tail budget Bonferroni "
                    "min-p fusion -min((1-u_vae)/0.95, (1-u_log)/0.05)."
                ),
                "per_seed": secondary_per_seed["weighted_tail_95_05"],
                "summary": secondary_summaries["weighted_tail_95_05"],
            },
            "raw_standardized_sum": {
                "description": (
                    "Exploratory: sum of per-arm raw anomaly z-scores using "
                    "benign-val mean/std (ddof=0) per seed."
                ),
                "per_seed": secondary_per_seed["raw_standardized_sum"],
                "summary": secondary_summaries["raw_standardized_sum"],
            },
        },
        "gate": {
            "rule": (
                "PASS iff ALL FOUR conditions hold: (a) fusion PRIMARY 4-seed "
                "mean macro AUROC > E110 committed rank-max fusion 0.864336867360532; "
                "(b) fusion PRIMARY mean > E109 committed logdensity subspace macro "
                "AUROC 0.8549288012655353; (c) fusion PRIMARY mean > same-run "
                "standalone 240-epoch LSTM-VAE 4-seed mean macro AUROC; (d) "
                "plateau_verified: all seeds complete 240/240 fixed epochs AND every "
                "seed's best benign-val CE epoch is at least 30 epochs before the "
                "ceiling (best_epoch <= 209; no new benign-val CE minimum in epochs "
                "210-239). SECONDARY fusions are exploratory and cannot decide the "
                "verdict."
            ),
            "fusion_primary_macro_auroc_mean": fusion_mean,
            "fusion_primary_macro_auroc_std": fusion_std,
            "fusion_passed_abc": fusion_passed,
            "condition_a_beats_e110_rank_max": cond_a,
            "condition_b_beats_e109_logdensity": cond_b,
            "condition_c_beats_standalone_vae": cond_c,
            "condition_d_plateau_verified": cond_d,
            "e110_rank_max_fusion_macro_auroc_mean": e110_fusion,
            "e109_logdensity_macro_auroc_mean": e109_logdensity,
            "same_run_standalone_vae_macro_auroc_mean": vae_mean,
            "same_run_standalone_vae_macro_auroc_std": vae_std,
            "plateau_verified": plateau_verified,
            "all_seeds_completed_fixed_budget": all_completed,
            "best_epochs": best_epochs,
            "best_epoch_gaps_to_ceiling": best_epoch_gaps,
            "plateau_window_epochs": PLATEAU_WINDOW,
            "gate_passed": gate_passed,
            "note": note,
        },
        "reproducibility": {
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "e104_unigram_macro_auroc": e104_unigram,
            "unigram_abs_diff": unigram_abs_diff,
            "unigram_tolerance": UNIGRAM_TOL,
            "unigram_matched": unigram_matched,
            "logdensity_macro_auroc": log_macro,
            "e109_logdensity_macro_auroc": e109_logdensity,
            "logdensity_abs_diff": log_abs_diff,
            "logdensity_tolerance": E109_TOL,
            "logdensity_matched": log_matched,
            "determinism_note": (
                "CUDA LSTM training is not bit-reproducible even with the fixed "
                "seed recipe (see E105/E108); exact per-seed values may vary run "
                "to run. The two subspace arms are deterministic."
            ),
        },
    }

    result = _to_native(result)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    sec_bits = " ".join(
        f"{name}={float(secondary_summaries[name]['macro_auroc_mean']):.6f}"
        f"/{float(secondary_summaries[name]['macro_calibrated_tpr_mean']):.4f}"
        for name in secondary_summaries
    )
    print("\n" + "=" * 72)
    print(
        f"E111 rank-max fusion: logdensity={log_macro:.6f} (matched={log_matched}), "
        f"fresh unigram={fresh_unigram_macro:.6f} (matched={unigram_matched})"
    )
    print(
        f"  standalone 240-epoch LSTM-VAE (fixed budget, no early stop): "
        f"mean {vae_mean:.6f} +- {vae_std:.6f} best_epochs={best_epochs} "
        f"epochs_run={epochs_run_list} gaps={best_epoch_gaps} "
        f"plateau_verified={plateau_verified}"
    )
    print(
        f"  PRIMARY rank-max fusion: mean {fusion_mean:.6f} +- {fusion_std:.6f} "
        f"(vs E110 {deltas['vs_e110_rank_max']['mean']:+.6f}, "
        f"vs E109 {deltas['vs_e109_logdensity']['mean']:+.6f}, "
        f"vs VAE {deltas['vs_standalone_vae_same_seed']['mean']:+.6f})"
    )
    print(
        f"  gate conditions: (a) vs E110={cond_a} (b) vs E109={cond_b} "
        f"(c) vs VAE={cond_c} (d) plateau={cond_d} -> "
        f"gate_passed={gate_passed} ({verdict})"
    )
    print(f"  SECONDARY (exploratory, not verdict): {sec_bits}")
    print(f"  wall={wall_time:.1f}s; wrote JSON -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    main()
