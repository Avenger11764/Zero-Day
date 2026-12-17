"""E107: epoch-resolution test of the LSTM-VAE host candidate (bounded early stopping).

A separate, new clean-protocol experiment under the EXACT E104/E106 held-out-
family protocol (this script does NOT modify E104, E105 or E106):

  * Fresh unigram 50-D subspace baseline (same construction as E104/E106):
    128-D HostFeatureVector (vocab fitted on benign-train syscall names), first
    50 dims, BenignSubspaceAnomalyDetector(n_components=8) fitted on the 833
    benign train traces; expected macro AUROC 0.7948576439762051 (verified
    against E104's JSON within 1e-5).
  * PRIMARY arm (decides the verdict): LSTMVAE(vocab_size=151, embed_dim=32,
    hidden=64, latent=16) imported from detection/exp_host_lstm_vae.py, trained
    with the E106 30-epoch secondary beta ramp FIXED for every epoch
    (`beta = 0.5 * min(1.0, (ep + 1) / 15.0)`, reaching 0.5 at epoch 15 and
    staying 0.5), up to MAX_EPOCHS=120 with bounded early stopping
    (PATIENCE=15, MIN_DELTA=0.001) on benign-only validation CE.

Protocol (identical to E104/E106): train on 833 benign traces; all 4372
val_benign traces for benign evaluation/calibration; all 746 attacks across six
families. Syscall-name tokens, vocab pinned from benign train via pin_vocab
(V=150, unk_idx=50, vocab_size=151 incl PAD), max_len=200, batch 32, Adam
lr=1e-3. Early stopping / epoch selection = deterministic reconstruction CE on
the FIRST 2186 val_benign traces only (same slice as E104/E106); an epoch is a
qualifying improvement iff `val_ce < best_val_ce - MIN_DELTA`; best state
(CPU clone) saved on improvement, patience reset to 0; patience incremented
otherwise; stop when patience >= PATIENCE after that epoch's validation. Best
state always restored before final scoring. No attack labels are used for
early stopping, model selection or threshold. Seeds 0,1,2,3 with set_seed(sd)
from detection.host_ae BEFORE DataLoader and model creation; shuffle=True.

Final evaluation after restoring best state: all 4372 benign val + all 746
attacks scored deterministically (mu decode via score_seqs/model.recon_error).
Threshold = 99th percentile of the 4372 benign val scores; detection flag uses
>=; per-family macro AUROC = mean of six per-family AUROCs vs all 4372 benign
val scores (compute_roc_metrics), identical to E106's evaluate_family_metrics.
No checkpoints are written; no detection/*.pt or E101 artifact is touched.

Pre-registered gate rule:
    PASS iff (a) all 4 seeds early-stopped before MAX_EPOCHS
    (converged_budget = all(early_stopped), no seed truncated) AND
    (b) 4-seed mean macro AUROC > fresh unigram 0.7948576439762051.
If any seed reaches MAX_EPOCHS without early stopping the budget is truncated
(grid_edge_truncated=true) and gate_passed=false regardless of the macro AUROC.

Usage (from repo root):
    .\\venv\\Scripts\\python.exe experiments\\E107_host_lstm_vae_epoch_resolution\\exp_e107_host_lstm_vae_epoch_resolution.py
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

OUT_JSON = Path(__file__).resolve().parent / "exp_e107_host_lstm_vae_epoch_resolution.json"
E104_JSON = REPO / "experiments" / "E104_host_heldout_gate" / "exp_e104_heldout_gate.json"
E106_JSON = REPO / "experiments" / "E106_host_lstm_vae_clean_gate" / "exp_e106_host_lstm_vae_clean_gate.json"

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
MAX_EPOCHS = 120            # pre-registered epoch budget
PATIENCE = 15               # pre-registered early-stopping patience
MIN_DELTA = 0.001           # pre-registered qualifying-improvement margin
UNIGRAM_TOL = 1e-5          # platform drift tolerance vs E104 unigram macro AUROC
E104_UNIGRAM_REF = 0.7948576439762051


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

    Same per-family macro approach as E104/E105/E106 (compute_roc_metrics per
    family, mean over the six families); calibrated detection uses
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
    edge_n = int(sum(1 for r in per_seed if r.get("best_epoch_at_grid_edge")))
    summary["best_epoch_at_grid_edge_count"] = edge_n
    summary["n_early_stopped"] = int(sum(1 for r in per_seed if r.get("early_stopped")))
    summary["n_seeds"] = int(len(per_seed))
    return summary


def run_primary(device, train_ids, val_ids, fam_ids, families, sel_n):
    """Train/evaluate the LSTM-VAE with bounded early stopping over all seeds.

    Deterministic evaluation (mu decode) via score_seqs/model.recon_error;
    benign-only validation CE on the first `sel_n` benign val traces decides
    early stopping and best-state selection (qualifying improvement iff
    val_ce < best_val_ce - MIN_DELTA; strict margin, no attack labels).
    """
    Xtr, Ltr = pad_seqs(train_ids, MAX_LEN)
    Xvb, Lvb = pad_seqs(val_ids, MAX_LEN)
    Xfam_seq = {}
    Lfam_seq = {}
    for fam in families:
        Xf, Lf = pad_seqs(fam_ids[fam], MAX_LEN)
        Xfam_seq[fam] = Xf
        Lfam_seq[fam] = Lf

    sel_n = min(sel_n, len(Xvb))
    Xvb_sel = Xvb[:sel_n]
    Lvb_sel = Lvb[:sel_n]

    per_seed = []
    for seed in SEEDS:
        sd = int(seed)
        # Seed BEFORE DataLoader (shuffle order) and model creation.
        set_seed(sd)
        train_ds = TensorDataset(
            torch.tensor(Xtr, dtype=torch.long),
            torch.tensor(Ltr, dtype=torch.long),
        )
        train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
        # max train token id == V, so vocab_size = V + 1 (0 = PAD).
        model = LSTMVAE(
            vocab_size=int(max(int(v.max()) for v in train_ids) + 1),
            embed_dim=EMBED_DIM, hidden=HIDDEN, latent=LATENT,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR)

        best_val_ce = float("inf")
        best_state = None
        best_epoch = 0
        final_loss = float("nan")
        final_beta = float("nan")
        epochs_run = 0
        patience = 0
        early_stopped = False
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
            epochs_run = ep + 1

            # Benign-only validation reconstruction CE (deterministic mu decode,
            # first 2186 benign val traces only; no attack labels).
            sel_scores = score_seqs(model, Xvb_sel, Lvb_sel, device, batch_size=256)
            val_ce = float(np.mean(sel_scores))
            val_ce_by_epoch.append(val_ce)
            if val_ce < best_val_ce - MIN_DELTA:  # qualifying improvement
                best_val_ce = val_ce
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                best_epoch = ep
                patience = 0
            else:
                patience += 1
            if patience >= PATIENCE:  # checked after completing the epoch's validation
                early_stopped = True
                break

        if best_state is None:  # epochs <= 0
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

        threshold = float(np.percentile(benign_val_scores, 99.0))
        ev = evaluate_family_metrics(benign_val_scores, fam_scores, threshold)
        edge = bool(best_epoch == MAX_EPOCHS - 1)
        rec = {
            "seed": sd,
            "best_epoch": int(best_epoch),
            "epochs_run": int(epochs_run),
            "early_stopped": bool(early_stopped),
            "best_benign_val_ce": float(best_val_ce),
            "val_ce_by_epoch": [float(v) for v in val_ce_by_epoch],
            "final_train_loss": float(final_loss),
            "final_beta": float(final_beta),
            "best_epoch_at_grid_edge": edge,
            "grid_edge_truncated": bool(not early_stopped),
            "threshold": float(threshold),
            "benign_val_fpr": float(ev["benign_val_fpr"]),
            "benign_val_flagged": int(ev["benign_val_flagged"]),
            "macro_auroc": float(ev["macro_auroc"]),
            "macro_pr_auc": float(ev["macro_pr_auc"]),
            "macro_tpr_at_1pct_fpr": float(ev["macro_tpr_at_1pct_fpr"]),
            "macro_calibrated_tpr": float(ev["macro_calibrated_tpr"]),
            "by_family": ev["by_family"],
        }
        per_seed.append(rec)
        print(
            f"  [PRIMARY] seed={sd} best_ep={best_epoch} run={epochs_run}/{MAX_EPOCHS} "
            f"early_stopped={early_stopped} edge={edge} val_ce={best_val_ce:.4f} "
            f"thr={threshold:.6f} macro_auc={rec['macro_auroc']:.4f} "
            f"macro_cal_tpr={rec['macro_calibrated_tpr']:.4f}"
        )

    fields = [
        "best_epoch", "epochs_run", "best_benign_val_ce", "final_train_loss",
        "final_beta", "threshold", "benign_val_fpr",
        "macro_auroc", "macro_pr_auc", "macro_tpr_at_1pct_fpr",
        "macro_calibrated_tpr",
    ]
    summary = summarize_per_seed(per_seed, families, fields)
    return per_seed, summary


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}")

    # ------------------------------------------------------------------
    # 0. Read-only references: E104 (clean gate) and E106 (clean VAE gate)
    # ------------------------------------------------------------------
    e104 = json.loads(E104_JSON.read_text(encoding="utf-8"))
    e104_unigram = float(e104["gate"]["unigram_baseline_macro_auroc"])
    e104_lstm_mean = float(e104["gate"]["lstm_ae_macro_auroc_mean"])
    e104_lstm_std = float(
        e104["options"]["B_lstm_ae_sequence"]["summary"]["macro_auroc_std"]
    )
    e104_lstm_per_seed = [
        {"seed": int(r["seed"]), "macro_auroc": float(r["macro_auroc"])}
        for r in e104["options"]["B_lstm_ae_sequence"]["per_seed"]
    ]
    e106 = json.loads(E106_JSON.read_text(encoding="utf-8"))
    e106_primary_mean = float(e106["gate"]["primary_macro_auroc_mean"])
    e106_primary_std = float(
        e106["primary_20epoch"]["summary"]["macro_auroc_std"]
    )
    e106_secondary_mean = float(e106["gate"]["secondary_macro_auroc_mean"])
    e106_secondary_std = float(
        e106["secondary_30epoch_sensitivity"]["summary"]["macro_auroc_std"]
    )
    e106_gate_passed = bool(e106["gate"]["gate_passed"])
    e104_gate_passed = bool(e104["gate"]["gate_passed"])
    print(
        f"  E104 refs: unigram={e104_unigram:.10f} "
        f"lstm_ae_mean={e104_lstm_mean:.6f}+/-{e104_lstm_std:.6f} "
        f"(gate_passed={e104_gate_passed})"
    )
    print(
        f"  E106 refs: primary 20ep={e106_primary_mean:.6f}+/-{e106_primary_std:.6f} "
        f"secondary 30ep={e106_secondary_mean:.6f}+/-{e106_secondary_std:.6f} "
        f"(gate_passed={e106_gate_passed})"
    )

    # ------------------------------------------------------------------
    # 1. Load traces (exact E104/E106 counts)
    # ------------------------------------------------------------------
    print("\n[1/4] Loading ADFA-LD traces...")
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
    print(f"  counts: {counts}")

    # ------------------------------------------------------------------
    # 2. Fresh unigram 50-D subspace baseline (E104/E105/E106 construction)
    # ------------------------------------------------------------------
    print("\n[2/4] Fresh unigram 50-D subspace baseline...")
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
    print("\n[3/4] Tokenising (syscall names, vocab pinned on benign train)...")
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
    # 4. PRIMARY arm: LSTM-VAE, MAX_EPOCHS with bounded early stopping
    # ------------------------------------------------------------------
    print(
        f"\n[4/4] PRIMARY arm: LSTM-VAE, up to {MAX_EPOCHS} epochs, "
        f"early stopping (patience={PATIENCE}, min_delta={MIN_DELTA}), 4 seeds..."
    )
    primary_per_seed, primary_summary = run_primary(
        device, train_ids, val_ids, fam_ids, families, SELECTION_N,
    )
    primary_mean = float(primary_summary["macro_auroc_mean"])
    primary_std = float(primary_summary["macro_auroc_std"])

    # ------------------------------------------------------------------
    # 5. Pre-registered gate verdict + JSON output
    # ------------------------------------------------------------------
    n_early_stopped = int(sum(1 for r in primary_per_seed if r["early_stopped"]))
    converged_budget = bool(n_early_stopped == len(SEEDS))
    grid_edge_truncated = bool(any(not r["early_stopped"] for r in primary_per_seed))
    mean_exceeds_unigram = bool(primary_mean > fresh_unigram_macro)
    primary_passed = bool(mean_exceeds_unigram)
    # Pre-registered rule: budget must converge AND mean must beat unigram.
    gate_passed = bool(converged_budget and primary_passed)

    best_epochs = [r["best_epoch"] for r in primary_per_seed]
    epochs_run_list = [r["epochs_run"] for r in primary_per_seed]
    edge_seeds = [r["seed"] for r in primary_per_seed if r["best_epoch_at_grid_edge"]]
    truncated_seeds = [r["seed"] for r in primary_per_seed if not r["early_stopped"]]

    if primary_passed:
        mean_state = "EXCEEDS"
    else:
        mean_state = "DOES NOT EXCEED"
    if converged_budget:
        budget_state = "CONVERGED"
    else:
        budget_state = "TRUNCATED"
    note = (
        f"E107 is a NEW clean-protocol epoch-resolution test of the SAME LSTM-VAE "
        f"candidate under the exact E104/E106 held-out-family protocol; it leaves "
        f"E104's historical gate_passed={e104_gate_passed} and E106's "
        f"gate_passed={e106_gate_passed} unchanged, and passing E107 would still "
        f"not be automatic production promotion. Budget check: {n_early_stopped}/4 "
        f"seeds early-stopped before MAX_EPOCHS={MAX_EPOCHS} "
        f"(epochs_run={epochs_run_list}, best epochs={best_epochs}) -> "
        f"budget {budget_state} (converged_budget={converged_budget}, "
        f"grid_edge_truncated={grid_edge_truncated}, truncated seeds="
        f"{truncated_seeds}). Mean check: 4-seed mean macro AUROC "
        f"{primary_mean:.6f} {mean_state} the fresh unigram baseline "
        f"{fresh_unigram_macro:.6f} -> mean_exceeds_unigram="
        f"{mean_exceeds_unigram} (primary_passed={primary_passed}). "
        f"Pre-registered rule: gate_passed = converged_budget AND "
        f"primary_passed -> gate_passed={gate_passed}."
    )

    wall_time = float(time.time() - t0)
    result = {
        "experiment": "E107_host_lstm_vae_epoch_resolution",
        "description": (
            "Pre-registered epoch-resolution test of the LSTM-VAE host candidate "
            "under the exact E104/E106 held-out-family protocol: fresh unigram "
            "50-D subspace baseline, one PRIMARY LSTM-VAE arm with the E106 "
            "30-epoch beta ramp FIXED for every epoch and bounded early stopping "
            "(MAX_EPOCHS=120, PATIENCE=15, MIN_DELTA=0.001) on benign-only "
            "validation CE. Separate experiment; E104, E105 and E106 are "
            "untouched and their historical gate results stand."
        ),
        "dataset": "ADFA-LD",
        "protocol": (
            "E104/E106 clean held-out-family protocol: train 833 benign; all 4372 "
            "val_benign used for benign-only selection/calibration/eval; all 746 "
            "attacks across 6 families; no attack labels for early stopping, "
            "model selection or threshold; early stopping / best-state selection "
            "= deterministic reconstruction CE on the FIRST 2186 val_benign "
            "traces only (qualifying improvement iff val_ce < best_val_ce - "
            "MIN_DELTA, patience reset on improvement), best state restored; "
            "deterministic mu evaluation via score_seqs/model.recon_error; "
            "per-family macro AUROC = mean over six families of AUROC vs all "
            "4372 benign val scores (compute_roc_metrics); threshold = 99th "
            "percentile of benign val scores; detection flag uses score >= "
            "threshold; seeds 0,1,2,3 with set_seed before DataLoader/model "
            "creation; std ddof=0"
        ),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "summary_std_ddof": 0,
        "wall_time_sec": wall_time,
        "counts": counts,
        "references": {
            "e104_json": "experiments/E104_host_heldout_gate/exp_e104_heldout_gate.json",
            "e104_unigram_baseline_macro_auroc": e104_unigram,
            "e104_lstm_ae_macro_auroc_mean": e104_lstm_mean,
            "e104_lstm_ae_macro_auroc_std": e104_lstm_std,
            "e104_lstm_ae_per_seed": e104_lstm_per_seed,
            "e104_gate_passed": e104_gate_passed,
            "e106_json": "experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.json",
            "e106_primary_20epoch_macro_auroc_mean": e106_primary_mean,
            "e106_primary_20epoch_macro_auroc_std": e106_primary_std,
            "e106_secondary_30epoch_macro_auroc_mean": e106_secondary_mean,
            "e106_secondary_30epoch_macro_auroc_std": e106_secondary_std,
            "e106_gate_passed": e106_gate_passed,
            "note": (
                "E104 and E106 are quoted read-only for comparison; their gate "
                "results are unchanged by E107. E106's SECONDARY 30-epoch arm "
                "(0.804889) was sensitivity-only and truncated at the grid edge "
                "(4/4 seeds at epoch 29); E107 is the follow-up that lets the "
                "same recipe run longer with bounded early stopping."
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
            "early_stopping": {
                "max_epochs": MAX_EPOCHS,
                "patience": PATIENCE,
                "min_delta": MIN_DELTA,
                "criterion": (
                    "deterministic reconstruction CE on the first 2186 benign "
                    "val traces; qualifying improvement iff val_ce < best_val_ce "
                    "- MIN_DELTA; on improvement save best state (CPU clone), "
                    "set best epoch, reset patience to 0; otherwise increment "
                    "patience; stop when patience >= PATIENCE after that "
                    "epoch's validation; always restore best state before final "
                    "scoring"
                ),
                "constants_pre_registered": True,
            },
            "selection_benign_val_n": SELECTION_N,
            "eval": "deterministic mu decode (recon_error via score_seqs)",
        },
        "baseline_unigram": {
            "description": (
                "Fresh unigram 50-D subspace baseline (same construction as "
                "E104/E105/E106): 128-D HostFeatureVector (vocab fitted on "
                "benign-train syscall names), first 50 dims, "
                "BenignSubspaceAnomalyDetector(n_components=8) fitted on "
                "benign train; deterministic, seed-independent."
            ),
            **baseline_ev,
        },
        "primary_vae": {
            "description": (
                "PRIMARY (decides the verdict): LSTMVAE(vocab_size=151, "
                "embed_dim=32, hidden=64, latent=16) with the E106 30-epoch "
                "beta ramp FIXED for every epoch (0.5 from epoch 15), up to "
                "MAX_EPOCHS=120 with bounded early stopping (PATIENCE=15, "
                "MIN_DELTA=0.001) on benign-only validation CE over the first "
                "2186 benign val traces; deterministic mu evaluation; "
                "threshold = 99th percentile of all 4372 benign val scores; "
                "flag uses >=. Gate requires converged budget AND 4-seed mean "
                "macro AUROC > fresh unigram macro AUROC."
            ),
            "per_seed": primary_per_seed,
            "summary": primary_summary,
            "best_epochs": best_epochs,
            "epochs_run": epochs_run_list,
            "n_seeds_early_stopped": n_early_stopped,
            "grid_edge_rule": f"best_epoch == MAX_EPOCHS - 1 (== {MAX_EPOCHS - 1})",
        },
        "gate": {
            "rule": (
                "PASS iff (a) all 4 seeds early-stopped before MAX_EPOCHS=120 "
                "(converged_budget = all(early_stopped), no seed truncated) AND "
                "(b) 4-seed mean macro AUROC > fresh unigram macro AUROC "
                "0.7948576439762051; if any seed reaches MAX_EPOCHS without "
                "early stopping, grid_edge_truncated=true and gate_passed=false "
                "regardless of the macro AUROC number"
            ),
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "primary_macro_auroc_mean": primary_mean,
            "primary_macro_auroc_std": primary_std,
            "mean_exceeds_unigram": mean_exceeds_unigram,
            "converged_budget": converged_budget,
            "grid_edge_truncated": grid_edge_truncated,
            "n_seeds_early_stopped": n_early_stopped,
            "primary_passed": primary_passed,
            "gate_passed": gate_passed,
            "note": note,
        },
        "reproducibility": {
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "e104_unigram_macro_auroc": e104_unigram,
            "abs_diff": unigram_abs_diff,
            "tolerance": UNIGRAM_TOL,
            "matched": unigram_matched,
            "determinism_note": (
                "CUDA LSTM training is not bit-reproducible even with the fixed "
                "seed recipe (see E105); exact per-seed values may vary run to "
                "run."
            ),
        },
    }

    result = _to_native(result)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"E107 epoch resolution: fresh unigram macro AUROC = {fresh_unigram_macro:.6f}")
    print(
        f"  PRIMARY LSTM-VAE (max {MAX_EPOCHS} ep, patience {PATIENCE}, "
        f"min_delta {MIN_DELTA}): mean {primary_mean:.6f} +- {primary_std:.6f} "
        f"mean_exceeds_unigram={mean_exceeds_unigram}"
    )
    print(
        f"  budget: {n_early_stopped}/4 seeds early-stopped "
        f"epochs_run={epochs_run_list} best_epochs={best_epochs} "
        f"converged_budget={converged_budget} "
        f"grid_edge_truncated={grid_edge_truncated}"
    )
    print(f"  gate_passed={gate_passed} wall={wall_time:.1f}s")
    print(f"  reproducibility: |diff vs E104 unigram|={unigram_abs_diff:.3e} "
          f"tolerance={UNIGRAM_TOL:g} matched={unigram_matched}")
    print(f"wrote JSON -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    main()
