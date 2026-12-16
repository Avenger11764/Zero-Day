"""E104: Week-8 D1 held-out-family gate for host anomaly detection.

Compares Person A's held-out-family subspace baselines (unigram 50-D and rich
128-D SVD) against two benign-only neural detectors trained by us under the
exact same protocol:
  * Option A: 128-D HostAutoencoder SAE (bottleneck 4, same architecture as E96)
  * Option B: LSTM sequence AE (syscall-name tokens, same architecture as E98)

Protocol: train on 833 benign traces; all 4372 val_benign traces are used for
benign validation/calibration and benign-side evaluation; all 746 attacks
across 6 held-out families are scored. Threshold = 99th percentile of benign
val scores (scoring uses >= consistently). No attack labels are used for model
selection or thresholding.

Usage:
    python experiments/E104_host_heldout_gate/exp_e104_heldout_gate.py
"""
from __future__ import annotations

import contextlib
import io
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
from detection.host_ae import HostAutoencoder, HostScaler, set_seed
from detection.exp_host_lstm_ae import (
    LSTMAutoencoder,
    name_seq,
    pad_seqs,
    score_seqs,
    tokens_to_ids,
)
from detection.host_held_out_protocol import (
    compute_roc_metrics,
    run_held_out_protocol,
)

OUT_JSON = Path(__file__).resolve().parent / "exp_e104_heldout_gate.json"
SEEDS = (0, 1, 2, 3)
PAD_IDX = 0
MAX_LEN = 200
LSTM_EPOCHS = 20
LSTM_SELECTION_N = 2186  # first 2186 benign val traces (deterministic slice)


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


def evaluate_family_metrics(
    benign_val_scores,
    family_scores_by_family,
    threshold,
    fpr_calibration_scores=None,
):
    """Evaluate each family's attack scores against ALL benign validation scores.

    Uses compute_roc_metrics (same as Person A's protocol) for direct
    comparability. Calibrated detection uses `score >= threshold` (matching
    Person A's calibrated detected count / >= convention) consistently.

    Returns dict with per-family metrics, macro means over families, and
    benign_val_fpr (fraction of benign val traces >= threshold).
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
    out = {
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
    if fpr_calibration_scores is not None:
        out["fpr_calibration_note"] = (
            "benign_val_fpr computed on benign_val_scores (same pool as calibration)"
        )
    return out


def _mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(np.std(arr, ddof=0))


def summarize_per_seed(per_seed, families):
    fields = [
        "best_epoch",
        "epochs_run",
        "threshold",
        "benign_val_fpr",
        "macro_auroc",
        "macro_pr_auc",
        "macro_tpr_at_1pct_fpr",
        "macro_calibrated_tpr",
    ]
    summary = {}
    for f in fields:
        m, s = _mean_std([r[f] for r in per_seed])
        summary[f"{f}_mean"] = m
        summary[f"{f}_std"] = s
    # Per-family mean/std AUROC across seeds
    per_family = {}
    for fam in families:
        vals = [r["by_family"][fam]["auroc"] for r in per_seed]
        m, s = _mean_std(vals)
        per_family[fam] = {"auroc_mean": m, "auroc_std": s}
    summary["per_family_mean_auroc"] = {
        fam: float(per_family[fam]["auroc_mean"]) for fam in families
    }
    summary["per_family_auroc"] = per_family
    return summary


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}")

    # ------------------------------------------------------------------
    # 1. Person A subspace baselines (suppress stdout, do NOT write file)
    # ------------------------------------------------------------------
    print("\n[1/3] Running Person A held-out protocol baselines...")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        person_a = run_held_out_protocol(DATA_ROOT, output_file=None)
    person_a_baselines = _to_native({
        "macro_metrics": person_a.get("macro_metrics", {}),
        "thresholds": person_a.get("thresholds", {}),
        "by_family": person_a.get("by_family", {}),
    })
    unigram_macro_auroc = float(
        person_a_baselines["macro_metrics"]["unigram_baseline_macro_auroc"]
    )
    rich_macro_auroc = float(
        person_a_baselines["macro_metrics"]["rich_context_128d_macro_auroc"]
    )
    print(
        f"  Person A macro AUROC: unigram={unigram_macro_auroc:.4f} "
        f"rich128d_svd={rich_macro_auroc:.4f}"
    )

    # ------------------------------------------------------------------
    # 2. Load traces & build 128-D features + LSTM token arrays
    # ------------------------------------------------------------------
    print("\n[2/3] Loading ADFA-LD traces and extracting features...")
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

    # 128-D features (same extractor defaults as Person A / E96: 49+20)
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
    print(
        f"  features: X_train={X_train.shape} X_val_b={X_val_b.shape} "
        f"vocab={len(extractor.vocab)} bigram={len(extractor.bigram_vocab)}"
    )

    # ------------------------------------------------------------------
    # 3. Option A: 128-D HostAutoencoder SAE, 4 seeds, benign-only selection
    # ------------------------------------------------------------------
    print("\n[3/3a] Option A: 128-D HostAutoencoder SAE (4 seeds)...")
    Xtr_t = torch.tensor(X_train, dtype=torch.float32)
    Xval_b_t = torch.tensor(X_val_b, dtype=torch.float32)
    Xfam_t = {fam: torch.tensor(X_fam[fam], dtype=torch.float32) for fam in families}

    sae_per_seed = []
    for seed in SEEDS:
        sd = int(seed)
        set_seed(sd)
        scaler = HostScaler(log=True).fit(Xtr_t)
        Xn = scaler.transform(Xtr_t).to(device)
        Xvb_scaled = scaler.transform(Xval_b_t).to(device)
        model = HostAutoencoder(input_dim=128, bottleneck=4).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        lf = nn.MSELoss()

        best_val_mse = float("inf")
        best_state = None
        best_epoch = 0
        no_improve = 0
        final_loss = float("nan")
        epochs_run = 0
        patience = 8
        max_epochs = 40

        for ep in range(max_epochs):
            model.train()
            opt.zero_grad()
            loss = lf(model(Xn), Xn)
            loss.backward()
            opt.step()
            final_loss = float(loss.item())
            epochs_run = ep + 1

            # Benign-only validation reconstruction MSE (no attack labels)
            model.eval()
            with torch.no_grad():
                val_mse = float(
                    model.anomaly_score(Xvb_scaled).mean().item()
                )
            if val_mse < best_val_mse - 1e-12:
                best_val_mse = val_mse
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                best_epoch = ep
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                break

        if best_state is None:
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()

        with torch.no_grad():
            benign_val_scores = (
                model.anomaly_score(Xvb_scaled).cpu().numpy().astype(np.float64)
            )
            fam_scores = {}
            for fam in families:
                Xf = scaler.transform(Xfam_t[fam]).to(device)
                fam_scores[fam] = (
                    model.anomaly_score(Xf).cpu().numpy().astype(np.float64)
                )

        threshold = float(np.percentile(benign_val_scores, 99.0))
        ev = evaluate_family_metrics(
            benign_val_scores, fam_scores, threshold,
            fpr_calibration_scores=benign_val_scores,
        )
        rec = {
            "seed": sd,
            "best_epoch": int(best_epoch),
            "epochs_run": int(epochs_run),
            "final_train_loss": float(final_loss),
            "best_benign_val_mse": float(best_val_mse),
            "threshold": float(threshold),
            "benign_val_fpr": float(ev["benign_val_fpr"]),
            "benign_val_flagged": int(ev["benign_val_flagged"]),
            "macro_auroc": float(ev["macro_auroc"]),
            "macro_pr_auc": float(ev["macro_pr_auc"]),
            "macro_tpr_at_1pct_fpr": float(ev["macro_tpr_at_1pct_fpr"]),
            "macro_calibrated_tpr": float(ev["macro_calibrated_tpr"]),
            "by_family": ev["by_family"],
        }
        sae_per_seed.append(rec)
        print(
            f"  seed={sd} best_ep={best_epoch} run={epochs_run} "
            f"val_mse={best_val_mse:.6f} thr={threshold:.6f} "
            f"macro_auc={rec['macro_auroc']:.4f} macro_cal_tpr={rec['macro_calibrated_tpr']:.4f}"
        )

    sae_summary = summarize_per_seed(sae_per_seed, families)
    sae_macro_mean = float(sae_summary["macro_auroc_mean"])

    # ------------------------------------------------------------------
    # 4. Option B: LSTM sequence AE, 4 seeds, benign-only selection
    # ------------------------------------------------------------------
    print("\n[3/3b] Option B: LSTM sequence AE (4 seeds)...")
    pin = pin_vocab(train_seqs_names)
    vocab = dict(pin["vocab"])
    V = int(pin["V"])
    unk_idx = int(pin["unk_idx"])
    vocab_size = V + 1  # 0 = PAD, names -> 1..V
    assert V > 0, "empty training vocabulary"

    def to_ids(trace):
        return tokens_to_ids(name_seq(trace, nr), vocab, unk_idx)

    train_ids = [to_ids(t) for t in train_traces]
    max_train_id = max(int(a.max()) for a in train_ids if a.size)
    assert max_train_id == V, f"max token id {max_train_id} != V {V}"

    Xtr_seq, Ltr_seq = pad_seqs(train_ids, MAX_LEN)
    Xvb_seq, Lvb_seq = pad_seqs([to_ids(t) for t in val_b_traces], MAX_LEN)
    Xfam_seq = {}
    Lfam_seq = {}
    for fam in families:
        Xf, Lf = pad_seqs([to_ids(t) for t in fam_traces[fam]], MAX_LEN)
        Xfam_seq[fam] = Xf
        Lfam_seq[fam] = Lf
    print(
        f"  tokens: vocab V={V} vocab_size={vocab_size} unk_idx={unk_idx} "
        f"Xtr={Xtr_seq.shape} Xval_b={Xvb_seq.shape}"
    )

    # Fixed benign-only validation subset for epoch selection
    sel_n = min(LSTM_SELECTION_N, len(Xvb_seq))
    Xvb_sel = Xvb_seq[:sel_n]
    Lvb_sel = Lvb_seq[:sel_n]

    lstm_per_seed = []
    for seed in SEEDS:
        sd = int(seed)
        set_seed(sd)
        train_ds = TensorDataset(
            torch.tensor(Xtr_seq, dtype=torch.long),
            torch.tensor(Ltr_seq, dtype=torch.long),
        )
        train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
        model = LSTMAutoencoder(vocab_size).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)

        best_val_ce = float("inf")
        best_state = None
        best_epoch = 0
        final_loss = float("nan")
        epochs_run = 0

        for ep in range(LSTM_EPOCHS):
            model.train()
            total_loss = 0.0
            n_batches = 0
            for xb, lb in train_dl:
                xb, lb = xb.to(device), lb.to(device)
                logits, _ = model(xb, lb)
                _, _, out_v = logits.shape
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, out_v),
                    xb.reshape(-1),
                    reduction="mean",
                    ignore_index=PAD_IDX,
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += float(loss.item())
                n_batches += 1
            final_loss = total_loss / max(n_batches, 1)
            epochs_run = ep + 1

            # Benign-only validation reconstruction CE (no attack labels)
            sel_scores = score_seqs(model, Xvb_sel, Lvb_sel, device, batch_size=256)
            val_ce = float(np.mean(sel_scores))
            if val_ce < best_val_ce:
                best_val_ce = val_ce
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                best_epoch = ep

        if best_state is None:
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()

        benign_val_scores = score_seqs(
            model, Xvb_seq, Lvb_seq, device, batch_size=256
        ).astype(np.float64)
        fam_scores = {
            fam: score_seqs(
                model, Xfam_seq[fam], Lfam_seq[fam], device, batch_size=256
            ).astype(np.float64)
            for fam in families
        }

        threshold = float(np.percentile(benign_val_scores, 99.0))
        ev = evaluate_family_metrics(
            benign_val_scores, fam_scores, threshold,
            fpr_calibration_scores=benign_val_scores,
        )
        rec = {
            "seed": sd,
            "best_epoch": int(best_epoch),
            "epochs_run": int(epochs_run),
            "final_train_loss": float(final_loss),
            "best_benign_val_ce": float(best_val_ce),
            "threshold": float(threshold),
            "benign_val_fpr": float(ev["benign_val_fpr"]),
            "benign_val_flagged": int(ev["benign_val_flagged"]),
            "macro_auroc": float(ev["macro_auroc"]),
            "macro_pr_auc": float(ev["macro_pr_auc"]),
            "macro_tpr_at_1pct_fpr": float(ev["macro_tpr_at_1pct_fpr"]),
            "macro_calibrated_tpr": float(ev["macro_calibrated_tpr"]),
            "by_family": ev["by_family"],
        }
        lstm_per_seed.append(rec)
        print(
            f"  seed={sd} best_ep={best_epoch} run={epochs_run} "
            f"val_ce={best_val_ce:.4f} thr={threshold:.6f} "
            f"macro_auc={rec['macro_auroc']:.4f} macro_cal_tpr={rec['macro_calibrated_tpr']:.4f}"
        )

    lstm_summary = summarize_per_seed(lstm_per_seed, families)
    lstm_macro_mean = float(lstm_summary["macro_auroc_mean"])

    # ------------------------------------------------------------------
    # 5. Gate verdict + JSON output
    # ------------------------------------------------------------------
    sae_passed = bool(sae_macro_mean > unigram_macro_auroc)
    lstm_passed = bool(lstm_macro_mean > unigram_macro_auroc)
    gate_passed = bool(sae_passed or lstm_passed)
    if sae_macro_mean >= lstm_macro_mean:
        best_arm = "A_128d_sae"
    else:
        best_arm = "B_lstm_ae_sequence"

    if gate_passed:
        note = (
            f"Gate PASSED: at least one benign-only neural arm exceeds the unigram "
            f"baseline macro AUROC ({unigram_macro_auroc:.4f}): "
            f"SAE mean={sae_macro_mean:.4f} (passed={sae_passed}), "
            f"LSTM AE mean={lstm_macro_mean:.4f} (passed={lstm_passed}). "
            f"On the unchanged held-out-family protocol (all 4372 benign val traces, "
            f"all 746 attacks across 6 families), the rich 128-D SVD baseline is "
            f"{rich_macro_auroc:.4f}."
        )
    else:
        note = (
            f"Gate FAILED: neither benign-only neural arm exceeds the unigram "
            f"baseline macro AUROC ({unigram_macro_auroc:.4f}): "
            f"SAE mean={sae_macro_mean:.4f}, LSTM AE mean={lstm_macro_mean:.4f}. "
            f"Reported honestly; no attack labels were used for epoch selection "
            f"or threshold."
        )

    wall_time = float(time.time() - t0)
    result = {
        "experiment": "E104_host_heldout_gate",
        "description": (
            "Week-8 D1 held-out-family gate: Person A subspace baselines vs "
            "128-D SAE (Option A) vs LSTM sequence AE (Option B), 4 seeds, "
            "benign-only selection/threshold."
        ),
        "dataset": "ADFA-LD",
        "protocol": (
            "held-out-family zero-day protocol: train 833 benign; val_benign 4372 "
            "(calibration + benign eval); all 746 attacks across 6 families; "
            "threshold 99th pct benign val; macro AUROC = mean per-family AUROC "
            "vs all 4372 benign val; no attack labels used for model selection "
            "or threshold; detection flag uses score >= threshold consistently"
        ),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "summary_std_ddof": 0,
        "wall_time_sec": wall_time,
        "counts": counts,
        "person_a_subspace_baselines": person_a_baselines,
        "options": {
            "A_128d_sae": {
                "description": (
                    "128-D HostAutoencoder SAE (bottleneck 4, 128->64->32->16->4 "
                    "->16->32->64->128, HostScaler(log=True)), benign-only training "
                    "on 833 traces, best epoch selected by lowest benign validation "
                    "reconstruction MSE on all 4372 val_benign traces (no attack labels)."
                ),
                "selection_criterion": (
                    "lowest benign validation reconstruction MSE (no attack labels)"
                ),
                "selection_detail": (
                    "Full-batch training, up to 40 epochs, early stop patience=8 on "
                    "no improvement of mean benign-val reconstruction MSE; best state "
                    "restored (strict improvement, earlier tie kept); threshold = "
                    "99th percentile of benign val scores after restoring best state."
                ),
                "hyperparameters": {
                    "input_dim": 128,
                    "bottleneck": 4,
                    "hidden": 64,
                    "scaler": "HostScaler(log=True) fitted on benign train only",
                    "optimizer": "Adam",
                    "lr": 1e-3,
                    "weight_decay": 1e-4,
                    "loss": "MSELoss",
                    "batch": "full-batch (833)",
                    "max_epochs": 40,
                    "early_stop_patience": 8,
                    "seeds": list(SEEDS),
                    "selection_benign_val_n": int(len(val_b_traces)),
                },
                "per_seed": sae_per_seed,
                "summary": sae_summary,
            },
            "B_lstm_ae_sequence": {
                "description": (
                    "LSTM autoencoder on syscall-name token sequences (embed 32, "
                    "hidden 64, latent 32, max_len 200, batch 32, lr 1e-3, masked "
                    "cross-entropy ignore_index=0), vocab pinned from benign-train "
                    "names; benign-only training for fixed 20 epochs with best state "
                    "selected by lowest benign validation reconstruction CE on the "
                    "first 2186 benign val traces (deterministic slice, no attack "
                    "labels). Eval deterministic (AE, no sampling); all 4372 benign "
                    "val and all 746 attacks scored after restoring best state."
                ),
                "selection_criterion": (
                    "lowest benign validation reconstruction CE on first 2186 "
                    "benign val traces (no attack labels)"
                ),
                "selection_detail": (
                    "Fixed 20 epochs; strict improvement on mean benign-val CE over "
                    "first 2186 val_benign traces, earlier tie kept; best state "
                    "restored before final scoring; threshold = 99th percentile of "
                    "all 4372 benign val scores after restoring best state."
                ),
                "hyperparameters": {
                    "tokens": "syscall names",
                    "vocab_size": int(vocab_size),
                    "V": int(V),
                    "unk_idx": int(unk_idx),
                    "embed_dim": 32,
                    "hidden": 64,
                    "latent": 32,
                    "max_len": MAX_LEN,
                    "batch": 32,
                    "lr": 1e-3,
                    "epochs": LSTM_EPOCHS,
                    "loss": "masked cross-entropy (ignore_index=0)",
                    "optimizer": "Adam",
                    "seeds": list(SEEDS),
                    "selection_benign_val_n": int(sel_n),
                },
                "per_seed": lstm_per_seed,
                "summary": lstm_summary,
            },
        },
        "gate": {
            "rule": "mean macro AUROC > unigram_baseline_macro_auroc",
            "unigram_baseline_macro_auroc": float(unigram_macro_auroc),
            "sae_macro_auroc_mean": float(sae_macro_mean),
            "sae_passed": bool(sae_passed),
            "lstm_ae_macro_auroc_mean": float(lstm_macro_mean),
            "lstm_ae_passed": bool(lstm_passed),
            "gate_passed": bool(gate_passed),
            "best_arm_by_macro": best_arm,
            "note": note,
        },
        "references": {
            "e96": "experiments/E96_host_sae_128d/exp_e96_sae_128d.json",
            "e98": "experiments/E98_host_lstm_ae/exp_e98_lstm_ae.json",
        },
    }

    result = _to_native(result)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"E104 gate: unigram baseline macro AUROC = {unigram_macro_auroc:.4f}")
    print(f"  rich 128-D SVD baseline macro AUROC   = {rich_macro_auroc:.4f}")
    print(
        f"  Option A SAE: macro AUROC {sae_summary['macro_auroc_mean']:.4f} "
        f"+- {sae_summary['macro_auroc_std']:.4f} | "
        f"thr {sae_summary['threshold_mean']:.6f} | "
        f"cal TPR {sae_summary['macro_calibrated_tpr_mean']:.4f} | "
        f"passed={sae_passed}"
    )
    print(
        f"  Option B LSTM AE: macro AUROC {lstm_summary['macro_auroc_mean']:.4f} "
        f"+- {lstm_summary['macro_auroc_std']:.4f} | "
        f"thr {lstm_summary['threshold_mean']:.6f} | "
        f"cal TPR {lstm_summary['macro_calibrated_tpr_mean']:.4f} | "
        f"passed={lstm_passed}"
    )
    print(f"  gate_passed={gate_passed} best_arm={best_arm} wall={wall_time:.1f}s")
    print(f"wrote JSON -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    main()
