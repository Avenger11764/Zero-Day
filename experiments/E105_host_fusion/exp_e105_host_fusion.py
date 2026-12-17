"""E105: benign-calibrated fusion of the unigram 50-D subspace baseline and the
E104 LSTM sequence AE under the exact E104 clean held-out-family protocol.

This is a *complementarity* experiment, separate from E104:
  * Unigram arm: 128-D HostFeatureVector (vocab fitted on benign-train syscall
    names), first 50 dims, BenignSubspaceAnomalyDetector(n_components=8) fitted
    on the 833 benign train traces (Person A's unigram baseline).
  * LSTM arm: same recipe as E104 Option B (syscall-name tokens, vocab
    pinned from benign-train, max_len 200, batch 32, lr 1e-3, 20 epochs, best
    state by lowest mean benign reconstruction CE on the FIRST 2186 benign val
    traces, restore best, score all 4372 benign val + all 746 attacks).

Fusion (no attack labels anywhere):
  * PRIMARY (pre-registered): equal-weight average of benign-empirical-CDF
    midranks (ECDF fitted on the 4372 benign val scores of each arm), threshold
    = 99th percentile of fused benign val scores, detection flag uses >=.
  * SECONDARY (exploratory only): Fisher combination of the same
    benign-calibrated p-values p = 1 - u clipped to [0.5/n, 1 - 0.5/n];
    statistic = -2*(log p_unigram + log p_lstm); threshold = 99th percentile of
    benign fused scores, >=. Reported but never decides the verdict.

Diagnostic only (not a gate): benign-only trace-length control,
score = abs(log1p(trace_len) - mean(log1p(benign-train lengths))).

This experiment does NOT modify E104 and does NOT claim E104's standalone
neural gate passes.

Usage:
    python experiments/E105_host_fusion/exp_e105_host_fusion.py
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
from detection.exp_host_lstm_ae import (
    LSTMAutoencoder,
    name_seq,
    pad_seqs,
    score_seqs,
    tokens_to_ids,
)
from detection.host_held_out_protocol import (
    BenignSubspaceAnomalyDetector,
    compute_roc_metrics,
)

OUT_JSON = Path(__file__).resolve().parent / "exp_e105_host_fusion.json"
E104_JSON = REPO / "experiments" / "E104_host_heldout_gate" / "exp_e104_heldout_gate.json"
SEEDS = (0, 1, 2, 3)
PAD_IDX = 0
MAX_LEN = 200
LSTM_EPOCHS = 20
LSTM_SELECTION_N = 2186  # first 2186 benign val traces (deterministic slice)
LSTM_TOL = 0.01           # material mismatch vs E104 standalone LSTM macro AUROC
UNIGRAM_TOL = 1e-5        # platform drift tolerance vs E104 unigram macro AUROC
T_CRIT_N4 = 3.182446305284263  # 95% t critical value for n=4 (df=3)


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

    Same per-family macro approach as E104 (compute_roc_metrics per family,
    mean over the six families); calibrated detection uses `score >= threshold`.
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
    return summary


def ecdf_midranks(benign_scores, x):
    """Benign-empirical-CDF midranks: u = (left + right) / (2n) via searchsorted."""
    s = np.sort(np.asarray(benign_scores, dtype=np.float64))
    n = s.size
    x = np.asarray(x, dtype=np.float64)
    left = np.searchsorted(s, x, side="left")
    right = np.searchsorted(s, x, side="right")
    return (left + right) / (2.0 * n)


def fisher_stat(u_uni, u_lstm, n):
    """Fisher combination of benign-calibrated p-values p = 1 - u."""
    lo, hi = 0.5 / n, 1.0 - 0.5 / n
    p_u = np.clip(1.0 - np.asarray(u_uni, dtype=np.float64), lo, hi)
    p_l = np.clip(1.0 - np.asarray(u_lstm, dtype=np.float64), lo, hi)
    return -2.0 * (np.log(p_u) + np.log(p_l))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}")

    # ------------------------------------------------------------------
    # 0. E104 references (read-only)
    # ------------------------------------------------------------------
    e104 = json.loads(E104_JSON.read_text(encoding="utf-8"))
    e104_unigram = float(e104["gate"]["unigram_baseline_macro_auroc"])
    e104_lstm_mean = float(e104["gate"]["lstm_ae_macro_auroc_mean"])
    e104_lstm_per_seed = {
        int(r["seed"]): float(r["macro_auroc"])
        for r in e104["options"]["B_lstm_ae_sequence"]["per_seed"]
    }
    print(
        f"  E104 refs: unigram={e104_unigram:.10f} "
        f"lstm_mean={e104_lstm_mean:.10f}"
    )

    # ------------------------------------------------------------------
    # 1. Load traces (exact E104 counts)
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
    print(f"  counts: {counts}")

    # ------------------------------------------------------------------
    # 2. Unigram 50-D subspace arm (Person A baseline, fresh)
    # ------------------------------------------------------------------
    print("\n[2/5] Unigram 50-D subspace arm (fresh)...")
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
    # 3. LSTM arm: same recipe as E104 Option B, 4 seeds
    # ------------------------------------------------------------------
    print("\n[3/5] LSTM sequence AE (E104 Option B, 4 seeds)...")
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

    sel_n = min(LSTM_SELECTION_N, len(Xvb_seq))
    Xvb_sel = Xvb_seq[:sel_n]
    Lvb_sel = Lvb_seq[:sel_n]

    lstm_per_seed = []
    fusion_primary_per_seed = []
    fusion_fisher_per_seed = []
    n_benign = len(Xvb_seq)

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

        lstm_benign_val = score_seqs(
            model, Xvb_seq, Lvb_seq, device, batch_size=256
        ).astype(np.float64)
        lstm_fam_scores = {
            fam: score_seqs(
                model, Xfam_seq[fam], Lfam_seq[fam], device, batch_size=256
            ).astype(np.float64)
            for fam in families
        }

        lstm_threshold = float(np.percentile(lstm_benign_val, 99.0))
        lstm_ev = evaluate_family_metrics(lstm_benign_val, lstm_fam_scores, lstm_threshold)
        lstm_rec = {
            "seed": sd,
            "best_epoch": int(best_epoch),
            "epochs_run": int(epochs_run),
            "final_train_loss": float(final_loss),
            "best_benign_val_ce": float(best_val_ce),
            "threshold": float(lstm_threshold),
            "benign_val_fpr": float(lstm_ev["benign_val_fpr"]),
            "benign_val_flagged": int(lstm_ev["benign_val_flagged"]),
            "macro_auroc": float(lstm_ev["macro_auroc"]),
            "macro_pr_auc": float(lstm_ev["macro_pr_auc"]),
            "macro_tpr_at_1pct_fpr": float(lstm_ev["macro_tpr_at_1pct_fpr"]),
            "macro_calibrated_tpr": float(lstm_ev["macro_calibrated_tpr"]),
            "by_family": lstm_ev["by_family"],
        }
        lstm_per_seed.append(lstm_rec)
        print(
            f"  seed={sd} best_ep={best_epoch} run={epochs_run} "
            f"val_ce={best_val_ce:.4f} thr={lstm_threshold:.6f} "
            f"macro_auc={lstm_rec['macro_auroc']:.4f} "
            f"macro_cal_tpr={lstm_rec['macro_calibrated_tpr']:.4f}"
        )

        # --------------------------------------------------------------
        # 4. Benign-calibrated fusion for this seed (no attack labels)
        # --------------------------------------------------------------
        u_uni_ben = ecdf_midranks(uni_benign_val, uni_benign_val)
        u_lstm_ben = ecdf_midranks(lstm_benign_val, lstm_benign_val)
        fused_ben = 0.5 * u_uni_ben + 0.5 * u_lstm_ben
        fused_thr = float(np.percentile(fused_ben, 99.0))
        fused_fam = {
            fam: 0.5 * ecdf_midranks(uni_benign_val, uni_fam_scores[fam])
            + 0.5 * ecdf_midranks(lstm_benign_val, lstm_fam_scores[fam])
            for fam in families
        }
        prim_ev = evaluate_family_metrics(fused_ben, fused_fam, fused_thr)
        prim_rec = {
            "seed": sd,
            "threshold": float(prim_ev["threshold"]),
            "benign_val_fpr": float(prim_ev["benign_val_fpr"]),
            "benign_val_flagged": int(prim_ev["benign_val_flagged"]),
            "macro_auroc": float(prim_ev["macro_auroc"]),
            "macro_pr_auc": float(prim_ev["macro_pr_auc"]),
            "macro_tpr_at_1pct_fpr": float(prim_ev["macro_tpr_at_1pct_fpr"]),
            "macro_calibrated_tpr": float(prim_ev["macro_calibrated_tpr"]),
            "by_family": prim_ev["by_family"],
        }
        fusion_primary_per_seed.append(prim_rec)
        print(
            f"  seed={sd} PRIMARY rank-average fusion: thr={prim_rec['threshold']:.6f} "
            f"macro_auc={prim_rec['macro_auroc']:.4f} "
            f"macro_cal_tpr={prim_rec['macro_calibrated_tpr']:.4f} "
            f"ben_fpr={prim_rec['benign_val_fpr']:.4f}"
        )

        # Secondary exploratory: Fisher combination of the same p-values
        fisher_ben = fisher_stat(u_uni_ben, u_lstm_ben, n_benign)
        fisher_thr = float(np.percentile(fisher_ben, 99.0))
        fisher_fam = {
            fam: fisher_stat(
                ecdf_midranks(uni_benign_val, uni_fam_scores[fam]),
                ecdf_midranks(lstm_benign_val, lstm_fam_scores[fam]),
                n_benign,
            )
            for fam in families
        }
        fish_ev = evaluate_family_metrics(fisher_ben, fisher_fam, fisher_thr)
        fish_rec = {
            "seed": sd,
            "threshold": float(fish_ev["threshold"]),
            "benign_val_fpr": float(fish_ev["benign_val_fpr"]),
            "benign_val_flagged": int(fish_ev["benign_val_flagged"]),
            "macro_auroc": float(fish_ev["macro_auroc"]),
            "macro_pr_auc": float(fish_ev["macro_pr_auc"]),
            "macro_tpr_at_1pct_fpr": float(fish_ev["macro_tpr_at_1pct_fpr"]),
            "macro_calibrated_tpr": float(fish_ev["macro_calibrated_tpr"]),
            "by_family": fish_ev["by_family"],
        }
        fusion_fisher_per_seed.append(fish_rec)
        print(
            f"  seed={sd} SECONDARY Fisher fusion: thr={fish_rec['threshold']:.6f} "
            f"macro_auc={fish_rec['macro_auroc']:.4f} "
            f"macro_cal_tpr={fish_rec['macro_calibrated_tpr']:.4f} "
            f"ben_fpr={fish_rec['benign_val_fpr']:.4f}"
        )

        # Stop BEFORE fusion verdicts if the LSTM arm does not reproduce E104
        lstm_seed_diff = abs(lstm_rec["macro_auroc"] - e104_lstm_per_seed.get(sd, float("nan")))
        print(f"  seed={sd} LSTM vs E104 |diff|={lstm_seed_diff:.6f}")

    # ------------------------------------------------------------------
    # 5. Reproducibility checks vs E104 (standalone LSTM)
    # ------------------------------------------------------------------
    print("\n[4/5] Reproducibility checks vs E104...")
    lstm_summary = summarize_per_seed(
        lstm_per_seed, families,
        ["best_epoch", "epochs_run", "threshold", "benign_val_fpr",
         "macro_auroc", "macro_pr_auc", "macro_tpr_at_1pct_fpr",
         "macro_calibrated_tpr"],
    )
    lstm_macro_mean = float(lstm_summary["macro_auroc_mean"])
    lstm_abs_diff = abs(lstm_macro_mean - e104_lstm_mean)
    lstm_matched = bool(lstm_abs_diff <= LSTM_TOL)
    lstm_seed_diffs = {
        str(sd): abs(float(r["macro_auroc"]) - e104_lstm_per_seed[sd])
        for sd, r in zip(SEEDS, lstm_per_seed)
    }
    print(
        f"  LSTM macro AUROC mean={lstm_macro_mean:.10f} "
        f"(E104 {e104_lstm_mean:.10f}, |diff|={lstm_abs_diff:.6f}, "
        f"tolerance={LSTM_TOL}, matched={lstm_matched})"
    )
    for sd, d in lstm_seed_diffs.items():
        print(f"    seed {sd}: |diff| vs E104 = {d:.6f}")
    if not lstm_matched:
        print(
            "STOP: standalone LSTM macro AUROC differs materially from E104 "
            f"(|diff|={lstm_abs_diff:.6f} > {LSTM_TOL}). Likely causes: different "
            "random-seed path, library/CUDA nondeterminism beyond tolerance, or an "
            "accidental change to the E104 Option B recipe (vocab pinning, "
            "max_len=200, batch=32, lr=1e-3, 20 epochs, first-2186 benign-val "
            "selection, best-state restore). No fusion verdict is reported."
        )
        sys.exit(2)

    # Fresh unigram vs E104 (warning only; recorded in JSON)
    if not unigram_matched:
        print(
            f"  NOTE: fresh unigram |diff|={unigram_abs_diff:.3e} exceeds "
            f"{UNIGRAM_TOL:g} platform-drift tolerance."
        )

    # ------------------------------------------------------------------
    # 6. Summaries: primary / secondary fusion + trace-length control
    # ------------------------------------------------------------------
    print("\n[5/5] Summaries and diagnostics...")
    core_fields = ["threshold", "benign_val_fpr", "macro_auroc", "macro_pr_auc",
                   "macro_tpr_at_1pct_fpr", "macro_calibrated_tpr"]
    primary_summary = summarize_per_seed(fusion_primary_per_seed, families, core_fields)
    fisher_summary = summarize_per_seed(fusion_fisher_per_seed, families, core_fields)
    primary_mean = float(primary_summary["macro_auroc_mean"])
    fisher_mean = float(fisher_summary["macro_auroc_mean"])

    # Per-seed delta: primary fusion macro AUROC minus fresh unigram macro AUROC
    deltas = [float(r["macro_auroc"]) - fresh_unigram_macro
              for r in fusion_primary_per_seed]
    delta_mean, delta_std = _mean_std(deltas)
    delta_half = T_CRIT_N4 * delta_std / np.sqrt(len(deltas))
    delta_ci = [delta_mean - delta_half, delta_mean + delta_half]
    print(
        f"  primary delta vs fresh unigram per seed: "
        + ", ".join(f"{d:+.4f}" for d in deltas)
    )
    print(
        f"  delta mean={delta_mean:+.6f} std(ddof=0)={delta_std:.6f} "
        f"95% t-CI (n=4, t={T_CRIT_N4}) = [{delta_ci[0]:+.6f}, {delta_ci[1]:+.6f}]"
    )

    # Benign-only trace-length control (diagnostic, not a gate)
    train_loglen = np.log1p(np.array([len(t["seq"]) for t in train_traces],
                                     dtype=np.float64))
    mu_loglen = float(np.mean(train_loglen))
    len_benign_val = np.abs(
        np.log1p(np.array([len(t["seq"]) for t in val_b_traces], dtype=np.float64))
        - mu_loglen
    )
    len_fam_scores = {
        fam: np.abs(
            np.log1p(np.array([len(t["seq"]) for t in fam_traces[fam]],
                              dtype=np.float64))
            - mu_loglen
        )
        for fam in families
    }
    len_threshold = float(np.percentile(len_benign_val, 99.0))
    len_ev = evaluate_family_metrics(len_benign_val, len_fam_scores, len_threshold)
    print(
        f"  trace-length control: macro AUROC={len_ev['macro_auroc']:.4f} "
        f"(per-family: "
        + ", ".join(f"{f}={len_ev['by_family'][f]['auroc']:.4f}" for f in families)
        + ")"
    )

    # ------------------------------------------------------------------
    # 7. Gate verdict + JSON output
    # ------------------------------------------------------------------
    primary_passed = bool(primary_mean > fresh_unigram_macro)
    secondary_passed = bool(fisher_mean > fresh_unigram_macro)
    gate_passed = bool(primary_passed)  # gate = PRIMARY only

    if primary_passed:
        note = (
            f"PRIMARY rank-average fusion PASSES the complementarity gate: mean "
            f"macro AUROC {primary_mean:.6f} > fresh unigram baseline "
            f"{fresh_unigram_macro:.6f} (per-seed deltas "
            + ", ".join(f"{d:+.4f}" for d in deltas)
            + f"; mean {delta_mean:+.4f}, std {delta_std:.4f}, 95% t-CI "
            f"[{delta_ci[0]:+.4f}, {delta_ci[1]:+.4f}], n=4). This is a "
            f"complementarity result only: E104's standalone-neural gate REMAINS "
            f"FAILED (E104 LSTM standalone {e104_lstm_mean:.6f} < unigram "
            f"{e104_unigram:.6f}); this experiment does not modify E104 and is "
            f"NOT a clean zero-day gate pass for a standalone neural arm. The "
            f"secondary Fisher fusion (exploratory) mean={fisher_mean:.6f} "
            f"(passed={secondary_passed}) does not decide the verdict."
        )
    else:
        note = (
            f"PRIMARY rank-average fusion does NOT beat the fresh unigram "
            f"baseline: mean macro AUROC {primary_mean:.6f} <= "
            f"{fresh_unigram_macro:.6f} (per-seed deltas "
            + ", ".join(f"{d:+.4f}" for d in deltas)
            + f"; mean {delta_mean:+.4f}, std {delta_std:.4f}, 95% t-CI "
            f"[{delta_ci[0]:+.4f}, {delta_ci[1]:+.4f}], n=4). NEGATIVE for the "
            f"fusion complementarity claim. E104's standalone-neural gate also "
            f"remains FAILED. The secondary Fisher fusion (exploratory) "
            f"mean={fisher_mean:.6f} (passed={secondary_passed}) does not "
            f"decide the verdict."
        )

    wall_time = float(time.time() - t0)
    result = {
        "experiment": "E105_host_fusion",
        "description": (
            "Benign-calibrated fusion (ECDF midrank average, primary; Fisher "
            "combination, secondary exploratory) of Person A's 50-D unigram "
            "subspace baseline and the E104 LSTM sequence AE under the exact "
            "E104 clean held-out-family protocol; separate complementarity "
            "experiment, E104 untouched."
        ),
        "dataset": "ADFA-LD",
        "protocol": (
            "E104 clean held-out-family protocol: train 833 benign; all 4372 "
            "val_benign used for benign-only selection/calibration/eval; all 746 "
            "attacks across 6 families; no attack labels for epoch selection, "
            "fusion fitting, or threshold; per-family macro AUROC = mean over "
            "six families of AUROC vs all 4372 benign val scores "
            "(compute_roc_metrics); thresholds = 99th percentile of benign val "
            "scores; detection flag uses score >= threshold; fusion ECDFs fitted "
            "on benign val scores only; seeds 0,1,2,3; std ddof=0"
        ),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "summary_std_ddof": 0,
        "wall_time_sec": wall_time,
        "counts": counts,
        "references": {
            "e104_json": "experiments/E104_host_heldout_gate/exp_e104_heldout_gate.json",
            "e104_unigram_baseline_macro_auroc": e104_unigram,
            "e104_lstm_macro_auroc_mean": e104_lstm_mean,
        },
        "baseline_unigram": {
            "description": (
                "Person A unigram 50-D subspace baseline, fresh run: 128-D "
                "HostFeatureVector (vocab fitted on benign-train syscall names), "
                "first 50 dims, BenignSubspaceAnomalyDetector(n_components=8) "
                "fitted on benign train; deterministic, seed-independent."
            ),
            **baseline_ev,
        },
        "lstm_standalone": {
            "description": (
                "Same recipe as E104 Option B: LSTM sequence AE on "
                "syscall-name tokens, vocab pinned from benign-train names, "
                "max_len=200, batch=32, lr=1e-3, 20 epochs, best state by "
                "lowest mean benign reconstruction CE on the first 2186 benign "
                "val traces only, restore best state, score all 4372 benign val "
                "and all 746 attacks; seeds 0,1,2,3."
            ),
            "per_seed": lstm_per_seed,
            "summary": lstm_summary,
        },
        "fusion_rank_average_primary": {
            "description": (
                "PRIMARY (pre-registered): equal-weight average of "
                "benign-empirical-CDF midranks. Per arm and seed, ECDF fitted "
                "on all 4372 benign val scores; u = (left + right) / (2n) via "
                "searchsorted; fused = 0.5*u_unigram + 0.5*u_lstm; threshold = "
                "99th percentile of fused benign val scores; flag uses >=. No "
                "attack labels used for fusion fitting or threshold."
            ),
            "per_seed": fusion_primary_per_seed,
            "summary": primary_summary,
        },
        "fusion_fisher_secondary_exploratory": {
            "description": (
                "SECONDARY (exploratory only, does not decide the verdict): "
                "Fisher combination of the same benign-calibrated p-values "
                "p = 1 - u clipped to [0.5/n, 1 - 0.5/n]; statistic = "
                "-2*(log p_unigram + log p_lstm); threshold = 99th percentile "
                "of benign fused scores; flag uses >=."
            ),
            "per_seed": fusion_fisher_per_seed,
            "summary": fisher_summary,
        },
        "diagnostics": {
            "trace_length_control": {
                "description": (
                    "Benign-only trace-length control (diagnostic only, not a "
                    "gate): score = abs(log1p(trace_len) - mean(log1p(benign-"
                    "train lengths))); threshold = 99th percentile of benign "
                    "val scores; flag uses >=."
                ),
                "benign_train_mean_log1p_length": mu_loglen,
                **len_ev,
            },
            "primary_delta_vs_fresh_unigram": {
                "description": (
                    "Per-seed primary fusion macro AUROC minus fresh unigram "
                    "macro AUROC; mean, population std (ddof=0), and 95% t "
                    "confidence interval for n=4 (t=3.182446305284263). Not a "
                    "significance claim beyond that CI."
                ),
                "per_seed_delta": deltas,
                "mean": delta_mean,
                "std_ddof0": delta_std,
                "t_critical_n4": T_CRIT_N4,
                "ci95": [float(delta_ci[0]), float(delta_ci[1])],
            },
        },
        "gate": {
            "rule": (
                "primary (rank-average) fusion mean macro AUROC > fresh unigram "
                "macro AUROC; gate_passed = primary_passed only (secondary "
                "Fisher is exploratory and cannot decide the verdict)"
            ),
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "primary_fusion_macro_auroc_mean": primary_mean,
            "primary_passed": primary_passed,
            "secondary_fusion_macro_auroc_mean": fisher_mean,
            "secondary_passed": secondary_passed,
            "gate_passed": gate_passed,
            "note": note,
        },
        "reproducibility": {
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "e104_unigram_macro_auroc": e104_unigram,
            "unigram_abs_diff": unigram_abs_diff,
            "unigram_tolerance": UNIGRAM_TOL,
            "unigram_matched_e104": unigram_matched,
            "lstm_macro_auroc_mean": lstm_macro_mean,
            "e104_lstm_macro_auroc_mean": e104_lstm_mean,
            "lstm_abs_diff": lstm_abs_diff,
            "lstm_tolerance": LSTM_TOL,
            "lstm_matched_e104": lstm_matched,
            "lstm_per_seed_abs_diff_vs_e104": lstm_seed_diffs,
            "note": (
                "Standalone LSTM macro AUROC must match E104 within 0.01 "
                "(script stops otherwise); fresh unigram must match E104 within "
                "1e-5 platform drift."
            ),
        },
    }

    result = _to_native(result)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"E105 fusion: fresh unigram macro AUROC = {fresh_unigram_macro:.6f}")
    print(
        f"  LSTM standalone: mean {lstm_macro_mean:.6f} "
        f"+- {float(lstm_summary['macro_auroc_std']):.6f} "
        f"(E104 {e104_lstm_mean:.6f}, |diff|={lstm_abs_diff:.6f})"
    )
    print(
        f"  PRIMARY rank-average fusion: mean {primary_mean:.6f} "
        f"+- {float(primary_summary['macro_auroc_std']):.6f} "
        f"passed={primary_passed}"
    )
    print(
        f"  SECONDARY Fisher (exploratory): mean {fisher_mean:.6f} "
        f"+- {float(fisher_summary['macro_auroc_std']):.6f} "
        f"passed={secondary_passed}"
    )
    print(
        f"  trace-length control (diagnostic): macro AUROC "
        f"{len_ev['macro_auroc']:.6f}"
    )
    print(
        f"  delta primary-unigram: mean {delta_mean:+.6f} "
        f"std {delta_std:.6f} 95% t-CI [{delta_ci[0]:+.6f}, {delta_ci[1]:+.6f}]"
    )
    print(f"  gate_passed={gate_passed} (primary only) wall={wall_time:.1f}s")
    print(f"wrote JSON -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    main()
