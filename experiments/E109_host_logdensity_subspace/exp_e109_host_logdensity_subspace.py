"""E109: full-vocabulary log1p-density host subspace under the clean E104 protocol.

A separate, NEW experiment under the EXACT E104/E105/E106/E107/E108 clean
held-out-family protocol (this script does NOT modify any earlier experiment;
no promotion):

  * Primary arm: a deterministic benign-only subspace detector on a
    log1p-density representation of the FULL benign-train syscall-name
    vocabulary. Vocab is pinned from the 833 benign train traces only
    (`pin_vocab`: V=150 names, plus one UNK bin -> 151 columns). For each trace,
    count tokens per bin (unseen names -> UNK bin), apply log1p to counts, and
    row-normalise by the sum of log1p counts:
        x = log1p(counts) / sum(log1p(counts)).
    Fit BenignSubspaceAnomalyDetector(n_components=8) on the 833 benign train
    traces only; score all 4,372 val_benign traces and all 746 attacks.
    Threshold = 99th percentile of the 4,372 benign val scores; detection flag
    uses `>=`. The representation is deterministic and seed-independent; the
    script repeats the fit/score for seeds (0,1,2,3) to record exact
    reproducibility and reports zero seed spread.

    Why n_components=8: it is the pre-registered convention of the E104/E105/
    E108 unigram baseline subspace, not a sweep maximum. This feature family
    was identified in exploratory diagnostics after E108 (see README honest
    provenance); the primary transform, k=8 and gate are fixed before this
    formal deterministic run. It is a same-split follow-up, not independent
    validation.

  * Reference baseline: fresh unigram 50-D subspace baseline reconstructed
    exactly as E104/E105/E108 (first 50 dims of the 128-D HostFeatureVector,
    BenignSubspaceAnomalyDetector(n_components=8)); run value is verified
    against E104's committed unigram macro AUROC 0.7948576439762051 within
    1e-5 and `matched` is recorded.

Protocol: 833 benign train; all 4,372 val_benign for benign-only
calibration/evaluation; all 746 attacks across six families (Adduser 91,
Hydra_FTP 162, Hydra_SSH 176, Java_Meterpreter 124, Meterpreter 75, Web_Shell
118). NO attack labels are used anywhere in training, feature fitting,
detector fitting, selection or thresholding.

Pre-registered PRIMARY gate (same standalone clean-gate rule as E104):
  PASS iff the 4-seed mean macro AUROC of the PRIMARY log1p-density subspace
  arm exceeds the fresh unigram baseline 0.7948576439762051.
Per-family macro AUROC = unweighted mean over the six families of per-family
AUROC computed with compute_roc_metrics against all 4,372 benign val scores.

Exploratory diagnostics (non-deciding, reported for ceiling/robustness):
dimension sensitivity k in {4,6,8,10,12,14,16} on the same primary features,
and a small set of non-primary representation controls (top-50-frequency
vocabulary scope, sqrt-density transform, raw un-normalized log1p counts,
and the frozen unigram baseline). They cannot change the verdict.

No checkpoints are written; no detection/*.pt or earlier artifact is touched.

Usage (from repo root):
    .\\venv\\Scripts\\python.exe experiments\\E109_host_logdensity_subspace\\exp_e109_host_logdensity_subspace.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from capture.host_feature_extractor import HostFeatureExtractor
from detection.host_features import load_adfa, load_nr_map, pin_vocab, DATA_ROOT
from detection.exp_host_lstm_ae import name_seq
from detection.host_held_out_protocol import (
    BenignSubspaceAnomalyDetector,
    compute_roc_metrics,
)

OUT_JSON = Path(__file__).resolve().parent / "exp_e109_host_logdensity_subspace.json"
E104_JSON = REPO / "experiments" / "E104_host_heldout_gate" / "exp_e104_heldout_gate.json"
E105_JSON = REPO / "experiments" / "E105_host_fusion" / "exp_e105_host_fusion.json"
E106_JSON = REPO / "experiments" / "E106_host_lstm_vae_clean_gate" / "exp_e106_host_lstm_vae_clean_gate.json"
E107_JSON = REPO / "experiments" / "E107_host_lstm_vae_epoch_resolution" / "exp_e107_host_lstm_vae_epoch_resolution.json"
E108_JSON = REPO / "experiments" / "E108_host_fusion_rankmax" / "exp_e108_host_fusion_rankmax.json"

SEEDS = (0, 1, 2, 3)
N_COMPONENTS = 8          # same subspace rank as E104/E105/E108 unigram baseline
UNIGRAM_TOL = 1e-5
E104_UNIGRAM_REF = 0.7948576439762051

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

    Same per-family macro approach as E104/E105/E106/E107/E108: compute_roc_metrics
    per family, mean over the six families; calibrated detection uses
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


def _eval_arm(Xtr, Xval, Xfam, families, n_components):
    det = BenignSubspaceAnomalyDetector(n_components=int(n_components))
    det.fit(Xtr)
    benign_scores = det.score(Xval).astype(np.float64)
    fam_scores = {fam: det.score(Xfam[fam]).astype(np.float64) for fam in families}
    threshold = float(np.percentile(benign_scores, 99.0))
    ev = evaluate_family_metrics(benign_scores, fam_scores, threshold)
    return ev, benign_scores, fam_scores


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


def sqrt_density_features(seqs, vocab, V):
    """Control transform: sqrt counts, row-normalised."""
    out = np.zeros((len(seqs), V + 1), dtype=np.float64)
    for i, seq in enumerate(seqs):
        if not seq:
            continue
        ids = np.fromiter((vocab.get(n, V) for n in seq), dtype=np.int64, count=len(seq))
        counts = np.bincount(ids, minlength=V + 1).astype(np.float64)
        rooted = np.sqrt(counts)
        total = float(rooted.sum())
        if total > 0.0:
            out[i] = rooted / total
    return out.astype(np.float32)


def log_raw_features(seqs, vocab, V):
    """Control transform: raw log1p counts without row normalisation."""
    out = np.zeros((len(seqs), V + 1), dtype=np.float64)
    for i, seq in enumerate(seqs):
        if not seq:
            continue
        ids = np.fromiter((vocab.get(n, V) for n in seq), dtype=np.int64, count=len(seq))
        counts = np.bincount(ids, minlength=V + 1).astype(np.float64)
        out[i] = np.log1p(counts)
    return out.astype(np.float32)


def main():
    t0 = time.time()

    # ------------------------------------------------------------------
    # 0. Read-only references: E104 / E105 / E106 / E107 / E108
    # ------------------------------------------------------------------
    e104 = json.loads(E104_JSON.read_text(encoding="utf-8"))
    e104_unigram = float(e104["gate"]["unigram_baseline_macro_auroc"])
    e104_lstm = float(e104["gate"]["lstm_ae_macro_auroc_mean"])
    e104_gate = bool(e104["gate"]["gate_passed"])

    e105 = json.loads(E105_JSON.read_text(encoding="utf-8"))
    e105_rank_avg = float(
        e105["fusion_rank_average_primary"]["summary"]["macro_auroc_mean"]
    )
    e105_gate = bool(e105["gate"]["gate_passed"])

    e106 = json.loads(E106_JSON.read_text(encoding="utf-8"))
    e106_primary = float(e106["gate"]["primary_macro_auroc_mean"])
    e106_secondary = float(e106["gate"]["secondary_macro_auroc_mean"])
    e106_gate = bool(e106["gate"]["gate_passed"])

    e107 = json.loads(E107_JSON.read_text(encoding="utf-8"))
    e107_vae = float(e107["gate"]["primary_macro_auroc_mean"])
    e107_gate = bool(e107["gate"]["gate_passed"])

    e108 = json.loads(E108_JSON.read_text(encoding="utf-8"))
    e108_fusion = float(e108["gate"]["fusion_primary_macro_auroc_mean"])
    e108_vae = float(e108["gate"]["standalone_vae_macro_auroc_mean"])
    e108_gate = bool(e108["gate"]["gate_passed"])

    print(f"E104 refs: unigram={e104_unigram:.10f} lstm={e104_lstm:.6f} gate={e104_gate}")
    print(f"E105 rank-avg fusion={e105_rank_avg:.6f} gate={e105_gate}")
    print(f"E106 primary={e106_primary:.6f} secondary={e106_secondary:.6f} gate={e106_gate}")
    print(f"E107 VAE={e107_vae:.6f} gate={e107_gate}")
    print(f"E108 rank-max fusion={e108_fusion:.6f} standalone VAE={e108_vae:.6f} gate={e108_gate}")

    # ------------------------------------------------------------------
    # 1. Load traces (exact E104-E108 counts)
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
    # 2. Reference: fresh unigram 50-D subspace baseline (exact E104/E105/E108)
    # ------------------------------------------------------------------
    print("\n[2/5] Reference: fresh unigram 50-D subspace baseline...")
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
    assert X_train_full.shape[1] == 128
    Xtr_1g = X_train_full[:, 0:50]
    Xvb_1g = X_val_full[:, 0:50]
    Xfam_1g = {fam: X_fam_full[fam][:, 0:50] for fam in families}
    uni_ev, _, _ = _eval_arm(Xtr_1g, Xvb_1g, Xfam_1g, families, 8)
    fresh_unigram_macro = float(uni_ev["macro_auroc"])
    unigram_abs_diff = abs(fresh_unigram_macro - e104_unigram)
    unigram_matched = bool(unigram_abs_diff <= UNIGRAM_TOL)
    print(
        f"  fresh unigram macro AUROC={fresh_unigram_macro:.10f} "
        f"(E104 {e104_unigram:.10f}, |diff|={unigram_abs_diff:.2e}, "
        f"matched={unigram_matched})"
    )

    # ------------------------------------------------------------------
    # 3. Primary features: full benign-train-vocabulary log1p density
    # ------------------------------------------------------------------
    print("\n[3/5] Building pinned-vocab log1p-density features...")
    pin = pin_vocab(train_seqs_names)
    vocab = dict(pin["vocab"])
    V = int(pin["V"])
    unk_idx = int(pin["unk_idx"])
    assert V > 0
    assert V == 150 and unk_idx == 50, f"expected V=150 unk_idx=50, got V={V} unk_idx={unk_idx}"
    Xtr_log = log_density_features(train_seqs_names, vocab, V)
    Xvb_log = log_density_features(val_seqs_names, vocab, V)
    Xfam_log = {fam: log_density_features(fam_seqs_names[fam], vocab, V) for fam in families}
    assert Xtr_log.shape[1] == V + 1 == 151
    print(
        f"  vocab V={V} (+UNK bin -> {V + 1} cols), features "
        f"Xtr={Xtr_log.shape} Xvb={Xvb_log.shape}; "
        f"nonzero train cols={int((Xtr_log.sum(axis=0) > 0).sum())}"
    )

    # ------------------------------------------------------------------
    # 4. Primary deterministic arm repeated over seeds (seed-independent)
    # ------------------------------------------------------------------
    print("\n[4/5] PRIMARY: log1p-density subspace (k=8), deterministic seed checks...")
    primary_per_seed = []
    primary_scores = None
    for seed in SEEDS:
        ev, benign_scores, fam_scores = _eval_arm(
            Xtr_log, Xvb_log, Xfam_log, families, N_COMPONENTS
        )
        rec = {
            "seed": int(seed),
            "threshold": float(ev["threshold"]),
            "benign_val_fpr": float(ev["benign_val_fpr"]),
            "benign_val_flagged": int(ev["benign_val_flagged"]),
            "macro_auroc": float(ev["macro_auroc"]),
            "macro_pr_auc": float(ev["macro_pr_auc"]),
            "macro_tpr_at_1pct_fpr": float(ev["macro_tpr_at_1pct_fpr"]),
            "macro_calibrated_tpr": float(ev["macro_calibrated_tpr"]),
            "by_family": ev["by_family"],
        }
        primary_per_seed.append(rec)
        if primary_scores is None:
            primary_scores = (benign_scores, fam_scores, ev)
        else:
            assert np.array_equal(benign_scores, primary_scores[0])
            for fam in families:
                assert np.array_equal(fam_scores[fam], primary_scores[1][fam])
        print(
            f"  seed={seed} thr={rec['threshold']:.8f} macro_auc={rec['macro_auroc']:.6f} "
            f"pr={rec['macro_pr_auc']:.6f} cal_tpr={rec['macro_calibrated_tpr']:.4f} "
            f"benign_fpr={rec['benign_val_fpr']:.4f}"
        )

    def summarize(per_seed):
        fields = [
            "threshold", "benign_val_fpr", "macro_auroc", "macro_pr_auc",
            "macro_tpr_at_1pct_fpr", "macro_calibrated_tpr",
        ]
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

    primary_summary = summarize(primary_per_seed)
    primary_mean = float(primary_summary["macro_auroc_mean"])
    primary_std = float(primary_summary["macro_auroc_std"])
    primary_ev = primary_scores[2]

    # ------------------------------------------------------------------
    # 5. Exploratory non-deciding diagnostics (ceiling / robustness)
    # ------------------------------------------------------------------
    print("\n[5/5] Exploratory non-deciding diagnostics...")
    k_sensitivity = []
    for k in (4, 6, 8, 10, 12, 14, 16):
        ev_k, _, _ = _eval_arm(Xtr_log, Xvb_log, Xfam_log, families, k)
        k_sensitivity.append({
            "n_components": int(k),
            "macro_auroc": float(ev_k["macro_auroc"]),
            "macro_pr_auc": float(ev_k["macro_pr_auc"]),
            "macro_calibrated_tpr": float(ev_k["macro_calibrated_tpr"]),
            "threshold": float(ev_k["threshold"]),
            "benign_val_fpr": float(ev_k["benign_val_fpr"]),
        })
        print(
            f"  [diag] k={k:2d} macro_auc={ev_k['macro_auroc']:.6f} "
            f"pr={ev_k['macro_pr_auc']:.6f} cal_tpr={ev_k['macro_calibrated_tpr']:.4f}"
        )

    # Top-50-frequency vocabulary scope (benign-train column sums; no labels)
    col_sums = np.asarray(Xtr_log, dtype=np.float64).sum(axis=0)
    keep_cols = np.argsort(-col_sums, kind="mergesort")[:50]
    top50_ev, _, _ = _eval_arm(
        Xtr_log[:, keep_cols], Xvb_log[:, keep_cols],
        {fam: Xfam_log[fam][:, keep_cols] for fam in families},
        families, N_COMPONENTS,
    )
    sqrt_tr = sqrt_density_features(train_seqs_names, vocab, V)
    sqrt_vb = sqrt_density_features(val_seqs_names, vocab, V)
    sqrt_fam = {fam: sqrt_density_features(fam_seqs_names[fam], vocab, V) for fam in families}
    sqrt_ev, _, _ = _eval_arm(sqrt_tr, sqrt_vb, sqrt_fam, families, N_COMPONENTS)
    raw_tr = log_raw_features(train_seqs_names, vocab, V)
    raw_vb = log_raw_features(val_seqs_names, vocab, V)
    raw_fam = {fam: log_raw_features(fam_seqs_names[fam], vocab, V) for fam in families}
    raw_ev, _, _ = _eval_arm(raw_tr, raw_vb, raw_fam, families, N_COMPONENTS)

    def _brief(ev):
        return {
            "macro_auroc": float(ev["macro_auroc"]),
            "macro_pr_auc": float(ev["macro_pr_auc"]),
            "macro_calibrated_tpr": float(ev["macro_calibrated_tpr"]),
            "threshold": float(ev["threshold"]),
            "benign_val_fpr": float(ev["benign_val_fpr"]),
        }

    controls = {
        "top50_frequency_vocab_k8": _brief(top50_ev),
        "sqrt_density_k8": _brief(sqrt_ev),
        "log1p_raw_unnormalised_k8": _brief(raw_ev),
    }
    for name, item in controls.items():
        print(
            f"  [diag] {name}: macro_auc={item['macro_auroc']:.6f} "
            f"pr={item['macro_pr_auc']:.6f} cal_tpr={item['macro_calibrated_tpr']:.4f}"
        )

    # ------------------------------------------------------------------
    # 6. Gate + JSON output
    # ------------------------------------------------------------------
    cond_a = bool(primary_mean > e104_unigram)
    gate_passed = bool(cond_a)
    verdict = "PASSES" if gate_passed else "DOES NOT PASS"
    note = (
        f"E109 is a NEW clean-protocol standalone subspace gate test under the "
        f"exact E104/E105/E106/E107/E108 held-out-family protocol; it leaves "
        f"all earlier experiments untouched (E104 gate_passed={e104_gate}, "
        f"E105 gate_passed={e105_gate}, E106 gate_passed={e106_gate}, "
        f"E107 gate_passed={e107_gate}, E108 gate_passed={e108_gate}) and no "
        f"production promotion follows. PRIMARY full-vocab log1p-density "
        f"subspace (k=8) 4-seed mean macro AUROC {primary_mean:.6f} +/- "
        f"{primary_std:.6f} vs fresh unigram {e104_unigram:.10f} -> condition "
        f"a={cond_a} -> gate_passed={gate_passed} ({verdict}). The arm is "
        f"deterministic so all four repeats are identical; same-split follow-up, "
        f"not independent validation. Honest caveat: macro PR-AUC "
        f"{primary_summary['macro_pr_auc_mean']:.6f} and calibrated TPR "
        f"{primary_summary['macro_calibrated_tpr_mean']:.4f} are reported as-is; "
        f"no operating-point dominance over standalone VAE or production "
        f"promotion is claimed."
    )

    wall_time = float(time.time() - t0)
    result = {
        "experiment": "E109_host_logdensity_subspace",
        "title": (
            "E109 - full-vocabulary log1p-density host subspace under the clean "
            "E104 held-out-family protocol."
        ),
        "date": "2026-12-18",
        "description": (
            "Pre-registered deterministic standalone subspace arm: benign-train "
            "pinned full syscall-name vocabulary, counts -> log1p -> row-sum "
            "normalisation, BenignSubspaceAnomalyDetector(n_components=8) fitted "
            "on 833 benign train traces only; evaluated under the exact "
            "E104/E105/E106/E107/E108 clean held-out-family protocol. Separate "
            "experiment; earlier experiments untouched; no promotion."
        ),
        "dataset": "ADFA-LD",
        "protocol": {
            "name": "E104/E105/E106/E107/E108 clean held-out-family protocol",
            "train": "833 benign traces only (no attack traces)",
            "val_benign": (
                "all 4372 val_benign traces used for benign-only calibration and "
                "evaluation"
            ),
            "attacks": (
                "all 746 attacks across six families: Adduser 91, Hydra_FTP 162, "
                "Hydra_SSH 176, Java_Meterpreter 124, Meterpreter 75, Web_Shell 118"
            ),
            "attack_labels": (
                "never used for training, feature fitting, detector fitting, "
                "selection or thresholds"
            ),
            "evaluation": (
                "per-family macro AUROC = mean over six families of AUROC vs all "
                "4372 benign val scores (compute_roc_metrics); threshold = 99th "
                "percentile of benign val scores; detection flag = score >= threshold"
            ),
            "seeds": list(SEEDS),
            "summary_std_ddof": 0,
            "prior_experiments": "E104/E105/E106/E107/E108 remain untouched; no promotion",
        },
        "device": "CPU (NumPy/SVD deterministic; no CUDA or RNG)",
        "wall_time_sec": wall_time,
        "counts": counts,
        "refs": {
            "e104_json": "experiments/E104_host_heldout_gate/exp_e104_heldout_gate.json",
            "e104_unigram_baseline_macro_auroc": e104_unigram,
            "e104_lstm_ae_macro_auroc_mean": e104_lstm,
            "e104_gate_passed": e104_gate,
            "e105_json": "experiments/E105_host_fusion/exp_e105_host_fusion.json",
            "e105_rank_average_fusion_macro_auroc_mean": e105_rank_avg,
            "e105_gate_passed": e105_gate,
            "e106_json": "experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.json",
            "e106_primary_macro_auroc_mean": e106_primary,
            "e106_secondary_macro_auroc_mean": e106_secondary,
            "e106_gate_passed": e106_gate,
            "e107_json": "experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.json",
            "e107_vae_macro_auroc_mean": e107_vae,
            "e107_gate_passed": e107_gate,
            "e108_json": "experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.json",
            "e108_fusion_macro_auroc_mean": e108_fusion,
            "e108_standalone_vae_macro_auroc_mean": e108_vae,
            "e108_gate_passed": e108_gate,
            "note": (
                "All references are read-only; E109 does not modify E104-E108 "
                "and does not promote anything. E104/E106/E107 remain "
                "gate_passed=false; E105/E108 remain their own complementarity "
                "passes only."
            ),
        },
        "hyperparameters": {
            "feature_family": "full-benign-train-vocabulary log1p density",
            "vocab_source": "pin_vocab on benign-train syscall names (V=150; +1 UNK bin -> 151 cols)",
            "V": int(V),
            "unk_idx_name": int(unk_idx),
            "counts_bin_unknown": int(V),
            "transform": "counts -> log1p(counts) -> divide by sum(log1p(counts)) per trace",
            "dtype": "float32",
            "detector": "BenignSubspaceAnomalyDetector(n_components=8, metric='mse')",
            "n_components": N_COMPONENTS,
            "fit_data": "833 benign train traces only",
            "threshold": "99th percentile of 4372 benign val scores; flag >= threshold",
            "selection_note": (
                "n_components=8 matches the E104/E105/E108 unigram baseline rank "
                "convention; feature family explored in pre-formal diagnostics "
                "(see README); transform, k and gate fixed before this run"
            ),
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
        "primary_logdensity_subspace": {
            "description": (
                "PRIMARY (decides the verdict): full benign-train-vocabulary "
                "log1p-density features, BenignSubspaceAnomalyDetector("
                "n_components=8) fitted on 833 benign train traces only; "
                "deterministic and seed-independent; repeated across seeds 0-3 "
                "with exact array equality."
            ),
            "per_seed": primary_per_seed,
            "summary": primary_summary,
            "deltas_vs_fresh_unigram": {
                "macro_auroc_delta_mean": float(primary_mean - e104_unigram),
                "macro_pr_auc_delta_mean": float(
                    primary_summary["macro_pr_auc_mean"] - uni_ev["macro_pr_auc"]
                ),
                "macro_calibrated_tpr_delta_mean": float(
                    primary_summary["macro_calibrated_tpr_mean"] - uni_ev["macro_calibrated_tpr"]
                ),
            },
            "deterministic": True,
            "seed_independent": True,
        },
        "diagnostics_exploratory_non_deciding": {
            "note": (
                "Reported for robustness/ceiling context only; never decides "
                "the E109 verdict."
            ),
            "dimension_sensitivity_k": k_sensitivity,
            "representation_controls_k8": controls,
        },
        "gate": {
            "rule": (
                "PASS iff 4-seed mean macro AUROC of PRIMARY log1p-density "
                "subspace arm > fresh unigram baseline 0.7948576439762051 "
                "(same standalone clean-gate rule as E104)."
            ),
            "primary_macro_auroc_mean": primary_mean,
            "primary_macro_auroc_std": primary_std,
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "fresh_unigram_macro_auroc_ref": e104_unigram,
            "condition_a_primary_beats_fresh_unigram": cond_a,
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
                "E109 arm is deterministic NumPy/SVD; four seed repetitions "
                "produced bit-identical benign and attack score arrays."
            ),
        },
    }

    result = _to_native(result)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print(
        f"E109 log1p-density subspace: macro AUROC {primary_mean:.6f} +/- "
        f"{primary_std:.6f}; PR-AUC {primary_summary['macro_pr_auc_mean']:.6f}; "
        f"cal TPR {primary_summary['macro_calibrated_tpr_mean']:.4f}"
    )
    print(
        f"  fresh unigram macro AUROC={fresh_unigram_macro:.10f} "
        f"(matched={unigram_matched}); gate_passed={gate_passed} (a={cond_a})"
    )
    print(f"  wall={wall_time:.2f}s; wrote JSON -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    main()
