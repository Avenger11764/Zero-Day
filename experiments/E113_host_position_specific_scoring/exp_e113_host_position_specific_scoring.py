"""E113: Position-specific scoring / Combined Anomaly Detection (CoAD)
under the exact clean E104 held-out-family protocol.

A separate, NEW pre-registered method test (this script does NOT modify any
earlier experiment; no production promotion):

Question: Under the E104 clean held-out-family protocol, does the strongest
published ADFA-LD method - Shamim et al. (2025), "Integrating system calls
and position-specific scoring for enhanced anomaly detection in Internet of
Things environments", Computers & Security 158, 104613 - beat the fresh
unigram baseline, and does it approach the same-split subspace/fusion ceiling?

Published method implemented here (Shamim et al. 2025, Sections 4.2-4.5):
  * Fixed 350-symbol host syscall ID space (IDs 0..349; the paper scales the
    content matrices to 350x350). This is fixed host metadata, not a
    train-only vocabulary and uses no attack labels. It preserves the
    ascending numeric ordering of content vectors even for calls unseen in
    benign training.
  * Content vectors v = distinct syscall IDs in a trace sorted ascending.
    PFM[c, j] counts training traces whose sorted content vector has call c
    at position j (1-based). Algorithm 1:
        PPM = PFM / N                    (N = 833 benign train traces)
        PWM = log10(PPM / b_c)           (b_c = training row count)
    PSS_v(v) = sum_j PWM[c_j, j]         (paper Eq. 4).
  * Structure PWM over raw syscall sequence positions, aligned at sequence
    start, with width = maximum benign-train trace length (the paper's
    unambiguous max-length single-pass path; it also mentions an
    average-length segmented path but does not fully specify aggregation).
    PFM and PPM use the same formulas; PSS_s(s) = sum_j PWM[c_j, j]
    (paper Eq. 5). Positions beyond the training width are unseen positions.
  * Length thresholds: for every training trace length group l, T(l) =
    minimum training PSS in that length group. For a query length, T is
    linearly interpolated between bracketing training lengths (paper Eq. 6)
    and clamped to the nearest endpoint outside the training length range.
  * Paper binary rule: normal iff PSS >= T(l); anomaly iff PSS < T(l).
    CAD uses PSS_v, SAD uses PSS_s, and CoAD flags anomaly iff either component
    is anomalous (paper Eq. 7-9).

Numerical deviation required for ranking (fixed before the formal run):
  The paper's PWM shows -inf for a zero-count cell. -inf makes AUROC ties
  degenerate, so zero-count cells for a benign-seen symbol receive the
  minimum finite PWM value in that matrix; rows of symbols with zero
  benign-training background receive that value minus 1.0 (one log10 unit
  worse). All floors are computed from benign training data only. This is a
  finite numerical surrogate for the paper's -inf, not a tuned parameter.
  A pre-registered floor-sensitivity diagnostic shifts the zero-cell floor
  by +/-1.0 (non-deciding).

Primary ranking scores (higher = more anomalous; fixed before the run):
  * CAD: T_v(l_v) - PSS_v
  * SAD: T_s(l_s) - PSS_s
  * CoAD (PRIMARY): max(CAD margin, SAD margin)
These are the signed distances to the paper's length-specific thresholds;
positive means the paper rule would label the trace anomalous. Ranking AUROC
is computed on these continuous margins. The clean-protocol detection
threshold is the 99th percentile of the benign validation margin; flag uses
`>=`, exactly as E104-E112. Paper-style threshold FPR/TPR (margin > 0) is
reported as a non-deciding diagnostic because Shamim et al. used 10-fold CV
over the 833 normal ADFA-LD traces rather than this 833-train / 4,372-val
held-out benign split.

Protocol (exact E104/E105/E106/E107/E108/E109/E110/E111/E112 contract):
  * Training: 833 benign ADFA-LD traces only.
  * Benign validation/evaluation: all 4,372 val_benign traces.
  * Attacks: all 746 attacks across six families (Adduser 91, Hydra_FTP 162,
    Hydra_SSH 176, Java_Meterpreter 124, Meterpreter 75, Web_Shell 118);
    evaluation only. NO attack labels are used for PFM/PWM fitting,
    thresholds, floors, interpolation or any selection.
  * Per-family macro AUROC = unweighted mean over six families, each AUROC
    computed against all 4,372 benign val scores with compute_roc_metrics.
  * Threshold for flags = 99th percentile of the 4,372 benign val scores
    for that arm; flag uses `>=`.
  * Seeds 0,1,2,3: method is deterministic, so repeated fits/scores are
    asserted bit-identical and reported with zero seed spread.

Pre-registered PRIMARY gate (same standalone rule as E104/E109):
  PASS iff the CoAD primary macro AUROC exceeds the fresh unigram 50-D
  baseline 0.7948576439762051. The fresh unigram baseline is recomputed from
  scratch and checked against E104 within 1e-5. This is a deterministic
  single-arm gate; CAD and SAD are reported components, not the primary arm.
  If CoAD PASSES the unigram gate, its standing relative to E109's subspace
  (0.854929) and E111's same-split fusion ceiling (0.864535) is reported
  honestly as a scope caveat, not hidden.

Exploratory / non-deciding diagnostics:
  * Raw `-PSS_v`, `-PSS_s`, and OR-style `max(-PSS_v, -PSS_s)` ranking.
  * Paper-style training-min thresholds: benign val FPR and macro attack
    detection rate under `PSS < T(l)`.
  * Finite-floor sensitivity: zero-cell floor shifted by -1.0 and +1.0 log10
    units (unseen row remains floor - 1.0).
  * Per-family performance for CAD, SAD, and CoAD.

No checkpoints are written; no detection/*.pt or earlier artifact is touched.

Usage (from repo root):
    .\\venv\\Scripts\\python.exe experiments\\E113_host_position_specific_scoring\\exp_e113_host_position_specific_scoring.py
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
from detection.exp_host_lstm_ae import name_seq
from detection.host_features import load_adfa, load_nr_map, DATA_ROOT
from detection.host_held_out_protocol import (
    BenignSubspaceAnomalyDetector,
    compute_roc_metrics,
)

OUT_JSON = Path(__file__).resolve().parent / "exp_e113_host_position_specific_scoring.json"
E104_JSON = REPO / "experiments" / "E104_host_heldout_gate" / "exp_e104_heldout_gate.json"
E105_JSON = REPO / "experiments" / "E105_host_fusion" / "exp_e105_host_fusion.json"
E106_JSON = REPO / "experiments" / "E106_host_lstm_vae_clean_gate" / "exp_e106_host_lstm_vae_clean_gate.json"
E107_JSON = REPO / "experiments" / "E107_host_lstm_vae_epoch_resolution" / "exp_e107_host_lstm_vae_epoch_resolution.json"
E108_JSON = REPO / "experiments" / "E108_host_fusion_rankmax" / "exp_e108_host_fusion_rankmax.json"
E109_JSON = REPO / "experiments" / "E109_host_logdensity_subspace" / "exp_e109_host_logdensity_subspace.json"
E110_JSON = REPO / "experiments" / "E110_host_fusion_logdensity" / "exp_e110_host_fusion_logdensity.json"
E111_JSON = REPO / "experiments" / "E111_host_vae_budget_plateau" / "exp_e111_host_vae_budget_plateau.json"
E112_JSON = REPO / "experiments" / "E112_host_train_scale_curve" / "exp_e112_host_train_scale_curve.json"

HOST_SYSCALLS = 350  # paper's 350x350 host syscall matrix, IDs 0..349
N_TRAIN = 833
N_VAL_BENIGN = 4372
N_ATTACK = 746
SEEDS = (0, 1, 2, 3)
N_COMPONENTS_UNIGRAM = 8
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


def _mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(np.std(arr, ddof=0))


def _seq_ids(seq):
    ids = np.asarray(seq, dtype=np.int64)
    if ids.size == 0:
        return ids
    if int(ids.min()) < 0 or int(ids.max()) >= HOST_SYSCALLS:
        raise ValueError(
            f"syscall id outside fixed 0..{HOST_SYSCALLS - 1} host set: "
            f"min={int(ids.min())} max={int(ids.max())}"
        )
    return ids


# ---------------------------------------------------------------------------
# PSS model construction and scoring (Shamim et al. 2025, Algorithm 1/Eqs 1-5)
# ---------------------------------------------------------------------------
def build_pss_matrix(train_seqs, kind, floor_delta=0.0):
    """Build content or structure PSS PWM from benign training sequences only.

    kind='content': PFM shape (350, 350), positions are ranks in sorted unique
                    content vector; query score sums positions 1..|unique|.
    kind='structure': PFM shape (350, max_train_len), positions are raw
                      trace positions; query scores positions 1..len (tail
                      beyond training width uses unseen-position floors).
    """
    if kind not in ("content", "structure"):
        raise ValueError(f"unknown PSS kind: {kind}")
    n_train = len(train_seqs)
    if kind == "content":
        width = HOST_SYSCALLS
        pfm = np.zeros((HOST_SYSCALLS, width), dtype=np.int64)
        for seq in train_seqs:
            u = np.unique(_seq_ids(seq))
            if u.size:
                pfm[u, np.arange(u.size)] += 1
        query_kind = "content"
    else:
        width = max(len(seq) for seq in train_seqs)
        pfm = np.zeros((HOST_SYSCALLS, width), dtype=np.int64)
        for seq in train_seqs:
            ids = _seq_ids(seq)
            if ids.size:
                pfm[ids, np.arange(ids.size)] += 1
        query_kind = "structure"

    row_b = pfm.sum(axis=1).astype(np.float64)
    ppm = pfm.astype(np.float64) / float(n_train)
    denom = np.maximum(row_b, 1.0)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.log10(ppm / denom)

    positive = pfm > 0
    min_finite = float(raw[positive].min())
    max_finite = float(raw[positive].max())
    floor_zero = float(min_finite + floor_delta)
    floor_unseen = float(floor_zero - 1.0)
    seen = row_b > 0.0

    # Paper shows -inf for zero PPM. Use the pre-registered finite floor.
    pwm = np.where(
        positive,
        raw,
        np.where(seen[:, None], floor_zero, floor_unseen),
    ).astype(np.float64)
    return {
        "kind": kind,
        "query_kind": query_kind,
        "pwm": pwm,
        "width": int(width),
        "seen": seen,
        "row_b": row_b,
        "pfm": pfm,
        "n_train": int(n_train),
        "n_seen_symbols": int(seen.sum()),
        "n_positive_cells": int(positive.sum()),
        "min_finite_pwm": min_finite,
        "max_finite_pwm": max_finite,
        "floor_zero": floor_zero,
        "floor_unseen": floor_unseen,
        "floor_delta": float(floor_delta),
    }


def score_pss(seq, model):
    """PSS similarity score for one trace (higher = more normal)."""
    ids = _seq_ids(seq)
    pwm = model["pwm"]
    width = model["width"]
    seen = model["seen"]
    floor_zero = model["floor_zero"]
    floor_unseen = model["floor_unseen"]

    if model["kind"] == "content":
        u = np.unique(ids)
        if u.size == 0:
            return 0.0
        # Content vectors are at most the 350-symbol host alphabet.
        return float(pwm[u, np.arange(u.size)].sum())

    # Structure: positions beyond the benign-training max width are unseen.
    length = int(ids.size)
    if length == 0:
        return 0.0
    if length <= width:
        return float(pwm[ids, np.arange(length)].sum())
    head = float(pwm[ids[:width], np.arange(width)].sum())
    tail_ids = ids[width:]
    tail = np.where(seen[tail_ids], floor_zero, floor_unseen)
    return float(head + tail.sum())


def score_pss_many(seqs, model):
    return np.asarray([score_pss(s, model) for s in seqs], dtype=np.float64)


def content_lengths(seqs):
    return np.asarray(
        [int(np.unique(_seq_ids(s)).size) for s in seqs], dtype=np.int64
    )


def structure_lengths(seqs):
    return np.asarray([len(s) for s in seqs], dtype=np.int64)


def build_length_thresholds(train_scores, train_lengths):
    """T(l) = min training PSS in each exact training-length group."""
    by_length = {}
    for score, length in zip(train_scores, train_lengths):
        length = int(length)
        score = float(score)
        if length not in by_length or score < by_length[length]:
            by_length[length] = score
    lengths = np.asarray(sorted(by_length.keys()), dtype=np.float64)
    thresholds = np.asarray([by_length[int(l)] for l in lengths], dtype=np.float64)
    return lengths, thresholds


def threshold_at_lengths(lengths, thresholds, query_lengths):
    """Linear interpolation of length thresholds; clamp outside train range."""
    return np.interp(
        np.asarray(query_lengths, dtype=np.float64),
        np.asarray(lengths, dtype=np.float64),
        np.asarray(thresholds, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Metrics (same conventions as E104-E112)
# ---------------------------------------------------------------------------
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


def evaluate_ranking_only(benign_val_scores, family_scores_by_family):
    """Threshold-free macro AUROC/PR ranking metrics for a scalar score."""
    benign_val_scores = np.asarray(benign_val_scores, dtype=np.float64)
    by_family = {}
    for fam in sorted(family_scores_by_family.keys()):
        fam_scores = np.asarray(family_scores_by_family[fam], dtype=np.float64)
        y = np.concatenate([
            np.zeros(len(benign_val_scores), dtype=int),
            np.ones(len(fam_scores), dtype=int),
        ])
        scores = np.concatenate([benign_val_scores, fam_scores])
        m = compute_roc_metrics(y, scores)
        by_family[fam] = {
            "trace_count": int(len(fam_scores)),
            "auroc": float(m["auroc"]),
            "pr_auc": float(m.get("pr_auc", 0.0)),
            "tpr_at_1pct_fpr": float(m.get("tpr_at_1pct_fpr", 0.0)),
        }

    def _mean(field):
        vals = [by_family[f][field] for f in by_family]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "macro_auroc": _mean("auroc"),
        "macro_pr_auc": _mean("pr_auc"),
        "macro_tpr_at_1pct_fpr": _mean("tpr_at_1pct_fpr"),
        "by_family": by_family,
    }


def paper_threshold_binary_metrics(benign_val_margin, family_margins_by_family):
    """Paper rule: anomaly iff margin = T - PSS > 0 (PSS < T, strict)."""
    benign_val_margin = np.asarray(benign_val_margin, dtype=np.float64)
    by_family = {}
    for fam in sorted(family_margins_by_family.keys()):
        fam_margins = np.asarray(family_margins_by_family[fam], dtype=np.float64)
        flagged = int(np.sum(fam_margins > 0.0))
        by_family[fam] = {
            "trace_count": int(len(fam_margins)),
            "detected_traces": flagged,
            "paper_threshold_tpr": float(np.mean(fam_margins > 0.0)) if len(fam_margins) else 0.0,
        }
    macro_tpr = float(np.mean([v["paper_threshold_tpr"] for v in by_family.values()]))
    return {
        "rule": "paper rule: anomaly iff PSS < T(length) (margin > 0; ties normal)",
        "benign_val_fpr": float(np.mean(benign_val_margin > 0.0)),
        "benign_val_flagged": int(np.sum(benign_val_margin > 0.0)),
        "n_benign_val": int(len(benign_val_margin)),
        "macro_attack_detection_rate": macro_tpr,
        "by_family": by_family,
    }


def fresh_unigram_baseline(train_traces, val_traces, fam_traces, nr, families):
    """Fresh unigram 50-D subspace baseline reconstructed exactly as E104/E109."""
    train_names = [name_seq(t, nr) for t in train_traces]
    val_names = [name_seq(t, nr) for t in val_traces]
    fam_names = {
        fam: [name_seq(t, nr) for t in fam_traces[fam]] for fam in families
    }
    extractor = HostFeatureExtractor()
    extractor.fit_vocab(train_names)
    X_tr = np.stack([
        extractor.extract_from_trace_numbers(t["seq"], nr) for t in train_traces
    ]).astype(np.float32)[:, 0:50]
    X_vb = np.stack([
        extractor.extract_from_trace_numbers(t["seq"], nr) for t in val_traces
    ]).astype(np.float32)[:, 0:50]
    X_fam = {
        fam: np.stack([
            extractor.extract_from_trace_numbers(t["seq"], nr)
            for t in fam_traces[fam]
        ]).astype(np.float32)[:, 0:50]
        for fam in families
    }
    det = BenignSubspaceAnomalyDetector(n_components=N_COMPONENTS_UNIGRAM)
    det.fit(X_tr)
    benign_scores = det.score(X_vb).astype(np.float64)
    fam_scores = {fam: det.score(X_fam[fam]).astype(np.float64) for fam in families}
    threshold = float(np.percentile(benign_scores, 99.0))
    ev = evaluate_family_metrics(benign_scores, fam_scores, threshold)
    return ev, benign_scores, fam_scores


def run_seed(train_seqs, val_seqs, fam_seqs, families, seed, floor_delta=0.0):
    """Build PWMs, score all splits, derive thresholds and arm margins."""
    content_model = build_pss_matrix(train_seqs, "content", floor_delta=floor_delta)
    structure_model = build_pss_matrix(train_seqs, "structure", floor_delta=floor_delta)

    train_pss_v = score_pss_many(train_seqs, content_model)
    val_pss_v = score_pss_many(val_seqs, content_model)
    fam_pss_v = {fam: score_pss_many(fam_seqs[fam], content_model) for fam in families}

    train_pss_s = score_pss_many(train_seqs, structure_model)
    val_pss_s = score_pss_many(val_seqs, structure_model)
    fam_pss_s = {fam: score_pss_many(fam_seqs[fam], structure_model) for fam in families}

    train_len_v = content_lengths(train_seqs)
    val_len_v = content_lengths(val_seqs)
    fam_len_v = {fam: content_lengths(fam_seqs[fam]) for fam in families}

    train_len_s = structure_lengths(train_seqs)
    val_len_s = structure_lengths(val_seqs)
    fam_len_s = {fam: structure_lengths(fam_seqs[fam]) for fam in families}

    tv_lengths, tv_thresholds = build_length_thresholds(train_pss_v, train_len_v)
    ts_lengths, ts_thresholds = build_length_thresholds(train_pss_s, train_len_s)

    # Continuous signed margins to the paper's length-specific thresholds.
    cad_val = threshold_at_lengths(tv_lengths, tv_thresholds, val_len_v) - val_pss_v
    cad_fam = {
        fam: threshold_at_lengths(tv_lengths, tv_thresholds, fam_len_v[fam])
        - fam_pss_v[fam]
        for fam in families
    }
    sad_val = threshold_at_lengths(ts_lengths, ts_thresholds, val_len_s) - val_pss_s
    sad_fam = {
        fam: threshold_at_lengths(ts_lengths, ts_thresholds, fam_len_s[fam])
        - fam_pss_s[fam]
        for fam in families
    }
    coad_val = np.maximum(cad_val, sad_val)
    coad_fam = {fam: np.maximum(cad_fam[fam], sad_fam[fam]) for fam in families}

    return {
        "seed": int(seed),
        "content_model": content_model,
        "structure_model": structure_model,
        "train_pss_v": train_pss_v,
        "val_pss_v": val_pss_v,
        "fam_pss_v": fam_pss_v,
        "train_pss_s": train_pss_s,
        "val_pss_s": val_pss_s,
        "fam_pss_s": fam_pss_s,
        "train_len_v": train_len_v,
        "val_len_v": val_len_v,
        "fam_len_v": fam_len_v,
        "train_len_s": train_len_s,
        "val_len_s": val_len_s,
        "fam_len_s": fam_len_s,
        "tv_lengths": tv_lengths,
        "tv_thresholds": tv_thresholds,
        "ts_lengths": ts_lengths,
        "ts_thresholds": ts_thresholds,
        "margins": {
            "CAD": {"val": cad_val, "fam": cad_fam},
            "SAD": {"val": sad_val, "fam": sad_fam},
            "CoAD": {"val": coad_val, "fam": coad_fam},
        },
    }


def evaluate_arms(result, families):
    """Apply clean 99th-percentile threshold + paper-style binary diagnostic."""
    arm_records = {}
    for arm in ("CAD", "SAD", "CoAD"):
        val_scores = result["margins"][arm]["val"]
        fam_scores = result["margins"][arm]["fam"]
        threshold = float(np.percentile(val_scores, 99.0))
        ev = evaluate_family_metrics(val_scores, fam_scores, threshold)
        paper_bin = paper_threshold_binary_metrics(val_scores, fam_scores)
        rec = dict(ev)
        rec["paper_style_threshold_diagnostic"] = paper_bin
        arm_records[arm] = rec
    return arm_records


def main():
    t0 = time.time()

    # ------------------------------------------------------------------
    # 0. Read-only references
    # ------------------------------------------------------------------
    e104 = json.loads(E104_JSON.read_text(encoding="utf-8"))
    e104_unigram = float(e104["gate"]["unigram_baseline_macro_auroc"])
    e104_lstm = float(e104["gate"]["lstm_ae_macro_auroc_mean"])
    e104_gate = bool(e104["gate"]["gate_passed"])

    e105 = json.loads(E105_JSON.read_text(encoding="utf-8"))
    e105_rank_avg = float(e105["fusion_rank_average_primary"]["summary"]["macro_auroc_mean"])
    e105_gate = bool(e105["gate"]["gate_passed"])

    e106 = json.loads(E106_JSON.read_text(encoding="utf-8"))
    e106_primary = float(e106["gate"]["primary_macro_auroc_mean"])
    e106_gate = bool(e106["gate"]["gate_passed"])

    e107 = json.loads(E107_JSON.read_text(encoding="utf-8"))
    e107_vae = float(e107["gate"]["primary_macro_auroc_mean"])
    e107_gate = bool(e107["gate"]["gate_passed"])

    e108 = json.loads(E108_JSON.read_text(encoding="utf-8"))
    e108_fusion = float(e108["gate"]["fusion_primary_macro_auroc_mean"])
    e108_vae = float(e108["gate"]["standalone_vae_macro_auroc_mean"])
    e108_gate = bool(e108["gate"]["gate_passed"])

    e109 = json.loads(E109_JSON.read_text(encoding="utf-8"))
    e109_subspace = float(
        e109["primary_logdensity_subspace"]["summary"]["macro_auroc_mean"]
    )
    e109_gate = bool(e109["gate"]["gate_passed"])

    e110 = json.loads(E110_JSON.read_text(encoding="utf-8"))
    e110_fusion = float(e110["gate"]["fusion_primary_macro_auroc_mean"])
    e110_gate = bool(e110["gate"]["gate_passed"])

    e111 = json.loads(E111_JSON.read_text(encoding="utf-8"))
    e111_fusion = float(e111["gate"]["fusion_primary_macro_auroc_mean"])
    e111_gate = bool(e111["gate"]["gate_passed"])

    e112 = json.loads(E112_JSON.read_text(encoding="utf-8"))
    e112_gate_obj = e112.get("gate", {})
    e112_verdict = str(e112_gate_obj.get("verdict", e112.get("verdict", "PARTIAL")))
    e112_gate = bool(e112_gate_obj.get("gate_passed", e112.get("gate_passed", False)))

    print(f"E104 refs: unigram={e104_unigram:.10f} lstm={e104_lstm:.6f} gate={e104_gate}")
    print(f"E105 rank-avg fusion={e105_rank_avg:.6f} gate={e105_gate}")
    print(f"E106 primary={e106_primary:.6f} gate={e106_gate}")
    print(f"E107 VAE={e107_vae:.6f} gate={e107_gate}")
    print(f"E108 rank-max fusion={e108_fusion:.6f} standalone VAE={e108_vae:.6f} gate={e108_gate}")
    print(f"E109 log1p subspace={e109_subspace:.6f} gate={e109_gate}")
    print(f"E110 log1p fusion={e110_fusion:.6f} gate={e110_gate}")
    print(f"E111 240-ep fusion={e111_fusion:.6f} gate={e111_gate}")
    print(f"E112 verdict={e112_verdict} gate={e112_gate}")

    # ------------------------------------------------------------------
    # 1. Load traces (exact E104-E112 counts)
    # ------------------------------------------------------------------
    print("\n[1/6] Loading ADFA-LD traces...")
    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    train_traces = [t for t in traces if t["split"] == "train"]
    val_traces = [t for t in traces if t["split"] == "val_benign"]
    attack_traces = [t for t in traces if t["split"] == "attack"]
    families = sorted(set(t["family"] for t in attack_traces if t["family"] is not None))
    assert len(train_traces) == N_TRAIN, f"expected {N_TRAIN} train, got {len(train_traces)}"
    assert len(val_traces) == N_VAL_BENIGN, f"expected {N_VAL_BENIGN} val, got {len(val_traces)}"
    assert len(attack_traces) == N_ATTACK, f"expected {N_ATTACK} attack, got {len(attack_traces)}"
    fam_traces = {fam: [t for t in attack_traces if t["family"] == fam] for fam in families}
    counts = {
        "n_train": int(len(train_traces)),
        "n_val_benign": int(len(val_traces)),
        "n_attack": int(len(attack_traces)),
        "families": {fam: int(len(fam_traces[fam])) for fam in families},
    }
    assert counts["families"] == EXPECTED_FAMILIES, (
        f"family counts {counts['families']} != pre-registered {EXPECTED_FAMILIES}"
    )

    train_seqs = [t["seq"] for t in train_traces]
    val_seqs = [t["seq"] for t in val_traces]
    fam_seqs = {fam: [t["seq"] for t in fam_traces[fam]] for fam in families}
    max_syscall_id = max(max(s) for s in train_seqs + val_seqs + [s for v in fam_seqs.values() for s in v])
    assert max_syscall_id < HOST_SYSCALLS, (
        f"observed syscall id {max_syscall_id} outside fixed 0..{HOST_SYSCALLS - 1}"
    )
    print(f"  counts: {counts}; max observed syscall id={max_syscall_id}")

    # ------------------------------------------------------------------
    # 2. Reference: fresh unigram 50-D baseline (must match E104)
    # ------------------------------------------------------------------
    print("\n[2/6] Reference: fresh unigram 50-D subspace baseline...")
    unigram_ev, _, _ = fresh_unigram_baseline(
        train_traces, val_traces, fam_traces, nr, families
    )
    fresh_unigram_macro = float(unigram_ev["macro_auroc"])
    unigram_abs_diff = abs(fresh_unigram_macro - e104_unigram)
    unigram_matched = bool(unigram_abs_diff <= UNIGRAM_TOL)
    print(
        f"  fresh unigram macro AUROC={fresh_unigram_macro:.10f} "
        f"(E104 {e104_unigram:.10f}, |diff|={unigram_abs_diff:.2e}, "
        f"matched={unigram_matched})"
    )

    # ------------------------------------------------------------------
    # 3. Fit PSS matrices on benign training only + deterministic repeat checks
    # ------------------------------------------------------------------
    print("\n[3/6] Fitting PSS content/structure PWMs on 833 benign train traces...")
    per_seed = []
    first = None
    for seed in SEEDS:
        res = run_seed(train_seqs, val_seqs, fam_seqs, families, seed, floor_delta=0.0)
        arm_records = evaluate_arms(res, families)
        seed_rec = {
            "seed": int(seed),
            "arms": arm_records,
        }
        per_seed.append(seed_rec)
        if first is None:
            first = res
        else:
            for key in ("val_pss_v", "val_pss_s", "train_pss_v", "train_pss_s"):
                assert np.array_equal(res[key], first[key]), f"non-deterministic {key}"
            for arm in ("CAD", "SAD", "CoAD"):
                assert np.array_equal(
                    res["margins"][arm]["val"], first["margins"][arm]["val"]
                )
                for fam in families:
                    assert np.array_equal(
                        res["margins"][arm]["fam"][fam], first["margins"][arm]["fam"][fam]
                    )
    print("  deterministic seed repeats 0-3: bit-identical scores and margins")

    cm = first["content_model"]
    sm = first["structure_model"]
    model_info = {
        "host_syscall_id_space": {"min": 0, "max": HOST_SYSCALLS - 1, "size": HOST_SYSCALLS},
        "content": {
            "pwm_shape": [int(cm["pwm"].shape[0]), int(cm["pwm"].shape[1])],
            "n_seen_symbols": cm["n_seen_symbols"],
            "n_positive_cells": cm["n_positive_cells"],
            "min_finite_pwm": cm["min_finite_pwm"],
            "max_finite_pwm": cm["max_finite_pwm"],
            "floor_zero": cm["floor_zero"],
            "floor_unseen": cm["floor_unseen"],
            "training_content_length_unique": int(len(set(first["train_len_v"].tolist()))),
            "training_content_length_min": int(first["train_len_v"].min()),
            "training_content_length_max": int(first["train_len_v"].max()),
        },
        "structure": {
            "pwm_shape": [int(sm["pwm"].shape[0]), int(sm["pwm"].shape[1])],
            "n_seen_symbols": sm["n_seen_symbols"],
            "n_positive_cells": sm["n_positive_cells"],
            "min_finite_pwm": sm["min_finite_pwm"],
            "max_finite_pwm": sm["max_finite_pwm"],
            "floor_zero": sm["floor_zero"],
            "floor_unseen": sm["floor_unseen"],
            "training_length_unique": int(len(set(first["train_len_s"].tolist()))),
            "training_length_min": int(first["train_len_s"].min()),
            "training_length_max": int(first["train_len_s"].max()),
        },
        "length_thresholds": {
            "content_unique_length_groups": int(len(first["tv_lengths"])),
            "structure_unique_length_groups": int(len(first["ts_lengths"])),
            "interpolation": "linear between exact benign-train length groups; clamp at endpoints",
        },
        "finite_floor_deviation": (
            "The paper marks zero-PPM cells -inf. For finite AUROC ranking, "
            "zero cells of benign-seen symbols get min finite PWM and rows of "
            "benign-unseen symbols get min finite PWM - 1.0; all derived from "
            "benign training data only."
        ),
    }

    # ------------------------------------------------------------------
    # 4. Primary arm summaries and gate
    # ------------------------------------------------------------------
    print("\n[4/6] Primary clean-protocol metrics (99th percentile benign val)...")
    primary_summary = {}
    primary_per_seed = {}
    for arm in ("CAD", "SAD", "CoAD"):
        recs = [seed_rec["arms"][arm] for seed_rec in per_seed]
        fields = [
            "threshold", "benign_val_fpr", "benign_val_flagged",
            "macro_auroc", "macro_pr_auc",
            "macro_tpr_at_1pct_fpr", "macro_calibrated_tpr",
        ]
        summary = {}
        for field in fields:
            mean, std = _mean_std([r[field] for r in recs])
            summary[f"{field}_mean"] = mean
            summary[f"{field}_std"] = std
        per_family = {}
        for fam in families:
            vals = [r["by_family"][fam]["auroc"] for r in recs]
            mean, std = _mean_std(vals)
            per_family[fam] = {"auroc_mean": mean, "auroc_std": std}
        summary["per_family_mean_auroc"] = {
            fam: float(per_family[fam]["auroc_mean"]) for fam in families
        }
        summary["per_family_auroc"] = per_family
        summary["n_seeds"] = int(len(recs))

        # Paper-style threshold diagnostics (mean over deterministic repeats = value)
        paper_recs = [r["paper_style_threshold_diagnostic"] for r in recs]
        summary["paper_style_threshold_diagnostic"] = {
            "rule": paper_recs[0]["rule"],
            "benign_val_fpr_mean": float(np.mean([p["benign_val_fpr"] for p in paper_recs])),
            "benign_val_fpr_std": float(np.std([p["benign_val_fpr"] for p in paper_recs], ddof=0)),
            "benign_val_flagged_mean": float(np.mean([p["benign_val_flagged"] for p in paper_recs])),
            "macro_attack_detection_rate_mean": float(
                np.mean([p["macro_attack_detection_rate"] for p in paper_recs])
            ),
            "macro_attack_detection_rate_std": float(
                np.std([p["macro_attack_detection_rate"] for p in paper_recs], ddof=0)
            ),
            "per_family_paper_threshold_tpr": {
                fam: float(paper_recs[0]["by_family"][fam]["paper_threshold_tpr"])
                for fam in families
            },
            "per_family_detected_traces": {
                fam: int(paper_recs[0]["by_family"][fam]["detected_traces"])
                for fam in families
            },
            "note": (
                "Non-deciding diagnostic. Uses the paper's training-length-min "
                "threshold rule directly (PSS < T(l)); our clean protocol uses "
                "the 99th-percentile benign-val threshold above."
            ),
        }
        primary_summary[arm] = summary
        primary_per_seed[arm] = recs

        print(
            f"  {arm:4s}: macro_AUC={summary['macro_auroc_mean']:.6f} "
            f"PR={summary['macro_pr_auc_mean']:.6f} "
            f"cal_TPR={summary['macro_calibrated_tpr_mean']:.4f} "
            f"thr={summary['threshold_mean']:.6f} "
            f"paper_FPR={summary['paper_style_threshold_diagnostic']['benign_val_fpr_mean']:.4f} "
            f"paper_TPR={summary['paper_style_threshold_diagnostic']['macro_attack_detection_rate_mean']:.4f}"
        )

    coad_auc = float(primary_summary["CoAD"]["macro_auroc_mean"])
    coad_std = float(primary_summary["CoAD"]["macro_auroc_std"])
    condition_a = bool(coad_auc > e104_unigram)
    gate_passed = condition_a
    verdict = "PASS" if gate_passed else "NEGATIVE"

    print(
        f"  CoAD PRIMARY macro AUROC={coad_auc:.6f} vs fresh unigram "
        f"{e104_unigram:.10f} -> condition_a={condition_a}, verdict={verdict}"
    )

    # ------------------------------------------------------------------
    # 5. Exploratory non-deciding diagnostics
    # ------------------------------------------------------------------
    print("\n[5/6] Exploratory diagnostics (non-deciding)...")

    # 5a. Raw -PSS rankings and paper-style binary diagnostic summaries.
    raw_ranking = {}
    for name, val_scores, fam_scores in [
        ("CAD_raw_neg_pss", -first["val_pss_v"], {f: -first["fam_pss_v"][f] for f in families}),
        ("SAD_raw_neg_pss", -first["val_pss_s"], {f: -first["fam_pss_s"][f] for f in families}),
        (
            "CoAD_raw_or_max_neg_pss",
            np.maximum(-first["val_pss_v"], -first["val_pss_s"]),
            {f: np.maximum(-first["fam_pss_v"][f], -first["fam_pss_s"][f]) for f in families},
        ),
    ]:
        raw_ranking[name] = evaluate_ranking_only(val_scores, fam_scores)
        print(
            f"  [diag] {name}: macro_AUC={raw_ranking[name]['macro_auroc']:.6f} "
            f"PR={raw_ranking[name]['macro_pr_auc']:.6f}"
        )

    # 5b. Finite-floor sensitivity (non-deciding).
    floor_sensitivity = []
    for delta in (-1.0, 1.0):
        res_d = run_seed(
            train_seqs, val_seqs, fam_seqs, families, seed=0, floor_delta=delta
        )
        ev_d = evaluate_arms(res_d, families)
        entry = {"floor_delta": float(delta), "arms": {}}
        for arm in ("CAD", "SAD", "CoAD"):
            entry["arms"][arm] = {
                "macro_auroc": float(ev_d[arm]["macro_auroc"]),
                "macro_pr_auc": float(ev_d[arm]["macro_pr_auc"]),
                "macro_calibrated_tpr": float(ev_d[arm]["macro_calibrated_tpr"]),
                "benign_val_fpr": float(ev_d[arm]["benign_val_fpr"]),
            }
        floor_sensitivity.append(entry)
        print(
            f"  [diag] floor_delta={delta:+.1f}: "
            f"CAD={entry['arms']['CAD']['macro_auroc']:.6f} "
            f"SAD={entry['arms']['SAD']['macro_auroc']:.6f} "
            f"CoAD={entry['arms']['CoAD']['macro_auroc']:.6f}"
        )

    # 5c. Component comparison/deltas.
    deltas = {}
    for arm in ("CAD", "SAD", "CoAD"):
        auc = float(primary_summary[arm]["macro_auroc_mean"])
        deltas[arm] = {
            "vs_fresh_unigram": auc - e104_unigram,
            "vs_e109_logdensity_subspace": auc - e109_subspace,
            "vs_e110_logdensity_fusion": auc - e110_fusion,
            "vs_e111_240ep_fusion_plateau": auc - e111_fusion,
        }

    # ------------------------------------------------------------------
    # 6. Save JSON
    # ------------------------------------------------------------------
    print("\n[6/6] Writing raw JSON...")
    wall_time = time.time() - t0
    payload = {
        "experiment": "E113",
        "title": "Position-specific scoring / CoAD under the clean held-out-family protocol",
        "date": "2026-12-18",
        "description": (
            "Pre-registered test of the Shamim et al. (2025) position-specific "
            "scoring (CAD/SAD/CoAD) method under the exact E104-E112 clean "
            "held-out-family host protocol, with a deterministic standalone gate "
            "against the fresh unigram baseline."
        ),
        "dataset": "ADFA-LD (833 benign train; 4,372 benign val; 746 attacks across 6 families)",
        "protocol": {
            "train_benign": N_TRAIN,
            "val_benign": N_VAL_BENIGN,
            "attack_total": N_ATTACK,
            "families": EXPECTED_FAMILIES,
            "attack_labels_used_in_fitting": False,
            "attack_labels_used_in_evaluation_only": True,
            "threshold_rule": "99th percentile of benign val margin; flag score >= threshold",
            "macro_auroc": "unweighted mean of six per-family AUROCs vs all 4,372 benign val traces",
            "seeds": list(SEEDS),
            "std_ddof": 0,
        },
        "device": "CPU (NumPy only; deterministic, no CUDA or RNG)",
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
            "e106_gate_passed": e106_gate,
            "e107_json": "experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.json",
            "e107_vae_macro_auroc_mean": e107_vae,
            "e107_gate_passed": e107_gate,
            "e108_json": "experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.json",
            "e108_fusion_macro_auroc_mean": e108_fusion,
            "e108_standalone_vae_macro_auroc_mean": e108_vae,
            "e108_gate_passed": e108_gate,
            "e109_json": "experiments/E109_host_logdensity_subspace/exp_e109_host_logdensity_subspace.json",
            "e109_logdensity_subspace_macro_auroc_mean": e109_subspace,
            "e109_gate_passed": e109_gate,
            "e110_json": "experiments/E110_host_fusion_logdensity/exp_e110_host_fusion_logdensity.json",
            "e110_fusion_macro_auroc_mean": e110_fusion,
            "e110_gate_passed": e110_gate,
            "e111_json": "experiments/E111_host_vae_budget_plateau/exp_e111_host_vae_budget_plateau.json",
            "e111_fusion_macro_auroc_mean": e111_fusion,
            "e111_gate_passed": e111_gate,
            "e112_json": "experiments/E112_host_train_scale_curve/exp_e112_host_train_scale_curve.json",
            "e112_verdict": e112_verdict,
            "e112_gate_passed": e112_gate,
            "note": (
                "All references read-only; E113 modifies none of E104-E112 and "
                "promotes no model. E104/E106/E107 remain gate_passed=false; "
                "E105/E108/E109/E110/E111 keep their own scopes; E112 remains PARTIAL."
            ),
        },
        "hyperparameters": {
            "method": "Shamim et al. (2025) position-specific scoring / CoAD",
            "host_syscall_id_space": "fixed IDs 0..349 (350-symbol host alphabet as in paper)",
            "content_pfm_pwm": "PPM=PFM/N; PWM=log10(PPM/b_c), b_c=benign-train row count; PSS_v=sum_j PWM[c_j,j]",
            "structure_pfm_pwm": "start-aligned sequence positions; width=max benign-train trace length (single-pass path); same PWM; PSS_s=sum_j PWM[c_j,j]",
            "length_thresholds": "T(l)=min training PSS per exact length group; linear interpolation between training lengths; clamp outside range",
            "ranking_scores": "CAD=T_v(l_v)-PSS_v; SAD=T_s(l_s)-PSS_s; CoAD=max(CAD,SAD)",
            "finite_floor": "zero cells of benign-seen symbols=min finite PWM; benign-unseen symbol rows=min finite PWM-1.0 (log10 units)",
            "gate_rule": "PASS iff CoAD primary macro AUROC > fresh unigram baseline 0.7948576439762051",
            "unigram_reference": "fresh 50-D unigram subspace (n_components=8), exact E104/E109 reconstruction",
            "deterministic": True,
            "attack_labels_used": False,
        },
        "models": model_info,
        "reproducibility": {
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "e104_unigram_macro_auroc": e104_unigram,
            "abs_diff": float(unigram_abs_diff),
            "tolerance": UNIGRAM_TOL,
            "matched": unigram_matched,
            "determinism_note": (
                "All four seed repetitions (0-3) produced bit-identical PSS "
                "scores, margins, thresholds and family metrics."
            ),
        },
        "baseline_unigram": {
            "description": "fresh 50-D unigram subspace baseline (n_components=8), exact E104/E109 reconstruction",
            "macro_auroc": fresh_unigram_macro,
            "macro_pr_auc": float(unigram_ev["macro_pr_auc"]),
            "macro_calibrated_tpr": float(unigram_ev["macro_calibrated_tpr"]),
            "benign_val_fpr": float(unigram_ev["benign_val_fpr"]),
            "threshold": float(unigram_ev["threshold"]),
            "by_family": unigram_ev["by_family"],
        },
        "primary_position_specific_scoring": {
            "description": "Pre-registered PSS/CoAD test; PRIMARY arm is CoAD signed margin to paper length thresholds.",
            "per_seed": primary_per_seed,
            "summary": primary_summary,
            "deltas": deltas,
            "deterministic": True,
            "seed_independent": True,
        },
        "diagnostics_exploratory_non_deciding": {
            "note": "Never decides the E113 verdict.",
            "raw_neg_pss_ranking": raw_ranking,
            "finite_floor_sensitivity": floor_sensitivity,
        },
        "gate": {
            "rule": (
                "PASS iff CoAD primary macro AUROC > fresh unigram baseline "
                "0.7948576439762051 (same standalone clean-gate rule as E104/E109)."
            ),
            "primary_arm": "CoAD",
            "primary_macro_auroc_mean": coad_auc,
            "primary_macro_auroc_std": coad_std,
            "fresh_unigram_macro_auroc": fresh_unigram_macro,
            "fresh_unigram_macro_auroc_ref": e104_unigram,
            "condition_a_primary_beats_fresh_unigram": condition_a,
            "gate_passed": gate_passed,
            "verdict": verdict,
            "note": (
                f"E113 is a NEW clean-protocol method test of Shamim et al. "
                f"(2025) PSS/CoAD. CoAD macro AUROC {coad_auc:.6f} vs fresh "
                f"unigram {e104_unigram:.10f} -> condition_a={condition_a}, "
                f"gate_passed={gate_passed}. No earlier result is modified and "
                f"no production promotion follows."
            ),
        },
        "verdict": verdict,
        "gate_passed": gate_passed,
    }
    OUT_JSON.write_text(
        json.dumps(_to_native(payload), indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nWrote {OUT_JSON.relative_to(REPO)}; wall={wall_time:.2f}s")
    print(f"VERDICT: {verdict} (gate_passed={gate_passed})")


if __name__ == "__main__":
    main()
