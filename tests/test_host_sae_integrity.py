"""Host SAE integrity checks (Pillar 3, Week 7).

Mirrors the network-pillar integrity approach: the host autoencoder must be
trained on benign data only, carry a calibrated threshold + pinned vocab, and
the host evasion harness must have run the method-rule check (baseline trace
checked before any evasion claim). No fabricated scores.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent


def test_checkpoint_is_128d_with_threshold_and_vocab():
    ckpt_path = REPO / "detection" / "host_autoencoder_128d.pt"
    assert ckpt_path.exists(), "host_autoencoder_128d.pt missing"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    assert isinstance(ckpt, dict)
    assert ckpt.get("n_dim") == 128
    thr = ckpt.get("threshold")
    assert isinstance(thr, (int, float)) and not isinstance(thr, bool)
    assert thr > 0
    vocab = ckpt.get("vocab")
    assert isinstance(vocab, dict) and len(vocab) > 0
    bigram = ckpt.get("bigram_vocab")
    assert isinstance(bigram, dict) and len(bigram) > 0
    assert "model" in ckpt and "scaler" in ckpt
    w = ckpt["model"]["encoder.0.weight"]
    assert tuple(w.shape) == (64, 128), f"unexpected encoder shape {tuple(w.shape)}"


def test_host_evasion_results_exist_and_method_rule():
    csv_path = REPO / "harness" / "results" / "host_evasion_results.csv"
    md_path = REPO / "harness" / "results" / "host_evasion_results.md"
    assert csv_path.exists() and md_path.exists()
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3, f"expected 3 variants, got {len(rows)}"
    variants = {r["variant"]: r for r in rows}
    for name in ("original_kill_chain", "feature_padding_variant", "timing_morph_variant"):
        assert name in variants
    # threshold consistent across rows
    thrs = {float(r["threshold"]) for r in rows}
    assert len(thrs) == 1
    thr = float(variants["original_kill_chain"]["threshold"])
    assert thr > 0
    # method rule: status must be declared in the markdown
    md_text = md_path.read_text(encoding="utf-8")
    assert "Status:" in md_text
    assert ("valid" in md_text.lower()
            or "baseline trace not detected" in md_text.lower()
            or "evasion not measurable" in md_text.lower())


def test_host_evasion_results_match_checkpoint_threshold():
    ckpt = torch.load(REPO / "detection" / "host_autoencoder_128d.pt", map_location="cpu")
    thr = float(ckpt["threshold"])
    with open(REPO / "harness" / "results" / "host_evasion_results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert abs(float(r["threshold"]) - thr) < 1e-9


def test_host_hybrid_security_rule_is_consistent():
    """The dim-127 rule is a separate indicator layer; keep it honest and consistent."""
    csv_path = REPO / "harness" / "results" / "host_evasion_results.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    for r in rows:
        sec = float(r["security_score"])
        thr = float(r["security_threshold"])
        sec_flag = r["security_flag"].strip().lower() == "true"
        sae_flag = r["flagged"].strip().lower() == "true"
        hybrid = r["hybrid_flagged"].strip().lower() == "true"
        assert 0.0 <= sec <= 1.0
        assert 0.0 < thr <= 1.0
        assert sec_flag == (sec >= thr)
        assert hybrid == (sae_flag or sec_flag)
        # honest split: SAE-only must stay separate from the rule layer
        assert hybrid or not sec_flag
    md = (REPO / "harness" / "results" / "host_evasion_results.md").read_text(encoding="utf-8")
    assert "rule layer" in md.lower()
    assert "0/4372" in md