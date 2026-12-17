"""Tests for Person B's callable 128-D host scoring seam (Person D request)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from capture.host_feature_extractor import HostFeatureExtractor
from detection.host_scoring import score_host_vector
from harness.run_host_evasion import ORIGINAL_TRACE, extract_128d_vector, load_records

CHECKPOINT = REPO / "detection" / "host_autoencoder_128d.pt"
RESULTS_CSV = REPO / "harness" / "results" / "host_evasion_results.csv"


def _original_trace_vector() -> np.ndarray:
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    extractor = HostFeatureExtractor(
        vocab=dict(ckpt["vocab"]),
        bigram_vocab=dict(ckpt.get("bigram_vocab") or {}),
    )
    return extract_128d_vector(load_records(ORIGINAL_TRACE), extractor)


def test_score_host_vector_matches_harness_result():
    result = score_host_vector(_original_trace_vector())
    assert set(result) == {"anomaly_score", "threshold", "flagged"}
    assert isinstance(result["anomaly_score"], float)
    assert isinstance(result["threshold"], float)
    assert isinstance(result["flagged"], bool)

    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        rows = {r["variant"]: r for r in csv.DictReader(f)}
    orig = rows["original_kill_chain"]
    assert abs(result["anomaly_score"] - float(orig["anomaly_score"])) < 1e-6
    assert abs(result["threshold"] - float(orig["threshold"])) < 1e-12
    assert result["flagged"] == (orig["flagged"].strip().lower() == "true")
    assert result["flagged"] is False


def test_score_host_vector_rejects_bad_vector_shape_and_nonfinite():
    with pytest.raises(ValueError, match=r"shape \(128,\)"):
        score_host_vector(np.zeros(127, dtype=np.float32))
    with pytest.raises(ValueError, match=r"shape \(128,\)"):
        score_host_vector(np.zeros((2, 128), dtype=np.float32))
    bad = np.zeros(128, dtype=np.float32)
    bad[0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        score_host_vector(bad)


def test_score_host_vector_requires_threshold_and_uses_strict_gt(tmp_path):
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    vec = _original_trace_vector()
    base = score_host_vector(vec)

    missing_thr = dict(ckpt)
    missing_thr.pop("threshold")
    missing_path = tmp_path / "no_threshold.pt"
    torch.save(missing_thr, missing_path)
    with pytest.raises(ValueError, match="threshold"):
        score_host_vector(vec, checkpoint_path=missing_path)

    below = dict(ckpt)
    below["threshold"] = base["anomaly_score"] - 0.01
    below_path = tmp_path / "below.pt"
    torch.save(below, below_path)
    flagged = score_host_vector(vec, checkpoint_path=below_path)
    assert flagged["flagged"] is True

    equal = dict(ckpt)
    equal["threshold"] = base["anomaly_score"]
    equal_path = tmp_path / "equal.pt"
    torch.save(equal, equal_path)
    strict = score_host_vector(vec, checkpoint_path=equal_path)
    assert strict["flagged"] is False
