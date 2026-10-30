"""
Host Dataset Split Generator — Pillar 3, Week 6 (Person A: Saharsh - Data & Capture).

Generates clean, leak-free train/validation/test splits and pre-extracted 128-D
HostFeatureVector matrices conforming to schemas/host_feature_vector.json:
  1. Train Split: 833 Benign Traces (Training_Data_Master). Benign baseline only.
  2. Validation Split: 2,186 Benign Traces (50% split of Validation_Data_Master). For threshold calibration.
  3. Test Split: 2,932 Traces (2,186 Benign + 746 Held-Out Attack Traces across 6 families).

Outputs shipped to data/splits/:
  - host_train_features_128d.npy (833, 128)
  - host_val_features_128d.npy   (2186, 128)
  - host_test_features_128d.npy  (2932, 128)
  - host_test_labels.json        (Ground-truth labels: is_attack, family, trace_id)
  - host_benign_background_matrix.npy (100, 128) (Stratified benign background for Person C SHAP)
  - host_feature_names.json      (Canonical 128 feature names for Person C)
  - host_splits_manifest.json    (Comprehensive checksums, metadata, and split statistics)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from capture.host_feature_extractor import HostFeatureExtractor, resolve_data_root
from detection.host_features import load_adfa, load_nr_map

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def generate_host_splits(
    data_root: Path | None = None,
    out_dir: Path = SPLITS_DIR,
    val_split_ratio: float = 0.5,
    random_seed: int = 42,
    bg_sample_size: int = 100
) -> Dict[str, Any]:
    """Generate clean, leak-free train/val/test splits and extract 128-D features."""
    start_time = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(random_seed)
    np.random.seed(random_seed)

    # 1. Resolve dataset root & load syscall map
    root = resolve_data_root(data_root)
    print(f"[*] Loading ADFA-LD from: {root}")
    nr_map = load_nr_map(root / "ADFA-LD+Syscall+List.txt")
    print(f"[*] Loaded {len(nr_map)} syscall mappings from header.")

    # 2. Ingest raw traces
    print("[*] Ingesting ADFA-LD trace files...")
    all_traces = load_adfa(root)
    train_traces = [t for t in all_traces if t["split"] == "train"]
    val_master_traces = [t for t in all_traces if t["split"] == "val_benign"]
    attack_traces = [t for t in all_traces if t["split"] == "attack"]

    print(f"    - Training Master:   {len(train_traces):>5} benign traces")
    print(f"    - Validation Master: {len(val_master_traces):>5} benign traces")
    print(f"    - Attack Master:     {len(attack_traces):>5} attack traces")

    # 3. Methodologically split Validation Master into Val (Calibration) and Test (Benign)
    # Shuffle deterministically
    val_indices = list(range(len(val_master_traces)))
    random.shuffle(val_indices)
    split_point = int(len(val_master_traces) * val_split_ratio)

    calib_val_traces = [val_master_traces[i] for i in val_indices[:split_point]]
    test_benign_traces = [val_master_traces[i] for i in val_indices[split_point:]]

    test_traces = test_benign_traces + attack_traces

    print(f"[*] Split Partitioning (seed={random_seed}):")
    print(f"    - Clean Train (Benign-Only Baseline):     {len(train_traces):>5} traces")
    print(f"    - Calibration Val (Benign Thresholding):  {len(calib_val_traces):>5} traces")
    print(f"    - Final Test (Zero-Day Evaluation):       {len(test_traces):>5} traces ({len(test_benign_traces)} benign, {len(attack_traces)} attack)")

    # 4. Fit Feature Extractor vocabularies STRICTLY on benign training set (Zero-leakage discipline)
    print("[*] Fitting unigram (top-49) and bigram (top-20) vocabularies on Train Benign traces only...")
    train_seqs = [[nr_map.get(s, f"nr_{s}") for s in t["seq"]] for t in train_traces]
    extractor = HostFeatureExtractor()
    extractor.fit_vocab(train_seqs, top_k_unigrams=49, top_k_bigrams=20)

    # 5. Extract 128-D Feature Vectors for all three splits
    print("[*] Extracting 128-D HostFeatureVectors for Train split...")
    t0 = time.time()
    train_features = np.stack([extractor.extract_from_trace_numbers(t["seq"], nr_map) for t in train_traces])
    print(f"    Extracted Train features: {train_features.shape} in {time.time() - t0:.2f}s")

    print("[*] Extracting 128-D HostFeatureVectors for Calibration Validation split...")
    t0 = time.time()
    val_features = np.stack([extractor.extract_from_trace_numbers(t["seq"], nr_map) for t in calib_val_traces])
    print(f"    Extracted Val features:   {val_features.shape} in {time.time() - t0:.2f}s")

    print("[*] Extracting 128-D HostFeatureVectors for Zero-Day Test split...")
    t0 = time.time()
    test_features = np.stack([extractor.extract_from_trace_numbers(t["seq"], nr_map) for t in test_traces])
    print(f"    Extracted Test features:  {test_features.shape} in {time.time() - t0:.2f}s")

    # 6. Verify dimensional integrity and zero NaNs
    for name, arr in [("Train", train_features), ("Val", val_features), ("Test", test_features)]:
        assert arr.shape[1] == 128, f"{name} dimension is {arr.shape[1]}, expected 128"
        assert not np.isnan(arr).any(), f"{name} contains NaN values!"
        assert (arr >= 0.0).all() and (arr <= 1.0).all(), f"{name} contains values outside [0, 1]!"

    # 7. Generate stratified benign background matrix for Person C (SHAP Explainer)
    bg_indices = np.random.choice(len(train_features), size=min(bg_sample_size, len(train_features)), replace=False)
    bg_matrix = train_features[bg_indices]

    # 8. Build ground-truth test labels metadata
    test_labels = []
    for idx, t in enumerate(test_traces):
        is_attack = t["split"] == "attack"
        family = t["family"] if is_attack else "benign"
        test_labels.append({
            "test_index": idx,
            "trace_id": t["id"],
            "is_attack": is_attack,
            "family": family,
            "trace_length": len(t["seq"])
        })

    # 9. Save all artifacts to data/splits/
    train_feat_path = out_dir / "host_train_features_128d.npy"
    val_feat_path = out_dir / "host_val_features_128d.npy"
    test_feat_path = out_dir / "host_test_features_128d.npy"
    bg_matrix_path = out_dir / "host_benign_background_matrix.npy"
    labels_path = out_dir / "host_test_labels.json"
    names_path = out_dir / "host_feature_names.json"
    manifest_path = out_dir / "host_splits_manifest.json"

    print(f"[*] Saving artifacts to {out_dir}...")
    np.save(train_feat_path, train_features)
    np.save(val_feat_path, val_features)
    np.save(test_feat_path, test_features)
    np.save(bg_matrix_path, bg_matrix)

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(test_labels, f, indent=2)

    with open(names_path, "w", encoding="utf-8") as f:
        json.dump(extractor.FEATURE_NAMES, f, indent=2)

    # 10. Generate comprehensive manifest
    elapsed_total = time.time() - start_time
    manifest = {
        "title": "Clean Host Dataset Splits & Pre-Extracted 128-D Feature Matrices",
        "milestone": "Checkpoint 1.5 (Week 6)",
        "author": "Person A (Saharsh - Data & Capture / Host Telemetry)",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_source": "ADFA-LD (Australian Defence Force Academy Linux Dataset)",
        "feature_dimension": 128,
        "conforming_schemas": [
            "schemas/host_feature_vector.json (v1.0-frozen)",
            "schemas/syscall_record.json (v2.0-frozen)"
        ],
        "split_summary": {
            "train_benign_count": len(train_traces),
            "val_benign_count": len(calib_val_traces),
            "test_total_count": len(test_traces),
            "test_benign_count": len(test_benign_traces),
            "test_attack_count": len(attack_traces),
            "attack_families": {
                fam: sum(1 for t in attack_traces if t["family"] == fam)
                for fam in sorted(set(t["family"] for t in attack_traces if t["family"]))
            }
        },
        "artifacts": {
            "host_train_features_128d.npy": {
                "shape": list(train_features.shape),
                "dtype": str(train_features.dtype),
                "sha256": compute_sha256(train_feat_path),
                "description": "Benign-only baseline training matrix for Person B's HostAutoencoder."
            },
            "host_val_features_128d.npy": {
                "shape": list(val_features.shape),
                "dtype": str(val_features.dtype),
                "sha256": compute_sha256(val_feat_path),
                "description": "Benign validation matrix for Person B to calibrate decision thresholds (e.g. 99th, 99.9th percentile)."
            },
            "host_test_features_128d.npy": {
                "shape": list(test_features.shape),
                "dtype": str(test_features.dtype),
                "sha256": compute_sha256(test_feat_path),
                "description": "Held-out evaluation matrix containing 2,186 benign traces + 746 zero-day attack traces."
            },
            "host_benign_background_matrix.npy": {
                "shape": list(bg_matrix.shape),
                "dtype": str(bg_matrix.dtype),
                "sha256": compute_sha256(bg_matrix_path),
                "description": "Stratified 100-trace benign background matrix for Person C's SHAP explainer (detection/host_shap_explainer.py)."
            },
            "host_test_labels.json": {
                "count": len(test_labels),
                "sha256": compute_sha256(labels_path),
                "description": "Ground truth labels (is_attack, family, trace_id) for every test sample."
            },
            "host_feature_names.json": {
                "count": len(extractor.FEATURE_NAMES),
                "sha256": compute_sha256(names_path),
                "description": "Ordered canonical list of 128 feature names for Person C's SHAP attribution."
            }
        },
        "feature_statistics": {
            "train_global_min": float(train_features.min()),
            "train_global_max": float(train_features.max()),
            "train_mean_sparsity": float(np.mean(train_features == 0.0)),
            "test_global_min": float(test_features.min()),
            "test_global_max": float(test_features.max())
        },
        "generation_elapsed_seconds": round(elapsed_total, 2)
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[+] All split artifacts generated successfully in {elapsed_total:.2f}s!")
    print(f"    Manifest written to: {manifest_path}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate clean train/val/test splits for Host Telemetry")
    parser.add_argument("--root", default=None, help="Root path of ADFA-LD dataset")
    parser.add_argument("--out", default=SPLITS_DIR, help="Output directory for splits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    args = parser.parse_args()

    generate_host_splits(data_root=args.root, out_dir=Path(args.out), random_seed=args.seed)

