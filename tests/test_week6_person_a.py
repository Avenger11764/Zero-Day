"""
Comprehensive test suite verifying Week 6 deliverables for Role A (Data & Capture).
Author: Person A (Saharsh - Data & Capture / Host Telemetry)
"""

import json
import unittest
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from capture.host_feature_extractor import HostFeatureExtractor, SyscallRecord


class Week6PersonATests(unittest.TestCase):
    def setUp(self):
        self.splits_dir = PROJECT_ROOT / "data" / "splits"
        self.replay_dir = PROJECT_ROOT / "data" / "replay"
        self.schemas_dir = PROJECT_ROOT / "schemas"
        self.capture_dir = PROJECT_ROOT / "capture"
        self.docs_dir = PROJECT_ROOT / "docs"

    def test_01_frozen_schemas(self):
        """Verify SyscallRecord and HostFeatureVector are frozen contracts."""
        syscall_schema_path = self.schemas_dir / "syscall_record.json"
        host_feat_schema_path = self.schemas_dir / "host_feature_vector.json"

        self.assertTrue(syscall_schema_path.exists())
        self.assertTrue(host_feat_schema_path.exists())

        with open(syscall_schema_path, "r", encoding="utf-8") as f:
            sc_schema = json.load(f)
        self.assertEqual(sc_schema["version"], "2.0-frozen")
        self.assertEqual(sc_schema["status"], "frozen")

        with open(host_feat_schema_path, "r", encoding="utf-8") as f:
            hf_schema = json.load(f)
        self.assertEqual(hf_schema["version"], "1.0-frozen")
        self.assertEqual(hf_schema["status"], "frozen")
        self.assertEqual(hf_schema["length"], 128)
        self.assertEqual(len(hf_schema["canonical_feature_names"]), 128)

    @unittest.skipUnless(
        (PROJECT_ROOT / "data" / "splits" / "host_train_features_128d.npy").exists(),
        "data/splits/ artifacts not shipped on this machine",
    )
    def test_02_shipped_dataset_splits(self):
        """Verify train/val/test splits and SHAP background matrix exist and have valid shapes."""
        train_path = self.splits_dir / "host_train_features_128d.npy"
        val_path = self.splits_dir / "host_val_features_128d.npy"
        test_path = self.splits_dir / "host_test_features_128d.npy"
        bg_path = self.splits_dir / "host_benign_background_matrix.npy"
        labels_path = self.splits_dir / "host_test_labels.json"
        names_path = self.splits_dir / "host_feature_names.json"
        manifest_path = self.splits_dir / "host_splits_manifest.json"

        for p in (train_path, val_path, test_path, bg_path, labels_path, names_path, manifest_path):
            self.assertTrue(p.exists(), f"Missing split artifact: {p.name}")

        X_train = np.load(train_path)
        X_val = np.load(val_path)
        X_test = np.load(test_path)
        X_bg = np.load(bg_path)

        self.assertEqual(X_train.shape, (833, 128))
        self.assertEqual(X_val.shape, (2186, 128))
        self.assertEqual(X_test.shape, (2932, 128))
        self.assertEqual(X_bg.shape, (100, 128))

        # Check values are normalized and non-NaN
        for name, arr in [("train", X_train), ("val", X_val), ("test", X_test), ("bg", X_bg)]:
            self.assertFalse(np.isnan(arr).any(), f"NaNs detected in {name}")
            self.assertTrue((arr >= 0.0).all(), f"Negative values in {name}")
            self.assertTrue((arr <= 1.0).all(), f"Values > 1.0 in {name}")

        with open(labels_path, "r", encoding="utf-8") as f:
            labels = json.load(f)
        self.assertEqual(len(labels), 2932)
        n_atk = sum(1 for l in labels if l["is_attack"])
        n_benign = sum(1 for l in labels if not l["is_attack"])
        self.assertEqual(n_atk, 746)
        self.assertEqual(n_benign, 2186)

        with open(names_path, "r", encoding="utf-8") as f:
            names = json.load(f)
        self.assertEqual(len(names), 128)
        self.assertEqual(names[0], "sc_1gram_0")
        self.assertEqual(names[127], "sec_attack_surface_score")

    @unittest.skipUnless(
        (PROJECT_ROOT / "data" / "replay" / "host_attack_replay.jsonl").exists(),
        "data/replay/ artifacts not shipped on this machine",
    )
    def test_03_labelled_replay_trace(self):
        """Verify replay trace for Person D conforms to schema and extracts rich indicators."""
        replay_path = self.replay_dir / "host_attack_replay.jsonl"
        manifest_path = self.replay_dir / "replay_manifest.json"

        self.assertTrue(replay_path.exists())
        self.assertTrue(manifest_path.exists())

        records = []
        with open(replay_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(SyscallRecord.from_dict(json.loads(line.strip())))

        self.assertEqual(len(records), 167)
        attack_records = [r for r in records if r.is_attack]
        self.assertEqual(len(attack_records), 17)

        # Check all 5 stages exist
        stages = {r.stage_id for r in attack_records}
        expected_stages = {
            "stage_1_dropper", "stage_2_injection", "stage_3_credentials",
            "stage_4_persistence", "stage_5_c2_exfil"
        }
        self.assertEqual(stages, expected_stages)

        # Test extraction
        extractor = HostFeatureExtractor()
        feat = extractor.extract_from_records(records)
        self.assertEqual(feat.shape, (128,))
        self.assertFalse(np.isnan(feat).any())

        # Verify key attack flags in dims 120..127
        self.assertEqual(feat[122], 1.0)  # sec_ptrace_flag
        self.assertEqual(feat[123], 1.0)  # sec_rootkit_module_flag
        self.assertEqual(feat[124], 1.0)  # sec_mount_flag
        self.assertEqual(feat[126], 1.0)  # sec_priv_port_connect
        self.assertEqual(feat[127], 1.0)  # sec_attack_surface_score

    def test_04_collector_overhead_benchmark(self):
        """Verify collector overhead benchmark metrics meet the <2% CPU literature target."""
        bench_json = self.capture_dir / "collector_benchmark_results.json"
        bench_md = self.docs_dir / "COLLECTOR_OVERHEAD_BENCHMARK.md"

        self.assertTrue(bench_json.exists())
        self.assertTrue(bench_md.exists())

        with open(bench_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        headline = data["headline_results"]
        cpu_val = float(headline["measured_system_cpu_overhead"].rstrip("%"))
        self.assertLess(cpu_val, 2.0, f"Overhead {cpu_val}% exceeded target <2.0%")
        self.assertEqual(headline["event_drop_rate"], "0.00%")


if __name__ == "__main__":
    unittest.main()

