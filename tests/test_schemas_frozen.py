"""
Unit tests verifying frozen schema contracts for Checkpoint 1.5 (Week 6).
Author: Person A (Saharsh - Data & Capture)
"""

import json
import unittest
from pathlib import Path
import numpy as np

from capture.host_feature_extractor import HostFeatureExtractor, SyscallRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class FrozenSchemaTests(unittest.TestCase):
    def setUp(self):
        self.syscall_schema_path = PROJECT_ROOT / "schemas" / "syscall_record.json"
        self.host_feat_schema_path = PROJECT_ROOT / "schemas" / "host_feature_vector.json"
        self.feat_vec_schema_path = PROJECT_ROOT / "schemas" / "feature_vector.json"

    def test_schemas_exist_and_are_valid_json(self):
        for path in (self.syscall_schema_path, self.host_feat_schema_path, self.feat_vec_schema_path):
            self.assertTrue(path.exists(), f"Missing schema file: {path}")
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertIsInstance(data, dict)
            self.assertEqual(data.get("status"), "frozen")

    def test_syscall_record_frozen_spec(self):
        with open(self.syscall_schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)

        self.assertEqual(schema["version"], "2.0-frozen")
        self.assertEqual(schema["status"], "frozen")
        self.assertEqual(schema["freeze_milestone"], "Checkpoint 1.5 (Week 6)")

        required = set(schema.get("required", []))
        self.assertTrue({"timestamp", "pid", "uid", "comm", "syscall", "args"}.issubset(required))

        # Check argument keys for all 12 pinned syscalls
        args_props = schema["properties"]["args"]["properties"]
        expected_arg_keys = {
            "filename", "dfd", "flags", "mode", "fd", "family", "ip", "port",
            "addrlen", "uid", "gid", "ruid", "euid", "suid", "request", "pid",
            "addr", "data", "clone_flags", "child_stack", "len", "umod", "dev_name"
        }
        self.assertTrue(expected_arg_keys.issubset(set(args_props.keys())))

    def test_host_feature_vector_frozen_spec(self):
        with open(self.host_feat_schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)

        self.assertEqual(schema["version"], "1.0-frozen")
        self.assertEqual(schema["length"], 128)
        self.assertEqual(len(schema["canonical_feature_names"]), 128)

        # Check block partitioning
        blocks = schema["blocks"]
        self.assertEqual(blocks["unigrams_1gram"]["count"], 50)
        self.assertEqual(blocks["bigrams_2gram"]["count"], 20)
        self.assertEqual(blocks["ngram_hash_motifs"]["count"], 20)
        self.assertEqual(blocks["process_context"]["count"], 10)
        self.assertEqual(blocks["return_distribution"]["count"], 10)
        self.assertEqual(blocks["timing_dynamics"]["count"], 10)
        self.assertEqual(blocks["security_indicators"]["count"], 8)

        total_dims = sum(b["count"] for b in blocks.values())
        self.assertEqual(total_dims, 128)

    def test_feature_extractor_matches_frozen_schema(self):
        extractor = HostFeatureExtractor()
        self.assertEqual(extractor.VECTOR_DIM, 128)
        self.assertEqual(len(extractor.FEATURE_NAMES), 128)

        with open(self.host_feat_schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)

        self.assertEqual(extractor.FEATURE_NAMES, schema["canonical_feature_names"])

        # Test extraction produces valid 128-dim vector bounded in [0, 1]
        records = [
            SyscallRecord(timestamp=1.0, pid=100, uid=0, comm="sh", syscall="openat", args={"filename": "/etc/shadow"}),
            SyscallRecord(timestamp=1.1, pid=100, uid=0, comm="sh", syscall="ptrace", args={"request": "PTRACE_ATTACH", "pid": 50}),
            SyscallRecord(timestamp=1.2, pid=100, uid=0, comm="sh", syscall="connect", args={"ip": "1.2.3.4", "port": 443}),
        ]
        feat = extractor.extract_from_records(records)
        self.assertEqual(feat.shape, (128,))
        self.assertFalse(np.isnan(feat).any())
        self.assertTrue((feat >= 0.0).all())
        self.assertTrue((feat <= 1.0).all())


if __name__ == "__main__":
    unittest.main()

