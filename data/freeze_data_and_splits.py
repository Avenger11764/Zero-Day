"""
Week 11 Data, Splits & Collector Freeze Verifier (Person A)
===========================================================
Locks all frozen schemas, data splits, replay artifacts, and capture
collectors with SHA-256 checksums and enforces "No new collectors"
to protect the Week 11 evaluation freeze.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
FREEZE_MANIFEST_PATH = REPO_ROOT / "data" / "splits" / "FREEZE_MANIFEST.json"

FROZEN_CAPTURE_SCRIPTS = sorted([
    "benchmark_collector.py",
    "ebpf_syscall_watcher.py",
    "host_feature_extractor.py",
    "live_capture_gate.py",
    "pcap_to_flows.py",
    "schema_mapper.py",
    "validate_replay_conformance.py",
])

TRACKED_FROZEN_ARTIFACTS = [
    "schemas/syscall_record.json",
    "schemas/host_feature_vector.json",
    "schemas/feature_vector.json",
    "schemas/scored_alert.json",
    "data/splits/host_splits_manifest.json",
    "data/splits/host_feature_names.json",
    "data/splits/host_test_labels.json",
    "data/splits/d1_comparison_manifest.json",
    "data/replay/host_attack_replay.jsonl",
    "data/replay/replay_manifest.json",
    "capture/institutional_approval_status.json",
] + [f"capture/{name}" for name in FROZEN_CAPTURE_SCRIPTS]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_no_new_collectors() -> List[str]:
    """Return sorted list of .py files in capture/ and verify no new collectors exist."""
    capture_dir = REPO_ROOT / "capture"
    actual = sorted(p.name for p in capture_dir.glob("*.py"))
    extra = sorted(set(actual) - set(FROZEN_CAPTURE_SCRIPTS))
    missing = sorted(set(FROZEN_CAPTURE_SCRIPTS) - set(actual))
    if extra or missing:
        raise RuntimeError(
            f"Collector freeze violated! extra={extra}, missing={missing}"
        )
    return actual


def build_freeze_manifest() -> Dict[str, Any]:
    collectors = check_no_new_collectors()
    checksums: Dict[str, str] = {}
    for rel in TRACKED_FROZEN_ARTIFACTS:
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Frozen artifact missing: {rel}")
        checksums[rel] = sha256_file(p)

    return {
        "title": "Week 11 Data, Splits & Collector Freeze Manifest",
        "week": 11,
        "status": "frozen",
        "author": "Person A (Saharsh - Data & Capture)",
        "policy": "No new collectors. Data, splits, replay traces, and schemas are frozen for evaluation.",
        "frozen_collectors": collectors,
        "artifact_count": len(checksums),
        "sha256_checksums": checksums,
    }


def verify_freeze_manifest(manifest_path: Path = FREEZE_MANIFEST_PATH) -> Dict[str, Any]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    check_no_new_collectors()
    mismatches: List[str] = []
    for rel, expected_hash in manifest["sha256_checksums"].items():
        p = REPO_ROOT / rel
        if not p.exists():
            mismatches.append(f"missing:{rel}")
            continue
        actual_hash = sha256_file(p)
        if actual_hash != expected_hash:
            mismatches.append(f"hash_mismatch:{rel}")
    if mismatches:
        raise RuntimeError(f"Freeze verification failed: {mismatches}")
    return {"verified": True, "artifact_count": len(manifest["sha256_checksums"])}


def main() -> int:
    parser = argparse.ArgumentParser(description="Week 11 data/splits/collector freeze tool")
    parser.add_argument("--write", action="store_true", help="Write data/splits/FREEZE_MANIFEST.json")
    parser.add_argument("--verify", action="store_true", help="Verify against FREEZE_MANIFEST.json")
    args = parser.parse_args()

    if args.write:
        manifest = build_freeze_manifest()
        with open(FREEZE_MANIFEST_PATH, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"Wrote {FREEZE_MANIFEST_PATH.relative_to(REPO_ROOT)} ({manifest['artifact_count']} artifacts)")
        return 0

    if args.verify:
        res = verify_freeze_manifest()
        print(json.dumps(res, indent=2))
        return 0

    print(json.dumps(build_freeze_manifest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
