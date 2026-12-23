"""
Week 9 Hook & Replay Conformance Validator (Person A)
=====================================================
1. Confirms capture/ebpf_syscall_watcher.py hooks both `ptrace` and
   `process_vm_readv` required by Person C's T1055.008 mapping.
2. Validates SyscallRecord v2.0-frozen conformance for replay traces and
   Person D's evasion variants (`variant_padding.jsonl`, `variant_timing.jsonl`).
3. Reports T1055.008 signal presence without modifying frozen schemas.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness.host_evasion_variants import generate_variants
WATCHER_PATH = REPO_ROOT / "capture" / "ebpf_syscall_watcher.py"
SCHEMA_PATH = REPO_ROOT / "schemas" / "syscall_record.json"
REPLAY_PATH = REPO_ROOT / "data" / "replay" / "host_attack_replay.jsonl"
STORY_TRACE_PATH = REPO_ROOT / "harness" / "results" / "host_attack_story_trace.jsonl"

REQUIRED_FIELDS = ("timestamp", "pid", "uid", "comm", "syscall", "args")


def verify_ebpf_hooks(watcher_path: Path = WATCHER_PATH) -> Dict[str, Any]:
    """Verify both ptrace and process_vm_readv tracepoints are present in watcher."""
    text = watcher_path.read_text(encoding="utf-8")
    has_ptrace = bool(re.search(r"TRACEPOINT_PROBE\(syscalls,\s*sys_enter_ptrace\)", text))
    has_vm_readv = bool(re.search(r"TRACEPOINT_PROBE\(syscalls,\s*sys_enter_process_vm_readv\)", text))
    has_map_ptrace = '"ptrace"' in text
    has_map_vm_readv = '"process_vm_readv"' in text
    return {
        "ptrace_hooked": has_ptrace and has_map_ptrace,
        "process_vm_readv_hooked": has_vm_readv and has_map_vm_readv,
        "both_t1055_008_hooks_present": has_ptrace and has_map_ptrace and has_vm_readv and has_map_vm_readv,
    }


def validate_jsonl_conformance(jsonl_path: Path) -> Dict[str, Any]:
    """Validate every record in a JSONL file against SyscallRecord v2.0-frozen."""
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    if schema.get("version") != "2.0-frozen" or schema.get("status") != "frozen":
        raise ValueError("schemas/syscall_record.json must remain frozen at v2.0-frozen")

    errors: List[str] = []
    count = 0
    syscalls_seen: Dict[str, int] = {}
    prev_ts = None
    non_monotonic = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            count += 1
            rec = json.loads(line)
            for field in REQUIRED_FIELDS:
                if field not in rec:
                    errors.append(f"line {idx}: missing required field '{field}'")
            if not isinstance(rec.get("timestamp"), (int, float)):
                errors.append(f"line {idx}: timestamp must be number")
            if not isinstance(rec.get("pid"), int):
                errors.append(f"line {idx}: pid must be int")
            if not isinstance(rec.get("uid"), int):
                errors.append(f"line {idx}: uid must be int")
            if not isinstance(rec.get("comm"), str) or len(rec.get("comm", "")) > 64:
                errors.append(f"line {idx}: invalid comm")
            if not isinstance(rec.get("syscall"), str) or not rec.get("syscall"):
                errors.append(f"line {idx}: invalid syscall")
            if not isinstance(rec.get("args"), dict):
                errors.append(f"line {idx}: args must be dict")

            ts = rec.get("timestamp")
            if isinstance(ts, (int, float)):
                if prev_ts is not None and ts < prev_ts:
                    non_monotonic += 1
                prev_ts = ts

            sc = rec.get("syscall", "")
            syscalls_seen[sc] = syscalls_seen.get(sc, 0) + 1

    return {
        "path": str(jsonl_path.relative_to(REPO_ROOT)) if jsonl_path.is_relative_to(REPO_ROOT) else str(jsonl_path),
        "record_count": count,
        "conformant": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors[:10],
        "non_monotonic_timestamps": non_monotonic,
        "ptrace_count": syscalls_seen.get("ptrace", 0),
        "process_vm_readv_count": syscalls_seen.get("process_vm_readv", 0),
    }


def run_week9_conformance_audit() -> Dict[str, Any]:
    """Run full Week 9 hook + replay + D-variant conformance check."""
    hooks = verify_ebpf_hooks()
    replay_report = validate_jsonl_conformance(REPLAY_PATH)
    story_report = validate_jsonl_conformance(STORY_TRACE_PATH)

    with tempfile.TemporaryDirectory() as tmpdir:
        generate_variants(str(STORY_TRACE_PATH), tmpdir)
        padding_report = validate_jsonl_conformance(Path(tmpdir) / "variant_padding.jsonl")
        timing_report = validate_jsonl_conformance(Path(tmpdir) / "variant_timing.jsonl")

    return {
        "week": 9,
        "schema_version": "2.0-frozen",
        "ebpf_hooks": hooks,
        "replay_conformance": {
            "data_replay": replay_report,
            "story_trace": story_report,
            "variant_padding": padding_report,
            "variant_timing": timing_report,
        },
        "all_conformant": (
            hooks["both_t1055_008_hooks_present"]
            and replay_report["conformant"]
            and story_report["conformant"]
            and padding_report["conformant"]
            and timing_report["conformant"]
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_week9_conformance_audit(), indent=2))
