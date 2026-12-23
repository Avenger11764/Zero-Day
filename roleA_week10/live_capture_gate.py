"""
Week 10 Institutional Approval Gate & Replay-Only Enforcer (Person A)
======================================================================
Enforces the team boundary:
  Two items need institutional approval before running:
    1. eBPF live testbed (capture/ebpf_syscall_watcher.py)
    2. Network capture with friends' devices
  Until approval is recorded in capture/institutional_approval_status.json,
  live capture is blocked and recorded replay is the sole permitted source.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
APPROVAL_PATH = REPO_ROOT / "capture" / "institutional_approval_status.json"
REPLAY_PATH = REPO_ROOT / "data" / "replay" / "host_attack_replay.jsonl"


def load_approval_status(path: Path = APPROVAL_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_live_capture_approved(item: str, status: Dict[str, Any] | None = None) -> bool:
    st = status or load_approval_status()
    gated = st.get("gated_items", {})
    if item not in gated:
        return False
    entry = gated[item]
    return bool(entry.get("approved") is True and entry.get("approval_ref"))


def resolve_capture_source(requested_mode: str = "auto", status: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """
    Resolve the permitted data source.
    Raises PermissionError if requested_mode == 'live' without approval.
    """
    st = status or load_approval_status()
    ebpf_ok = is_live_capture_approved("ebpf_live_testbed", st)
    net_ok = is_live_capture_approved("friends_devices_network_capture", st)

    if requested_mode == "live":
        if not (ebpf_ok and net_ok):
            raise PermissionError(
                "Live capture blocked: institutional approval not granted for "
                "ebpf_live_testbed and/or friends_devices_network_capture. "
                "Use recorded replay instead."
            )
        return {"mode": "live", "replay_only": False}

    if not REPLAY_PATH.exists():
        raise FileNotFoundError(f"Required replay source missing: {REPLAY_PATH}")

    return {
        "mode": "recorded_replay_only",
        "replay_only": True,
        "ebpf_live_testbed_approved": ebpf_ok,
        "friends_devices_capture_approved": net_ok,
        "replay_path": str(REPLAY_PATH.relative_to(REPO_ROOT)),
    }


if __name__ == "__main__":
    print(json.dumps(resolve_capture_source("auto"), indent=2))
