# Week 10: Institutional Approval Gate & Replay-Only Source Policy

**Author:** Saharsh (Person A — Data & Capture)  
**Milestone:** Week 10 — Live Capture Governance  
**Boundary:** Approval first; recorded replay is the sole active source until approval is granted.

---

## 1. Gated Items Requiring Institutional Approval

1. **eBPF live testbed** (`capture/ebpf_syscall_watcher.py`)
2. **Network capture with friends' devices** (handover item)

Both are recorded as `approved: false` in `capture/institutional_approval_status.json`.

## 2. Programmatic Enforcement (`capture/live_capture_gate.py`)

- `resolve_capture_source("live")` raises `PermissionError` while either item lacks an explicit `approved: true` and `approval_ref`.
- `resolve_capture_source("auto")` resolves strictly to `recorded_replay_only`, pointing to `data/replay/host_attack_replay.jsonl` (and recorded offline datasets).

## 3. Verification

```bash
python3 capture/live_capture_gate.py
python3 -m unittest tests/test_week10_person_a.py -v
```
