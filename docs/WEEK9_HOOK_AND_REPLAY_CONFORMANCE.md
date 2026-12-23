# Week 9: `ptrace` + `process_vm_readv` Hook Confirmation & Replay Conformance

**Author:** Saharsh (Person A — Data & Capture)  
**Milestone:** Week 9 — T1055.008 Kill-Chain Signal & Evasion Replay Conformance  
**Boundary:** `schemas/syscall_record.json` remains **frozen at `v2.0-frozen`**.

---

## 1. Hook Confirmation (`capture/ebpf_syscall_watcher.py`)

- **Confirmed `ptrace`:** `TRACEPOINT_PROBE(syscalls, sys_enter_ptrace)` (ID `9`) captures `request`, `pid`, `addr`, `data`.
- **Added `process_vm_readv`:** `TRACEPOINT_PROBE(syscalls, sys_enter_process_vm_readv)` (ID `13`) captures `pid`, `liovcnt`, `riovcnt`, `flags`.
- **Schema Preservation:** Emits standard `SyscallRecord` `v2.0-frozen` JSON without altering `schemas/syscall_record.json` (`args` allows `additionalProperties: true`).

## 2. Replay Conformance for Person D's Variants (`capture/validate_replay_conformance.py`)

Validated `SyscallRecord` `v2.0-frozen` conformance across:
- `data/replay/host_attack_replay.jsonl` (167 records, 5 `ptrace` events)
- `harness/results/host_attack_story_trace.jsonl` (167 records, 5 `ptrace` events)
- `harness/host_evasion_variants.py` outputs:
  - `variant_padding.jsonl` (benign `openat`/`close` padding injected around attack calls)
  - `variant_timing.jsonl` (inter-arrival timestamps stretched by +3600s per attack step)

## 3. Honest Caveat on Recorded Replay vs Live Collector

- `data/replay/host_attack_replay.jsonl` was frozen in Week 6 and contains `ptrace` (5 events) without `process_vm_readv` (0 events).
- Person C's `T1055.008` mapper (`attack_mappers/host_syscall_attack_mapper.json`) requires paired `ptrace` + `process_vm_readv` evidence before firing; live eBPF capture now provides both hooks, while static Week 6 replay remains `ptrace`-only.

## 4. Verification

```bash
python3 capture/validate_replay_conformance.py
python3 -m unittest tests/test_week9_person_a.py -v
```

