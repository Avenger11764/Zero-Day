# Week 9 Task Summary — Saharsh (Person A, Data & Capture / Host Telemetry)

**Milestone:** Week 9 (`ptrace` + `process_vm_readv` Hook Confirmation & Replay Conformance)  
**Boundary:** `schemas/syscall_record.json` remains frozen at `v2.0-frozen`.

## Deliverables
1. `capture/ebpf_syscall_watcher.py` — Added `sys_enter_process_vm_readv` (ID 13) alongside `sys_enter_ptrace` (ID 9).
2. `capture/validate_replay_conformance.py` — Conformance & hook validator for replay and Person D's evasion variants (`variant_padding.jsonl`, `variant_timing.jsonl`).
3. `docs/WEEK9_HOOK_AND_REPLAY_CONFORMANCE.md` — Technical note on T1055.008 readiness and replay vs live capture caveats.
4. `tests/test_week9_person_a.py` — 2 automated unit tests (2/2 passing).

