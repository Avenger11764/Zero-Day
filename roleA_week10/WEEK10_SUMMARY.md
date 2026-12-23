# Week 10 Task Summary — Saharsh (Person A, Data & Capture)

**Milestone:** Week 10 (Institutional Approval Gate & Replay-Only Source)  
**Boundary:** Neither the eBPF live testbed nor the friends' devices network capture can run without institutional approval; recorded replay is the sole active source.

## Deliverables
1. `capture/institutional_approval_status.json` — Machine-readable approval status (`approved: false` for both gated items, `active_source: "recorded_replay_only"`).
2. `capture/live_capture_gate.py` — Enforcer that blocks `live` mode with `PermissionError` and resolves `auto` to `recorded_replay_only`.
3. `docs/WEEK10_INSTITUTIONAL_APPROVAL_AND_REPLAY_GATE.md` — Policy & usage note.
4. `tests/test_week10_person_a.py` — 3 automated unit tests (3/3 passing).
