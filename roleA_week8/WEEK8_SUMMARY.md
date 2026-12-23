# Week 8 Task Summary — Saharsh (Person A, Data & Capture / Host Telemetry)

**Milestone:** Week 8 (Decision D1 Comparison Harness & Published Split Manifest)  
**Scope:** Controlled D1 comparison protocol (128-D block vs `SyscallRecord` token stream) on the exact same held-out ADFA-LD split and 4-seed band `[0, 1, 2, 3]`, feeding Person B's Week 8 gate (`macro AUROC > 0.787`).

## Deliverables
1. `detection/d1_comparison_protocol.py` — Controlled D1 comparison harness + stdlib-safe manifest/gate verifier.
2. `data/splits/d1_comparison_manifest.json` — Published split & seed manifest with SHA-256 hashes and protocol parity guarantees.
3. `docs/WEEK8_D1_COMPARISON_AND_SPLIT_MANIFEST.md` — Technical note explaining why E01 (`0.8340`) is not comparable until run on A's held-out protocol.
4. `tests/test_week8_person_a.py` — 4 automated unit tests (4/4 passing).

## Verification
```bash
python3 detection/d1_comparison_protocol.py --verify-manifest --write-manifest
python3 -m unittest tests/test_week8_person_a.py -v
```
