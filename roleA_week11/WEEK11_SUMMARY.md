# Week 11 Task Summary — Saharsh (Person A, Data & Capture)

**Milestone:** Week 11 (Data, Splits & Collector Freeze)  
**Boundary:** No new collectors; schemas, splits, and replay artifacts are SHA-256 frozen to protect evaluation.

## Deliverables
1. `data/freeze_data_and_splits.py` — SHA-256 freeze manifest generator & verifier + `check_no_new_collectors()`.
2. `data/splits/FREEZE_MANIFEST.json` — Frozen manifest pinning 18 artifacts (schemas, splits, replay, approval gate, and 7 capture scripts).
3. `docs/WEEK11_DATA_AND_SPLITS_FREEZE.md` — Freeze scope and verification guide.
4. `tests/test_week11_person_a.py` — 3 automated unit tests (3/3 passing).
