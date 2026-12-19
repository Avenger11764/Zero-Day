# tests

Pytest suites for schemas, host pillar, drift, risk fusion and teammates' weekly deliverables.

Run: `.\venv\Scripts\python.exe -m pytest tests -q`

**Owner:** Deep (B), Aditya (C), Saharsh Singh (A)  ·  **Status:** active

| File | What it is |
|---|---|
| `test_schemas_frozen.py` | Guards the frozen schemas in `schemas/` |
| `test_host_*.py` | Host scoring, SAE integrity, drift, SHAP, syscall mapper |
| `test_risk_fusion.py` | Risk fusion interfaces |
| `test_week7_drift.py` | Week 7 drift checks |
| `test_week6_person_a.py`, `test_week7_person_a.py` | Saharsh's week 6 / week 7 deliverables |
