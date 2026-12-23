# Week 11: Data, Splits & Collector Freeze

**Author:** Saharsh (Person A — Data & Capture)  
**Milestone:** Week 11 — Code & Data Freeze  
**Boundary:** No new collectors; splits, schemas, and replay traces are locked.

---

## 1. Frozen Scope

`data/splits/FREEZE_MANIFEST.json` pins SHA-256 checksums for **18 tracked artifacts**:
- **4 frozen schemas:** `syscall_record.json` (`v2.0-frozen`), `host_feature_vector.json` (`v1.0-frozen`), `feature_vector.json`, `scored_alert.json`
- **4 split artifacts:** `host_splits_manifest.json`, `host_feature_names.json`, `host_test_labels.json`, `d1_comparison_manifest.json`
- **2 replay artifacts:** `host_attack_replay.jsonl`, `replay_manifest.json`
- **1 approval status:** `capture/institutional_approval_status.json`
- **7 capture scripts:** exact allowlist in `capture/` (`No new collectors` enforced by `check_no_new_collectors()`).

## 2. Verification

```bash
python3 data/freeze_data_and_splits.py --verify
python3 -m unittest tests/test_week11_person_a.py -v
```
