# Week 8: Decision D1 Comparison Harness & Published Split Manifest

**Author:** Saharsh (Person A — Data & Capture)  
**Milestone:** Week 8 — Host Gate Preparation (`0.787` unigram macro AUROC)  
**Decision Alignment:** D1 (128-D block vs `SyscallRecord` token stream), D4 (existing variants only)

---

## 1. Objective

Make **Decision D1 Option A** (frozen 128-D `HostFeatureVector`) and **Option B** (`SyscallRecord` token stream Sequence AE) strictly comparable on **Person A's held-out ADFA-LD split** and **4-seed band `[0, 1, 2, 3]`**, feeding Person B's Week 8 gate (`macro AUROC > 0.787`).

## 2. Why E01 Numbers Were Not Comparable

- `experiments/E01_host_seqae/ablation_host_seqae_torch.json` reported `0.8340 ± 0.0037` mean AUC over seeds `[0, 1, 2, 3]`, but used a different train/test protocol rather than Person A's held-out attack-family split.
- `detection/held_out_host_results.json` reported `0.7949` unigram macro AUROC and `0.7128` 128-D subspace macro AUROC on Person A's held-out split (`833` train benign, `2,186` val benign, `2,932` test = `2,186` benign + `746` attack across 6 held-out families).

## 3. Published Split & Seed Contract (`data/splits/d1_comparison_manifest.json`)

- **Train benign:** `833` traces (`host_train_features_128d.npy`)
- **Val benign:** `2,186` traces (`host_val_features_128d.npy`)
- **Test total:** `2,932` traces (`2,186` benign + `746` attack)
  - `Adduser`: 91
  - `Hydra_FTP`: 162
  - `Hydra_SSH`: 176
  - `Java_Meterpreter`: 124
  - `Meterpreter`: 75
  - `Web_Shell`: 118
- **Seeds:** `[0, 1, 2, 3]`
- **Week 8 Gate:** `macro AUROC > 0.787`
- **Schema boundary:** Option A preserves `schemas/host_feature_vector.json` (`v1.0-frozen`); Option B requires team-wide agreement if it changes the host consumer contract.

## 4. Verification

```bash
python3 detection/d1_comparison_protocol.py --verify-manifest --write-manifest
python3 -m unittest tests/test_week8_person_a.py -v
```
