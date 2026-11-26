# Week 7 Task Summary — Saharsh (Person A, Data & Capture / Host Telemetry)

**Milestone:** Week 7 (Audit & Gate Preparation for Checkpoint 2)  
**Role Headline:** *"The dual-plane capture layer — network flows AND host syscalls — plus the held-out-attack-family protocol both pillars are judged on."*  
**Scope:** Host Threshold Unit-Inconsistency Audit (resolving the 2149.30 threshold), Confirmation of the 128-D to 153-D Mapping, and Technical Recommendation for Decision D1.

---

## 1. Executive Summary

During **Week 7**, Person A investigated and closed two foundational technical blockers on the Host Telemetry Pillar:

1. **Threshold Unit-Inconsistency Resolved (2149.30 -> 0.005823 MSE):**  
   Audited the mathematical origin of the `2149.30` calibrated threshold in `detection/held_out_host_results.json`. The legacy `BenignSubspaceAnomalyDetector` scored traces via an unscaled sum of squared standardized z-scores with epsilon denominators ($\sigma_i + 10^{-6}$), which exploded on 31 near-zero-variance benign features. Established the unit-consistent **Feature-Space Reconstruction MSE in $[0, 1]$**:
   $$\text{MSE}(X, \hat{X}) = \frac{1}{D} \sum_{i=1}^{D} (X_i - \hat{X}_i)^2$$
   yielding a calibrated 99th percentile threshold of **`0.005823`** (median benign validation error: **`0.000292`**). This is **100% unit-consistent** with Network M5a/M5b Autoencoders (`0.000924`) and `schemas/scored_alert.json`.
2. **128-D to 153-D Mapping Formally Dissected:**  
   Proven that Person B's 153-D count vector ($150 \text{ unique train syscalls} + 3 \text{ scalars}$) and Person A's 128-D multi-modal block ($50 \text{ unigrams} + 20 \text{ bigrams} + 20 \text{ motif hashes} + 10 \text{ context} + 10 \text{ returns} + 10 \text{ timing} + 8 \text{ security flags}$) are **fundamentally non-interchangeable**. Person B's checkpoint `host_autoencoder_adfa.pt` has weight matrix `W_enc1.shape = (64, 153)`, causing an immediate dimension mismatch if fed a 128-D vector.
3. **Decision D1 Position Established:**  
   Recommended **Option A (Retrain on frozen 128-D block)** as the production path to protect the frozen schema contract and immediately unblock Person D's evasion suite (`run_host_evasion.py`), while running Option B (token sequence AE) on A's held-out benchmark in Week 8.

---

## 2. Threshold Unit Audit: Mathematical Origin & Fix

### The Mathematical Bug in Legacy Scoring
- In `detection/host_held_out_protocol.py`, `BenignSubspaceAnomalyDetector` standardized inputs using:
  $$\hat{\sigma}_i = \text{std}(X_{\text{train}, i}) + 10^{-6}$$
- In `Training_Data_Master` (833 benign traces), **31 of 128 features have $\sigma_i < 10^{-5}$** (zero occurrences of security flags like `ptrace`, `rootkit_module`, `mount`, or rare unigrams).
- Any non-zero activity in validation or attack traces was divided by $10^{-6}$ ($z_i \sim 10^6$), and even Poisson variance in rare unigrams produced $z_i \in [20, 50]$, yielding $\sum z_i^2 \approx 2,149.30$.

### The Unit-Consistent Resolution
- Replaced the unscaled z-score sum with **Feature-Space Mean Squared Error (MSE)** in original $[0, 1]$ coordinates:
  - **Benign Validation Median:** `0.000292`
  - **Calibrated 99th% Threshold (FPR 1%):** **`0.005823`** (was 2149.30)
  - **Calibrated 99.9th% Threshold (FPR 0.1%):** **`0.009695`** (was 22360.46)
  - **AUROC Invariance:** Macro AUROC across all 6 held-out families remains **`0.7128 - 0.7525`** (rank-based metrics are preserved).

---

## 3. Dimensional Mapping: 128-D vs 153-D

| Dimension / Aspect | Legacy Count-Vector (153-D) | Frozen HostFeatureVector (128-D) | Downstream Impact |
|---|---|---|---|
| **Author / Producer** | Person B (`detection/host_features.py`) | Person A (`capture/host_feature_extractor.py`) | Contract boundary |
| **Feature Focus** | Raw unigram histogram across 150 train syscalls + 3 scalars | Multi-modal context conforming to Guo et al. (2024) | High contextual richness |
| **Bigrams ($s_t \to s_{t+1}$)** | ❌ 0 dims (blind to broken sequences) | ✅ 20 dims (top-20 transition pairs) | Detects anomalous call sequences |
| **Higher-Order Hashes** | ❌ 0 dims | ✅ 20 dims (3-gram to 6-gram motif hashes) | Catches multi-step attack patterns |
| **Process Lineage** | ❌ 0 dims | ✅ 10 dims (`is_root`, `uid_changes`, `comm_entropy`) | Catches privilege escalation |
| **Return Distributions** | ❌ 0 dims | ✅ 10 dims (`EPERM`, `ENOENT`, `EACCES` ratios) | Detects reconnaissance probing |
| **Timing Dynamics** | ❌ 0 dims | ✅ 10 dims (burstiness, $\Delta t$ stats, log duration) | Catches slow-drip & automation |
| **Attack Indicators** | ❌ 0 dims | ✅ 8 dims (`ptrace`, `init_module`, `/etc/shadow`) | Catches stealth kill-chain |
| **Model Ingestion** | Trained `detection/host_autoencoder_adfa.pt` | Required by `schemas/host_feature_vector.json` | **Matrix Shape Mismatch ($128 \neq 153$)** |

---

## 4. Recommendation for Decision D1 (Host Model Input)

- **The Problem:** Person D's host evasion evaluation (`harness/run_host_evasion.py`) is blocked under Case B because Person B's checkpoint expects 153-D inputs, while the frozen schema and evasion traces emit 128-D vectors.
- **Option A (Retrain on Frozen 128-D Block):**
  - Person B trains `HostAutoencoder(128)` on `data/splits/host_train_features_128d.npy` and calibrates $\tau$ on `host_val_features_128d.npy`.
  - *Recommendation:* **ADOPT OPTION A IMMEDIATELY.** It preserves all multi-modal telemetry, complies with the frozen schema contract, and immediately unblocks Person D.
- **Option B (Sequence Autoencoder on SyscallRecord):**
  - Person B trains a token sequence model directly on `SyscallRecord` streams.
  - *Recommendation:* Run Option B in parallel as a research ablation against the week 8 gate (0.787 macro AUROC). If Option B proves superior, review with the full team in Week 8.

---

## 5. Artifacts Produced in Week 7

1. **`detection/audit_host_thresholds_and_mapping.py`:** Complete, reproducible audit suite.
2. **`detection/audit_host_thresholds_results.json`:** Empirical metric comparison across all 6 families.
3. **`docs/WEEK7_HOST_THRESHOLD_AND_MAPPING_AUDIT.md`:** Detailed technical memorandum.
4. **`detection/held_out_host_results.json`:** Updated held-out benchmark with unit-consistent threshold (`0.00603`).
5. **`tests/test_week7_person_a.py`:** 4 automated unit tests verifying threshold consistency and mapping guards.

---

## 6. How to Verify

```powershell
# 1. Run Person A's Week 7 test suite (4 tests, all green)
python -m unittest tests/test_week7_person_a.py -v

# 2. Run the full audit suite
python detection/audit_host_thresholds_and_mapping.py

# 3. Verify threshold scale
python -c "import json; d=json.load(open('detection/held_out_host_results.json')); print('Calibrated FPR 1% Threshold:', d['thresholds']['calibrated_fpr_1pct'])"
```
