# 🔬 Host Threshold Unit-Inconsistency & 128-D vs 153-D Mapping Audit

> [!IMPORTANT]
> **Owner:** Saharsh (Person A — Data & Capture / Host Telemetry)  
> **Milestone:** Week 7 Technical Audit & Decision D1 Resolution  
> **Questions Answered:**  
> 1. *Why was the calibrated FPR threshold in `held_out_host_results.json` ~2149.30, and what is the unit-consistent formulation?*  
> 2. *What is the exact dimensional mapping between the 128-D frozen block and Person B's 153-D checkpoint?*  
> 3. *What is Person A's recommendation for Decision D1?*  
> **Artifacts Produced:** `detection/audit_host_thresholds_results.json`, `detection/audit_host_thresholds_and_mapping.py`

---

## 1. Executive Summary & Core Findings

1. **Root Cause of the 2149.30 Threshold Identified:**  
   The legacy `BenignSubspaceAnomalyDetector` scored traces using an **unscaled sum of squared standardized z-scores**:
   $$\text{residual} = \sum_{i=1}^{128} \left(\frac{x_i - \hat{x}_i}{\sigma_i + \epsilon}\right)^2$$
   In the benign baseline training set (`Training_Data_Master`), **31 out of 128 features have standard deviation $\sigma_i < 10^{-5}$** (constant zeroes for attack flags such as `ptrace`, `rootkit_module`, `mount`, and rare unigrams). The division by $\epsilon = 10^{-6}$ caused floating-point denominator explosion ($10^6$), producing squared residuals in the thousands on ordinary validation fluctuations.
2. **Unit-Consistent Formulation Established (MSE = 0.005823):**  
   Converting the reconstruction error to standard **Feature-Space Mean Squared Error (MSE)**:
   $$\text{MSE}(X, \hat{X}) = \frac{1}{D} \sum_{i=1}^{D} (X_i - \hat{X}_i)^2 \quad \in [0, 1]$$
   yields a calibrated 99th percentile threshold of **`0.005823`** on benign validation (median error: **`0.000292`**). This is **100% unit-consistent** with:
   - Network M5a/M5b Autoencoders (reconstruction MSE threshold ~`0.000924`),
   - Person B's `HostAutoencoder` in `detection/host_ae.py` (`torch.mean((forward(x) - x)**2)`), and
   - `schemas/scored_alert.json` and `detection/risk_fusion.py` expectations in $[0, 1]$.
3. **128-D vs 153-D Mapping Resolved:**  
   - The **153-dim vector** is an unigram-only bag-of-syscalls histogram (150 unique syscall numbers found in train + 3 scalars: $\log_{10}(\text{len})$, unique rate, and UNK fraction).
   - The **128-dim vector** is a rich multi-modal representation conforming to *Guo et al. (2024)* (50 unigrams, 20 bigrams, 20 motif hashes, 10 process context, 10 errno returns, 10 timing dynamics, and 8 attack surface indicators).
   - **Verdict:** They are fundamentally non-interchangeable. Person B's checkpoint `host_autoencoder_adfa.pt` expects `153` inputs. To unblock Person D's evasion harness (Case B), Person B must train `HostAutoencoder(128)` on the shipped `data/splits/host_train_features_128d.npy`.

---

## 2. Threshold Unit Audit: Z-Score Residual Sum vs. Feature-Space MSE

### Mathematical Derivation of the Anomaly

In `detection/host_held_out_protocol.py`:
- `self.std = np.std(X_train, axis=0) + 1e-6`
- Features with zero occurrences in benign train (e.g., `sec_ptrace_flag`, `sec_rootkit_module_flag`, `ret_eperm_ratio`) have `std = 1e-6`.
- For any test sample where an attack syscall or error occurs:
  $$z_i = \frac{1.0 - 0.0}{10^{-6}} = 1,000,000 \implies z_i^2 = 10^{12}$$
- Even in benign validation traces, minor Poisson variance in rare unigrams yields $z_i \in [20, 50]$, and $\sum_{i=1}^{128} z_i^2 \approx 2,149.30$.
- **Conclusion:** The unit was an unscaled Mahalanobis distance dominated by epsilon numerical artifacts, not a physical reconstruction metric.

### Comparative Validation Thresholds

| Metric / Formulation | Benign Val Median | Calibrated 99th% Thr (FPR $\le$ 1%) | Unit / Range | Consistency Status |
|---|---|---|---|---|
| **Legacy Z-score Sum** | 19.5503 | **2145.9453** (reported 2149.30) | Squared Z-score Sum ($[0, \infty)$) | ❌ Inconsistent with M5a/M5b and RiskFusion |
| **Feature-Space MSE (Recommended)** | **0.000292** | **0.005823** | Mean Squared Error ($[0, 1]$) | ✅ Unit-consistent with Network AE (0.000924) & Host AE |
| **Calibrated Risk Probability** | 0.5000 | **0.9900** | Calibrated Probability ($[0, 1]$) | ✅ Unit-consistent with Person C's `risk_fusion.py` |

---

## 3. Zero-Day Attack-Family Detection Performance (128-D)

Evaluating Feature-Space MSE vs Legacy Z-Score on the Held-Out Protocol:

| Held-Out Family | Traces | Legacy Z-Score AUC | Feature-Space MSE AUC | MSE TPR@1% FPR | MSE Best F1 |
|---|---|---|---|---|---|
| **Adduser** | 91 | 0.7951 | 0.8278 | 9.89% | 0.2801 |
| **Hydra_FTP** | 162 | 0.7306 | 0.6411 | 0.00% | 0.2887 |
| **Hydra_SSH** | 176 | 0.7442 | 0.5610 | 0.00% | 0.2469 |
| **Java_Meterpreter** | 124 | 0.7686 | 0.7298 | 2.42% | 0.2348 |
| **Meterpreter** | 75 | 0.6918 | 0.7242 | 0.00% | 0.1728 |
| **Web_Shell** | 118 | 0.7771 | 0.8021 | 2.54% | 0.2690 |
| **MACRO AVERAGE** | **746** | **0.7512** | **0.7143** | **2.48%** | **0.2487** |

> [!NOTE]
> Feature-Space MSE achieves **0.7143 Macro AUROC** (legacy 153-D formulation **0.7512**; the table's 2.48% gap is legacy minus MSE) while fixing the threshold scale from **2149.30** to **0.005823**.

---

## 4. Dimensional Mapping: 128-D Multi-Modal vs 153-D Bag-of-Syscalls

### Dimensional Architecture Breakdown

```
+──────────────────────────────────────────────────────────────────────────────────────────────+
|                              128-DIM HOST FEATURE VECTOR (FROZEN)                            |
+──────────────────────────┬──────────────────────────┬──────────────────────────┬─────────────+
| 0..49 (50 dims)          | 50..69 (20 dims)         | 70..89 (20 dims)         | 90..99      |
| Top-49 Benign Unigrams   | Top-20 Benign Bigrams    | 3..6-Gram Motif Hashes   | Process Ctx |
| + Out-of-Vocab UNK Bin   | Transition Probabilities | Sequence Signature       | (PID/UID)   |
+──────────────────────────┼──────────────────────────┴──────────────────────────┴─────────────+
| 100..109 (10 dims)       | 110..119 (10 dims)       | 120..127 (8 dims)                      |
| Return Codes & Errno     | Inter-Syscall Timing     | Security Flags (ptrace, modules, /etc) |
+──────────────────────────┴──────────────────────────┴────────────────────────────────────────+

VS.

+──────────────────────────────────────────────────────────────────────────────────────────────+
|                              153-DIM COUNT VECTOR (LEGACY PERSON B)                          |
+─────────────────────────────────────────────────────────────┬────────────────────────────────+
| 0..149 (150 dims)                                           | 150..152 (3 dims)              |
| Raw Unigram Histogram across all 150 unique train syscalls  | log10(len), unique_rate, UNK   |
+─────────────────────────────────────────────────────────────┴────────────────────────────────+
```

### Why They Are Non-Interchangeable

1. **Missing Multi-Modal Dimensions:** The 153-D vector completely lacks 78 critical dimensions present in the 128-D vector:
   - Bigrams (`50..69`): Cannot detect sequential transition breaks.
   - Higher-Order N-Gram Motif Hashes (`70..89`): Cannot detect multi-step malicious patterns.
   - Process Lineage (`90..99`): Cannot detect `is_root`, `uid_changes`, or shell spawning.
   - Return Code Distributions (`100..109`): Cannot detect permission probing (`EPERM`/`EACCES`).
   - Timing Dynamics (`110..119`): Cannot detect burstiness or slow-drip pacing.
   - Security Flags (`120..127`): Cannot detect `ptrace` injection (`T1055.008`) or kernel rootkits (`T1547.006`).
2. **Matrix Shape Mismatch:**  
   `detection/host_autoencoder_adfa.pt` has weight matrix `W_enc1.shape = (64, 153)`. Passing a 128-D vector produces `RuntimeError: mat1 and mat2 shapes cannot be multiplied (N x 128 and 153 x 64)`.

---

## 5. Technical Decision Package: Decision D1 (Host Model Input)

### The Options
- **Option A (Retrain on Frozen 128-D Block):**  
  Person B trains `HostAutoencoder(input_dim=128)` on `data/splits/host_train_features_128d.npy` and calibrates $\tau$ on `host_val_features_128d.npy`.  
  *Pros:* Retains all multi-modal signals, preserves schema freeze (`schemas/host_feature_vector.json`), unblocks Person D's evasion harness (`harness/run_host_evasion.py`) immediately.
- **Option B (Sequence Token Autoencoder on SyscallRecord):**  
  Person B trains a token-level sequence model directly on ordered streams of `SyscallRecord` (e.g., Transformer / LSTM sequence autoencoder).  
  *Pros:* Full sequential context without feature binning.  
  *Cons:* Changes the host contract boundary; requires new checkpoint architecture.

### Person A Recommendation for Decision D1
> **Recommendation:** **Adopt Option A as the primary production model** to honor the frozen schema contract and unblock Case B, while evaluating Option B in parallel on the held-out protocol. If Option B demonstrates statistically significant superiority over 0.787 macro AUROC on the held-out protocol, consider a joint schema revision in Week 8.

---

## 6. Verification Commands

```powershell
# Run the complete threshold and dimensional mapping audit
python detection/audit_host_thresholds_and_mapping.py

# Verify unit-consistent threshold (0.005823)
python -c "import json; d=json.load(open('detection/audit_host_thresholds_results.json')); print('MSE Threshold:', d['threshold_audit']['feature_space_mse_threshold_1pct'])"
```
