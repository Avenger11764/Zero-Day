# Host Pillar Research — SAE Integrity & Improvement

Owner: trex2 (DEEP-PC operator). Date: 2026-11-27.

## 1. Current state (measured, honest)

- **128-D SAE** (HostAutoencoder on ADFA-LD→128-D): val AUC 0.71, test AUC 0.73,
  1/374 attacks at 1% FPR. Baseline not detected on mock kill-chain (calibration
  transfer problem). Alternative detectors worse (IsolationForest 0.52, OneClassSVM 0.57).
- **153-D ADFA-LD path** (host_features.py, exp_host_ablation): AE 0.7768±0.0050 vs
  HMM 0.7217 on ADFA-LD (Week 5). Better, but no evasion harness.
- **Mock kill-chain** (host_attack_scenario.py, 167 events): detects with overfit
  60-epoch model (0.1017 > 0.0427) but not with properly calibrated threshold.

## 2. Literature survey (host-based anomaly detection)

| Paper / Method | Dataset | Key idea | Result |
|---|---|---|---|
| VLRAE4ID (2024) | ADFA-LD | LSTM VAE (dynamic) + static frequency features | AUC 0.93, TPR 90%, FPR 13% |
| Complete syscall info (2024) | LID-DS | Process name + thread ID + return value + directed graph features + AE | 96.8% acc, 97.7% F1 |
| Position-specific scoring (2025) | ADFA-LD, UNM | Position-aware content+structure scoring | DR 1.0, FPR 0.017 |
| Semantic feature fusion (2024) | ADFA-LD | Semantic abstraction + attention (TextCNN) | F1 0.980, FPR < 2.2% |
| U-SCAD (2025) | Containers | eBPF + VAE-LSTM, unsupervised | acc > 92.85% |
| In-kernel IDS (2025) | Packets | eBPF + QAT autoencoder | 224K pkt/s |

### Key insights

1. **Dynamic features matter**: Sequence order (LSTM/VAE) captures temporal
   patterns that static count vectors miss. VLRAE4ID's dynamic features (reconstruction
   error of LSTM VAE) are the main discriminator.
2. **Complete information**: Using return values, process names, thread IDs (not just
   syscall names) dramatically improves detection (96.8% vs ~70%).
3. **Semantic abstraction**: Mapping syscalls to semantic groups + attention reduces
   false positives and improves robustness to obfuscation.
4. **eBPF enables real-time**: In-kernel IDS achieves 224K pkt/s vs 3.2K user-space.

## 3. What can be done on DEEP-PC (Windows, no eBPF)

### 3a. LSTM autoencoder on ADFA-LD (feasible)
- Train an LSTM AE on benign syscall sequences (ADFA-LD has 833 benign train traces).
- Use the LSTM reconstruction error as the anomaly score.
- Expected: AUC ~0.93 (per VLRAE4ID), much better than the feedforward SAE (0.71).
- This is the highest-impact improvement available on DEEP-PC.

### 3b. Improve 128-D features (feasible)
- Fill context/timing/ret dims (90-127) with derived values instead of defaults.
- Add n-gram entropy, sequence length, unique syscall ratio.
- Partially done (context dims derived from syscall presence).

### 3c. Train on 153-D ADFA-LD (already done, better AUC 0.78)
- The 153-D count-vector path (exp_host_ablation) has better detection.
- But no evasion harness for 153-D. Could adapt run_host_evasion.py to 153-D.

### 3d. Host drift monitoring (feasible)
- Wire an M6-equivalent for host scores: 3 streams (relational/per_flow/fused).
- Needs benign baseline computation + alarm threshold.

### 3e. eBPF data (NOT feasible on Windows)
- Requires Linux + BCC + kernel headers.
- Would need a Linux VM or WSL2.
- The mock trace (host_attack_scenario.py) provides a synthetic alternative.

## 4. Recommended next steps (priority order)

1. **LSTM AE on ADFA-LD** — highest impact. Train on benign sequences, evaluate AUC.
   If AUC > 0.9, this is a real improvement over the feedforward SAE (0.71).
2. **Adapt host evasion harness to 153-D** — use the better 153-D model for evasion
   testing. Requires modifying run_host_evasion.py to accept 153-D.
3. **Host drift monitoring** — wire M6-equivalent for host scores.
4. **eBPF on WSL2** — if a Linux environment is available, capture real host traces.

## 4b. Scoring variants (2026-12-11) — tried, not promoted

The mean-MSE scorer dilutes the 8 security-flag dims (120-127) by 1/128. Tested
alternatives on the SAME checkpoint (`detection/exp_host_scoring_variants.py`):

| Scorer | ADFA-LD val AUC | test AUC | mock baseline | flagged? |
|---|---|---|---|---|
| mean MSE (current) | 0.7120 | 0.7276 | 0.1982 (thr 0.2396) | no |
| max per-dim error | 0.6988 | 0.7036 | 0.3000 (thr 0.3005) | no (by 0.0005) |
| top-8 mean error | 0.6072 | 0.6347 | 0.285234 (thr 0.285199) | "yes" by +3.5e-5 |
| security-weighted MSE | 0.7113 | 0.7256 | 0.1804 (thr 0.2400) | no |

Honest verdict: **not promoted.** top-8 only crosses the 99th-pct threshold by
3.5e-5, and the mock score (0.285234) is still BELOW the benign maximum
(0.287156), i.e. inside the benign range; it is threshold noise, not detection.
The mock's largest errors are dims 97/45/112/118, not the security flags. top-8
also loses ADFA-LD AUC (0.607 vs 0.712) and flags all three variants identically
(0.2852), so it cannot measure evasion. Security-weighted MSE does not move the
mock score. Further scoring tweaks are not the bottleneck; the features are.

## 5. Constraints

- DEEP-PC is Windows. eBPF (BCC) requires Linux.
- ADFA-LD is the only host dataset available (5951 traces, 833 benign train).
- The 128-D schema (host_feature_vector.json) is frozen; changes require a new version.
- The host evasion harness (run_host_evasion.py) is 128-D only.
- No fabricated scores. Method rule: baseline must be flagged before claiming evasion.
