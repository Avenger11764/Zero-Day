# Host Pillar Research — SAE Integrity & Improvement

Owner: trex2 (DEEP-PC operator). Last corrected: 2026-12-16.
Full model-evaluation handoff: [`docs/report/Chapter_Model_Evaluation.md`](report/Chapter_Model_Evaluation.md).

## 1. Current state (measured, honest — supersedes the 2026-11-27/12-11 notes)

The branch host numbers were rebuilt from scratch under the frozen 128-D feature
contract and are now recorded in numbered experiments **E96–E104**:

- **128-D SAE rebuilt (E96, 4 seeds, bottleneck 4/8):** val AUROC
  `0.7262 ± 0.0061`, test AUROC `0.7448 ± 0.0062` at threshold `0.2423 ± 0.0017`
  (99th percentile of benign validation scores), test benign FPR `1.21%`,
  test attack recall `0.27%` (1/374 each seed). Bottleneck 8 gives `0.7318 ±
  0.0037` / `0.7490 ± 0.0020`: no meaningful difference; bottleneck 4 is kept
  only for continuity. Canonical checkpoint:
  `detection/host_autoencoder_128d.pt` (seed 0, threshold `0.241245`).
- **Feature extractor reverted:** the branch's ADFA-LD context-default heuristic
  in `capture/host_feature_extractor.py` was reverted to the frozen constant
  defaults. Rebuilding `data/splits` reproduces every tracked manifest SHA-256
  hash exactly. ADFA-LD has no process/args/return/timing telemetry, so derived
  context values were not semantically supported.
- **Leak-free baselines (E97):** IsolationForest test AUROC `0.3720 ± 0.0500`
  (below chance), OneClassSVM peaks at `0.6039` (raw, ν=0.1), both below the
  SAE `0.7448`. The old `0.52` / `0.57` figures came from a leaky split and are
  superseded.
- **Scoring variants (E99):** mean MSE `0.7448`, max-dim `0.5292`, top-8 mean
  `0.7041`, security-weighted `0.7485` test AUROC. None flags the mock
  kill-chain in any seed (`0/4` for all scorers/variants); top-8's old
  "+3.5e-5 yes" was single-seed threshold noise. Not promoted.
- **Row-z arms (E100):** `row_z_log_true` (branch path; negative values clipped
  to 0 by `HostScaler(log=True)`) gives test AUROC `0.7315 ± 0.0111` and flags
  the mock `0/4`; `row_z_log_false` (plain min-max) flags mock `4/4` but
  collapses ADFA-LD test AUROC to `0.5526 ± 0.0345`. Not a usable detector and
  not promoted.
- **LSTM sequence AE (E98):** val AUROC `0.7997 ± 0.0077`, test AUROC
  `0.8116 ± 0.0078`, calibrated recall `5.88% ± 4.60%`. After fixing the
  numeric-vocab/name-vocab and checkpoint `V+1` bugs, it **does detect** the
  mock kill-chain in `4/4` seeds (score `6.5269 ± 0.6529` vs threshold
  `4.5510`); padding and timing variants are also flagged `4/4`. Timing has the
  same score as original because the model ignores timestamps. The old
  "1.92 < 3.82, not detected" claim was a bug, not calibration transfer.
- **LSTM-VAE (E101):** deterministic evaluation via `μ`, same tokenisation and
  `max_len=200` as E98. Val AUROC `0.8089 ± 0.0084`, test AUROC `0.8258 ±
  0.0079`, calibrated recall `10.29% ± 1.83%`, mock flagged `4/4`. Best epochs
  are 27–29 of 30 (grid edge) and it was not run on the clean held-out gate;
  candidate only, not promoted.
- **Clean held-out-family gate (E104, Week-8 D1):** train 833 benign, all 4,372
  `val_benign` for calibration/eval, all 746 attacks across 6 families,
  benign-only epoch selection/threshold. Unigram subspace baseline macro AUROC
  `0.7949`; rich 128-D SVD `0.7128`; Option A 128-D SAE `0.7122 ± 0.0085`
  (macro calibrated TPR `0.23%`); Option B LSTM sequence AE `0.7918 ± 0.0097`
  (macro calibrated TPR `7.97%`). **Gate not met** (`gate_passed=false`,
  LSTM AE `-0.0031` vs unigram, SAE `-0.0826`). Recorded as an honest negative;
  do not quote E98's `0.8116` as a held-out gate result (epoch selection used
  validation-attack AUROC).
- **153-D count-vector AE path (E23, Week 5):** `0.7768 ± 0.0050` vs HMM
  `0.7217` on its own feature path; reference only. No 128-D evasion harness
  coverage.
- **Mock kill-chain / hybrid rule (E102):** canonical SAE scores baseline
  `0.192862`, padding `0.198940`, timing `0.188204` vs threshold `0.241245`
  → SAE baseline not detected, SAE evasion not measurable. The separate dim-127
  `sec_attack_surface_score >= 0.5` rule flags all three (security score 1.000;
  0/4,372 ADFA-LD benign ≥ 0.5, benign max 0.30) → no hybrid evasion by these
  transforms, but this is a signature-like rule layer on rich args/flags, **not**
  zero-day anomaly detection and it cannot raise ADFA-LD AUC.
- **Host drift wiring (E103, PASS wiring only):** rolling-mean +0.05 rule on
  benign baseline 2,186 traces (`mean 0.200293`, `std 0.012085`). Benign test
  split drift `+0.000257` (stable), attack stream `+0.008601` (stable; honest
  weak-detector result), synthetic `+0.06` stream `+0.068601`
  (`drift_detected`, labelled synthetic). This is a wiring/saturation gauge, not
  real-data concept-drift evidence.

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

1. **Dynamic features matter:** sequence order (LSTM/VAE) captures patterns
   static count vectors miss, and E98/E101 confirm this on the split protocol.
   It is not enough by itself to beat a simple unigram baseline on the clean
   held-out-family protocol (E104).
2. **Complete information:** using return values, process names and thread IDs,
   not just syscall names, dramatically improves detection (96.8% vs ~70%).
   ADFA-LD lacks these fields.
3. **Semantic abstraction:** mapping syscalls to semantic groups and attention
   reduces false positives and improves robustness to obfuscation.
4. **eBPF enables real-time:** in-kernel IDS achieves 224K pkt/s vs 3.2K
   user-space.

## 3. What can be done on DEEP-PC (Windows, no eBPF)

### 3a. LSTM autoencoder on ADFA-LD (done, E98/E101)
- Plain LSTM AE split-protocol test AUROC `0.8116 ± 0.0078`, LSTM-VAE `0.8258
  ± 0.0079`; both detect the mock kill-chain `4/4`.
- Clean benign-selected LSTM AE held-out macro AUROC `0.7918 ± 0.0097` (E104),
  still below unigram `0.7949`. Not promoted.
- Expected `~0.93` from VLRAE4ID did not transfer: that work uses richer dynamic
  features on the same traces, whereas this pipeline has syscall names only.

### 3b. Improve 128-D features (frozen contract)
- The derived context/timing/ret defaults were reverted to frozen constants.
  ADFA-LD cannot supply process/args/return/timing, and invented derived values
  invalidated split hashes. Feature work requires rich eBPF/Linux traces, not
  fabricated ADFA defaults.
- Adding entropy/sequence-length/unique-syscall features is possible only as a
  new feature-vector version, not inside the frozen v3.0 schema.

### 3c. 153-D ADFA-LD count-vector path (reference only)
- E23: AE `0.7768 ± 0.0050` vs HMM `0.7217` on its own path; no evasion
  harness. Not directly comparable to E96's 128-D frozen schema.

### 3d. Host drift monitoring (wired, E103)
- M6-equivalent rolling-mean +0.05 monitor on host scores: benign/attack stable,
  synthetic +0.06 alarms. See scope caveats in section 4c.

### 3e. eBPF data (not feasible on Windows)
- Requires Linux + BCC + kernel headers (Linux VM or WSL2).
- The mock trace (`host_attack_scenario.py`) is a synthetic rich-record
  alternative, not a zero-day dataset.

## 4. Recommended next steps (priority order)

1. **Accept the measured negative at the Week-8 gate.** Report E104 honestly;
   do not promote a 128-D or sequence host model on a gate-pass claim.
2. **Richer data, not more scoring** — the remaining gap is features. eBPF/Linux
   traces with return values, process names, thread IDs and timing are the fix.
3. **Sequence model as future candidate** — LSTM AE is the strongest neural arm
   (E104 macro `0.7918`, calibrated TPR `7.97%`) and is closest to unigram
   `0.7949`; retest only with richer telemetry and a clean benign-only VAE grid.
4. **Position-specific scoring (2025 paper)** — DR 1.0 / FPR 0.017 on ADFA-LD is
   the strongest published ADFA-LD method and has not been implemented here.
5. **Host drift calibration** — E103 is a wiring/saturation gauge only; calibrate
   a relative threshold on deployment host traffic before operational use.

## 4b. Scoring variants (E99, 2026-12-16) — tried, not promoted

Four scorers on the four canonical E96 bottleneck-4 checkpoints:

| Scorer | ADFA-LD val AUROC | test AUROC | Mock original | Flagged seeds |
|---|---|---|---|---|
| mean MSE | 0.7262 ± 0.0061 | 0.7448 ± 0.0062 | 0.19293 ± 0.00068 | 0/4 |
| max per-dim error | 0.5297 ± 0.1745 | 0.5292 ± 0.1766 | 0.29557 ± 0.00638 | 0/4 |
| top-8 mean error | 0.6876 ± 0.0296 | 0.7041 ± 0.0154 | 0.28515 ± 0.00258 | 0/4 |
| security-weighted MSE | 0.7319 ± 0.0081 | 0.7485 ± 0.0086 | 0.17664 ± 0.00086 | 0/4 |

Padding and timing variants are also `0/4` for every scorer. The old single-seed
"top-8 yes by +3.5e-5" is threshold noise. Honest verdict: **not promoted**;
the bottleneck is the feature space/data, not the scalar scoring rule.

## 4c. Further model attempts (E98–E101 / E103)

| Attempt | Val AUROC | Test AUROC | Mock baseline | Verdict |
|---|---|---|---|---|
| LSTM AE (E98, split) | 0.7997 ± 0.0077 | 0.8116 ± 0.0078 | 6.5269 vs thr 4.5510 → **4/4 flagged** | PARTIAL: better split signal, fails E104 gate |
| LSTM-VAE (E101, split) | 0.8089 ± 0.0084 | 0.8258 ± 0.0079 | 6.7026 vs thr 3.6287 → **4/4 flagged** | PARTIAL: grid edge 27–29/30, not gate-tested |
| SAE + row-z (E100 `log=True`) | 0.7129 ± 0.0115 | 0.7315 ± 0.0111 | 0.23378 vs thr 0.23551 → 0/4 | NEGATIVE: log clamp, still misses mock |
| SAE + row-z (E100 `log=False`) | 0.5293 ± 0.0342 | 0.5526 ± 0.0345 | 0.16629 vs thr 0.14246 → 4/4 | NEGATIVE: flags mock only by collapsing ADFA |

The variational term slightly improves the split-protocol band during a longer
30-epoch budget, but budget was not matched and the best epochs pin to the edge,
so the archive's standing rule ("a parameter pinned to the edge of a sweep has
been truncated") applies: not promoted. Host drift (E103) is a wiring test:
benign test drift `+0.000257` stable, attack `+0.008601` stable, synthetic
`+0.06` alarms `+0.068601`. Attack traffic is not concept drift and no
real-data drift claim is made.

## 4d. Hybrid security-indicator rule — separate layer

The frozen schema has `sec_attack_surface_score` (dim 127, 0–1). ADFA-LD benign
max is 0.30 (0/4,372 cross 0.5) and ADFA-LD attacks also max at 0.30 (no args),
while the mock kill-chain and both transforms score 1.000. A rule
`dim 127 >= 0.5` flags all three, so padding/timing do **not** evade the rule.

This is **not** an anomaly-model improvement: it is a signature-like indicator
layer that only fires on rich traces (args/flags), cannot raise ADFA-LD AUC and
must not be presented as zero-day detection. It is reported as separate columns
in `harness/results/host_evasion_results.{csv,md}` so the SAE-only result stays
honest.

## 5. Constraints

- DEEP-PC is Windows. eBPF (BCC) requires Linux.
- ADFA-LD is the only host dataset available (5,951 traces, 833 benign train).
- The 128-D schema (`schemas/host_feature_vector.json`) is frozen; changes
  require a new version.
- The host evasion harness (`run_host_evasion.py`) is 128-D only.
- No fabricated scores. Method rule: baseline must be flagged before claiming
  evasion.
