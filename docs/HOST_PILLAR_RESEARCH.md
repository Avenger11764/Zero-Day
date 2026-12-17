# Host Pillar Research — SAE Integrity & Improvement

Owner: trex2 (DEEP-PC operator). Last corrected: 2026-12-17.
Full model-evaluation handoff: [`docs/report/Chapter_Model_Evaluation.md`](report/Chapter_Model_Evaluation.md).

## 1. Current state (measured, honest — supersedes the 2026-11-27/12-11 notes)

The branch host numbers were rebuilt from scratch under the frozen 128-D feature
contract and are now recorded in numbered experiments **E96–E108**:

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
- **Complementarity fusion (E105, 2026-12-17, PASS complementarity only):**
  same E104 clean protocol; primary benign-ECDF midrank average of the fresh
  unigram arm and the retrained E104 Option B LSTM AE. Unigram `0.794858`
  (bit-identical to E104); LSTM standalone `0.795357 ± 0.007068` (E104
  `0.791779`; |diff| `0.003578`, within 0.01); primary fusion
  `0.833466 ± 0.003891`, delta `+0.038608` (95% t-CI `[+0.032417, +0.044800]`,
  all four seeds above baseline). Secondary Fisher exploratory `0.843523`
  (not used for verdict); trace-length control `0.568153`. **Pass is
  complementarity only:** E104's standalone-neural gate remains FAILED
  (`gate_passed=false` there), no standalone neural host model is promoted, and
  fusion calibrated TPR (`4.61%`) is below LSTM standalone (`7.47%`) even
  though macro AUROC/PR-AUC beat the unigram baseline. CUDA LSTM rerun
  nondeterminism observed: an earlier run gave LSTM `0.791875` and primary
  `0.830393`, same conclusion.
- **Clean-gate LSTM-VAE (E106, 2026-12-17, NEGATIVE):** separate
  pre-registered E104-protocol test of the LSTM-VAE candidate. Fresh unigram
  `0.794858` (bit-identical); PRIMARY 20-epoch arm budget-matched to E104
  Option B `0.787286 ± 0.008286` (below unigram by `-0.007572`; macro
  calibrated TPR `5.95% ± 2.86%`; best epochs 19/20 in 4/4 seeds) →
  `gate_passed=false` (primary only). SECONDARY 30-epoch sensitivity (E101
  budget) `0.804889 ± 0.006526` is above unigram but was pre-registered
  sensitivity-only and its best epochs pin to 29/30 in 4/4 seeds (truncated
  budget), so it cannot decide a pass. E104's historical `gate_passed=false`
  remains unchanged; no host model promoted. Earlier run `0.786262` /
  `0.806090`; conclusion unchanged.
- **Epoch-resolution LSTM-VAE (E107, 2026-12-17, NEGATIVE — budget not
  converged):** same E104/E106 clean protocol, LSTM-VAE given `MAX_EPOCHS=120`
  with benign-only early stopping (`PATIENCE=15`, `MIN_DELTA=0.001`, first
  2,186 benign val traces, deterministic μ decode, threshold 99th percentile
  of all 4,372 benign val scores `>=`, seeds 0–3). Four-seed mean macro AUROC
  `0.819835 ± 0.004947` *exceeds* fresh unigram `0.794858` (+0.024977), macro
  PR-AUC `0.125773 ± 0.002683`, calibrated TPR `10.96% ± 1.18%`, benign FPR
  `1.0121%`; per-seed AUROC `0.812444/0.818695/0.822430/0.825771`. **But only
  2/4 seeds early-stopped** (seeds 1 and 2 at runs 95 and 101; seeds 0 and 3
  ran 120/120 with patience still below 15), so `converged_budget=false`,
  `grid_edge_truncated=true`, and the pre-registered gate requiring converged
  budget AND mean > unigram gives `mean_exceeds_unigram=true`,
  `primary_passed=true`, `gate_passed=false`. Mean is reported as truncated,
  not a clean pass; E104/E106 unchanged and no host model promoted. Earlier
  MiMo run `0.818013 ± 0.003181` also had 2/4 early-stopped; verdict unchanged.
- **Rank-max fusion (E108, 2026-12-17, PASS — complementarity only):** same
  clean E104 protocol; fresh unigram `0.794858` (bit-identical) fused with the
  E107-recipe LSTM-VAE run to a **fixed** 120 epochs (no early stopping; all
  seeds 120/120; best epochs 108/112/118/101; budget diagnostic only, E107
  remains NEGATIVE) via benign-ECDF **rank-max** `max(u_uni, u_vae)` fitted on
  all 4,372 benign val scores only. Standalone VAE `0.819245 ± 0.006719`;
  PRIMARY rank-max fusion **0.859943 ± 0.001724** > unigram (`+0.065085`) >
  standalone VAE (`+0.040698`) > E105 rank-average `0.833466` (`+0.026477`),
  so all three pre-registered gate conditions pass. Macro PR-AUC
  `0.106996 ± 0.003322`; calibrated TPR `6.03% ± 1.99%`; benign FPR `1.0064%`.
  Secondary exploratory: rank-average `0.842711`, noisy-or/Fisher `0.849893`
  (monotone-equivalent here); did not decide verdict. **Caveat:** ranking beats
  all arms and E105, and TPR beats E105 (`4.61%`) and unigram (`1.28%`), but
  calibrated TPR and PR-AUC still trail the standalone VAE (`10.67%`,
  `0.121996`). PASS is rank-max fusion complementarity only, not a
  standalone-neural clean-gate pass and not production promotion; E104–E107
  remain unchanged. Same-split follow-up to E105, not independent validation.
  Run wall `901.9 s` (CUDA torch `2.11.0+cu128`).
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
   held-out-family protocol: plain LSTM AE `0.7918` (E104) and matched 20-epoch
   LSTM-VAE `0.7873` (E106 primary) both fall short of `0.7949`. E106's 30-epoch
   sensitivity (`0.8049`) is above baseline but pre-registered non-deciding and
   edge-truncated (29/30 in 4/4 seeds).
2. **Complete information:** using return values, process names and thread IDs,
   not just syscall names, dramatically improves detection (96.8% vs ~70%).
   ADFA-LD lacks these fields.
3. **Semantic abstraction:** mapping syscalls to semantic groups and attention
   reduces false positives and improves robustness to obfuscation.
4. **eBPF enables real-time:** in-kernel IDS achieves 224K pkt/s vs 3.2K
   user-space.

## 3. What can be done on DEEP-PC (Windows, no eBPF)

### 3a. LSTM autoencoder on ADFA-LD (done, E98/E101/E104/E106)
- Plain LSTM AE split-protocol test AUROC `0.8116 ± 0.0078`, LSTM-VAE `0.8258
  ± 0.0079`; both detect the mock kill-chain `4/4`.
- Clean benign-selected held-out macro AUROC: plain LSTM AE `0.7918 ± 0.0097`
  (E104) and 20-epoch LSTM-VAE `0.7873 ± 0.0083` (E106 primary), both below
  unigram `0.7949`. E106's 30-epoch sensitivity `0.8049 ± 0.0065` is above
  baseline but sensitivity-only and grid-edge truncated (29/30 in 4/4 seeds).
  Not promoted.
- Expected `~0.93` from VLRAE4ID did not transfer: that work uses richer dynamic
  features on the same traces, whereas this pipeline has syscall names only.
- E108 rank-max fusion of unigram + fixed-120-epoch VAE reaches `0.8599 ± 0.002`
  clean macro AUROC (complementarity PASS), above unigram `0.7949`, standalone
  VAE `0.8192` and E105 `0.8335`; operational caveat: fused calibrated TPR
  `6.03%` and PR-AUC `0.1070` remain below standalone VAE (`10.67%`, `0.1220`).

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

1. **Keep the Week-8 standalone gate negative.** E104 remains `gate_passed=false`;
   E105 and E108 are separate two-arm complementarity results (`0.8335` and
   `0.8599` macro AUROC), not retroactive standalone-neural passes and not
   production promotions. E106's clean-gate LSTM-VAE primary arm and E107's
   epoch-resolution arm also failed their pre-registered gates, so E104 stays
   the authoritative standalone-neural gate.
2. **Richer data first** — the remaining gap is features. eBPF/Linux traces with
   return values, process names, thread IDs and timing are the main fix.
3. **Fusion operating point next (E108 done, ranking PASS):** E108 rank-max
   fusion lifts clean macro AUROC to `0.8599 ± 0.0017` (beats both arms and E105)
   but calibrated TPR `6.03%` and PR-AUC `0.1070` still trail the standalone VAE
   (`10.67%`, `0.1220`). Pre-register a fusion/threshold rule that improves
   fixed-FPR tail recall before promoting any two-arm host detector; do not
   hide the TPR trade-off behind the AUROC gain.
4. **Longer-budget VAEs and convergence (E107 done, negative):** E107 gave the
   same LSTM-VAE `MAX_EPOCHS=120` with benign-only early stopping; its 4-seed
   mean macro AUROC `0.819835 ± 0.004947` beats unigram `0.794858`, but only
   2/4 seeds early-stopped before 120, so `converged_budget=false`,
   `grid_edge_truncated=true`, and `gate_passed=false`. E107's constants are
   fixed; any wider budget or smoothed convergence rule must be a new
   pre-registered experiment, and the truncated mean must not be quoted as a
   clean pass. E108 later reused the E107-recipe VAE at a pre-registered fixed
   120 epochs (no early stopping; all seeds 120/120) for fusion only, not as a
   convergence claim or standalone-gate pass.
5. **Position-specific scoring (2025 paper)** — DR 1.0 / FPR 0.017 on ADFA-LD is
   the strongest published ADFA-LD method and has not been implemented here.
6. **Host drift calibration** — E103 is a wiring/saturation gauge only; calibrate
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
| LSTM-VAE (E101, split) | 0.8089 ± 0.0084 | 0.8258 ± 0.0079 | 6.7026 vs thr 3.6287 → **4/4 flagged** | PARTIAL: grid edge 27–29/30; clean gate later tested in E106 (primary failed) |
| SAE + row-z (E100 `log=True`) | 0.7129 ± 0.0115 | 0.7315 ± 0.0111 | 0.23378 vs thr 0.23551 → 0/4 | NEGATIVE: log clamp, still misses mock |
| SAE + row-z (E100 `log=False`) | 0.5293 ± 0.0342 | 0.5526 ± 0.0345 | 0.16629 vs thr 0.14246 → 4/4 | NEGATIVE: flags mock only by collapsing ADFA |

The variational term slightly improves the split-protocol band during a longer
30-epoch budget, but budget was not matched and the best epochs pin to the edge,
so the archive's standing rule ("a parameter pinned to the edge of a sweep has
been truncated") applies: not promoted. E106 later tested the VAE under the
clean E104 protocol (section 4f): primary 20 epochs `0.7873` below baseline;
30-epoch sensitivity `0.8049` above baseline but sensitivity-only and again at
the grid edge (29/30 in 4/4). Host drift (E103) is a wiring test:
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

## 4e. Complementarity fusion (E105, 2026-12-17) — PASS (complementarity only)

Same clean held-out-family protocol as E104 (833 benign train; all 4,372
benign val for calibration/eval; all 746 attacks across 6 families; no attack
labels for epoch selection, fusion fitting, or threshold; seeds 0-3; macro
AUROC via `compute_roc_metrics`; thresholds = benign-val 99th percentile;
flag `>=`). Primary fusion is a fixed equal-weight average of each arm's
benign-empirical-CDF midrank; each ECDF is fit on the 4,372 benign val scores
only. Fisher combination is secondary exploratory and cannot decide the verdict.

| Arm | Macro AUROC | Macro PR-AUC | Calibrated TPR | Benign FPR |
|---|---|---|---|---|
| Unigram 50-D subspace (fresh) | 0.794858 | 0.081137 | 1.28% | 1.0064% |
| LSTM standalone (E104 Option B recipe) | 0.795357 ± 0.007068 | 0.104574 ± 0.009839 | 7.47% ± 2.60% | 1.0064% |
| **Rank-average fusion (primary)** | **0.833466 ± 0.003891** | 0.102188 ± 0.003708 | 4.61% ± 0.11% | 1.0178% ± 0.0198% |
| Fisher fusion (secondary, exploratory) | 0.843523 ± 0.003509 | 0.099538 ± 0.005323 | 4.67% ± 0.25% | 1.0064% |

- Fresh unigram is bit-identical to E104 (`|diff|=0`); standalone LSTM matches
  E104 within `0.003578` macro AUROC (pre-registered tolerance 0.01).
- Primary delta vs fresh unigram: `+0.038608 ± 0.003891` (per-seed
  `+0.0426/+0.0417/+0.0373/+0.0329`; 95% t-CI `[+0.032417, +0.044800]`, n=4);
  all four seeds beat baseline. Fusion per-family AUROC: Adduser 0.864994,
  Hydra_FTP 0.818112, Hydra_SSH 0.787517, Java_Meterpreter 0.843052,
  Meterpreter 0.828709, Web_Shell 0.858412. It beats unigram on Hydra_FTP,
  Hydra_SSH and Web_Shell, while still losing to unigram on Adduser,
  Java_Meterpreter and Meterpreter; the macro gain comes from large Hydra gains.
- Trace-length control macro AUROC `0.568153` (not a gate), so not a length
  artifact.
- **Honest caveat:** ranking improves, but calibrated TPR (4.61%) is below the
  standalone LSTM (7.47%) and PR-AUC (0.1022) is slightly below LSTM (0.1046).
  Rank averaging dilutes single-arm tail detections. E105 does **not** promote
  a host model and does **not** change E104's failed standalone-neural gate.
- CUDA LSTM training is not bit-reproducible: an earlier run of the same script
  gave LSTM `0.791875 ± 0.006866` and primary `0.830393 ± 0.003691`; committed
  JSON is the 2026-12-17 run (`0.795357`, `0.833466`). Conclusion unchanged.

## 4f. Clean-gate LSTM-VAE (E106, 2026-12-17) — NEGATIVE (primary gate not met)

Pre-registered separate clean-protocol test under the exact E104 protocol, with
the same fresh unigram baseline (bit-identical, `|diff|=0`) and 4 seeds. Primary
arm: 20 epochs budget-matched to E104 Option B; secondary arm: 30 epochs (E101
budget), pre-registered sensitivity-only and unable to decide the verdict.
Epoch selection = lowest mean benign reconstruction CE on the first 2,186
benign val traces; deterministic μ evaluation; threshold = 99th percentile of
all 4,372 benign val scores; flag `>=`; macro AUROC via `compute_roc_metrics`.

| Arm | Macro AUROC | Macro PR-AUC | Calibrated TPR | Benign FPR | Best epochs |
|---|---|---|---|---|---|
| Unigram 50-D (fresh; bit-identical to E104) | 0.794858 | 0.081137 | 1.28% | 1.0064% | n/a |
| E104 plain LSTM AE (20 ep, reference) | 0.791779 ± 0.009721 | 0.104641 ± 0.014009 | 7.97% ± 3.71% | 1.006% ± 0.000% | 19/20 (4/4) |
| **E106 PRIMARY: LSTM-VAE 20 ep** | **0.787286 ± 0.008286** | 0.100730 ± 0.009015 | 5.95% ± 2.86% | 1.0064% ± 0.0000% | 19/20 (4/4) |
| E106 SECONDARY: LSTM-VAE 30 ep (sensitivity only) | 0.804889 ± 0.006526 | 0.119890 ± 0.005823 | 11.66% ± 2.09% | 1.0064% ± 0.0000% | 29/30 (4/4) |

- **Verdict NEGATIVE:** primary 20-epoch LSTM-VAE `0.787286` < unigram
  `0.794858` (deficit `-0.007572`); it also trails the plain LSTM AE at the same
  budget (`0.791779`). `gate_passed=false` (primary only). Seed bands overlap
  and CUDA run-to-run variance means the AE-vs-VAE gap should not be over-read.
- Secondary 30-epoch sensitivity `0.804889` > unigram (`+0.010031`), but the arm
  was pre-registered sensitivity-only and cannot decide the verdict; all four
  best epochs pin to the grid edge (`29/30`), so the budget is truncated, not
  converged. A wider pre-registered epoch grid would be needed before treating
  that as evidence.
- Per-family primary AUROC: Adduser `0.7650`, Hydra_FTP `0.8410`, Hydra_SSH
  `0.8405`, Java_Meterpreter `0.7462`, Meterpreter `0.7177`, Web_Shell `0.8132`;
  secondary: Adduser `0.7803`, Hydra_FTP `0.8588`, Hydra_SSH `0.8526`,
  Java_Meterpreter `0.7684`, Meterpreter `0.7389`, Web_Shell `0.8303`. Same
  family pattern as E104/E105.
- Calibrated TPR is noisy across seeds (primary `1.09%-8.41%`; secondary
  `8.05%-12.99%`); AUROC is the pre-registered decision statistic.
- Run-to-run note: an earlier run gave primary `0.786262 ± 0.006092` and
  secondary `0.806090 ± 0.009092`; committed JSON is the main-agent verification
  run (`0.787286` / `0.804889`). Verdict unchanged.
- E104 remains `gate_passed=false`; E106 is a new clean-protocol test of a new
  candidate arm, not a retroactive change to E104, and no host model is promoted.

## 4g. Epoch-resolution LSTM-VAE (E107, 2026-12-17) — NEGATIVE (budget not converged)

Separate pre-registered follow-up to E106 under the identical E104/E106 clean
protocol: fresh unigram baseline (bit-identical, `|diff|=0`), LSTM-VAE with the
E106 30-epoch beta ramp fixed for every epoch (`β` reaches 0.5 at epoch 15 and
stays there), `MAX_EPOCHS=120`, `PATIENCE=15`, `MIN_DELTA=0.001`; early
stopping/best-state selection on deterministic reconstruction CE over the first
2,186 benign val traces only; deterministic μ evaluation; threshold = 99th
percentile of all 4,372 benign val scores (`>=`); seeds 0–3; ddof=0 std.

| Arm | Macro AUROC | Macro PR-AUC | Calibrated TPR | Benign FPR | Best epochs / runs |
|---|---|---|---|---|---|
| Unigram 50-D (fresh; bit-identical to E104) | 0.794858 | 0.081137 | 1.28% | 1.0064% | n/a |
| E104 plain LSTM AE (20 ep, reference) | 0.791779 ± 0.009721 | 0.104641 ± 0.014009 | 7.97% ± 3.71% | 1.006% ± 0.000% | 19/20 (4/4) |
| E106 SECONDARY LSTM-VAE 30 ep (reference, truncated) | 0.804889 ± 0.006526 | 0.119890 ± 0.005823 | 11.66% ± 2.09% | 1.0064% ± 0.0000% | 29/30 (4/4) |
| **E107 LSTM-VAE ≤120 ep (PRIMARY, budget truncated)** | **0.819835 ± 0.004947** | 0.125773 ± 0.002683 | 10.96% ± 1.18% | 1.0121% ± 0.0099% | 108/79/85/118; runs 120/95/101/120 |

- **Mean clears unigram but gate fails:** `0.819835 > 0.794858`
  (`mean_exceeds_unigram=true`, `primary_passed=true`), but only 2/4 seeds
  early-stopped (seeds 1 and 2 at runs 95 and 101); seeds 0 and 3 reached
  120/120 with patience below 15, so `converged_budget=false`,
  `grid_edge_truncated=true`, and by the pre-registered rule (`converged budget
  AND mean > unigram`) `gate_passed=false`.
- **Best epochs are interior, but budget still not converged:** best epochs are
  108, 79, 85 and 118 (no literal `best_epoch==119` seed), yet the
  pre-registered truncation definition is any seed not early-stopping before
  the ceiling. Seeds 0 and 3 kept making qualifying `>0.001` CE improvements
  inside every 15-epoch window; the trajectory was not settled.
- **Best state always restored before final scoring.** Per-family mean AUROC:
  Adduser `0.7828`, Hydra_FTP `0.8705`, Hydra_SSH `0.8605`,
  Java_Meterpreter `0.7984`, Meterpreter `0.7569`, Web_Shell `0.8501`. Same
  family pattern as E104–E106 (strong on Hydra families where unigram is weak,
  weak on Adduser/Meterpreter where unigram is strong).
- **Run-to-run note:** MiMo first run gave `0.818013 ± 0.003181` with 2/4
  early-stopped (seeds 2, 3; best epochs 116/118/96/103; runs 120/120/112/119);
  the committed JSON is the main-agent verification rerun (`0.819835`) above.
  Both runs have 2/4 seeds truncated and `gate_passed=false`; CUDA LSTM
  training is not bit-reproducible (see E105).
- **Scope:** E107 is a new test and does not retroactively change E104's or
  E106's failed gates. No host model is promoted; the truncated mean must not
  be quoted as a clean host gate pass.

## 4h. Rank-max fusion (E108, 2026-12-17) — PASS (complementarity only, tail caveat)

Separate pre-registered clean-protocol follow-up to E105 testing
benign-ECDF **rank-max** (`max(u_uni, u_vae)`) fusion of the fresh unigram 50-D
subspace arm and the E107-recipe LSTM-VAE (fixed 120-epoch budget, **no early
stopping**; every seed 120/120; best epochs 108/112/118/101; strict `<` best
benign-val CE on first 2,186 val traces restored; deterministic μ evaluation;
threshold = 99th percentile of fused benign val scores, `>=`; seeds 0–3).
Attack labels are never used for training, state selection, fusion fitting or
threshold. Primary gate required fused mean macro AUROC to exceed fresh unigram
`0.794858`, same-run standalone VAE mean, and E105's committed rank-average
`0.833466`; secondary exploratory fusions (rank-average, noisy-or, Fisher)
cannot decide the verdict. Fisher and noisy-or are monotone-equivalent on these
midranks and therefore report identical metrics.

| Arm / fusion | Macro AUROC | Macro PR-AUC | Calibrated TPR | Benign FPR | Threshold |
|---|---|---|---|---|---|
| Fresh unigram 50-D (bit-identical to E104) | 0.794858 | 0.081137 | 1.28% | 1.0064% | 0.014286 |
| E108 standalone LSTM-VAE (fixed 120 ep) | 0.819245 ± 0.006719 | 0.121996 ± 0.006201 | 10.67% ± 2.09% | 1.0064% | 3.692890 ± 0.025790 |
| **E108 PRIMARY rank-max fusion** | **0.859943 ± 0.001724** | 0.106996 ± 0.003322 | 6.03% ± 1.99% | 1.0064% | 0.995157 ± 0.000014 |
| E108 rank-average (secondary) | 0.842711 ± 0.005768 | 0.120628 ± 0.017979 | 5.27% ± 4.67% | 1.0350% ± 0.0249% | 0.957394 ± 0.013350 |
| E108 noisy-or (secondary) | 0.849893 ± 0.002121 | 0.114852 ± 0.009312 | 6.86% ± 3.94% | 1.0064% | 0.999335 ± 0.000253 |
| E108 Fisher (secondary) | 0.849893 ± 0.002121 | 0.114852 ± 0.009312 | 6.86% ± 3.94% | 1.0064% | 14.789033 ± 0.801808 |

- **Gate PASS (all three conditions true):** `0.859943 > 0.794858` (+0.065085),
  `> 0.819245` (+0.040698), and `> 0.833466` (+0.026477). Per-seed fusion AUROC
  `0.861437 / 0.858857 / 0.861788 / 0.857689`; per-seed standalone VAE AUROC
  `0.810716 / 0.814735 / 0.824655 / 0.826874`. Fresh unigram reproduction is
  bit-identical to E104 (`|diff| = 0.0`, `matched=true`).
- **Honest operating-point caveat:** rank-max beats all arms on macro AUROC and
  beats unigram/E105 on PR-AUC (`0.0811` / `0.1022`) and calibrated TPR (`1.28%`
  / `4.61%`), but PR-AUC `0.1070` and calibrated TPR `6.03%` still trail the
  standalone VAE (`0.1220`, `10.67%`). Ranking improves from complementary
  families (Hydra_FTP/Hydra_SSH/Web_Shell etc.); fixed-FPR tail recall remains a
  trade-off, not a dominance result.
- **Per-family rank-max mean AUROC:** Adduser `0.8673`, Hydra_FTP `0.8698`,
  Hydra_SSH `0.8570`, Java_Meterpreter `0.8666`, Meterpreter `0.8228`,
  Web_Shell `0.8763` (beats standalone VAE on every family; still below unigram
  on Adduser `0.8884` and Meterpreter `0.8438`).
- **Scope:** complementarity fusion only; E104/E106/E107 historical gates remain
  failed/negative, E105 remains its own complementarity pass, and no host model
  is promoted. The fixed-budget VAE arm is not a claim that E107 converged; the
  E108 gate deliberately had no VAE convergence requirement. Same ADFA-LD split
  as E104–E107, so this is not independent replication. Run wall `901.9 s` on
  CUDA torch `2.11.0+cu128`.

## 5. Constraints

- DEEP-PC is Windows. eBPF (BCC) requires Linux.
- ADFA-LD is the only host dataset available (5,951 traces, 833 benign train).
- The 128-D schema (`schemas/host_feature_vector.json`) is frozen; changes
  require a new version.
- The host evasion harness (`run_host_evasion.py`) is 128-D only.
- No fabricated scores. Method rule: baseline must be flagged before claiming
  evasion.
