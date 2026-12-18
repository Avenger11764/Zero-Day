# Host Pillar Research — SAE Integrity & Improvement

Owner: trex2 (DEEP-PC operator). Last corrected: 2026-12-18.
Full model-evaluation handoff: [`docs/report/Chapter_Model_Evaluation.md`](report/Chapter_Model_Evaluation.md).

## 1. Current state (measured, honest — supersedes the 2026-11-27/12-11 notes)

The branch host numbers were rebuilt from scratch under the frozen 128-D feature
contract and are now recorded in numbered experiments **E96–E114** (E96–E113
are the ADFA-LD clean/split host record; E114 is a separate LID-DS 2021 rich
host-telemetry data/feature test):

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
- **Full-vocabulary log1p-density subspace (E109, 2026-12-18, PASS —
  standalone ranking only, tail weak):** same clean E104 protocol;
  deterministic benign-train pinned vocabulary (`V=150` + UNK = 151 columns),
  counts -> `log1p` -> row-sum normalisation,
  `BenignSubspaceAnomalyDetector(n_components=8)` fitted on the 833 benign
  train traces only; all four seed repeats are bit-identical. Fresh unigram
  `0.794858` (bit-identical); E109 macro AUROC **`0.854929 ± 0.000000`**
  (`+0.060071`, beating unigram on all six families), macro PR-AUC `0.102038`,
  calibrated TPR **`0.75%`**, benign FPR `1.0064%`, threshold `0.003506`.
  Gate `0.854929 > 0.794858` -> `gate_passed=true`. Feature family was
  identified in exploratory same-split diagnostics after E108; transform,
  `k=8` and gate fixed before formal run - same-split follow-up, not
  independent validation. Caveat: calibrated TPR is below unigram `1.28%` and
  PR-AUC remains below the standalone VAE (`0.1220`); ranking gain, not recall
  dominance or production promotion.
- **Log-density + fixed-120-epoch VAE rank-max fusion (E110, 2026-12-18, PASS
  — fusion only, tail trade-off):** same clean protocol; benign-ECDF rank-max
  `max(u_log, u_vae)` of E109 logdensity subspace and same-run E108-recipe
  LSTM-VAE with fixed `MAX_EPOCHS=120` (no early stopping; 4/4 seeds 120/120;
  best epochs 116/119/119/116, two at `119/120` literal edge; no convergence
  claim, E107 remains NEGATIVE). Standalone VAE `0.821198 ± 0.001696` (PR
  `0.124339 ± 0.006567`, calibrated TPR `11.73% ± 1.78%`). PRIMARY fusion
  **`0.864337 ± 0.002096`** beats E109 `0.854929` (`+0.009408`), same-run VAE
  (`+0.043138`) and E108 rank-max `0.859943` (`+0.004394`) -> `gate_passed=true`.
  Fusion macro PR-AUC `0.114537 ± 0.004100`, calibrated TPR `6.43% ± 1.42%`;
  both still trail standalone VAE. Five secondary fusions exploratory only;
  none dominates VAE on both ranking and tail recall. PASS is fusion only, no
  promotion.
- **240-epoch VAE plateau check and ranking ceiling (E111, 2026-12-18, PASS —
  fusion/plateau only, marginal over E110):** same protocol with fixed
  `MAX_EPOCHS=240` (no early stopping; all seeds 240/240) and pre-registered
  benign-only plateau condition (best benign-val CE epoch <=209; no new
  minimum in final 30 epochs). Standalone VAE **`0.819509 ± 0.002491`** (PR
  `0.127123 ± 0.007098`, calibrated TPR `10.84% ± 2.93%`), essentially flat vs
  E108/E110. Best epochs 156/152/154/113, gaps 83/87/85/126 to ceiling ->
  `plateau_verified=true`. PRIMARY rank-max fusion **`0.864535 ± 0.001158`**
  beats E110 `0.864337` by only **`+0.000198`** (within seed spread; per-seed
  deltas mixed), E109 by `+0.009606`, and same-run VAE by `+0.045026`; all four
  gate conditions hold -> `gate_passed=true`. Fusion macro PR-AUC `0.115247 ±
  0.005479`, calibrated TPR `6.40% ± 2.08%` still trail standalone VAE. The
  `0.864–0.865` band is a same-split **ranking plateau/ceiling** for this
  arm/fusion family; further epoch or fusion-rule tuning on this split is not
  justified, no host model promoted, E107 remains NEGATIVE.
- **Benign-training-size learning curve (E112, 2026-12-18, PARTIAL — mixed;
  diminishing returns, no promotion):** same E104–E111 clean protocol with
  nested benign-train subsets `n=104/208/417/625/833`, vocabulary pinned once
  from all 833 benign train traces (`V=150` + UNK = 151, held fixed per size),
  and E111's fixed-240-epoch LSTM-VAE (no early stopping; all seeds 240/240 at
  every size). Primary contrast `417 -> 833` macro AUROC: deterministic E109
  subspace **`+0.005470`**, standalone VAE **`+0.006008 ± 0.008184`** (both
  below the pre-registered `0.01` material threshold); benign-ECDF rank-max
  fusion **`+0.010016 ± 0.001703`** — only `0.000016` over the cutoff, driven
  by a dip at `n=417` (`0.853803` below `n=208`'s `0.854802`) and reversing on
  the last step (`n=625` `0.864817` -> `n=833` `0.863819`, `-0.000998 ±
  0.003628`). One material-gain arm maps to **PARTIAL** (`gate_passed=false`),
  not a clean all-arm saturation PASS or all-arm NEGATIVE; subspace 8-draw
  sensitivity mean delta `+0.002306 ± 0.002994` (`6/8` positive). Curve rises
  mainly `104 -> 208` then flattens/noise-dominates; more benign ADFA-LD traces
  of the same kind are not supported as the main lever, E111's plateau stands,
  no host model promoted.
- **Position-specific scoring / CoAD (E113, 2026-12-18, NEGATIVE — clean-protocol
  method test, no promotion):** separate pre-registered test of Shamim et al.
  (2025), *Integrating system calls and position-specific scoring for enhanced
  anomaly detection in Internet of Things environments* (Computers & Security
  158, 104613; https://doi.org/10.1016/j.cose.2025.104613), under the exact
  E104–E112 clean protocol. Fixed 350-symbol host syscall ID space `0..349`;
  content vectors are sorted distinct IDs; PFM/PPM/PWM `= log10(PPM/row_count)`
  as in the paper's Fig. 2; structure PWM uses start-aligned positions on the
  max benign-train width `2948` (single-pass path); length thresholds are the
  minimum training PSS per exact length group, linearly interpolated and
  endpoint-clamped; zero-probability cells use a benign-train-only finite floor
  (`-inf` would make AUROC ties degenerate); continuous margins `T - PSS` feed
  `CAD`, `SAD` and `CoAD = max(CAD, SAD)`. No attack labels anywhere in fitting,
  floors, thresholds or selection; deterministic seed repeats 0–3 are
  bit-identical; fresh unigram matched E104 exactly (`0.7948576439762051`,
  `|diff|=0`). PRIMARY **CoAD macro AUROC `0.599174 ± 0.000000`** (CAD
  `0.644082`, SAD `0.593626`), below fresh unigram `0.794858` by `-0.195684` ->
  `gate_passed=false`; macro PR-AUC `0.035445`, calibrated TPR `0.00%` (0/746
  attacks at the 99th-percentile benign threshold), benign val FPR `1.0064%`.
  Paper-style training-min thresholds give CoAD `89.32%` macro attack detection
  at `77.45%` benign val FPR (CAD `45.50%`/`17.29%`, SAD `87.21%`/`75.87%`).
  Floor sensitivity shifts CoAD to `0.594646`/`0.612213` at `-1`/`+1` log10
  units, still below unigram. Scope caveat: a disclosed clean-protocol
  adaptation, not an exact author-code replication (the paper's ten-fold-CV
  split and optional average-length segmentation differ), same-split only, no
  promotion; E104/E106/E107 remain failed gates, E109/E111 keep their scopes,
  E112 remains PARTIAL.
- **LID-DS 2021 rich host-telemetry gate (E114, 2026-12-18, PASS — narrow,
  one-scenario-driven ranking only; no promotion):** separate pre-registered
  data/feature test on the four smallest official LID-DS 2021 scenario archives
  (`CVE-2014-0160`, `CVE-2012-2122`, `Bruteforce_CWE-307`, `CVE-2020-23839`;
  4,626 recordings, 65,945,580 completed logical syscalls, 219,695 pure-attack
  windows) with 64-event logical-syscall windows, FIFO `(thread_id,
  syscall_name)` entry/exit pairing and attack-time segmentation. The
  benign-only 128-D experimental vector adds process names, arguments/paths,
  return values/errno, thread context and timing to the 50-D unigram prefix.
  PRIMARY `rich_128` (k=16) macro AUROC **`0.679546`** vs `unigram_50` (k=8)
  **`0.662213`** (`+0.017334`; three repeats bit-identical) ->
  `gate_passed=true`. **Narrow caveat:** the gain is entirely
  `CVE-2012-2122` (`0.687144` vs `0.547063`, `+0.140081`); rich loses on
  `CVE-2014-0160` (`-0.038532`), `Bruteforce_CWE-307` (`-0.025613`) and
  `CVE-2020-23839` (`-0.006602`). Macro PR-AUC `0.481190` vs `0.501217`,
  macro calibrated TPR `7.22%` vs `8.14%`, test-normal FPR `1.0113%` vs
  `0.8317%`, pre-attack FPR `2.1176%` vs `1.1645%`. The non-unigram 78-D
  diagnostic macro AUROC `0.669054` also beats unigram macro by `+0.006841`
  but again only via `CVE-2012-2122`. Same-data offline window-level PASS only;
  no production/frozen-schema promotion; E104–E113 unchanged.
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
| Position-specific scoring (2025) | ADFA-LD, UNM | Position-aware content+structure scoring | Published DR 1.0, FPR 0.017 (10-fold CV); E113 clean-protocol CoAD 0.5992 vs unigram 0.7949 (NEGATIVE) |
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
   edge-truncated (29/30 in 4/4 seeds). E107's 120-epoch early-stop mean
   `0.8198` beats unigram numerically but only 2/4 seeds converged, so its gate
   failed. E109's deterministic full-vocabulary log1p-density subspace reaches
   `0.8549` (above unigram on all six families) but calibrated TPR is only
   `0.75%`; E110/E111 benign-calibrated rank-max fusions plateau around
   `0.8643-0.8645` with calibrated TPR `6.4%`, still below the standalone VAE
   (`10.8%`). E112's nested benign-train size curve (`104-833` traces) gives a
   mixed `PARTIAL` verdict: `417 -> 833` gains are `+0.0055` (subspace) and
   `+0.0060` (standalone VAE), both below the pre-registered `0.01` material
   cutoff, while fusion's `+0.010016` barely crosses via a dip at `417` and is
   negative on the last step (`625 -> 833 -0.0010`). More same-kind benign data
   is not supported as the main bottleneck; richer telemetry remains the fix.
   E113's clean-protocol test of published position-specific scoring / CoAD is
   also NEGATIVE (`0.5992` vs unigram `0.7949`; paper-style thresholds flag
   `77.45%` of benign validation traces), so that published method family does
   not close the gap on the clean split either.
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
- E109 deterministic full-vocab log1p-density subspace `0.8549` (standalone
  ranking PASS, calibrated TPR `0.75%`), then E110 rank-max fusion with fixed
  120-epoch VAE `0.8643 ± 0.0021` (fusion PASS, calibrated TPR `6.43%` below VAE
  `11.73%`). E111 doubles fixed VAE budget to 240 epochs with a pre-registered
  benign-only plateau check: all seeds plateau >=83 epochs before the ceiling,
  fusion `0.8645 ± 0.0012` moves only `+0.0002` over E110 (within seed spread),
  and standalone VAE is flat (`0.8195`). That is a same-split ranking plateau,
  not operational tail dominance or production promotion; no further
  epoch/fusion-rule tuning on this split is justified. E112 holds that fixed
  240-epoch budget across benign train subsets `n=104-833`: primary `417 -> 833`
  deltas are `+0.005470` deterministic subspace, `+0.006008 ± 0.008184`
  standalone VAE and `+0.010016 ± 0.001703` rank-max fusion, so only fusion
  barely clears the pre-registered `0.01` material threshold; verdict is
  **PARTIAL** (mixed), with the fusion curve non-monotonic and last step
  negative (`625 -> 833 -0.000998`). The curve rises mostly `104 -> 208` and
  then flattens/noise-dominates: more same-kind benign traces are not supported
  as the main lever (`docs/HOST_PILLAR_RESEARCH.md` section 4l).
- E113 tests Shamim et al. (2025) position-specific scoring / CoAD under the
  same clean protocol: CoAD macro AUROC `0.5992` (CAD `0.6441`, SAD `0.5936`)
  vs unigram `0.7949` -> NEGATIVE, calibrated TPR `0.00%`; paper-style
  thresholds flag `77.45%` of benign validation traces at `89.32%` macro attack
  detection. Clean-protocol method test only (disclosed adaptation, not author
  code), no promotion (`docs/HOST_PILLAR_RESEARCH.md` section 4m).
- E114 moves to public LID-DS 2021 rich host telemetry (four smallest official
  scenarios; process names, arguments/paths, return values/errno, thread IDs
  and timing; 64-event logical windows): `rich_128` macro AUROC `0.679546` vs
  `unigram_50` `0.662213` -> narrow pre-registered PASS, but the gain is
  entirely `CVE-2012-2122`; rich loses on three scenarios, macro PR-AUC/TPR
  fall and benign FPRs rise. Same-data offline ranking only, no promotion
  (`docs/HOST_PILLAR_RESEARCH.md` section 4n).

### 3b. Improve 128-D features (frozen contract)
- The derived context/timing/ret defaults were reverted to frozen constants.
  ADFA-LD cannot supply process/args/return/timing, and invented derived values
  invalidated split hashes. Feature work requires rich eBPF/Linux traces
  (E114's offline public LID-DS rich telemetry is the first data/feature test),
  not fabricated ADFA defaults.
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
- Public pre-captured LID-DS 2021 rich telemetry is now tested in E114 as an
  offline alternative (4 scenarios; data untracked); live eBPF capture on
  DEEP-PC remains unavailable.

## 4. Recommended next steps (priority order)

1. **Keep the Week-8 standalone gate negative.** E104 remains `gate_passed=false`;
   E105, E108, E110 and E111 are separate fusion/complementarity or
   plateau-check results, not retroactive standalone-neural passes and not
   production promotions. E106's clean-gate LSTM-VAE primary arm and E107's
   epoch-resolution arm also failed their pre-registered gates, so E104 stays
   the authoritative standalone-neural gate. E109 passes its own deterministic
   standalone subspace gate on ranking (`0.8549`) but has weak tail recall
   (`0.75%`) and is not promoted. E112 is a separate benign-training-size
   diagnostic (`PARTIAL`), not a standalone gate pass or promotion. E113 is a
   separate clean-protocol method test of published position-specific scoring /
   CoAD and is `NEGATIVE` (`0.5992` vs unigram `0.7949`); it likewise changes no
   gate and promotes nothing. E114's separate LID-DS 2021 rich-telemetry test
   passes only its narrow macro gate (`0.679546` vs `0.662213`), driven by
   `CVE-2012-2122`, and promotes nothing.
2. **Richer data first** — the remaining gap is features. E112 tested benign
   example quantity directly with nested subsets `n=104-833` and found a
   mixed `PARTIAL` curve: `417 -> 833` deltas are `+0.0055` (subspace) and
   `+0.0060` (standalone VAE), below the pre-registered `0.01` material
   threshold, while fusion's `+0.010016` barely crosses due to a dip at `417`
   and reverses on the last step (`625 -> 833 -0.0010`). More benign traces of
   the same ADFA-LD syscall-name kind are not supported as the main lever;
   eBPF/Linux traces with return values, process names, thread IDs and timing
   remain the fix. E114 is a first offline public-data test of rich LID-DS 2021
   telemetry: a narrow macro-gate PASS (`0.679546` vs unigram `0.662213`) but
   one-scenario-driven, with lower PR-AUC/tail TPR and higher benign FPRs; rich
   telemetry is not yet an operational fix, and live eBPF remains untested.
3. **Fusion operating point is plateaued on this split (E108-E112 done):**
   E108 opened rank-max fusion (`0.8599`), E109 raised the subspace arm
   (`0.8549`), E110 fused it with the fixed-120-epoch VAE (`0.8643`), and E111
   confirmed a plateau at `0.8645 ± 0.0012` when doubling the VAE budget to 240
   epochs: the E110->E111 gain is only `+0.000198` (within seed spread), while
   fusion calibrated TPR (`6.40%`) and PR-AUC (`0.1152`) still trail the
   standalone VAE (`10.84%`, `0.1271`). Do not hide the tail trade-off behind
   the AUROC plateau, and do not keep tuning fusion rules/thresholds/epochs on
   this same split; a fixed-FPR gain would need a new independent protocol or
   richer telemetry. E112 corroborates that adding more benign traces of the
   same kind does not yield a clean monotone gain (`PARTIAL`, fusion last step
   negative). E113's clean-protocol test of the published position-specific
   scoring / CoAD method is also `NEGATIVE` (`0.5992` vs unigram `0.7949`), so
   neither more same-kind data nor that published scoring family is the fix on
   this split; E114's separate public LID-DS rich-telemetry test is only a
   narrow one-scenario ranking PASS with weaker tail/FPR metrics, so a new
   independent protocol, fuller/deployment telemetry and operational validation
   remain the path.
4. **Longer-budget VAEs and convergence (E107/E110/E111/E112 done):** E107 gave the
   same LSTM-VAE `MAX_EPOCHS=120` with benign-only early stopping; its 4-seed
   mean macro AUROC `0.819835 ± 0.004947` beats unigram `0.794858`, but only
   2/4 seeds early-stopped before 120, so `converged_budget=false`,
   `grid_edge_truncated=true`, and `gate_passed=false`. E107's constants are
   fixed and its truncated mean must not be quoted as a clean pass. E108/E110
   reused the recipe at fixed 120 epochs (no early stop; no convergence claim).
   E111 pre-registered a fixed 240-epoch budget plus benign-only plateau rule:
   all seeds ran 240/240, best epochs `156/152/154/113` (gaps `83/87/85/126`),
   so `plateau_verified=true` and all four E111 gate conditions hold; but the
   fusion gain over E110 is within noise and standalone VAE is flat, so E111 is
   a ceiling/plateau result only. E107 remains NEGATIVE; further budget
   extension on this split is not justified.
5. **Published-method follow-up (E113 done, NEGATIVE; author-code replication
   open):** Shamim et al. (2025) position-specific scoring / CoAD (the strongest
   published ADFA-LD method in the literature table) was pre-registered and
   tested under the clean E104 protocol in E113: CoAD macro AUROC `0.599174`
   (CAD `0.644082`, SAD `0.593626`) vs fresh unigram `0.794858`, calibrated TPR
   `0.00%`; paper-style training-min thresholds give `89.32%` attack detection
   at `77.45%` benign validation FPR. This is a clean-protocol adaptation with a
   disclosed finite floor and max-length single-pass structure PWM, not an exact
   author-code replication; the paper's ten-fold-CV split and optional
   average-length segmentation remain untested. Replicating those details is
   possible but lower priority than a new independent protocol/deployment
   validation and fuller rich telemetry (E114 narrow result) given the size of
   the gap (`-0.1957` vs unigram).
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

## 4i. Full-vocabulary log1p-density subspace (E109, 2026-12-18) — PASS (standalone ranking only, weak tail recall)

Separate deterministic clean-protocol subspace arm under the exact
E104/E105/E106/E107/E108 contract: 833 benign train traces; all 4,372
`val_benign` for calibration/evaluation; all 746 attacks across six families;
no attack labels for feature fitting, detector fitting or thresholds. Pins the
full benign-train syscall-name vocabulary (`V=150` + one UNK bin = 151
columns), counts tokens per trace, applies `log1p`, and row-normalises by the
sum of `log1p` counts. Fits
`BenignSubspaceAnomalyDetector(n_components=8, metric='mse')` on benign train
only; threshold = 99th percentile of all 4,372 benign val scores (`>=`).
Seeds 0–3 repeat the deterministic arm bit-identically; zero spread is
determinism, not four stochastic draws.

| Arm | Macro AUROC | Macro PR-AUC | Calibrated TPR | Benign FPR | Threshold |
|---|---|---|---|---|---|
| Fresh unigram 50-D (bit-identical to E104/E105/E108) | 0.794858 | 0.081137 | 1.28% | 1.0064% | 0.014286 |
| **E109 full-vocab log1p-density subspace (`k=8`)** | **0.854929 ± 0.000000** | **0.102038** | **0.75%** | 1.0064% | 0.003506 |

- **Gate PASS (one condition, same standalone rule as E104):**
  `0.854929 > 0.794858` (`+0.060071`), `gate_passed=true`. Per-family AUROC
  beats unigram on all six families: Adduser `0.899779` vs `0.888363`,
  Hydra_FTP `0.816251` vs `0.697203`, Hydra_SSH `0.796098` vs `0.646849`,
  Java_Meterpreter `0.878007` vs `0.864148`, Meterpreter `0.862232` vs
  `0.843846`, Web_Shell `0.877206` vs `0.828737`.
- **Honest caveat:** macro calibrated TPR is only `0.75%` (5/746 attacks
  flagged at the 1%-FPR reference), below unigram's `1.28%`; PR-AUC `0.102038`
  improves on unigram `0.081137` but trails the E108 standalone VAE `0.121996`.
  Ranking gain is not operational tail dominance and no model is promoted.
- **Exploratory provenance (non-deciding):** the feature family was identified
  in exploratory same-split diagnostics after E108; transform, `k=8` and gate
  were fixed before the formal deterministic run. Dimension sweep
  `k=4/6/8/10/12/14/16` gave AUROC `0.851821 / 0.850080 / 0.854929 / 0.856282 /
  0.859720 / 0.853529 / 0.841587`; `k=12` reached `4.12%` calibrated TPR but
  switching post hoc is rejected. Controls: top-50-frequency vocab `0.860792`,
  sqrt density `0.847730`, unnormalised raw log1p `0.710389` (all exploratory;
  none decides the verdict).
- **Scope:** same-split follow-up (not independent validation); E104/E106/E107
  remain NEGATIVE, E105/E108 remain their own complementarity passes. CPU
  NumPy/SVD deterministic, wall `7.0 s`; no production code/checkpoints
  changed.

## 4j. Log-density + fixed-120-epoch VAE rank-max fusion (E110, 2026-12-18) — PASS (fusion only, tail trade-off, no convergence claim)

Separate pre-registered follow-up under the exact E104–E109 clean protocol.
Arm 1 is the deterministic E109 log1p-density subspace (matched `|diff|=0.0`);
Arm 2 is the same-run E108/E110-recipe LSTM-VAE with a fixed `MAX_EPOCHS=120`
budget and no early stopping (all seeds 120/120; best epochs `116/119/119/116`,
two at the literal `119` grid edge). Per-arm benign-ECDF midranks are fitted on
all 4,372 benign val scores only; PRIMARY = rank-max `max(u_log, u_vae)`,
threshold = 99th percentile of fused benign val scores (`>=`). Pre-registered
gate requires fusion mean macro AUROC > E109 committed `0.854929`, > same-run
standalone VAE mean, and > E108 committed rank-max `0.859943`.

| Arm / fusion | Macro AUROC | Macro PR-AUC | TPR@1% FPR | Calibrated TPR | Benign FPR |
|---|---|---|---|---|---|
| Fresh unigram 50-D | 0.794858 | 0.081137 | 1.28% | 1.28% | 1.0064% |
| E109 log1p-density subspace | 0.854929 | 0.102038 | 0.75% | 0.75% | 1.0064% |
| E110 standalone fixed-120-ep LSTM-VAE | 0.821198 ± 0.001696 | 0.124339 ± 0.006567 | 11.70% ± 1.75% | 11.73% ± 1.78% | 1.0121% ± 0.0099% |
| **E110 PRIMARY rank-max fusion** | **0.864337 ± 0.002096** | 0.114537 ± 0.004100 | 6.29% ± 1.39% | 6.43% ± 1.42% | 1.0236% ± 0.0297% |

- **Gate PASS (all three conditions true):** fusion beats E109 `+0.009408`,
  same-run standalone VAE `+0.043138`, and E108 `+0.004394`; `gate_passed=true`.
  Per-seed fusion AUROC `0.864853 / 0.865457 / 0.866231 / 0.860807`.
- **Tail caveat:** fusion PR-AUC `0.114537` and calibrated TPR `6.43%` (TPR@1%
  `6.29%`) trail the same-run standalone VAE (`0.124339`, `11.73%`). Rank-max
  wins macro ranking across all arms/references, not the 1%-tail operating
  point; PASS is fusion complementarity only, not standalone-neural pass or
  promotion.
- **Secondary exploratory (non-deciding):** rank-average `0.861243` (PR
  `0.127356`, TPR `5.11%`), noisy-or `0.863495` (PR `0.125817`, TPR `8.82%`),
  weighted-tail 80/20 `0.815644` (TPR `10.99%`), weighted-tail 95/05 `0.819099`
  (PR `0.122061`, TPR `11.76%`), raw z-sum `0.837112` (TPR `1.19%`). None
  dominates standalone VAE on both ranking and calibrated tail recall; none
  decides the verdict.
- **Per-family PRIMARY mean AUROC:** Adduser `0.874929`, Hydra_FTP `0.876945`,
  Hydra_SSH `0.865882`, Java_Meterpreter `0.848585`, Meterpreter `0.833328`,
  Web_Shell `0.886353`; beats E109 only on Hydra_FTP/Hydra_SSH/Web_Shell, but
  beats standalone VAE on every family.
- **Scope:** same-split follow-up after E109's exploratory origin; no attack
  labels; fixed-120 budget diagnostic only, no convergence claim (E107 remains
  NEGATIVE); E104/E106/E109 unchanged; no promotion. CUDA torch
  `2.11.0+cu128`, wall `259.3 s`; no production code/checkpoints changed.

## 4k. Fixed-240-epoch VAE plateau check and ceiling (E111, 2026-12-18) — PASS (fusion/plateau only; marginal, within-noise gain; ranking ceiling)

Separate pre-registered follow-up under the exact E104–E110 clean protocol,
doubling the fixed LSTM-VAE budget to `MAX_EPOCHS=240` (no early stopping; all
seeds 240/240). Adds a pre-registered benign-only plateau condition: all seeds
complete 240/240 AND every seed's best benign-val CE epoch is at least 30
epochs before the ceiling (`best_epoch <= 209`; no new benign-val CE minimum
in epochs 210–239). Arm 1 is the deterministic E109 subspace; Arm 2 is the
same-run fixed-240-epoch E108/E110-recipe LSTM-VAE; fusion is unchanged
benign-ECDF rank-max. Pre-registered gate requires all four: (a) > E110
committed rank-max `0.864337`; (b) > E109 `0.854929`; (c) > same-run VAE; (d)
plateau verified.

| Arm / fusion | Macro AUROC | Macro PR-AUC | TPR@1% FPR | Calibrated TPR | Benign FPR |
|---|---|---|---|---|---|
| E110 committed rank-max (reference) | 0.864337 ± 0.002096 | 0.114537 ± 0.004100 | 6.29% ± 1.39% | 6.43% ± 1.42% | 1.0236% ± 0.0297% |
| E111 same-run standalone 240-ep VAE | 0.819509 ± 0.002491 | 0.127123 ± 0.007098 | 10.79% ± 3.01% | 10.84% ± 2.93% | 1.0121% ± 0.0099% |
| **E111 PRIMARY rank-max fusion** | **0.864535 ± 0.001158** | 0.115247 ± 0.005479 | 6.14% ± 2.16% | 6.40% ± 2.08% | 1.0236% ± 0.0297% |

- **Gate PASS (all four conditions true):** fusion beats E110 by `+0.000198`,
  E109 by `+0.009606`, same-run VAE by `+0.045026`; best epochs
  `156/152/154/113` with gaps `83/87/85/126` to the 239 ceiling; every
  final-30-epoch minimum CE is above that seed's best CE -> `plateau_verified =
  true`, `gate_passed=true`. Per-seed fusion AUROC `0.865879 / 0.864775 /
  0.864801 / 0.862683` (deltas vs E110 constant `+0.001543 / +0.000438 /
  +0.000464 / -0.001653`).
- **Ceiling reading (honest):** the `+0.000198` gain over E110 is well inside
  the E111 seed spread `0.001158` and is mixed per seed; standalone 240-epoch
  VAE `0.819509` is essentially flat vs E108 `0.819245` and below E110
  `0.821198`. All seeds' benign-val CE plateaued at least 83 epochs before the
  ceiling. Together this is a same-split **ranking plateau/ceiling** around
  `0.864–0.865` macro AUROC for this arm/fusion family, not a new tier or a
  reason for further epoch/fusion-rule sweeps on this split.
- **Tail caveat persists:** fusion PR-AUC `0.115247` and calibrated TPR `6.40%`
  still trail standalone VAE `0.127123` and `10.84%`; exploratory rank-average
  (`0.858841`, PR `0.137130`, TPR `9.62%`), noisy-or (`0.863481`, PR `0.131542`,
  TPR `8.85%`), weighted-tail 80/20 (`0.814660`, TPR `9.96%`), 95/05 (`0.817189`,
  PR `0.124497`, TPR `10.84%`) and raw z-sum (`0.834974`, TPR `1.83%`) do not
  dominate both ranking and tail recall and remain non-deciding.
- **Scope:** plateau condition uses benign-val CE on the same split only, not
  independent generalization; E107 remains NEGATIVE (`gate_passed=false`), E111
  is a new pre-registered experiment, no host model is promoted. CUDA torch
  `2.11.0+cu128`, wall `497.0 s`; no production code/checkpoints changed.

## 4l. Benign-training-size learning curve (E112, 2026-12-18) — PARTIAL (mixed; diminishing returns, no promotion)

Separate pre-registered diagnostic under the exact E104–E111 clean protocol,
testing whether benign-training-example quantity is the bottleneck for the
current host ranking arms. Nested benign-only prefixes of
`np.random.default_rng(0).permutation(833)` at `n = 104, 208, 417, 625, 833`
(12.5%, 25%, 50%, 75%, 100% of the 833 benign training traces); vocabulary
pinned once from all 833 benign train traces (`V=150` + UNK = 151) and held
fixed across sizes so only example count varies; all 4,372 `val_benign` for
benign-only state selection/thresholds/calibration/evaluation; all 746 attacks
across six families evaluation only; no attack labels for training, subset
selection, state selection, fusion fitting or thresholds. Arms: deterministic
E109 `log1p`-density subspace; E111-recipe LSTM-VAE at fixed
`MAX_EPOCHS=240` with no early stopping (all seeds 240/240 at every size); and
PRIMARY benign-ECDF rank-max fusion of same-size subspace and same-size,
same-seed VAE. Pre-registered material threshold: `417 -> 833` macro-AUROC
delta `>= 0.01` marks an arm as data-limited. PASS iff all three arms `< 0.01`;
PARTIAL iff 1–2 arms `>= 0.01`; NEGATIVE iff all three arms `>= 0.01`.
Secondary diagnostics (all doubling steps, last step, log2 slopes, 8-draw
subspace sensitivity) cannot decide the verdict.

| n (% of 833) | E109 subspace AUROC / PR / cal-TPR | Standalone 240-ep VAE AUROC | VAE PR / cal-TPR | PRIMARY rank-max fusion AUROC | Fusion PR / cal-TPR |
|---|---|---|---|---|---|
| 104 (12.5%) | 0.841087 / 0.097420 / 4.22% | 0.788288 ± 0.010658 | 0.093137 / 5.72% | 0.844227 ± 0.002490 | 0.093097 / 1.32% |
| 208 (25.0%) | 0.849640 / 0.100618 / 0.47% | 0.815543 ± 0.008718 | 0.123131 / 5.37% | 0.854802 ± 0.002517 | 0.116827 / 4.36% |
| 417 (50.1%) | 0.849459 / 0.100833 / 3.34% | 0.815521 ± 0.005833 | 0.123247 / 6.72% | 0.853803 ± 0.001302 | 0.112240 / 4.51% |
| 625 (75.0%) | 0.852528 / 0.101223 / 1.12% | 0.820555 ± 0.001705 | 0.132300 / 13.44% | 0.864817 ± 0.002895 | 0.119475 / 6.56% |
| 833 (100.0%) | 0.854929 / 0.102038 / 0.75% | 0.821528 ± 0.003213 | 0.136341 / 13.18% | 0.863819 ± 0.001157 | 0.121277 / 7.62% |

- **Primary `417 -> 833` contrast:** subspace **`+0.005470`** (below `0.01`);
  standalone VAE **`+0.006008 ± 0.008184`** (per-seed `+0.011182 / +0.003600 /
  -0.006135 / +0.015383`, below `0.01`); rank-max fusion **`+0.010016 ±
  0.001703`** (per-seed `+0.007386 / +0.010411 / +0.010124 / +0.012142`) — only
  `0.000016` above the `0.01` cutoff. One material-gain arm maps to **PARTIAL**
  (`gate_passed=false`): not an all-arm saturation PASS, not an all-arm
  data-limited NEGATIVE.
- **Fusion curve is non-monotonic:** `n=417` fusion (`0.853803`) dips below
  `n=208` (`0.854802`) and creates the `417 -> 833` trip; `n=625` fusion is
  already `0.864817`, above `n=833` (`0.863819`), so the last step is
  **`-0.000998 ± 0.003628`** (2/4 seeds negative). Other doubling steps:
  `104 -> 208` subspace `+0.008553`, VAE `+0.027255 ± 0.016362`, fusion
  `+0.010575 ± 0.002116`; `208 -> 417` subspace `-0.000181`, VAE `-0.000022 ±
  0.013715`, fusion `-0.000998 ± 0.002123`. Curve rises mostly `104 -> 208`,
  then flattens/noise-dominates.
- **Subspace multi-draw sensitivity (secondary):** 8 independent permutation
  draws per size give means `0.848880` (104), `0.852762` (208), `0.852620`
  (417), `0.853705` (625), `0.854926` (833); mean `417 -> 833` delta
  `+0.002306 ± 0.002994` (per-draw `+0.005470 / +0.003780 / +0.007031 /
  +0.000646 / +0.001028 / -0.001987 / +0.003702 / -0.001220`; 6/8 positive).
  VAE/fusion used one pre-registered subset draw because full training across
  draws is infeasible; their subset-sampling variance is not estimated here.
- **Standalone 240-epoch VAE best epochs:** `207/233/198/214` (104),
  `177/171/191/206` (208), `145/221/180/138` (417), `126/102/185/110` (625),
  `200/153/93/206` (833); all seeds ran `240/240` at every size. Best-state CE
  selection uses the first 2,186 benign val traces and no attack labels.
- **Reproducibility checks:** fresh unigram matched E104 exactly
  (`0.7948576439762051`, `|diff|=0`); full-size subspace matched E109 exactly
  (`0.8549288012655353`, `|diff|=0`). Full-size VAE `0.821528` vs E111
  committed `0.819509` (`+0.002020`) and fusion `0.863819` vs E111 `0.864535`
  (`-0.000716`, inside seed spread) reflect CUDA run-to-run non-determinism;
  E111's same-split plateau reading stands.
- **Honest reading and caveats:** practical curve shows diminishing returns
  and no monotone evidence that `417 -> 833` benign traces unlock a new tier;
  tail recall remains weak (full-size fusion cal-TPR `7.62%`/PR `0.121277`;
  subspace `0.75%`/`0.102038`; standalone VAE `13.18%`/`0.136341`). The `0.01`
  cutoff is a pre-registered materiality choice, not a significance test; one
  primary subset draw leaves VAE/fusion subset variance unestimated; vocab
  pinning is by design to isolate example count; fixed 240 epochs avoids
  budget confounding but does not claim per-size convergence. E112 is a
  same-split diagnostic, not independent validation; E104/E106/E107 remain
  failed gates, E111 remains plateau/fusion PASS, no host model is promoted.
  Wall `1196.8 s` on CUDA torch `2.11.0+cu128`; no production code/checkpoints
  changed.

## 4m. Position-specific scoring / CoAD (E113, 2026-12-18) — NEGATIVE (clean-protocol method test, no promotion)

- **Question:** E109–E112 plateaued around `0.864–0.865` macro AUROC on the
  clean split and showed more same-kind benign training traces are not the main
  lever. Does a genuinely different published scoring method — Shamim et al.
  (2025), position-specific scoring / CoAD, the strongest published ADFA-LD
  method in section 2 — transfer to the exact E104–E112 clean held-out-family
  protocol?
- **Method and pre-registration:** fixed 350-symbol host syscall ID space
  `0..349`; content vectors are sorted distinct syscall IDs; PFM/PPM/PWM
  `= log10(PPM / row_count)` with training row-count background as in the
  paper's Fig. 2 example; structure PWM uses start-aligned positions up to max
  benign-train width `2948` (the unambiguous single-pass path); length
  thresholds `T(l)` are the minimum training PSS in each exact length group,
  linearly interpolated between groups and endpoint-clamped; continuous margins
  `CAD = T_v(l_v) - PSS_v` (content), `SAD = T_s(l_s) - PSS_s` (structure) and
  `CoAD = max(CAD, SAD)`; clean threshold is the 99th percentile of benign
  validation margins (`>=`). `T(PSS) < 0` / paper-style rule flags a trace when
  `PSS < T(l)` (margin `> 0`; ties normal). All fitting, row backgrounds, length
  thresholds and floors use benign train only; no attack label touches scoring
  or selection. The paper's `-inf` for zero-count cells is replaced by a
  benign-train-only finite floor (zero cells = minimum finite PWM; unseen
  symbol rows = minimum finite PWM − 1.0 log10 unit); this is the one disclosed
  numerical deviation.
- **Primary gate (same standalone rule as E104/E109):** PASS iff CoAD macro
  AUROC > fresh unigram `0.7948576439762051`.
- **Result — NEGATIVE, `gate_passed = false`:** CoAD macro AUROC **`0.599174
  ± 0.000000`** vs fresh unigram `0.794858` (`-0.195684`); CAD `0.644082`
  (`-0.150776`), SAD `0.593626` (`-0.201232`). CoAD PR-AUC `0.035445`,
  calibrated TPR `0.00%` (0/746 attacks flagged at the clean threshold),
  benign val FPR `1.0064%`. Deterministic seed repeats 0–3 are bit-identical;
  fresh unigram matches E104 exactly (`|diff| = 0`). The reproduction is fast
  and CPU/NumPy-only: wall `8.0 s`.

| Arm | Macro AUROC | Delta vs unigram | Macro PR-AUC | Calibrated TPR | Benign val FPR |
|---|---:|---:|---:|---:|---:|
| Fresh unigram (reference) | 0.794858 | — | 0.081137 | 1.28% | 1.0064% |
| CAD (content) | 0.644082 | -0.150776 | 0.042428 | 0.00% | 1.6240% |
| SAD (structure) | 0.593626 | -0.201232 | 0.035290 | 0.00% | 1.0064% |
| **CoAD (primary)** | **0.599174** | **-0.195684** | **0.035445** | **0.00%** | **1.0064%** |

- **Per-family CoAD AUROC:** Adduser `0.652343`, Hydra_FTP `0.552999`,
  Hydra_SSH `0.516896`, Java_Meterpreter `0.649640`, Meterpreter `0.590384`,
  Web_Shell `0.632781`. Every component/CoAD arm flags `0/746` attacks at the
  clean threshold (all 746 are in the 99th-percentile benign tail).
- **Paper-style threshold diagnostic (not 1%-FPR evidence):** the paper's
  training-min `T(l)` rule (`PSS < T(l)`, ties normal) gives CoAD `89.32%` macro
  attack detection but flags `3386/4372 = 77.45%` of benign validation traces;
  CAD `45.50%` detection at `17.29%` benign FPR; SAD `87.21%` at `75.87%`.
  Per-family CoAD detection: Adduser `92.31%`, Hydra_FTP `88.89%`, Hydra_SSH
  `85.80%`, Java_Meterpreter `89.52%`, Meterpreter `85.33%`, Web_Shell `94.07%`.
  This confirms the paper's threshold rule is not transferable to this
  validation protocol at a low false-alarm rate; it is not evidence for the
  published result under the paper's own ten-fold-CV setup.
- **Finite-floor sensitivity (non-deciding):** shifting the zero-cell floor by
  `-1`/`+1` log10 unit moves CoAD macro AUROC to `0.594646`/`0.612213` (CAD
  `0.681871`/`0.579781`, SAD `0.588893`/`0.607081`), all still far below
  unigram. Model facts: content PWM `350 × 350`, 150 seen symbols, 1,567
  positive cells, min finite PWM `-5.710226`; structure PWM `350 × 2948`, 150
  seen symbols, 45,674 positive cells, min finite PWM `-7.666219`; 46 content
  length groups and 431 raw-trace length groups in benign train.
- **Scope and caveats:** this is a pre-registered clean-protocol adaptation of
  the paper's equations, not an exact author-code replication. The paper's
  optional average-length segmented structure path is underspecified and was
  not used; its ten-fold-CV protocol over benign traces differs from E113's
  separate `4,372`-trace benign validation pool; the finite-floor replacement
  for `-inf` is disclosed. Raw `-PSS` ranking diagnostics are also below chance
  for CAD (`0.188316`) and near chance for SAD/OR (`0.501918`). E113 is a
  same-split method test only; it changes no earlier gate, promotes no model,
  leaves E104/E106/E107 failed gates and E109/E111 scopes unchanged, and E112
  remains `PARTIAL`. Full reproduction command and raw JSON:
  `experiments/E113_host_position_specific_scoring/README.md` and
  `exp_e113_host_position_specific_scoring.json`.
- **Reference:** M. Shamim et al., “Integrating system calls and position-
  specific scoring for enhanced anomaly detection in Internet of Things
  environments,” *Computers & Security* **158** (2025) 104613,
  https://doi.org/10.1016/j.cose.2025.104613.

## 4n. LID-DS 2021 rich host telemetry (E114, 2026-12-18) — PASS on the pre-registered macro gate (narrow, one-scenario-driven; no promotion)

- **Question:** ADFA-LD has only syscall names, so E96–E113's rich context/
  argument/return/timing dimensions are constant and same-split epoch, fusion
  and threshold changes plateaued around `0.864–0.865`. Do real rich Linux host
  telemetry fields — process names, syscall arguments/paths, return values/
  errno, thread IDs and timing — carry detection signal beyond syscall-name
  unigram frequencies under a benign-only subspace detector?
- **Data (new to repo vs prior LID-DS):** official LID-DS 2021 Proton Drive
  share (15 scenario zips); the four smallest archives fixed before scoring:
  `CVE-2014-0160` (391.91 MB, 1,150 recordings), `CVE-2012-2122` (677.70 MB,
  1,152), `Bruteforce_CWE-307` (1.26 GB, 1,177) and `CVE-2020-23839` (1.39 GB,
  1,147); next smallest is `CWE-89-SQL-injection` at 3.68 GB. Total 4,626
  recordings, 65,945,580 completed logical events, 199,503 unmatched exits,
  341,764 entry-only events dropped, zero malformed lines. Prior repo LID-DS
  E58/E60/E62/E63 used unpaired `.sc` lines as syscall-name tokens on
  `CVE-2014-0160`/`CVE-2012-2122` and labeled whole exploit recordings; E114 is
  a different rich-telemetry, entry/exit-paired, timestamp-segmented protocol
  including two new archives and raw recording directories.
- **Fixed protocol:** `.sc` format `timestamp_ns uid pid process_name
  thread_id syscall_name direction params`; FIFO pairing per `(thread_id,
  syscall_name)` (exit timestamp, clamped duration, entry params overridden by
  exit, unmatched exits retained with zero duration). Non-overlapping 64-event
  logical windows per recording, trailing partial dropped. Labels: benign for
  `training`/`validation`/`test/normal`; for `exploit:true` attack recordings
  using metadata `exploit[0].absolute`, pure benign if last event `< attack_ns`,
  pure attack if first event `>= attack_ns`, mixed discarded. No attack labels
  in vocabulary fitting, detector fitting, scaling or thresholds. 128-D vector
  (clipped `[0,1]`): top-49 unigram + OOV (50, baseline prefix), top-14
  bigram + OOV (15), top-11 process name + OOV (12), process/thread context
  (10), arguments/security (15), return/error (12), timing (14). Vocab fit only
  on 841 benign training recordings: 59 distinct syscalls, 2,057 bigrams, 3
  process names (`apache2`, `mysqld`, `<NA>`). Pooled windows: 155,268 train,
  37,393 validation, 588,339 test-normal, 26,964 pre-attack, 219,695 attack;
  491 mixed windows discarded.
- **Gate:** baseline `BenignSubspaceAnomalyDetector(k=8, metric="mse")` on the
  50-D prefix; rich arm same detector `k=16` on full 128-D. Threshold = 99th
  percentile of pooled benign validation scores (`>=`). Per scenario pure
  attack windows vs pooled benign validation windows; unweighted macro AUROC;
  PASS iff rich macro AUROC > unigram macro AUROC (strict). Three deterministic
  repeats; all score/metric differences `0.0`.
- **Result — PASS, narrow:** `rich_128` macro AUROC **`0.679546`** vs
  `unigram_50` **`0.662213`** (`+0.017334`) -> `gate_passed=true`. The gain is
  entirely one scenario: `CVE-2012-2122` `0.687144` vs `0.547063`
  (`+0.140081`); rich loses on `CVE-2014-0160` (`0.579422` vs `0.617953`,
  `-0.038532`), `Bruteforce_CWE-307` (`0.825057` vs `0.850670`, `-0.025613`)
  and `CVE-2020-23839` (`0.626562` vs `0.633164`, `-0.006602`). Rich has lower
  macro PR-AUC `0.481190` vs `0.501217`, lower macro calibrated TPR `7.2208%`
  vs `8.1429%`, higher test-normal FPR `1.0113%` vs `0.8317%` and higher
  pre-attack FPR `2.1176%` vs `1.1645%` (overall attack-window TPR `20.4415%`
  vs `21.0328%`). The non-gating non-unigram diagnostic (columns 50–127, k=16,
  one repeat) macro AUROC is `0.669054` (`+0.006841` vs unigram), also winning
  only on `CVE-2012-2122` (`0.709978`). Wall `900.0 s` (vocab `32.2 s`, window
  build `833.0 s`, evaluation `34.8 s`), CPU NumPy `2.4.4` / Python `3.13.14`.
- **Scope and caveats:** same-data offline window-level ranking PASS only; it
  does not change E104–E113, the frozen `schemas/host_feature_vector.json`
  contract or any production/checkpoint artifact; no model promoted. Four of 15
  LID-DS scenarios, only three victim-container process names, summary rather
  than raw argument tokens, correlated windows from long recordings (190,540
  attack windows from 120 `CVE-2012-2122` recordings; only 97/121
  `CVE-2014-0160` attack recordings contribute a pure-attack window), and
  absolute AUROC far below the ADFA-LD clean plateau (`0.854–0.865`). The
  `PR-AUC`/tail/FPR results show the macro ranking gain is not operational
  superiority.

| Arm | Macro AUROC | Δ vs unigram | Macro PR-AUC | Macro TPR@val99 | Test-normal FPR | Pre-attack FPR |
|---|---:|---:|---:|---:|---:|---:|
| `unigram_50` (k=8) | 0.662213 | — | 0.501217 | 8.1429% | 0.8317% | 1.1645% |
| **`rich_128` (k=16)** | **0.679546** | **+0.017334** | 0.481190 | 7.2208% | 1.0113% | 2.1176% |
| `rich_nonunigram_78` (diagnostic) | 0.669054 | +0.006841 | 0.482923 | 3.7747% | 1.0856% | 2.1844% |

Raw JSON: `experiments/E114_host_lid_ds_rich_telemetry/exp_e114_host_lid_ds_rich_telemetry.json`;
protocol: `experiments/E114_host_lid_ds_rich_telemetry/PREREGISTRATION.md`;
details/reproduction: `experiments/E114_host_lid_ds_rich_telemetry/README.md`.

## 5. Constraints

- DEEP-PC is Windows. eBPF (BCC) requires Linux.
- ADFA-LD is the same-victim ADFA-LD dataset used here (5,951 traces, 833
  benign train); public LID-DS 2021 rich telemetry is now tested offline in
  E114 (four scenarios, local/untracked, not a replacement benchmark).
- The 128-D schema (`schemas/host_feature_vector.json`) is frozen; changes
  require a new version.
- The host evasion harness (`run_host_evasion.py`) is 128-D only.
- No fabricated scores. Method rule: baseline must be flagged before claiming
  evasion.
