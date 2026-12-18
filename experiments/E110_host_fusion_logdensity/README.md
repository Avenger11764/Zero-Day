# E110 - Benign-calibrated rank-max fusion of the E109 log1p-density subspace and the fixed-120-epoch LSTM-VAE

**Verdict:** **PASS (fusion/complementarity only, with an operating-point
trade-off caveat and no VAE convergence claim).** Under the exact
E104/E105/E106/E107/E108/E109 clean held-out-family protocol, a pre-registered
benign-ECDF **rank-max** fusion (`max(u_log, u_vae)`) of the E109 full-vocab
log1p-density subspace arm and a fixed-120-epoch E108-recipe standalone
LSTM-VAE reaches 4-seed mean macro AUROC **0.864337 ± 0.002096**. It beats the
committed E109 logdensity subspace **0.854929** (`+0.009408`), the same-run
standalone LSTM-VAE **0.821198 ± 0.001696** (`+0.043138`), and E108's committed
rank-max fusion **0.859943** (`+0.004394`), so all three pre-registered gate
conditions hold (`gate_passed=true`).

**Scope caveat:** this is a **fusion-ranking PASS only**. It is not a
standalone-neural clean-gate pass, does not retroactively change E104, E105,
E106, E107, E108 or E109, and no host model is promoted. The fusion's macro
PR-AUC (**0.114537 ± 0.004100**) and calibrated TPR (**6.43% ± 1.42%**) still
trail the same-run standalone VAE (**0.124339 ± 0.006567** and
**11.73% ± 1.78%**). Rank-max improves global ranking over every compared arm
and reference, but the fused 1%-benign-tail operating point does not dominate
the single VAE arm. The VAE arm's fixed 120-epoch budget also shows a possible
truncation signal (two seeds pick epoch `119/120`), so no VAE convergence is
claimed; E107 remains NEGATIVE (`gate_passed=false`).

- **Title:** E110 - benign-calibrated rank-max fusion of the E109 log1p-density
  subspace and the E108-recipe LSTM-VAE under the clean protocol.
- **Date:** 2026-12-18.
- **Script:** `experiments/E110_host_fusion_logdensity/exp_e110_host_fusion_logdensity.py`
- **Raw JSON:** `experiments/E110_host_fusion_logdensity/exp_e110_host_fusion_logdensity.json`
- **Run:** DEEP-PC NVIDIA RTX 3090, CUDA, torch `2.11.0+cu128`, wall **259.3 s**
  (fixed 120 epochs x 4 seeds, no early stopping).

## Question

E109 showed a deterministic full-vocabulary log1p-density subspace could beat
the unigram baseline on clean held-out macro AUROC (`0.854929` vs `0.794858`),
while E108 showed rank-max fusion of unigram and a fixed-120-epoch LSTM-VAE
could beat both arms (`0.859943`). Can a benign-calibrated rank-max fusion of
the **E109 log1p-density subspace** and a **same-run fixed-120-epoch
LSTM-VAE** beat all three of: E109, the same-run standalone VAE, and E108's
committed rank-max result - under the identical clean protocol without using
attack labels for fusion fitting or thresholds?

## Protocol (exact E104-E109 clean contract)

- Train: 833 benign ADFA-LD traces only (no attack traces).
- Benign calibration/evaluation: all 4,372 `val_benign` traces.
- Attacks: all 746 attacks across six families - Adduser (91), Hydra_FTP (162),
  Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell (118).
- **Attack labels are never used** for training, state selection, fusion
  fitting or thresholds.
- Per-family macro AUROC = unweighted mean of the six per-family AUROCs, each
  computed against all 4,372 benign validation scores with
  `compute_roc_metrics`; threshold = 99th percentile of the relevant benign
  validation scores; detection flag uses `>=`; seeds 0,1,2,3; population std
  (`ddof=0`).
- Fresh unigram baseline and E109 logdensity arm were reproduced read-only:
  unigram `0.7948576439762051` (`|diff|=0.0`, `matched=true`), logdensity
  `0.8549288012655353` (`|diff|=0.0`, `matched=true`).

### Arm 1 - E109 full-vocabulary log1p-density subspace

Benign-train pinned full syscall-name vocabulary (`V=150` + UNK = 151 columns),
counts -> `log1p` -> row-sum normalisation,
`BenignSubspaceAnomalyDetector(n_components=8, metric='mse')` fitted on the 833
benign train traces only. Deterministic; all four seed repeats are identical.

### Arm 2 - same-run standalone fixed-120-epoch LSTM-VAE

Same E107/E108 recipe: syscall-name tokens with vocab pinned from benign train
(`V=150`, `vocab_size=151`, PAD=0, `unk_idx=50`), `max_len=200`, batch 32,
Adam `lr=1e-3`, fixed beta ramp for every epoch
`beta = 0.5 * min(1.0, (ep + 1) / 15.0)` (reaches 0.5 at epoch 15 and stays
there), deterministic reconstruction CE on the first 2,186 benign validation
traces for best-state selection (strict `<`; a tie keeps the earlier epoch),
deterministic mu evaluation (`score_seqs` / `model.recon_error`), seeds 0-3.
Budget: **fixed `MAX_EPOCHS=120` with no early stopping**; every seed ran
`120/120`. Best epochs were **116 / 119 / 119 / 116**; two seeds sit at the
literal `119/120` grid edge. This budget behavior is reported as diagnostic
only - E110's gate has **no convergence requirement**, and E107 remains
NEGATIVE (`gate_passed=false`).

### Fusion (per seed, benign-only calibration)

For each arm, benign-empirical-CDF midranks (`ecdf_midranks`, `u = (left +
right) / (2n)` via `searchsorted`) are fitted on all 4,372 benign validation
scores; benign and attack scores are transformed per arm. **PRIMARY** =
`max(u_log, u_vae)` elementwise; threshold = 99th percentile of fused benign
validation scores; detection flag uses `>=`.

## Results

| Arm / fusion | Macro AUROC | Macro PR-AUC | Macro TPR@1% FPR | Macro calibrated TPR | Benign val FPR | Threshold |
|---|---|---|---|---|---|---|
| Fresh unigram 50-D baseline | 0.794858 ± 0.000000 | 0.081137 | 1.28% | 1.28% | 1.0064% | 0.014286 |
| E109 log1p-density subspace (k=8) | 0.854929 ± 0.000000 | 0.102038 | 0.75% | 0.75% | 1.0064% | 0.003506 |
| E110 standalone fixed-120-ep LSTM-VAE | 0.821198 ± 0.001696 | 0.124339 ± 0.006567 | 11.70% ± 1.75% | 11.73% ± 1.78% | 1.0121% ± 0.0099% | 3.666417 ± 0.016311 |
| **E110 PRIMARY rank-max fusion** | **0.864337 ± 0.002096** | 0.114537 ± 0.004100 | 6.29% ± 1.39% | 6.43% ± 1.42% | 1.0236% ± 0.0297% | 0.995091 ± 0.000083 |

- **Gate PASS (all three conditions true):**
  - (a) fusion `0.864337` > E109 committed `0.854929` (`+0.009408`) -> true;
  - (b) fusion `0.864337` > same-run standalone VAE `0.821198` (`+0.043138`) ->
    true;
  - (c) fusion `0.864337` > E108 committed rank-max `0.859943` (`+0.004394`) ->
    true.
  `gate_passed=true`.
- Per-seed PRIMARY fusion AUROC: `0.864853 / 0.865457 / 0.866231 / 0.860807`;
  per-seed per-arm deltas vs E109: `+0.009924 / +0.010528 / +0.011302 /
  +0.005878`; vs same-run VAE: `+0.044608 / +0.046414 / +0.042730 /
  +0.038802`; vs E108: `+0.004910 / +0.005514 / +0.006288 / +0.000864`.
- Standalone VAE per-seed AUROC: `0.820245 / 0.819043 / 0.823501 / 0.822005`;
  per-seed calibrated TPR: `9.14% / 13.65% / 13.08% / 11.05%`.
  Primary fusion per-seed calibrated TPR: `4.03% / 7.41% / 7.56% / 6.71%`;
  per-seed macro PR-AUC: `0.110930 / 0.119284 / 0.117906 / 0.110027`.
- **Per-family PRIMARY rank-max mean AUROC:** Adduser `0.874929` (std 0.000519),
  Hydra_FTP `0.876945` (0.004310), Hydra_SSH `0.865882` (0.004569),
  Java_Meterpreter `0.848585` (0.001639), Meterpreter `0.833328` (0.001016),
  Web_Shell `0.886353` (0.003286). Same-run standalone VAE per-family mean
  AUROC: Adduser `0.786685`, Hydra_FTP `0.867182`, Hydra_SSH `0.856011`,
  Java_Meterpreter `0.806506`, Meterpreter `0.759758`, Web_Shell `0.851048`.
  Rank-max improves over the VAE on every family, but relative to E109's
  standalone arm it is higher only on Hydra_FTP, Hydra_SSH and Web_Shell and
  below it on Adduser (`0.874929` vs `0.899779`), Java_Meterpreter (`0.848585`
  vs `0.878007`) and Meterpreter (`0.833328` vs `0.862232`).

### Operating-point trade-off (honest limitation)

Rank-max fusion achieves the best macro AUROC in this clean-protocol series,
but it does **not** dominate the standalone VAE at the fixed 99th-percentile
benign threshold: fusion macro PR-AUC `0.114537` is below VAE `0.124339`, and
fusion calibrated TPR `6.43%` / TPR@1% FPR `6.29%` are below VAE `11.73%` /
`11.70%`. The fusion preserves more ranking information across arms than a
rank-average, but pushing the mixture into the extreme 1% benign tail shifts
the operating point away from the VAE's single-arm recall. This is a
ranking/complementarity result, not an operational-recall improvement.

### Secondary exploratory fusions (non-deciding)

All five rules below were evaluated on the same benign-ECDF midranks or raw
z-scores, with each one's own 99th-percentile benign-validation threshold; none
can decide the verdict, and none dominates the standalone VAE on both AUROC
and calibrated tail recall:

| Secondary fusion (exploratory) | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Benign val FPR |
|---|---|---|---|---|
| Rank average `0.5*u_log + 0.5*u_vae` | 0.861243 ± 0.001310 | 0.127356 ± 0.005071 | 5.11% ± 1.99% | 1.018% |
| Noisy-or `a + b - a*b` | 0.863495 ± 0.000726 | 0.125817 ± 0.005638 | 8.82% ± 1.79% | 1.0064% |
| Weighted tail 80/20 Bonferroni min-p | 0.815644 ± 0.001477 | 0.112986 ± 0.005772 | 10.99% ± 1.98% | 1.0064% |
| Weighted tail 95/05 Bonferroni min-p | 0.819099 ± 0.001764 | 0.122061 ± 0.006604 | 11.76% ± 1.77% | 1.0121% |
| Raw benign-standardised sum | 0.837112 ± 0.000569 | 0.103931 ± 0.001968 | 1.19% ± 0.91% | 1.0064% |

The rank-average and noisy-or rules raise PR-AUC somewhat, and 95/05 raises
calibrated TPR to about VAE level, but their AUROC is lower than PRIMARY
rank-max (`0.864337`) and none provides a rule that dominates both
ranking and tail recall. Chasing further fusion-rule or threshold variants on
this same attack split would risk overfitting, so PRIMARY rank-max remains the
pre-registered decision rule.

## Exploratory provenance and scope

- **Origin disclosure:** the E109 subspace transform was identified in
  exploratory same-split diagnostics after E108, and the E110 fusion question
  was motivated by that result; each fusion rule's benign calibration and the
  three-way gate were fixed before the formal E110 run. This is a
  **same-split follow-up**, not independent validation on unseen data.
- Same ADFA-LD split and exact E104-E109 protocol as earlier host experiments;
  no attack labels are used in training, VAE state selection, fusion fitting
  or thresholds.
- The E109 arm is deterministic; the VAE arm is CUDA-trained and not
  bit-reproducible run to run. Fixed-120 epoch budget with two best epochs at
  `119/120` is a budget diagnostic only, not a convergence claim; E107's
  pre-registered convergence gate remains failed.
- No earlier experiment is modified or retroactively reinterpreted: E104
  remains `gate_passed=false`, E105/E108 remain their own complementarity
  passes, E106/E107 remain NEGATIVE, E109 remains its own deterministic
  standalone subspace PASS. No host model is promoted to production.
- No shipped `detection/` or `capture/` code changed; no checkpoints are
  written. The script reuses `LSTMVAE` from `detection/exp_host_lstm_vae.py`,
  the sequence helpers from `detection/exp_host_lstm_ae.py`,
  `BenignSubspaceAnomalyDetector`/protocol helpers, and existing E104-E109
  read-only artifacts.

## Reproduce

```powershell
.\venv\Scripts\python.exe experiments\E110_host_fusion_logdensity\exp_e110_host_fusion_logdensity.py
```

Writes `experiments/E110_host_fusion_logdensity/exp_e110_host_fusion_logdensity.json`.
Requires CUDA; committed run wall 259.3 s on torch `2.11.0+cu128`.
