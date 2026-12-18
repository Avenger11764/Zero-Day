# E111 - Fixed-240-epoch LSTM-VAE plateau check and log1p-density rank-max ceiling

**Verdict:** **PASS (pre-registered fusion/plateau check only; marginal gain over
E110 within seed noise; no production promotion).** Under the exact
E104-E110 clean held-out-family protocol, a pre-registered follow-up that
doubles the fixed LSTM-VAE budget to 240 epochs (no early stopping; every seed
240/240) and adds a benign-only plateau condition passes all four conditions:
the benign-calibrated **rank-max** fusion of the E109 log1p-density subspace
and the same-run fixed-240-epoch E108/E110-recipe LSTM-VAE reaches 4-seed mean
macro AUROC **0.864535 +/- 0.001158**, which is above E110's committed rank-max
fusion **0.864337** (`+0.000198`), above E109's standalone subspace **0.854929**
(`+0.009606`), above the same-run standalone 240-epoch VAE **0.819509 +/-
0.002491** (`+0.045026`), and every seed's best benign-validation CE epoch lies
at least 30 epochs before the ceiling (`plateau_verified=true`).

**Ceiling interpretation and scope:** the E110 -> E111 change is **+0.000198**
macro AUROC, well inside the E111 fusion seed spread (`0.001158`) and not a
robust ranking improvement over E110; the doubled-budget standalone VAE mean
(`0.819509`) is essentially flat against E108's (`0.819245`) and below E110's
120-epoch VAE (`0.821198`). The benign-only convergence diagnostic now shows every seed's
best epoch interior (`156/152/154/113`, gaps `83/87/85/126` to ceiling), with
no new benign-validation CE minimum in any final 30 epochs. Together these
signal a **ranking plateau/ceiling** for this arm-and-fusion family on the
same ADFA-LD split around `0.864-0.865` macro AUROC, not a new performance
tier. The fixed operating point remains below the standalone VAE: fusion
PR-AUC **0.115247 +/- 0.005479** vs VAE **0.127123 +/- 0.007098**, calibrated
TPR **6.40% +/- 2.08%** vs **10.84% +/- 2.93%**, TPR@1% FPR **6.14% +/- 2.16%**
vs **10.79% +/- 3.01%**. The PASS is a fusion/plateau check only: not a
standalone-neural clean-gate pass, not a retroactive change to E107's NEGATIVE
(which remains `gate_passed=false`), not independent validation, and no host
model is promoted. Further epoch or fusion-rule tuning on this same split is
not justified by these results.

- **Title:** E111 - 240-epoch fixed-budget LSTM-VAE plateau check and
  log1p-density rank-max fusion under the clean protocol.
- **Date:** 2026-12-18.
- **Script:** `experiments/E111_host_vae_budget_plateau/exp_e111_host_vae_budget_plateau.py`
- **Raw JSON:** `experiments/E111_host_vae_budget_plateau/exp_e111_host_vae_budget_plateau.json`
- **Run:** DEEP-PC NVIDIA RTX 3090, CUDA, torch `2.11.0+cu128`, wall **497.0 s**
  (fixed 240 epochs x 4 seeds, no early stopping).

## Question

Does doubling the fixed LSTM-VAE training budget from E110's 120 epochs to 240
epochs produce a **plateau** (no new benign-validation CE minimum in the final
30 epochs for any seed) while the benign-calibrated rank-max fusion of the E109
log1p-density subspace and this stronger fixed-budget VAE continues to beat
E110, E109, and the same-run standalone VAE - or has the current arm/fusion
family reached a ceiling?

## Protocol (exact E104-E110 clean contract)

- Train: 833 benign ADFA-LD traces only (no attack traces).
- Benign validation/calibration/evaluation: all 4,372 `val_benign` traces.
- Attacks: all 746 attacks across six families - Adduser (91), Hydra_FTP (162),
  Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell (118).
- **Attack labels are never used** for training, state selection, fusion
  fitting, plateau checks or thresholds.
- Per-family macro AUROC = unweighted mean of the six per-family AUROCs, each
  computed against all 4,372 benign validation scores; threshold = 99th
  percentile of the relevant benign validation scores; detection flag uses
  `>=`; seeds 0,1,2,3; population std (`ddof=0`).
- Read-only references verified at run start: fresh unigram
  **0.7948576439762051** (`|diff|=0.0`, `matched=true`), E109 logdensity
  **0.8549288012655353** (`|diff|=0.0`, `matched=true`), E110 rank-max fusion
  **0.864336867360532** and E110 standalone VAE **0.8211984109893201**.

### Arm 1 - E109 full-vocabulary log1p-density subspace

Benign-train pinned full syscall-name vocabulary (`V=150` + UNK = 151 columns),
counts -> `log1p` -> row-sum normalisation,
`BenignSubspaceAnomalyDetector(n_components=8, metric='mse')` fitted on the 833
benign train traces only. Deterministic.

### Arm 2 - same-run standalone fixed-240-epoch LSTM-VAE

Same E107/E108/E110 recipe: syscall-name tokens with vocab pinned from benign
train (`V=150`, `vocab_size=151`, PAD=0, `unk_idx=50`), `max_len=200`, batch 32,
Adam `lr=1e-3`, fixed beta ramp for every epoch
`beta = 0.5 * min(1.0, (ep + 1) / 15.0)`, deterministic reconstruction CE on the
first 2,186 benign validation traces for best-state selection (strict `<`; tie
keeps earlier epoch), deterministic mu evaluation (`score_seqs` /
`model.recon_error`), seeds 0-3. Budget: **fixed `MAX_EPOCHS=240` with no early
stopping**; every seed ran 240/240.

### Fusion and pre-registered gate

Per-arm benign-empirical-CDF midranks fitted on all 4,372 benign validation
scores only; **PRIMARY** = rank-max `max(u_log, u_vae)`, threshold = 99th
percentile of fused benign validation scores, flag `>=`. Pre-registered PASS
requires all four conditions:

- (a) fusion 4-seed mean macro AUROC > E110 committed rank-max fusion
  `0.864336867360532` (loaded from JSON);
- (b) fusion mean > E109 committed logdensity subspace `0.8549288012655353`;
- (c) fusion mean > same-run standalone 240-epoch LSTM-VAE 4-seed mean;
- (d) `plateau_verified`: all seeds complete 240/240 **and** every seed's best
  benign-validation CE epoch is at least 30 epochs before the ceiling
  (`best_epoch <= 209`; no new benign-validation CE minimum in epochs 210-239).

## Results

| Arm / fusion | Macro AUROC | Macro PR-AUC | Macro TPR@1% FPR | Macro calibrated TPR | Benign val FPR | Threshold |
|---|---|---|---|---|---|---|
| Fresh unigram 50-D baseline | 0.794858 | 0.081137 | 1.28% | 1.28% | 1.0064% | 0.014286 |
| E109 log1p-density subspace | 0.854929 | 0.102038 | 0.75% | 0.75% | 1.0064% | 0.003506 |
| E110 committed rank-max fusion (reference) | 0.864337 +/- 0.002096 | 0.114537 +/- 0.004100 | 6.29% +/- 1.39% | 6.43% +/- 1.42% | 1.0236% +/- 0.0297% | 0.995091 +/- 0.000083 |
| E111 same-run standalone 240-ep LSTM-VAE | 0.819509 +/- 0.002491 | 0.127123 +/- 0.007098 | 10.79% +/- 3.01% | 10.84% +/- 2.93% | 1.0121% +/- 0.0099% | 3.757107 +/- 0.038359 |
| **E111 PRIMARY rank-max fusion** | **0.864535 +/- 0.001158** | 0.115247 +/- 0.005479 | 6.14% +/- 2.16% | 6.40% +/- 2.08% | 1.0236% +/- 0.0297% | 0.995091 +/- 0.000083 |

- **Gate:** (a) `+0.000198` > E110 -> true; (b) `+0.009606` > E109 -> true;
  (c) `+0.045026` > same-run VAE -> true; (d) plateau diagnostics below -> true.
  `fusion_passed_abc=true`, `gate_passed=true` (PASS, fusion/plateau only).
- PRIMARY per-seed AUROC: `0.865879 / 0.864775 / 0.864801 / 0.862683`
  (calibrated TPR `6.54% / 8.75% / 7.23% / 3.08%`; PR-AUC `0.114605 /
  0.123439 / 0.114939 / 0.108003`). Deltas vs E110 constant: `+0.001543 /
  +0.000438 / +0.000464 / -0.001653` (mean `+0.000198`, std `0.001158`), again
  showing the gain over E110 is not uniform or robust.
- Standalone 240-epoch VAE per-seed AUROC: `0.815542 / 0.821060 / 0.819343 /
  0.822089` (PR-AUC `0.125514 / 0.136929 / 0.128907 / 0.117142`; calibrated
  TPR `12.33% / 12.76% / 12.49% / 5.76%`).
- Per-family mean AUROC (E111 PRIMARY fusion): Adduser `0.873664 +/- 0.001713`,
  Hydra_FTP `0.877770 +/- 0.002175`, Hydra_SSH `0.866761 +/- 0.002310`,
  Java_Meterpreter `0.848808 +/- 0.002955`, Meterpreter `0.832450 +/-
  0.000621`, Web_Shell `0.887757 +/- 0.001011`. Same-run VAE per-family means:
  Adduser `0.784462`, Hydra_FTP `0.866585`, Hydra_SSH `0.855775`,
  Java_Meterpreter `0.805986`, Meterpreter `0.752914`, Web_Shell `0.851329`.

### Plateau evidence (benign-validation CE only; no attack labels)

| Seed | Best epoch | Gap to ceiling (239 - best) | Best benign-val CE | Epoch 120 CE | Epoch 209 CE | Epoch 239 CE | Final-30 min CE |
|---|---|---|---|---|---|---|---|
| 0 | 156 | 83 | 1.206562 | 1.225342 | 1.248715 | 1.254428 | 1.234670 |
| 1 | 152 | 87 | 1.189858 | 1.205166 | 1.206019 | 1.200862 | 1.199931 |
| 2 | 154 | 85 | 1.203090 | 1.211983 | 1.213122 | 1.229217 | 1.215223 |
| 3 | 113 | 126 | 1.216069 | 1.221401 | 1.233103 | 1.256245 | 1.231272 |

- All seeds ran `240/240` epochs (`all_seeds_completed_fixed_budget=true`,
  `best_epoch_at_grid_edge_count=0`). `best_epoch_mean=143.75`,
  `best_epoch_std=17.81`. Every final-30-epoch minimum CE is above that seed's
  best CE, so no seed found a new minimum in epochs 210-239:
  `all_best_epochs_at_least_30_before_ceiling=true`,
  `plateau_verified=true`.
- Best benign-val CE mean `1.203895 +/- 0.009394`; final train loss mean
  `0.847359 +/- 0.021985`; final beta `0.5` for all seeds. CE checkpoints at
  epochs `0,29,59,89,119,149,179,209,239` and per-seed plateau fields are in
  the raw JSON.
- This plateau criterion is benign-validation reconstruction CE only, on the
  same clean split; it is a convergence/plateau diagnostic, not independent
  generalization evidence or an attack-label-selected guarantee.

### Secondary exploratory fusions (non-deciding)

| Secondary fusion (exploratory) | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Benign val FPR |
|---|---|---|---|---|
| Rank average `0.5*u_log + 0.5*u_vae` | 0.858841 +/- 0.002349 | 0.137130 +/- 0.006301 | 9.62% +/- 3.72% | 1.0121% |
| Noisy-or `a + b - a*b` | 0.863481 +/- 0.000656 | 0.131542 +/- 0.006056 | 8.85% +/- 3.22% | 1.0293% |
| Weighted tail 80/20 Bonferroni min-p | 0.814660 +/- 0.001651 | 0.114967 +/- 0.007638 | 9.96% +/- 3.02% | 1.0064% |
| Weighted tail 95/05 Bonferroni min-p | 0.817189 +/- 0.002466 | 0.124497 +/- 0.007352 | 10.84% +/- 2.93% | 1.0121% |
| Raw benign-standardised sum | 0.834974 +/- 0.002553 | 0.103943 +/- 0.001172 | 1.83% +/- 0.55% | 1.0064% |

Rank-average and noisy-or raise PR-AUC above the standalone VAE in this
exploratory table, but their calibrated TPR (`9.62%`, `8.85%`) stays below the
VAE (`10.84%`) and their AUROC stays below PRIMARY rank-max (`0.864535`).
Weighted-tail 95/05 matches VAE-level calibrated TPR but lower ranking. No
secondary rule dominates the standalone VAE on both ranking and tail recall,
and none decides the verdict.

## Honest ceiling conclusion and scope

- **Ranking ceiling for this family on the same split:** E110 -> E111 fusion
  macro AUROC moves only `+0.000198` while the VAE budget doubles from 120 to
  240 epochs and all seeds plateau well before the ceiling; the standalone VAE
  macro AUROC also does not meaningfully improve (essentially flat against
  E108's `0.819245` and below E110's `0.821198`). The surrounding `0.864-0.865` macro-AUROC band is best
  read as a plateau for the current subspace + sequence-VAE + fusion-rule
  family on this split, not as evidence that another epoch/fusion sweep will
  keep improving.
- **Operating-point trade-off persists:** even at plateau, rank-max fusion's
  1%-tail recall (`6.40%` calibrated TPR) and PR-AUC (`0.115247`) remain below
  the same-run standalone 240-epoch VAE (`10.84%`, `0.127123`). Ranking and
  calibrated tail recall are not unified by these arms.
- Further tuning of fusion rules, thresholds or epoch budgets on this same
  ADFA-LD split would now be same-split exploitation; improvement would require
  a new independent protocol/split or richer host telemetry, not another
  post-hoc sweep.
- Same ADFA-LD split and exact E104-E110 protocol; no attack labels in
  training, state selection, fusion fitting, plateau checks or thresholds.
- E107 remains NEGATIVE (`gate_passed=false`); E111 is a new pre-registered
  experiment with a fixed 240-epoch budget and its own plateau condition, not a
  retroactive relabeling of E107. E104/E106 remain failed, E105/E108/E109/E110
  remain their own prior results, and no host model is promoted to production.
- No shipped `detection/` or `capture/` code changed; no checkpoints are
  written. The script reuses `LSTMVAE`, sequence helpers,
  `BenignSubspaceAnomalyDetector` and earlier protocol helpers unchanged.

## Reproduce

```powershell
.\venv\Scripts\python.exe experiments\E111_host_vae_budget_plateau\exp_e111_host_vae_budget_plateau.py
```

Writes `experiments/E111_host_vae_budget_plateau/exp_e111_host_vae_budget_plateau.json`.
Requires CUDA; committed run wall `497.0 s` on torch `2.11.0+cu128`.
