# E112 - Benign-training-size learning curve and data-saturation diagnostic

**Verdict:** **PARTIAL (pre-registered data-size diagnostic only; mixed arm
evidence; no production promotion).** Under the exact E104-E111 clean
held-out-family protocol, a pre-registered nested learning curve over benign
training subsets `n = 104, 208, 417, 625, 833` (12.5%, 25%, 50%, 75%, 100% of
the 833 benign train traces; vocabulary pinned once from the full benign train
set) tests whether doubling benign train data from `n=417` to `n=833` yields a
material macro-AUROC gain (`>= 0.01`) in any of the three primary current arms.
The deterministic E109 logp-density subspace gains **`+0.005470`** and the
same-run fixed-240-epoch LSTM-VAE gains **`+0.006008 +/- 0.008184`**, both below
the pre-registered material threshold. The benign-ECDF rank-max fusion gains
**`+0.010016 +/- 0.001703`**, just **0.000016** above the `0.01` threshold, so
one of three arms mechanically trips the material-gain rule.

Because the pre-registered rule maps exactly one material-gain arm to
**PARTIAL**, the verdict is **not** a clean all-arm data-saturation `PASS` and
**not** an all-arm data-limited `NEGATIVE`. The fusion trip is driven by a local
dip at `n=417` and is non-monotonic: fusion at `n=625` (`0.864817`) is already
higher than at `n=833` (`0.863819`; last-step delta **`-0.000998 +/- 0.003628`**).
Subspace multi-draw sensitivity likewise puts the mean `417 -> 833` gain at
only **`+0.002306 +/- 0.002994`** (`6/8` draws positive). The overall curve rises
mostly between `104 -> 208`, then flattens/noise-dominates; adding benign
traces of the same kind is **not supported as the main lever**, and nothing
here overturns E111's same-split ranking plateau or promotes a model.

- **Title:** E112 - benign-training-size learning curve for the clean-protocol
  log1p-density subspace, fixed-240-epoch LSTM-VAE and rank-max fusion.
- **Date:** 2026-12-18.
- **Script:** `experiments/E112_host_train_scale_curve/exp_e112_host_train_scale_curve.py`
- **Raw JSON:** `experiments/E112_host_train_scale_curve/exp_e112_host_train_scale_curve.json`
- **Run:** DEEP-PC, CUDA torch `2.11.0+cu128`, wall **1196.8 s** (5 sizes x
  4 seeds x fixed 240 epochs, no early stopping).

## Question

On the same clean ADFA-LD split, is the 833-trace benign training set a material
training-data bottleneck for the current host ranking arms (E109 logp-density
subspace, E111-recipe standalone LSTM-VAE, and their benign-calibrated rank-max
fusion), or has performance already saturated before/at 833 traces? E111 ruled
out a longer epoch budget as the explanation for its local plateau; E112 tests
training-example quantity instead.

## Protocol (exact E104-E111 clean contract)

- Train pool: 833 benign ADFA-LD traces only (no attack traces).
- Benign validation/calibration/evaluation: all 4,372 `val_benign` traces.
  First 2,186 benign val traces are used for benign-only VAE best-state CE
  selection; all 4,372 are used for benign-ECDF fusion calibration, thresholds
  and final evaluation.
- Attacks: all 746 attacks across six families - Adduser (91), Hydra_FTP (162),
  Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell (118);
  evaluation only. **No attack labels are used** for training, subset
  selection, state selection, fusion fitting or thresholds.
- Subsets: nested prefixes of one deterministic permutation
  `np.random.default_rng(0).permutation(833)` at sizes
  `104, 208, 417, 625, 833` (`12.5%, 25%, 50%, 75%, 100%`). The same nested
  subset is used for all arms and all seeds, so size steps are paired.
- Vocabulary: `pin_vocab` on all 833 benign train traces once (`V=150` syscall
  names + 1 UNK bin = 151 columns) and **held fixed for every subset size**,
  isolating training-example count from feature/input dimension. Benign-only;
  no attack labels.
- Per-family macro AUROC = unweighted mean over six families, each AUROC
  computed against all 4,372 benign val scores; threshold = 99th percentile of
  the relevant benign val scores; flag uses `>=`; seeds 0-3; population std
  (`ddof=0`). Deterministic subspace repeat spread is zero because the arm is
  deterministic, not four stochastic draws.
- Reference checks: fresh unigram `0.7948576439762051` matched E104 exactly
  (`|diff|=0`); full-size subspace `0.8549288012655353` matched E109 exactly
  (`|diff|=0`).

### Arm A - E109 full-vocabulary logp-density subspace

Benign-train pinned full vocabulary (`V=150` + UNK = 151 columns), per-trace
counts -> `log1p` -> row-sum normalisation,
`BenignSubspaceAnomalyDetector(n_components=8, metric='mse')` fitted on the
`n` benign train subset traces only. Deterministic.

### Arm B - same-run standalone fixed-240-epoch LSTM-VAE

Same E107/E108/E110/E111 recipe: syscall-name tokens with the pinned benign
vocab (`max_len=200`, batch 32, Adam `lr=1e-3`, fixed beta ramp
`beta = 0.5 * min(1.0, (ep + 1) / 15.0)` for every epoch), deterministic
reconstruction CE on the first 2,186 benign val traces for best-state selection
(strict `<`; tie keeps earlier epoch), deterministic mu evaluation, seeds 0-3.
Budget is **fixed `MAX_EPOCHS=240` with no early stopping for every subset
size**; every seed ran 240/240. E111 verified a benign-val CE plateau at 240
epochs for the full-size reference; E112 holds that budget constant across
sizes and claims no new convergence tier.

### Arm C - PRIMARY benign-ECDF rank-max fusion

Per-arm benign-empirical-CDF midranks fitted on all 4,372 benign val scores
only; fusion = `max(u_log, u_vae)` of the same-size subspace and same-size,
same-seed VAE; threshold = 99th percentile of fused benign val scores; flag
uses `>=`. Same rule as E111; no fusion-rule or threshold sweep. Secondary
fusion rules were not evaluated in E112.

## Pre-registered verdict rule (fixed before the run)

- **H_sat / material threshold:** doubling benign train data from `n=417` to
  `n=833` is material for an arm if its `417 -> 833` macro-AUROC delta is
  `>= 0.01` (1.0 point), fixed a priori as the smallest sweep-level effect worth
  calling data-limited (about 8x E111's fusion seed spread).
- **PASS:** all three arms have delta `< 0.01` (all tested arms data-saturated).
- **PARTIAL:** 1-2 arms have delta `>= 0.01` (mixed / arm-specific residual).
- **NEGATIVE:** all three arms have delta `>= 0.01` (saturation rejected across
  all arms; materially data-limited).
- Secondary diagnostics (all doubling steps, last step `625 -> 833`, log2-size
  slopes, PR-AUC/calibrated-TPR curves, and the 8-draw subspace sensitivity)
  never decide the verdict.

## Results

### Curve by benign training size

| n (% of 833) | E109 subspace macro AUROC / PR / cal-TPR | Standalone 240-ep VAE macro AUROC | VAE PR / cal-TPR | PRIMARY rank-max fusion macro AUROC | Fusion PR / cal-TPR |
|---|---|---|---|---|---|
| 104 (12.5%) | 0.841087 / 0.097420 / 4.22% | 0.788288 +/- 0.010658 | 0.093137 / 5.72% | 0.844227 +/- 0.002490 | 0.093097 / 1.32% |
| 208 (25.0%) | 0.849640 / 0.100618 / 0.47% | 0.815543 +/- 0.008718 | 0.123131 / 5.37% | 0.854802 +/- 0.002517 | 0.116827 / 4.36% |
| 417 (50.1%) | 0.849459 / 0.100833 / 3.34% | 0.815521 +/- 0.005833 | 0.123247 / 6.72% | 0.853803 +/- 0.001302 | 0.112240 / 4.51% |
| 625 (75.0%) | 0.852528 / 0.101223 / 1.12% | 0.820555 +/- 0.001705 | 0.132300 / 13.44% | 0.864817 +/- 0.002895 | 0.119475 / 6.56% |
| 833 (100.0%) | 0.854929 / 0.102038 / 0.75% | 0.821528 +/- 0.003213 | 0.136341 / 13.18% | 0.863819 +/- 0.001157 | 0.121277 / 7.62% |

(PR = macro PR-AUC; cal-TPR = macro calibrated TPR. Subspace is deterministic;
VAE/fusion values are 4-seed means +/- population std.)

### Primary contrast: `n=417 -> n=833` (2x benign train)

| Arm | Delta macro AUROC | Material gain (`>= 0.01`)? |
|---|---|---|
| E109 logp-density subspace | **+0.005470** | false |
| Standalone fixed-240-ep VAE | **+0.006008 +/- 0.008184** (per-seed `+0.011182 / +0.003600 / -0.006135 / +0.015383`) | false |
| PRIMARY rank-max fusion | **+0.010016 +/- 0.001703** (per-seed `+0.007386 / +0.010411 / +0.010124 / +0.012142`) | **true (by +0.000016)** |

**Pre-registered verdict:** one material-gain arm -> **PARTIAL**
(`gate_passed=false`; data-saturation hypothesis not confirmed for all arms,
and not rejected for all arms either). The fusion threshold crossing is
numerically marginal: `0.010016` vs `0.010000`.

### All doubling steps and last-step check

| Contrast | Subspace delta | Standalone VAE delta | PRIMARY fusion delta | Fusion material? |
|---|---|---|---|---|
| 104 -> 208 | +0.008553 | +0.027255 +/- 0.016362 | +0.010575 +/- 0.002116 | true |
| 208 -> 417 | -0.000181 | -0.000022 +/- 0.013715 | -0.000998 +/- 0.002123 | false |
| 417 -> 833 (2x) | +0.005470 | +0.006008 +/- 0.008184 | +0.010016 +/- 0.001703 | true (marginal) |
| 625 -> 833 (1.33x) | +0.002400 | +0.000973 +/- 0.004869 | **-0.000998 +/- 0.003628** | false |

- **Non-monotonic fusion curve:** the `417 -> 833` fusion gain is created by a
  dip at `n=417` (`0.853803`, below `n=208`'s `0.854802`); at `n=625` the fusion
  is already `0.864817`, and `625 -> 833` moves `-0.000998` (2/4 seeds negative).
- **Log2-size slope over all five points:** subspace `+0.004023` macro AUROC per
  doubling (`R2=0.880`), VAE `+0.009890` (`R2=0.775`), fusion `+0.006411`
  (`R2=0.864`); these descriptive fits mix the early jump and later plateau and
  do not decide the verdict.
- **Subspace multi-draw sensitivity (secondary, non-deciding):** across 8
  independent permutation draws per size, mean macro AUROC was `0.848880`
  (`n=104`), `0.852762` (`n=208`), `0.852620` (`n=417`), `0.853705` (`n=625`),
  `0.854926` (`n=833`); mean `417 -> 833` delta **`+0.002306 +/- 0.002994`**
  (per-draw `+0.005470 / +0.003780 / +0.007031 / +0.000646 / +0.001028 /
  -0.001987 / +0.003702 / -0.001220`). VAE/fusion used one pre-registered
  subset draw only because full training across draws is infeasible; their
  subset-sampling variance is not estimated here (seed spread is reported).

### Standalone 240-epoch VAE best-state diagnostics (all seeds 240/240)

| n | Best benign-val CE epochs (seeds 0-3) | Per-seed macro AUROC |
|---|---|---|
| 104 | 207 / 233 / 198 / 214 | 0.782899 / 0.806032 / 0.786243 / 0.777978 |
| 208 | 177 / 171 / 191 / 206 | 0.826639 / 0.811535 / 0.803641 / 0.820356 |
| 417 | 145 / 221 / 180 / 138 | 0.813963 / 0.814306 / 0.824918 / 0.808896 |
| 625 | 126 / 102 / 185 / 110 | 0.819375 / 0.822491 / 0.821939 / 0.818416 |
| 833 | 200 / 153 / 93 / 206 | 0.825145 / 0.817906 / 0.818783 / 0.824278 |

Full per-family AUROC, thresholds, benign FPR and CE checks are in the raw JSON.
At full size, the subspace full-size point and fresh unigram reproduce E104/E109
exactly; CUDA VAE full-size mean is `0.821528` vs E111's committed `0.819509`
(`+0.002020`, run-to-run CUDA non-determinism), and full-size fusion `0.863819`
vs E111's `0.864535` (`-0.000716`, inside seed spread). This leaves E111's
same-split plateau reading intact.

## Honest interpretation and scope

- **Literal pre-registered result is PARTIAL.** Two of three primary arms
  (subspace and standalone VAE) are below the material threshold from 417 to
  833; fusion crosses the threshold by only `0.000016`, driven by a local dip
  at 417 and reversing on the last step (`625 -> 833 = -0.000998`). It is not a
  clean all-arm saturation `PASS`, and it is plainly not an all-arm
  data-limited `NEGATIVE`.
- **Practical reading:** the curve improves mainly from `n=104` to `n=208`, then
  fluctuates/flattens for VAE/fusion and shows only a slow small subspace drift
  (`+0.0023` mean in multi-draw sensitivity). There is no monotone evidence
  that going from 417 to 833 benign traces unlocked a new performance tier or
  that the 833-trace pool is the primary bottleneck. More benign data of the
  same ADFA-LD syscall-name kind is not supported as the main fix; richer
  telemetry / a new independent protocol remain the main lever. Tail recall
  stays weak throughout (full-size fusion calibrated TPR `7.62%`/PR-AUC
  `0.121277`; subspace `0.75%`/`0.102038`; standalone VAE `13.18%`/`0.136341`).
- **No promotion; E104-E111 untouched.** E112 is a same-split diagnostic only,
  not independent validation and not a standalone-neural pass. E104/E106/E107
  remain their own failed gates, E111 remains fusion/plateau PASS, and no host
  model is promoted or production code/checkpoint changed.
- **Design caveats:** one primary subset draw for VAE/fusion (4 training seeds
  only; no subset-sampling variance for those arms); vocabulary was pinned from
  the full 833 benign train traces at every size by design, so rare tokens are
  unseen at smaller sizes and small-size arms are somewhat conservative; the
  fixed-240 budget was held constant rather than re-tuned per size, avoiding
  budget confounding but not proving per-size CE convergence; the `0.01`
  threshold is a pre-registered materiality choice, not a significance test;
  CUDA training is not bit-reproducible run-to-run.

## Reproduce

```powershell
.\venv\Scripts\python.exe experiments\E112_host_train_scale_curve\exp_e112_host_train_scale_curve.py
```

Writes `experiments/E112_host_train_scale_curve/exp_e112_host_train_scale_curve.json`.
Requires CUDA; committed run wall `1196.8 s` on torch `2.11.0+cu128`.
