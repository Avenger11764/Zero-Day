# E109 - Full-vocabulary log1p-density host subspace under the clean protocol

**Verdict:** **PASS (standalone deterministic subspace arm under the E104 clean
gate rule, with a strong operating-point caveat).** Under the exact
E104/E105/E106/E107/E108 clean held-out-family protocol, a deterministic
benign-only subspace detector on the full benign-train syscall-name vocabulary
with a `log1p`-density transform (`n_components=8`) reaches 4-seed mean macro
AUROC **0.854929 ± 0.000000** (the arm is deterministic, so all four seed
repeats are bit-identical). This beats the fresh unigram 50-D subspace baseline
**0.794858** by **+0.060071**, so the same standalone rule as E104 is
satisfied (`gate_passed=true`).

**Scope caveat:** this is a **standalone subspace-representation result only**.
It is a same-split follow-up to E104-E108, not independent validation, and no
host model is promoted to production. Its calibrated TPR at the 99th-percentile
benign validation threshold is only **0.75%**, *below* the unigram baseline's
**1.28%**; the AUROC gain comes from ranking across the full range, not from
better 1%-tail recall. Macro PR-AUC (**0.102038 ± 0.000000**) does improve on
unigram (**0.081137**), but remains below the standalone sequence VAE's
`0.121996` reported in E108. E104/E106/E107 remain NEGATIVE
(`gate_passed=false`); E105/E108 remain their own complementarity PASSes.

- **Title:** E109 - full-vocabulary log1p-density host subspace under the clean
  E104 held-out-family protocol.
- **Date:** 2026-12-18.
- **Script:** `experiments/E109_host_logdensity_subspace/exp_e109_host_logdensity_subspace.py`
- **Raw JSON:** `experiments/E109_host_logdensity_subspace/exp_e109_host_logdensity_subspace.json`
- **Run:** DEEP-PC CPU (NumPy/SVD deterministic; no CUDA or RNG), wall **7.0 s**.

## Question

Can a simple deterministic subspace detector over a richer benign-only
representation - the **full vocabulary** of benign-train syscall names with a
count-to-`log1p`-to-row-normalised density transform - beat the fresh unigram
50-D subspace baseline (`0.794858` macro AUROC) as a standalone host detector
under the exact clean held-out-family gate?

## Protocol (exact E104/E105/E106/E107/E108 contract)

- Train: 833 benign ADFA-LD traces only (no attack traces).
- Benign calibration/evaluation: all 4,372 `val_benign` traces.
- Attacks: all 746 attacks across six families - Adduser (91), Hydra_FTP (162),
  Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell (118).
- **Attack labels are never used** for training, vocabulary/feature fitting,
  detector fitting, selection or thresholds.
- Macro AUROC = unweighted mean over the six per-family AUROCs, each computed
  against all 4,372 benign validation scores with `compute_roc_metrics`.
- Threshold = 99th percentile of the 4,372 benign validation scores; detection
  flag uses `score >= threshold` (Person A's calibrated convention).
- Seeds 0,1,2,3; population standard deviation (`ddof=0`). The arm is
  deterministic, so the zero spread is recorded explicitly rather than treated
  as four independent stochastic replicates.

### Primary arm - full-vocabulary log1p density, `k=8`

- Vocabulary pinned from the 833 benign train traces only (`pin_vocab`):
  `V=150` syscall names plus one UNK bin = 151 columns (`unk_idx_name=50`,
  `counts_bin_unknown=150`).
- Per trace: count tokens in each bin (unseen names go to UNK), transform
  `counts -> log1p(counts)`, then row-normalise by the sum of `log1p` counts:
  `x = log1p(counts) / sum(log1p(counts))`.
- Fit `BenignSubspaceAnomalyDetector(n_components=8, metric='mse')` on the 833
  benign train traces only; score all benign validation and attack traces.
- Threshold = 99th percentile of the 4,372 benign validation scores; flagged
  = `score >= threshold`.
- Fresh unigram 50-D baseline reproduced bit-identically to E104/E105/E108
  (`0.7948576439762051`, `|diff|=0.0`, `matched=true`, tolerance `1e-5`).

## Results

| Arm | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Benign val FPR | Threshold |
|---|---|---|---|---|---|
| Fresh unigram 50-D baseline (identical to E104) | 0.794858 ± 0.000000 | 0.081137 | 1.28% | 1.0064% | 0.014286 |
| **E109 full-vocab log1p-density subspace, k=8 (PRIMARY)** | **0.854929 ± 0.000000** | **0.102038** | **0.75%** | 1.0064% | 0.003506 |

- **Gate PASS (one condition, same standalone rule as E104):**
  `0.8549288012655353 > 0.7948576439762051` (`+0.0600711573`),
  `condition_a_primary_beats_fresh_unigram=true`, `gate_passed=true`.
- Macro TPR@1% FPR is also `0.007517` (same as calibrated TPR here because the
  99th-percentile threshold is the 1%-FPR reference).
- Per-family AUROC beats the fresh unigram baseline on **all six** families:

| Family | n attacks | Unigram AUROC | E109 log1p-density AUROC | Delta | E109 PR-AUC | E109 calibrated TPR | Flagged traces |
|---|---|---|---|---|---|---|---|
| Adduser | 91 | 0.888363 | 0.899779 | +0.011416 | 0.115529 | 2.20% | 2/91 |
| Hydra_FTP | 162 | 0.697203 | 0.816251 | +0.119047 | 0.107543 | 0.62% | 1/162 |
| Hydra_SSH | 176 | 0.646849 | 0.796098 | +0.149249 | 0.102777 | 0.00% | 0/176 |
| Java_Meterpreter | 124 | 0.864148 | 0.878007 | +0.013858 | 0.114667 | 0.00% | 0/124 |
| Meterpreter | 75 | 0.843846 | 0.862232 | +0.018386 | 0.067336 | 0.00% | 0/75 |
| Web_Shell | 118 | 0.828737 | 0.877206 | +0.048468 | 0.104376 | 1.69% | 2/118 |

The mean gain is concentrated in the Hydra families where unigram is weak, but
the ranking gain is positive on every family. At the fixed 99th-percentile
threshold, however, only 5 of 746 attack traces are flagged across all
families, versus the unigram baseline's calibrated TPR of 1.28%; this is an
honest ranking-vs-tail limitation, not a recall win.

## Exploratory provenance and ceiling diagnostics (non-deciding)

- **Origin disclosure:** the feature family (`full-vocabulary log1p density`)
  was identified in exploratory same-split diagnostics after E108, not chosen
  blind. The primary transform, `k=8`, and gate rule were fixed before this
  formal deterministic run, but this remains a **same-split follow-up**, not an
  independent held-out validation split.
- `k=8` matches the E104/E105/E108 unigram subspace rank convention; it was not
  selected as the sweep maximum.
- **Dimension sensitivity (exploratory, non-deciding):**

| `n_components` | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Benign FPR |
|---|---|---|---|---|
| 4 | 0.851821 | 0.098133 | 0.51% | 1.3266% |
| 6 | 0.850080 | 0.100013 | 0.65% | 1.0064% |
| **8 (PRIMARY)** | **0.854929** | **0.102038** | **0.75%** | 1.0064% |
| 10 | 0.856282 | 0.112875 | 0.75% | 1.0064% |
| 12 | 0.859720 | 0.111743 | 4.12% | 1.0064% |
| 14 | 0.853529 | 0.111443 | 0.75% | 1.0064% |
| 16 | 0.841587 | 0.111912 | 0.47% | 1.0064% |

  The AUROC plateau is roughly `0.84-0.86` across `k=4..16`; `k=10/12` score
  slightly higher in this exploratory sweep, and `k=12` has much higher
  calibrated TPR (`4.12%`), but switching to `k=12` after seeing the result
  would be post-hoc selection, so the pre-registered `k=8` result remains the
  verdict.
- **Representation controls (exploratory, non-deciding):**

| Control (`k=8`) | Macro AUROC | Macro PR-AUC | Macro calibrated TPR |
|---|---|---|---|
| Top-50-frequency vocab instead of full vocab | 0.860792 | 0.102585 | 0.42% |
| `sqrt` density instead of `log1p` | 0.847730 | 0.096036 | 1.88% |
| `log1p` raw without row normalisation | 0.710389 | 0.062825 | 2.16% |

  The top-50-frequency-vocab control scores higher on AUROC in this exploratory
  run, but was not the pre-registered primary family; row normalisation is
  important, and alternate transforms buy some calibrated TPR while losing
  ranking. None of these exploratory rows changes the verdict.

## Limitations and scope

- Same ADFA-LD split and clean held-out-family protocol as E104-E108; it is not
  independent validation on unseen data.
- Macro AUROC improves strongly, but calibrated TPR at 1% benign FPR is weak
  (`0.75%`) and below the simple unigram baseline (`1.28%`). Do not quote this
  as an operational-recall improvement.
- Macro PR-AUC improves on unigram but is still below the standalone LSTM-VAE
  reference from E108 (`0.121996`) and far from production-grade.
- E104's standalone-neural gate remains failed; E105 and E108 remain
  complementarity-only passes; E106 and E107 remain NEGATIVE. E109 does not
  modify or retroactively reinterpret any earlier experiment, and no host model
  is promoted to production.
- No `detection/` or `capture/` production code changed; no checkpoints are
  written. The experiment reuses `BenignSubspaceAnomalyDetector` and the
  existing E104 protocol helpers unchanged.

## Reproduce

```powershell
.\venv\Scripts\python.exe experiments\E109_host_logdensity_subspace\exp_e109_host_logdensity_subspace.py
```

Writes `experiments/E109_host_logdensity_subspace/exp_e109_host_logdensity_subspace.json`.
The run is deterministic CPU/NumPy/SVD and completes in about 7 seconds.
