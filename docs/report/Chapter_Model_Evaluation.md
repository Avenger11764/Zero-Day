# Chapter — Model Evaluation: Baselines, Ablations and Drift Scope

**Week 12 handoff for Person B (Deep): "Model chapter: baselines, ablation, drift scope, viva answers."**

Status: final draft for report integration · Date: 2026-12-17 · Device: DEEP-PC, NVIDIA RTX 3090, CUDA, Python 3.13.14, torch `2.11.0+cu128`, scikit-learn `1.9.0`.

> **One-sentence verdict.** The network (graph) pillar is the positive headline (production recipe mean ROC-AUC `0.9996 ± 0.0001` across 7 held-out families); the host (ADFA-LD) pillar was rebuilt from scratch, every earlier single-seed host claim was audited, and on the clean Week-8 held-out-family gate **neither standalone neural host arm beats the simple unigram baseline** (`0.7949` versus LSTM AE `0.7918 ± 0.0097` and 128-D SAE `0.7122 ± 0.0085`). A separate benign-only fusion of the unigram and LSTM arms (E105) reaches `0.8335 ± 0.0039` macro AUROC — evidence of complementarity — but it does **not** retroactively pass the standalone gate, and its calibrated TPR (`4.61%`) is below the standalone LSTM (`7.47%`). The clean-gate LSTM-VAE follow-up (E106) also fails at its budget-matched 20-epoch primary (`0.7873 ± 0.0083`); its 30-epoch sensitivity arm (`0.8049`) is pre-registered non-deciding and pins to the grid edge. The 120-epoch early-stop follow-up (E107) reaches `0.8198 ± 0.0049` macro AUROC above the unigram baseline, but only 2/4 seeds early-stop before the ceiling, so its pre-registered converged-budget condition fails and it is a truncated NEGATIVE, not a pass. A separate pre-registered benign-ECDF **rank-max** fusion of the fresh unigram arm and a fixed-120-epoch E107-recipe LSTM-VAE (E108) then reaches `0.859943 ± 0.001724` macro AUROC, beating fresh unigram `0.794858`, the same-run standalone VAE `0.819245 ± 0.006719`, and E105's rank-average fusion `0.833466`, so all three gate conditions pass — **complementarity only**. Its calibrated TPR (`6.03% ± 1.99%`) and macro PR-AUC (`0.106996 ± 0.003322`) still trail the standalone VAE (`10.67%`, `0.121996`), so this is a ranking/complementarity PASS, not a standalone-neural clean-gate pass and not a production promotion. The failed standalone gate remains a **measured negative**, not a footnote to be hidden.

---

## 1. Scope, protocols and metric conventions

### 1.1 Why this chapter distinguishes two host protocols

The single most important methodological fact in the host pillar is that **two different protocols were run, and their numbers must never be quoted in the same sentence as if they measured the same thing**:

| Protocol | Used by | Train | Benign validation / test | Attacks | Epoch selection | Threshold |
|---|---|---|---|---|---|---|
| **Split protocol** | E96–E103 (including E98, E101) | 833 benign | 2,186 benign val + 2,186 benign test | 372 val + 374 test, stratified by family | Best validation AUROC (uses attack validation labels) | 99th percentile benign val scores, strict `>` |
| **Held-out-family gate** (Person A protocol) | E104, E105, E106, E107, E108 | 833 benign | all 4,372 `val_benign` for calibration and benign evaluation | all 746 attacks across 6 families | **Benign-only** reconstruction error (no attack labels) | 99th percentile benign val scores; calibration uses `>=` as in Person A's protocol |

- On the split protocol, half the attacks participate in epoch selection and are from the same six families as the test attacks. Its test AUROC therefore answers *"how well can this model separate these six families after hyperparameter selection on half the attacks?"* — it is useful for comparing architectures quickly, **not** a clean zero-day/held-out-family estimate.
- E104 is the clean gate: benign-only training, benign-only epoch selection, benign-only threshold, then all attacks scored once. Its macro AUROC falls from E98's `0.8116 ± 0.0078` (split) to `0.7918 ± 0.0097` (clean held-out). That `~0.020` drop is model-selection leakage, not an experimental contradiction. E105 uses the same clean protocol for a **two-arm fusion** (unigram + LSTM); it does not change E104's standalone-neural gate. E104 remains `gate_passed=false`, and E105 is a complementarity result, not a standalone neural pass. E106 later applies the same clean protocol to the **LSTM-VAE** candidate: its 20-epoch primary arm scores `0.7873 ± 0.0083` (fails), while the 30-epoch sensitivity arm scores `0.8049` but is pre-registered non-deciding and grid-edge truncated (`29/30` in 4/4 seeds); E106 changes neither E104 nor E105. E107 later applies the same clean protocol to an epoch-resolution LSTM-VAE test: a 120-epoch ceiling with benign-only early stopping reaches `0.8198 ± 0.0049` macro AUROC (> unigram `0.794858`) but only 2/4 seeds early-stop before the ceiling, so `converged_budget=false`, `grid_edge_truncated=true`, and `gate_passed=false`; E107 also leaves E104/E105/E106 untouched and promotes no model. E108 then applies the same clean protocol to a pre-registered benign-ECDF rank-max fusion of the fresh unigram arm and a fixed-120-epoch E107-recipe LSTM-VAE (no early stopping; all seeds 120/120): it passes its three-way complementarity gate at `0.859943 ± 0.001724` macro AUROC, beating unigram, same-run standalone VAE (`0.819245`) and E105 (`0.833466`), while calibrated TPR and PR-AUC remain below the standalone VAE; E104–E107 and the no-promotion rule remain unchanged.
- Every mean in E96–E108 is over 4 seeds (`0, 1, 2, 3`), with **population standard deviation (`ddof=0`)**, consistent with Pillar 1 conventions. Raw JSON is committed beside each script.

### 1.2 Network (graph) evaluation protocol (context for the baselines)

The network pillar uses CICIDS2017 flows drawn as directed host graphs per 60 s and 300 s window, trained on benign Monday only and evaluated with **HELD-OUT**: train on benign Monday, test each of seven attack families in turn, four GPU-deterministic seeds. Baselines were re-run under identical conditions (`experiments/E33_baselines/`, `baselines_4seed.json`). Its results and caveats belong to the network chapter; they are summarised here only so the model chapter covers **both** pillars and does not let the host negative erase the network positive.

### 1.3 Metric conventions

- **Macro AUROC** in E104 is the unweighted mean of the six per-family AUROCs; each family's AUROC compares that family's attack traces against all 4,372 benign validation traces.
- **Calibrated TPR** at the 99th-percentile benign threshold is reported alongside AUROC because AUROC is threshold-free and easy to read optimistically when operating recall is low. On ADFA-LD the threshold gap between ranking quality and usable recall is large (e.g., E96 SAE test AUROC `0.7448` but calibrated recall `0.27%`; E104 LSTM AE macro AUROC `0.7918` with macro calibrated TPR `7.97%`).
- **Threshold source** on all rebuilt host experiments is exactly `99th percentile of benign validation scores`. Thresholds are computed **after restoring the best checkpoint state**, never before early stopping or from the last epoch.
- **Seed bands** are reported even when deterministic scikit-learn baselines have zero band across seeds; the zero std is recorded transparently rather than inflating the number of independent runs.

---

## 2. Baselines

### 2.1 Network (graph) baselines — positive pillar context

| Method (identical protocol, `experiments/E33_baselines/`) | Mean ROC-AUC | Compared with shipped recipe |
|---|---|---|
| PCA reconstruction baseline | 0.9417 | below by ~5.8 points |
| IsolationForest baseline | 0.9357 | below by ~6.4 points |
| MLP autoencoder baseline | 0.9517 | below by ~4.8 points |
| **Production recipe**: GNN-logscale 60 s + 300 s + revived 87-dim ctx M5a, rank noisy-or (v1) | **0.9996 ± 0.0001** | — |
| Feature-set v2 (19 dims) | 0.9997 ± 0.0001 | v2 default flip pending sign-off |

Supporting network facts (source: `docs/report/ZeroDay_FYP_Report.tex` §4–5, `harness/results/m5b_evasion.json`):
- External replication: IDS2018 attacker top-11 of 32,935 in 3/4 seeds; CTU-13 Virut ranked #1 in 4/4 seeds, Rbot #1 in 3/4.
- M5b graph evasion harness threshold `0.000844` (99th percentile of 34,438 benign host-window scores): `slow_scan` first evades at **5 windows** (40 hosts/min; 20× is the tested upper setting), `distributed_scan` first evades at **4 machines** (16 is the tested upper setting); `cover_traffic` and `port_narrowing` never evade at the settings tried. M5a stays at its false-positive floor because evasion flows are real benign flows with only addressing/timing rewritten.
- Closed network negatives: temporal/LSTM arm neutral, leave-one-day-out (LODO) fails, `k=5` early graph result superseded by `k=30` on the clean target, small-window and latent-width sweeps gave no gain.

### 2.2 Host baselines — split protocol (E96–E103)

Same split for all rows: 833 benign train; 2,186 benign val + 372 attacks; 2,186 benign test + 374 attacks. Mean ± population std over 4 seeds.

| Method | Experiment | Val AUROC | Test AUROC | Test attack recall at ~1% FPR | Mock kill-chain transfer |
|---|---|---|---|---|---|
| 128-D SAE, bottleneck 4 (canonical) | E96 | 0.7262 ± 0.0061 | 0.7448 ± 0.0062 | 0.27% (1/374) | 0/4 flagged (mean score 0.1929 < thr 0.2423) |
| 128-D SAE, bottleneck 8 | E96 | 0.7318 ± 0.0037 | 0.7490 ± 0.0020 | 0.27% (1/374) | — |
| IsolationForest, raw features | E97 | 0.3771 ± 0.0450 | 0.3720 ± 0.0500 | 0.33% ± 0.44% | — |
| IsolationForest, logged-minmax | E97 | 0.3586 ± 0.0642 | 0.3518 ± 0.0575 | 0.27% ± 0.33% | — |
| OneClassSVM, raw, ν=0.10 (best test) | E97 | 0.5961 ± 0.0000 | 0.6039 ± 0.0000 | 0.00% | — |
| OneClassSVM, raw, ν=0.05 | E97 | 0.5893 ± 0.0000 | 0.5936 ± 0.0000 | 0.80% (3/374) | — |
| OneClassSVM, logged-minmax, ν=0.10 (best scaled) | E97 | 0.5398 ± 0.0000 | 0.5467 ± 0.0000 | 0.00% | — |
| LSTM sequence AE (20 epochs) | E98 | 0.7997 ± 0.0077 | 0.8116 ± 0.0078 | 5.88% ± 4.60% (up to 10.96% in seed 1) | **4/4 flagged** (6.5269 vs thr 4.5510) |
| LSTM-VAE (30 epochs, deterministic μ eval) | E101 | 0.8089 ± 0.0084 | 0.8258 ± 0.0079 | 10.29% ± 1.83% | **4/4 flagged** (6.7026 vs thr 3.6287) |
| 153-D count-vector AE (different path, reference) | E23 | — | 0.7768 ± 0.0050* | — | no 128-D harness |

\* E23 reproduces the 153-D count-vector Host AE (reported AUC `0.7768 ± 0.0050`, F1 `0.4646 ± 0.0096`) against HMM-16 (`0.7217`), using a validation argmax-F1 threshold and a 10–40 epoch grid. It is a different feature path, reports a single AUC column rather than the E96 val/test split, and has no 128-D evasion harness. Treat E23 as a separate host reference, not a row directly comparable to E96.

Key baseline conclusions:

1. **The 128-D SAE is the best of the three unsupervised 128-D detectors** on the split protocol (`0.7448` vs OneClassSVM `0.6039` vs IsolationForest `0.3720`), but all are weak in absolute terms.
2. **IsolationForest is below chance (`0.3720`).** Its anomaly direction ranks attacks as more normal than benign on this feature block. The sign is reported as measured; flipping it post hoc would not be a validated model and the calibrated threshold would still be oriented the wrong way. `contamination` changes `predict`, not `score_samples`, so the three contamination settings produce identical rankings — the zero spread across those settings is expected, not a bug.
3. **OneClassSVM is a distant second** (test max `0.6039` at raw ν=0.10, calibrated recall 0%). Logged min-max scaling lowers SVM AUROC. The branch's old `~0.52`/`~0.57` baseline numbers were from a leaky split (validation built from all 4,372 benign traces while test reused half of them) and are superseded by E97.
4. **The branch's old LSTM claim was wrong in both directions**: its reported split AUROC (`0.807`/`0.811`) came from unseeded single-seed runs with a global attack permutation and last-epoch threshold bug; its "mock not detected (`1.92 < 3.82`)" came from numeric-vocab/name-vocab mapping and a `V+1` checkpoint-shape bug. Corrected E98 numbers are in the table.

### 2.3 Host baselines — clean held-out-family gate (E104)

Protocol: train 833 benign; all 4,372 `val_benign` for benign threshold/eval; all 746 attacks across six families (Adduser 91, Hydra_FTP 162, Hydra_SSH 176, Java_Meterpreter 124, Meterpreter 75, Web_Shell 118); benign-only epoch selection; threshold = 99th percentile of benign val scores; detected = `score >= threshold`.

| Arm / baseline | Type | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Benign val FPR | Passes gate (> 0.794858)? |
|---|---|---|---|---|---|---|
| **Unigram 50-D subspace** (Person A baseline) | count/frequency subspace | **0.794858** | — | — | — | reference |
| Rich 128-D SVD subspace (Person A baseline) | SVD subspace | 0.712815 | — | 1.43% (rank @1% FPR) | — | reference |
| Option A: 128-D `HostAutoencoder` (bottleneck 4) | 128-D block AE | 0.712220 ± 0.008536 | 0.0520 ± 0.0017 | 0.23% ± 0.09% | 1.012% ± 0.010% | **NO** |
| Option B: LSTM sequence AE | ordered syscall tokens | 0.791779 ± 0.009721 | 0.1046 ± 0.0140 | 7.97% ± 3.71% | 1.006% ± 0.000% | **NO** |

Per-seed macro AUROC (E104):

| Seed | Option A: 128-D SAE | Option B: LSTM AE |
|---|---|---|
| 0 | 0.7010 | 0.7957 |
| 1 | 0.7107 | 0.8059 |
| 2 | 0.7250 | 0.7821 |
| 3 | 0.7123 | 0.7835 |

Per-family mean AUROC (4 seeds), E104:

| Family | n | Unigram baseline | Rich 128-D SVD | Option A SAE | Option B LSTM AE |
|---|---|---|---|---|---|
| Adduser | 91 | 0.8884 | 0.8259 | 0.8074 ± 0.0078 | 0.7749 ± 0.0113 |
| Hydra_FTP | 162 | 0.6972 | 0.6395 | 0.6052 ± 0.0123 | 0.8453 ± 0.0090 |
| Hydra_SSH | 176 | 0.6468 | 0.5598 | 0.5245 ± 0.0120 | 0.8387 ± 0.0077 |
| Java_Meterpreter | 124 | 0.8641 | 0.7284 | 0.8194 ± 0.0038 | 0.7427 ± 0.0158 |
| Meterpreter | 75 | 0.8438 | 0.7230 | 0.7456 ± 0.0116 | 0.7276 ± 0.0098 |
| Web_Shell | 118 | 0.8287 | 0.8003 | 0.7713 ± 0.0082 | 0.8215 ± 0.0096 |

Interpretation of the clean gate:

- **Gate result: FAILED (`gate_passed=false`).** Option B is the better neural arm but its 4-seed mean (`0.791779`) is `0.00308` below the unigram baseline (`0.794858`). Its 4-seed band (`± 0.009721`) straddles the baseline; seeds 0 and 1 are slightly above the baseline and seeds 2 and 3 below. A band spanning the baseline with a mean below it is **not** a pass, and reporting a favourable seed would be cherry-picking.
- Option A is clearly not competitive (`0.7122`, `-0.0826` below unigram): it is weakest on Hydra_SSH (`0.5245`, near chance) and Hydra_FTP (`0.6052`). The rich 128-D SVD baseline (`0.7128`) sits at essentially the same level as the SAE `0.7122`; the frozen 128-D block carries much less held-out discrimination than a plain unigram count subspace.
- Option B has a real operational signal at the calibrated threshold (`7.97%` macro TPR vs `0.23%` for the SAE and `1.43%` rank TPR for rich 128-D SVD) and beats the unigram baseline on the two Hydra families (`0.8453` vs `0.6972`; `0.8387` vs `0.6468`), but loses on Adduser, Java_Meterpreter, Meterpreter and Web_Shell. The mean-ranking verdict remains a fail.
- **Fresh rerun note:** running Person A's `run_held_out_protocol` fresh in the current environment gives unigram `0.794857643976` and rich 128-D SVD `0.712815164`; the committed `detection/held_out_host_results.json` records `0.794862760` / `0.712815889`, a difference of `~5e-6` attributable to floating-point/BLAS platform precision. The conclusion is unchanged and the committed Person A artifact was left untouched.

### 2.4 Complementarity follow-up: unigram + LSTM fusion (E105)

E104 showed the two benign-only neural arms fail the standalone gate. E105 asks a separate, pre-registered question under the **identical** clean held-out-family protocol: are the unigram 50-D subspace arm and the LSTM sequence AE complementary? No attack labels are used for epoch selection, fusion fitting or thresholds. The primary rule is a fixed equal-weight average of each arm's benign-empirical-CDF midrank (each ECDF fitted on all 4,372 benign validation scores only; threshold = 99th percentile of fused benign val scores, `>=`). A Fisher combination is reported as secondary exploratory and cannot decide the verdict. A benign-only trace-length control is diagnostic only.

| Arm | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Benign val FPR |
|---|---|---|---|---|
| Unigram 50-D subspace (fresh; bit-identical to E104) | 0.794858 | 0.081137 | 1.28% | 1.0064% |
| LSTM standalone (E104 Option B recipe retrained) | 0.795357 ± 0.007068 | 0.104574 ± 0.009839 | 7.47% ± 2.60% | 1.0064% |
| **Rank-average fusion (PRIMARY)** | **0.833466 ± 0.003891** | 0.102188 ± 0.003708 | 4.61% ± 0.11% | 1.0178% ± 0.0198% |
| Fisher fusion (SECONDARY, exploratory) | 0.843523 ± 0.003509 | 0.099538 ± 0.005323 | 4.67% ± 0.25% | 1.0064% |

- **Complementarity PASS:** primary fusion macro AUROC `0.833466` > unigram `0.794858`; per-seed `0.837445/0.836596/0.832110/0.827713`, all above baseline; delta `+0.038608 ± 0.003891`, 95% t-CI `[+0.032417, +0.044800]` (n=4). Fresh unigram matches E104 exactly; standalone LSTM matches E104's `0.791779` within `0.003578` (pre-registered tolerance `0.01`).
- **Not a standalone-neural gate pass:** E104's `gate_passed=false` stands. E105 tests a two-arm system, not a standalone neural model, and no host model is promoted on this result.
- **Ranking vs operating point:** fusion macro AUROC/PR-AUC beat the unigram baseline, but fusion calibrated TPR (`4.61%`) is below standalone LSTM (`7.47%`) and PR-AUC (`0.1022`) is slightly below LSTM (`0.1046`). Rank averaging dilutes single-arm detections at the 1% benign tail; this is the main caveat for any operational use.
- **Per-family:** fusion beats unigram on Hydra_FTP (`0.8181` vs `0.6972`), Hydra_SSH (`0.7875` vs `0.6468`) and Web_Shell (`0.8584` vs `0.8287`), while remaining below unigram on Adduser (`0.8650` vs `0.8884`), Java_Meterpreter (`0.8431` vs `0.8641`) and Meterpreter (`0.8287` vs `0.8438`). The macro gain comes from large Hydra improvements; it is not a uniform per-family win.
- **Not length:** benign-only trace-length control macro AUROC `0.568153`.
- **Run-to-run note:** CUDA LSTM training is not bit-reproducible; an earlier run of the same script gave LSTM `0.791875 ± 0.006866` and primary fusion `0.830393 ± 0.003691`, versus the committed run's `0.795357 ± 0.007068` and `0.833466 ± 0.003891`. The conclusion is unchanged; committed JSON is the later run.

### 2.5 Clean-gate LSTM-VAE follow-up (E106)

E106 is a separate pre-registered clean-protocol test of the LSTM-VAE candidate under the **identical** E104 held-out-family protocol: 833 benign train; benign-only epoch selection on the first 2,186 `val_benign` traces (lowest mean benign reconstruction CE); deterministic μ evaluation; threshold = 99th percentile of all 4,372 benign `val_benign` scores (`>=`); all 746 attacks scored across six families; seeds 0–3; fresh unigram baseline bit-identical to E104 (`|diff| = 0`). The **PRIMARY** arm uses 20 epochs, budget-matched to E104 Option B's plain LSTM AE, and decides the verdict. The **SECONDARY** arm uses 30 epochs (E101 budget), is pre-registered sensitivity-only, and cannot decide the verdict.

| Arm | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Benign val FPR | Best epochs |
|---|---|---|---|---|---|
| Unigram 50-D subspace (fresh; bit-identical to E104) | 0.794858 | 0.081137 | 1.28% | 1.0064% | n/a |
| E104 plain LSTM AE (20 ep, reference) | 0.791779 ± 0.009721 | 0.104641 ± 0.014009 | 7.97% ± 3.71% | 1.006% ± 0.000% | 19/20 (4/4) |
| **E106 PRIMARY: LSTM-VAE 20 ep** | **0.787286 ± 0.008286** | 0.100730 ± 0.009015 | 5.95% ± 2.86% | 1.0064% ± 0.0000% | 19/20 (4/4) |
| E106 SECONDARY: LSTM-VAE 30 ep (sensitivity only) | 0.804889 ± 0.006526 | 0.119890 ± 0.005823 | 11.66% ± 2.09% | 1.0064% ± 0.0000% | 29/30 (4/4) |

- **Verdict: NEGATIVE (primary gate not met).** PRIMARY 20-epoch LSTM-VAE `0.787286 ± 0.008286` < unigram `0.794858` (deficit `-0.007572`) and also below E104's plain LSTM AE at the same budget (`0.791779 ± 0.009721`). Per-seed primary AUROC: `0.798580 / 0.787776 / 0.787616 / 0.775172`; all four best epochs are `19/20`. `gate_passed=false`.
- **Secondary arm is sensitivity-only and truncated:** `0.804889 ± 0.006526` > unigram (`+0.010031`), but it cannot decide the verdict and all four best epochs sit at the grid edge (`29/30`), so the budget is truncated rather than converged. It is not a pass; a wider pre-registered epoch grid would be needed before treating longer-budget VAE results as evidence.
- **Per-family primary AUROC:** Adduser `0.7650`, Hydra_FTP `0.8410`, Hydra_SSH `0.8405`, Java_Meterpreter `0.7462`, Meterpreter `0.7177`, Web_Shell `0.8132` (secondary: `0.7803 / 0.8588 / 0.8526 / 0.7684 / 0.7389 / 0.8303`). Same family pattern as E104/E105.
- **Calibrated TPR is noisy:** primary seeds range `1.09%–8.41%`; secondary `8.05%–12.99%`; AUROC is the pre-registered decision statistic.
- **No promotion; E104 unchanged.** E106 is a new clean-protocol test of a new candidate arm, leaves E104's `gate_passed=false` untouched, and promotes no host model. E101's `0.8258 ± 0.0079` is pooled test AUROC on the split protocol with attack-labelled epoch selection, not a clean held-out macro-AUROC result.
- **Run-to-run note:** an earlier run of the same script gave primary `0.786262 ± 0.006092` and secondary `0.806090 ± 0.009092`; the committed verification run gives the table values above. The verdict is unchanged across both runs.

### 2.6 Epoch-resolution LSTM-VAE follow-up (E107)

E107 is a separate pre-registered follow-up to E106 under the **identical** E104/E106 clean held-out-family protocol: 833 benign train; all 4,372 `val_benign` for benign-only selection/calibration/evaluation; all 746 attacks across six families; syscall-name tokens pinned from benign train; `max_len=200`, batch 32, Adam `lr=1e-3`; deterministic μ evaluation; threshold = 99th percentile of all 4,372 benign val scores (`>=`); seeds 0–3; fresh unigram baseline bit-identical to E104 (`|diff| = 0`). The LSTM-VAE keeps the E106 30-epoch beta ramp fixed for every epoch (`β` reaches 0.5 at epoch 15 and stays there), is allowed up to `MAX_EPOCHS=120`, and uses bounded early stopping (`PATIENCE=15`, `MIN_DELTA=0.001`) on deterministic reconstruction CE over the first 2,186 benign val traces only. Best state is restored before scoring. The pre-registered gate requires **both** all four seeds to early-stop before the ceiling (`converged_budget`) **and** the 4-seed mean macro AUROC to exceed the fresh unigram baseline.

| Arm | Macro AUROC | Macro PR-AUC | Calibrated TPR | Benign val FPR | Best epochs / runs |
|---|---|---|---|---|---|
| Unigram 50-D subspace (fresh; bit-identical to E104) | 0.794858 | 0.081137 | 1.28% | 1.0064% | n/a |
| E104 plain LSTM AE (20 ep, reference) | 0.791779 ± 0.009721 | 0.104641 ± 0.014009 | 7.97% ± 3.71% | 1.006% ± 0.000% | 19/20 (4/4) |
| E106 SECONDARY LSTM-VAE 30 ep (reference, truncated) | 0.804889 ± 0.006526 | 0.119890 ± 0.005823 | 11.66% ± 2.09% | 1.0064% ± 0.0000% | 29/30 (4/4) |
| **E107 LSTM-VAE ≤120 ep (PRIMARY, budget truncated)** | **0.819835 ± 0.004947** | 0.125773 ± 0.002683 | 10.96% ± 1.18% | 1.0121% ± 0.0099% | 108/79/85/118; runs 120/95/101/120 |

- **Verdict: NEGATIVE (budget not converged — gate NOT met).** The 4-seed mean `0.819835 ± 0.004947` beats fresh unigram `0.794858` by `+0.024977`, so `mean_exceeds_unigram=true` and `primary_passed=true`. But only seeds 1 and 2 early-stopped (runs 95 and 101); seeds 0 and 3 ran 120/120 with patience still below 15, so `converged_budget=false`, `grid_edge_truncated=true`, and `gate_passed=false`.
- **Per-seed AUROC:** `0.812444 / 0.818695 / 0.822430 / 0.825771`; best epochs `108 / 79 / 85 / 118`; best benign-val CE `1.208716 / 1.235160 / 1.226106 / 1.205798`; thresholds `3.599956 / 3.693807 / 3.644432 / 3.730442`; calibrated TPR `11.08% / 11.19% / 12.44% / 9.14%`.
- **Interior best epochs do not imply convergence:** no seed's best epoch is the literal `119` edge, but the pre-registered rule defines `grid_edge_truncated` as any seed not early-stopping before `MAX_EPOCHS=120`; seeds 0 and 3 kept making qualifying `>0.001` CE improvements inside every 15-epoch window. The mean is therefore a truncated-budget estimate, not a clean gate pass.
- **Per-family mean AUROC:** Adduser `0.7828`, Hydra_FTP `0.8705`, Hydra_SSH `0.8605`, Java_Meterpreter `0.7984`, Meterpreter `0.7569`, Web_Shell `0.8501`. Same family pattern as E104–E106: strong where unigram is weak, weaker on Adduser/Meterpreter where unigram is strong.
- **Run-to-run note:** MiMo first run gave `0.818013 ± 0.003181` with 2/4 early-stopped (seeds 2, 3; best epochs 116/118/96/103; runs 120/120/112/119); the committed JSON is the main-agent verification rerun (`0.819835`) above. Both runs have 2/4 seeds truncated and `gate_passed=false`.
- **No promotion; E104/E106 unchanged.** E107 is a new test whose constants are fixed; its truncated mean must not be quoted as a clean pass, and no host model is promoted. A wider budget or smoothed convergence rule would need a new pre-registered experiment.

### 2.7 Benign-calibrated rank-max fusion follow-up (E108)

E108 is a separate pre-registered clean-protocol follow-up to E105 under the **identical** E104–E107 held-out-family protocol: 833 benign train; all 4,372 `val_benign` for benign-only selection/calibration/evaluation; all 746 attacks across six families; no attack labels for training, state selection, fusion fitting or thresholds; seeds 0–3; population std `ddof=0`. Fresh unigram is bit-identical to E104 (`|diff| = 0.0`, `matched=true`). The sequence arm uses the E107-recipe LSTM-VAE (syscall-name tokens pinned from benign train, `max_len=200`, batch 32, Adam `lr=1e-3`, fixed 30-epoch beta ramp reaching `0.5` at epoch 15) with a **fixed** 120-epoch budget and **no early stopping**; every seed ran `120/120`, best benign-val reconstruction CE on the first 2,186 `val_benign` traces was restored, and deterministic μ evaluation was scored. Per arm, benign-empirical-CDF midranks are fitted on all 4,372 `val_benign` scores; **PRIMARY** fusion is **rank-max** `max(u_uni, u_vae)`, threshold = 99th percentile of fused benign val scores (`>=`). Pre-registered gate PASS iff the fusion 4-seed mean macro AUROC exceeds: (a) fresh unigram `0.794858`; (b) the same-run standalone VAE mean; and (c) E105's committed rank-average fusion `0.833466` (loaded from its committed JSON). Secondary exploratory fusions (rank-average, noisy-or, Fisher) cannot decide the verdict; Fisher is monotone-equivalent to noisy-or on these midranks and therefore reports identical metrics. E108's gate has **no** VAE convergence requirement: the fixed-120-epoch budget is a diagnostic only, and E107 remains its own truncated NEGATIVE.

| Arm / fusion | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Benign val FPR | Best epochs / budget |
|---|---|---|---|---|---|
| Fresh unigram 50-D subspace (bit-identical to E104) | 0.794858 | 0.081137 | 1.28% | 1.0064% | n/a |
| E108 standalone LSTM-VAE (fixed 120 ep, no early stop) | 0.819245 ± 0.006719 | 0.121996 ± 0.006201 | 10.67% ± 2.09% | 1.0064% ± 0.0000% | 108/112/118/101; all 120/120 |
| **E108 PRIMARY rank-max fusion** | **0.859943 ± 0.001724** | 0.106996 ± 0.003322 | 6.03% ± 1.99% | 1.0064% ± 0.0000% | n/a |
| E108 rank-average (secondary, exploratory) | 0.842711 ± 0.005768 | 0.120628 ± 0.017979 | 5.27% ± 4.67% | 1.0350% ± 0.0249% | n/a |
| E108 noisy-or (secondary, exploratory) | 0.849893 ± 0.002121 | 0.114852 ± 0.009312 | 6.86% ± 3.94% | 1.0064% ± 0.0000% | n/a |
| E108 Fisher (secondary, exploratory; monotone-equivalent to noisy-or) | 0.849893 ± 0.002121 | 0.114852 ± 0.009312 | 6.86% ± 3.94% | 1.0064% ± 0.0000% | n/a |

- **Verdict: PASS (rank-max fusion complementarity only).** All three pre-registered conditions hold: `0.859943 > 0.794858` (`+0.065085`), `> 0.819245` (`+0.040698`), and `> 0.833466` (`+0.026477`), so `gate_passed=true`. Per-seed fusion AUROC: `0.861437 / 0.858857 / 0.861788 / 0.857689`; per-seed standalone VAE AUROC: `0.810716 / 0.814735 / 0.824655 / 0.826874`; best epochs `108 / 112 / 118 / 101` with all seeds running `120/120`.
- **Ranking vs operating point — honest limitation:** rank-max fusion beats unigram (`0.794858`) and E105 (`0.833466`) on PR-AUC (`0.106996` vs `0.081137` / `0.102188`) and calibrated TPR (`6.03%` vs `1.28%` / `4.61%`), but does **not** dominate the stronger standalone VAE, whose PR-AUC is `0.121996` and calibrated TPR is `10.67%`. At the 99th-percentile benign tail, combining two calibrated arms raises ranking while shifting the detection boundary away from single-arm recall. This is a complementarity/ranking pass, not an operational-recall win.
- **Per-family rank-max mean AUROC:** Adduser `0.8673`, Hydra_FTP `0.8698`, Hydra_SSH `0.8570`, Java_Meterpreter `0.8666`, Meterpreter `0.8228`, Web_Shell `0.8763`; it beats the standalone VAE on every family, but remains below unigram on Adduser (`0.8884`) and Meterpreter (`0.8438`).
- **No standalone pass and no promotion; E104–E107 unchanged.** The fixed 120-epoch VAE is not evidence that E107 converged; the pre-registered E108 gate deliberately contains no convergence condition. The rank-max rule was motivated by E105's documented tail-dilution caveat and pre-run exploratory fusion-rule diagnostics on E105's arms; E108 fixes rule, arm and gate before its 4-seed run but is a same-split follow-up, not independent validation on unseen data. No host model is promoted. Committed 4-seed run wall `901.9 s` on CUDA torch `2.11.0+cu128`; fresh unigram matched E104 exactly.

---

## 3. Ablations, corrections and rejected alternatives

### 3.1 Bottleneck width: 4 vs 8 (E96)

| Bottleneck | Val AUROC | Test AUROC | Threshold | Test benign FPR | Test attack recall |
|---|---|---|---|---|---|
| 4 (retained canonical) | 0.7262 ± 0.0061 | 0.7448 ± 0.0062 | 0.2423 ± 0.0017 | 1.21% ± 0.07% | 0.27% ± 0.00% (1/374) |
| 8 | 0.7318 ± 0.0037 | 0.7490 ± 0.0020 | 0.2453 ± 0.0011 | 1.14% ± 0.16% | 0.27% ± 0.00% (1/374) |

**Finding:** width is not a meaningful lever; test AUROC differs by `0.0042` and both flag exactly one of 374 attacks. The canonical bottleneck-4 checkpoint is retained for continuity with the branch/harness, **not** because 4 was shown superior. Early stopping selects epoch 0 on 7 of 8 runs and epoch 1 on one; with full-batch Adam (`lr=1e-3`), one update already reaches the validation-AUROC peak and later epochs overfit. `HostAutoencoder`'s default bottleneck was restored to 8 to match its docstring/legacy checkpoints; E96/E104 pass bottleneck 4 explicitly.

### 3.2 Scoring rule variants (E99)

| Scorer | Val AUROC | Test AUROC | Test recall | Mock original score ± std | Flagged seeds (orig / padding / timing) |
|---|---|---|---|---|---|
| `mean_mse` (E96 baseline) | 0.7262 ± 0.0061 | 0.7448 ± 0.0062 | 0.27% | 0.19293 ± 0.00068 | 0/4, 0/4, 0/4 |
| `max_dim` | 0.5297 ± 0.1745 | 0.5292 ± 0.1766 | 1.34% ± 1.21% | 0.29557 ± 0.00638 | 0/4, 0/4, 0/4 |
| `top8_mean` | 0.6876 ± 0.0296 | 0.7041 ± 0.0154 | 0.33% ± 0.29% | 0.28515 ± 0.00258 | 0/4, 0/4, 0/4 |
| `sec_weighted` (dims 120–127 ×10) | 0.7319 ± 0.0081 | 0.7485 ± 0.0086 | 0.27% | 0.17664 ± 0.00086 | 0/4, 0/4, 0/4 |

**Finding:** no scorer flags the mock trace in any seed. The branch's single-seed "top-8 crosses by `+3.5e-5`" was threshold noise; with 4 seeds top-8 loses ~0.041 test AUROC and sits 0/4. `max_dim` has huge seed variance (`std 0.177`) and is near chance. `sec_weighted` gives only a tiny test-AUROC shift (`+0.0037`) while *lowering* the mock score relative to its threshold (0.1766 vs thr 0.2448), i.e. worse transfer. The bottleneck is the feature space/data, not the scalar scoring rule.

### 3.3 Per-trace row z-score normalisation and the log-clamp bug (E100)

The branch hypothesis was that calibration transfer fails because the mock trace has a different feature magnitude/offset, so per-trace row z-scoring should normalise it. Review found `HostScaler(log=True)` applies `log1p(clamp(x, min=0))`, which clips negative row-z entries to zero — destroying the centering. Both arms were run:

| Arm | Val AUROC | Test AUROC | Threshold | Test recall | Mock original | Mock padding | Mock timing |
|---|---|---|---|---|---|---|---|
| `row_z_log_true` (branch path, negative clipped) | 0.7129 ± 0.0115 | 0.7315 ± 0.0111 | 0.2355 ± 0.0040 | 0.00% | 0/4 (0.23378) | 0/4 (0.23237) | 0/4 (0.23376) |
| `row_z_log_false` (plain min-max) | 0.5293 ± 0.0342 | 0.5526 ± 0.0345 | 0.1425 ± 0.0044 | 0.27% | **4/4 (0.16629)** | **4/4 (0.16657)** | **4/4 (0.17328)** |

**Finding:** preserving negative row-z values makes the mock trace cross threshold in 4/4 seeds, but only while ADFA-LD test AUROC collapses to near chance (`0.5526 ± 0.0345`; val `0.5293`). That is not a usable detector: it flags the synthetic mock by wrecking separation on the real dataset. On the branch's `log=True` path the SAE keeps mediocre ADFA-LD performance (`0.7315`) and still misses mock `0/4`. The old single-seed row-z numbers (`0.638`/`0.654`) are superseded, and the conclusion is that calibration transfer is not a simple magnitude/offset issue.

### 3.4 Sequence models: plain LSTM AE vs LSTM-VAE (E98 vs E101)

Both use syscall-name tokens pinned on benign train (`vocab_size = V+1 = 151`, PAD=0, `unk_idx=50`), `max_len=200`, the same E96 split and 99th-percentile benign validation threshold; means are over 4 seeds.

| Model | Epochs | Val AUROC | Test AUROC | Threshold | Test recall | Mock baseline | Mock padding | Mock timing |
|---|---|---|---|---|---|---|---|---|
| LSTM AE (E98) | 20 | 0.7997 ± 0.0077 | 0.8116 ± 0.0078 | 4.5510 ± 0.9303 | 5.88% ± 4.60% | 4/4 (6.5269) | 4/4 (7.3728) | 4/4 (6.5269) |
| LSTM-VAE (E101, deterministic μ eval) | 30 | 0.8089 ± 0.0084 | 0.8258 ± 0.0079 | 3.6287 ± 0.0633 | 10.29% ± 1.83% | 4/4 (6.7026) | 4/4 (8.2146) | 4/4 (6.7026) |

**Finding:** sequence order is a real host signal — both sequence models beat the 128-D SAE on split-protocol AUROC and detect the mock kill-chain in all four seeds. The VAE gives a modest mean gain over the plain AE (`+0.0143` test AUROC, tighter recall band) and removes the AE's seed-2 instability. **However these results have two disclosed limits that block promotion:**

1. **Grid edge:** the VAE's best epochs are 27, 29, 29, 29 out of a 30-epoch budget (AE selected epoch 19/20 for seeds 0, 1, 3). Per the archive's standing rule, a parameter pinned to the edge of a sweep has not been tested; it has been truncated.
2. **Not budget-matched / not clean-gated:** the VAE used 30 epochs vs the AE's 20, and neither used benign-only selection. E104 evaluates the plain LSTM AE on the clean gate (`0.7918`, fail); the VAE was **not** run on the clean gate and is a candidate for future work only.

Mock-transfer caveat: the timing-morph variant changes timestamps but not syscall order, so both sequence models give it the exact same score as the original. Padding/truncation increases reconstruction error (and only the first `max_len=200` of 337 records are used), still flagged 4/4. The mock trace is synthetic and carries explicit attack flags/repeated patterns; detecting it does not make either model a validated zero-day detector.

### 3.5 Feature freeze and extractor revert (E96 context)

The branch's `capture/host_feature_extractor.py` derived ADFA-LD context dims 90–99 from syscall presence (`execve` counts, root-like guesses, etc.). ADFA-LD has no process/args/return/timing telemetry, and the derived values changed the frozen feature split hashes. E96 **reverted them to the constant defaults**; rebuilding the splits reproduced every tracked `data/splits/host_splits_manifest.json` SHA-256 exactly. This is a correctness correction, not a model improvement. Also fixed: `HostScaler.transform` device handling for CUDA and the `HostAutoencoder` default bottleneck restoration (section 3.1).

### 3.6 Hybrid security-indicator rule is not an anomaly model (E102)

`harness/run_host_evasion.py` reports two channels separately:

| Variant | Canonical E96 SAE score | SAE threshold | SAE flag | Security dim-127 score | Security flag (`>=0.5`) | Hybrid flag |
|---|---|---|---|---|---|---|
| `original_kill_chain` | 0.192862 | 0.241245 | NO | 1.000 | YES | YES |
| `feature_padding_variant` | 0.198940 | 0.241245 | NO | 1.000 | YES | YES |
| `timing_morph_variant` | 0.188204 | 0.241245 | NO | 1.000 | YES | YES |

- **SAE-only:** baseline is NOT detected (`0.192862 < 0.241245`), confirmed across all four E96 seeds in E99 (0/4 flag every mock variant), so **SAE evasion is not measurable** under the project method rule.
- **Hybrid rule:** dim-127 `sec_attack_surface_score >= 0.5` flags all three traces. Calibration on 4,372 ADFA-LD benign traces: max dim-127 = `0.300000`, `0/4,372` cross `0.5`. ADFA-LD attack traces also max at 0.30 because they have no args/flags. Therefore the rule flags the synthetic rich trace but **cannot raise ADFA-LD AUROC** and is a signature-like indicator layer on rich args/flags, **not** zero-day anomaly detection. It is presented in separate columns so the zero-day claim is not blurred.

### 3.7 Integrity ledger — defects found and corrected

| Defect found | Effect before fix | Correction |
|---|---|---|
| Extractor context defaults derived from syscall presence | invalidated tracked split manifest hashes; semantics invented for ADFA-LD | reverted to frozen constants; hashes reproduce exactly (E96) |
| Threshold metadata said "argmax F1" while code used 99th percentile | misleading checkpoint provenance | rebuilt with source string `99th percentile of benign validation scores` and honest threshold computation after best-state restore (E96) |
| `HostAutoencoder` default bottleneck 4 vs docstring 8 | silent architecture drift | default restored to 8; E96/E104 pass bottleneck explicitly |
| `HostScaler.transform` not device-safe | CUDA scoring failure | scaler tensors moved to input device |
| E97 validation/test benign overlap + global attack permutation | leaky/incorrect baseline numbers (`0.52`/`0.57`) | reused E96 split/benign-train vocab; leak-free E97 |
| E98 unseeded, global attack split, last-epoch threshold | inflated/unstable claims | seeded 4-seed stratified split; best-state threshold recomputation |
| E98 numeric vocab vs name lookup; `V` vs `V+1` model shape | mock always scored UNK; loader crashed | name-token vocab from benign train; `vocab_size=V+1`; fixed scorer (E98) |
| E99 single-seed threshold noise (`+3.5e-5`) | false "top-8 detects mock" claim | 4-seed E99 shows 0/4 every scorer/variant |
| E100 `HostScaler(log=True)` clips negative row-z | branch row-z test measured a clamped path | both `log=True` and `log=False` arms run and reported (E100) |
| E101 stochastic `z` sampled during evaluation; numeric vocab; max_len mismatch | irreproducible scores and confounded AE comparison | deterministic `μ` eval, name tokens, `max_len=200` matched to E98 |
| E102 hardcoded markdown interpretation | output could contradict the scores | interpretation generated dynamically from `evaluate()` result |
| E103 non-shuffled half split / re-fitted vocab | baseline mismatched E96 checkpoint | checkpoint vocab + E96 `split_traces` (E103) |
| E104 risk of selection leakage | split-protocol numbers cannot answer Week-8 gate | benign-only epoch selection/threshold on all 4,372 val_benign; `gate_passed` explicit (E104) |

---

## 4. Drift scope

### 4.1 What "drift" means in this project

**Drift in the shipped monitor is a saturation gauge, not a statistical distribution-shift test.** This scope limitation is load-bearing and must appear wherever the monitor is presented.

- The network M6 monitor (`detection/drift_monitor.py`, `docs/WEEK7_DRIFT_MONITOR.md`) watches three streams: `relational`, `per_flow`, and `fused`. It self-calibrates benign baselines (`relational 0.001355`, `per_flow 0.014018`, `fused 0.742894`).
- Alarm rule: a rolling-mean rise of `+0.05` over a 1,000-edge window on the `fused` stream raises `drift_detected` and recommends retraining. The absolute `+0.05` threshold is meaningful only for the rank-normalised `fused` stream in `[0,1]`; `relational` (~0.001) and `per_flow` (~0.014) are instrumented and baselined but not realistic alarm sources under an absolute 0.05 rule.
- Live evidence (`detection/week7_integration_results.json`, Week 7): `Infiltration` produced a transient alarm `+0.055128` then rolled out of the 1,000-edge window; final `check_all()` was stable on all streams (`fused` drift `0.032552`). The alarm fired on an **attack day**, which is the expected behaviour of a score-saturation gauge (attack traffic pushes scores up the rank scale); it is not an attack detection and not proof of model failure.
- **Negative drift attempts that bound the claim:**
  - **E03 — MMD on score/embedding distributions (NEGATIVE):** MMD did not separate attack-day blocks from benign Monday blocks consistently (AUC 0.00–0.31 on most families; Patator 1.00 only because it is statistically distinct). It was measuring traffic/dataset differences, not operating-environment drift. A distributional MMD test is not the drift alarm.
  - **E09 — threshold re-pinning under synthetic noise (NEGATIVE):** on the host AE, Gaussian noise σ=0.05 collapsed test F1 from `0.4745` to `0.2549`; re-pinning moved the threshold correctly (`0.1324 → 0.1877`) but could not repair destroyed ranking (`F1 0.2538` at σ=0.2). Ranking/position matters; frozen thresholds are not the answer.
- **Decision scope (D2):** drift monitoring was **dropped from the headline claim** rather than presented as general concept-drift detection. It remains a wired saturation gauge for the fused network stream, with the absolute-threshold and single-lab limitations disclosed. A relative baseline ratio or deployment-specific recalibration is future work.

### 4.2 Host drift wiring test (E103, PASS wiring only)

`detection/host_drift_monitor.py` + `harness/host_drift_smoke.py` apply the same rolling-mean +0.05 rule to canonical E96 SAE scores, using the checkpoint's stored vocabulary and the E96 split.

- Baseline: 2,186 benign validation traces, `mean 0.200293`, `std 0.012085`.
- Streams:

| Stream | n | Current mean | Drift | Status | Caveat |
|---|---|---|---|---|---|
| `benign_test_split` | 2,186 | 0.200550 | +0.000257 | stable | disjoint benign test split |
| `attack_traces` | 746 | 0.208894 | +0.008601 | stable | not concept drift; included to show tiny score shift of weak detector |
| `synthetic_plus_0.06` | 746 | 0.268894 | +0.068601 | **drift_detected** | synthetic shift, explicitly labelled |

- **Scope:** this proves the host monitor is wired end to end and that an injected `+0.06` shift crosses the threshold; it is **not** evidence of real-world host concept drift. The attack stream is not drift, and the synthetic stream is labelled. The earlier branch baseline (`mean 0.201934`, drift `-0.005661` benign, `+0.0052` attack, `+0.0652` synthetic) used a non-shuffled half split and is superseded by E103.

### 4.3 How to state drift scope in the thesis

Use wording like:

> "The drift monitor is a deployment saturation gauge, not a general statistical drift detector. On the network pillar it tracks three score streams and raises a retraining recommendation when the fused rolling mean rises by 0.05; a transient alarm on Infiltration traffic is consistent with queue saturation and clears within the window. On the host pillar the same rule is wired and tested with a labelled synthetic +0.06 shift, while benign and attack streams remain stable. Distribution-level MMD (E03) and threshold re-pinning (E09) were tested and failed, so drift adaptation beyond a saturation gauge remains future work."

Do **not** claim: "we detect concept drift", "the monitor catches attacks", or "host drift is validated on real traffic".

---

## 5. Decision, honest verdict and what remains in the report

### 5.1 Week-8 gate decision (D1)

- **Rule:** beat the unigram subspace baseline (`0.794858` macro AUROC) on the clean held-out-family protocol with 4-seed bands.
- **Option A (128-D SAE):** `0.712220 ± 0.008536` → **fail** (`-0.0826`).
- **Option B (LSTM sequence AE):** `0.791779 ± 0.009721` → **fail** (`-0.00308`); best neural arm by macro AUROC.
- **Gate verdict:** `gate_passed = false`. Both neural arms fail; the unigram baseline remains the strongest measured host detector on this protocol.
- **E105 complementarity follow-up (does not change D1):** under the same clean protocol, the benign-only rank-average fusion of the unigram and LSTM arms scores `0.833466 ± 0.003891` macro AUROC vs unigram `0.794858` → **complementarity PASS**, but the standalone neural gate remains failed (`gate_passed=false`) and no host model is promoted. Fusion calibrated TPR is `4.61%` vs LSTM standalone `7.47%`.
- **E106 clean LSTM-VAE follow-up (does not change D1):** PRIMARY 20-epoch LSTM-VAE `0.787286 ± 0.008286` < unigram `0.794858` → **fail**; SECONDARY 30-epoch sensitivity `0.804889 ± 0.006526` > baseline but pre-registered sensitivity-only and `4/4` best epochs at the `29/30` grid edge, so it cannot decide. No host model is promoted; E104 `gate_passed=false` remains authoritative.
- **E107 epoch-resolution follow-up (does not change D1):** 120-epoch early-stop LSTM-VAE mean `0.819835 ± 0.004947` > unigram `0.794858`, but only 2/4 seeds early-stop before the ceiling, so `converged_budget=false`, `grid_edge_truncated=true`, `gate_passed=false`; reported as a truncated NEGATIVE and not promoted.
- **E108 rank-max fusion follow-up (does not change D1):** benign-only rank-max fusion of fresh unigram and a fixed-120-epoch E107-recipe LSTM-VAE (all seeds 120/120, no early stopping) scores `0.859943 ± 0.001724` macro AUROC, beating fresh unigram `0.794858`, same-run standalone VAE `0.819245 ± 0.006719`, and E105's historical rank-average `0.833466` (`gate_passed=true` for this pre-registered three-way complementarity gate). Calibrated TPR `6.03% ± 1.99%` and PR-AUC `0.106996 ± 0.003322` still trail the standalone VAE (`10.67%`, `0.121996`); complementarity/ranking PASS only, no standalone-neural pass, no promotion, and E104/E105/E106/E107 remain unchanged.
- **D1 outcome:** if a single neural arm must be named for future work, name **Option B (LSTM sequence AE)** because it is best by macro AUROC (E106's primary LSTM-VAE is `0.7873`, below it), has materially better calibrated detection than the SAE (`7.97%` vs `0.23%` macro TPR), and beats the unigram baseline on Hydra_FTP/Hydra_SSH. **Do not present D1 as a gate pass, and do not promote the model into the production alert path on gate-pass grounds.**

### 5.2 What is retained and what is not

| Artifact / claim | Status |
|---|---|
| Canonical 128-D SAE checkpoint `detection/host_autoencoder_128d.pt` (E96 seed 0, threshold 0.241245) | retained as reference/evidence for harness and drift wiring; weak detector |
| Per-seed checkpoints E96 (4), E98 (4), E101 (4); canonical `host_lstm_ae.pt`, `host_lstm_vae.pt` | evidence artifacts; not production-promoted |
| E98 LSTM AE / E101 LSTM-VAE split-protocol results | valid only on split protocol; not clean held-out gate results |
| E102 SAE baseline `0.192862 < 0.241245` | honest SAE-only negative: evasion not measurable |
| E102/E99 dim-127 security rule | separate rich-trace indicator layer, not zero-day detection |
| E103 host drift monitor | wiring/saturation gauge only |
| Unigram 50-D subspace baseline `0.7949` | strongest measured host ranking baseline on ADFA-LD held-out protocol |
| E105 rank-average fusion (unigram + LSTM) | complementarity evidence only: `0.833466 ± 0.003891` macro AUROC > `0.794858`; calibrated TPR `4.61%` below standalone LSTM `7.47%`; not a standalone neural pass, not promoted |
| E106 clean-gate LSTM-VAE | NEGATIVE: PRIMARY 20-epoch `0.787286 ± 0.008286` < unigram `0.794858`; SECONDARY 30-epoch `0.804889 ± 0.006526` is sensitivity-only and grid-edge (`29/30` in 4/4), not a pass; not promoted |
| E107 epoch-resolution LSTM-VAE | NEGATIVE (budget truncated): ≤120-epoch mean `0.819835 ± 0.004947` > unigram `0.794858`, but only 2/4 seeds early-stop → `converged_budget=false`, `grid_edge_truncated=true`, `gate_passed=false`; not promoted |
| E108 rank-max fusion (unigram + fixed-120-ep VAE) | PASS (complementarity/ranking only): `0.859943 ± 0.001724` > unigram `0.794858`, same-run VAE `0.819245 ± 0.006719`, E105 `0.833466`; calibrated TPR `6.03%`/PR-AUC `0.1070` still below standalone VAE `10.67%`/`0.1220`; not promoted |
| Network production recipe `0.9996 ± 0.0001` | positive network headline; unaffected by host negative |

### 5.3 Suggested abstract/results wording

> "On the network pillar the graph-based detector reaches mean ROC-AUC 0.9996 ± 0.0001 across seven held-out families, beating re-run PCA, IsolationForest and MLP-AE baselines. On the host pillar, a 4-seed audit under a frozen feature contract and a clean benign-selected held-out-family protocol produced an honest negative: neither a 128-D autoencoder (`0.7122 ± 0.0085` macro AUROC) nor an LSTM sequence autoencoder (`0.7918 ± 0.0097`) beat a unigram subspace baseline (`0.7949`), and a separate clean-protocol LSTM-VAE follow-up (E106) also failed at its budget-matched 20-epoch primary (`0.7873 ± 0.0083`; 30-epoch sensitivity `0.8049` was pre-registered non-deciding and pinned to the grid edge). A 120-epoch early-stop follow-up (E107) reached `0.8198 ± 0.0049` but only 2/4 seeds early-stopped before the ceiling, so its pre-registered convergence gate also failed. The host models were therefore not promoted. A separate benign-only rank-average fusion of the unigram and LSTM arms reaches `0.8335 ± 0.0039` macro AUROC (E105), showing complementarity, and a benign-only rank-max fusion of the unigram arm with a fixed-120-epoch LSTM-VAE reaches `0.8599 ± 0.0017` (E108), beating unigram, same-run standalone VAE (`0.8192`) and E105 while passing its three-way complementarity gate; neither changes the failed standalone neural gate, and E108's calibrated TPR (`6.03%`) and PR-AUC (`0.1070`) still trail the standalone VAE (`10.67%`, `0.1220`). A hybrid security-indicator rule is reported separately and is not claimed as zero-day detection, and the drift monitor is presented as a saturation gauge rather than a statistical drift detector."

### 5.4 Limitations and future work (host)

1. ADFA-LD contains only syscall numbers/names — no process names, arguments, return values, thread IDs or timing. The 128-D schema's context/args/return/timing dimensions are constants on ADFA-LD.
2. The clean held-out gate shows the sequence model is close (`-0.0031`) but does not pass; the budget-matched clean LSTM-VAE (E106 primary) is also below baseline (`0.7873`). E105's rank-average fusion lifts macro AUROC to `0.8335` and E108's rank-max fusion lifts it to `0.8599`, but both are two-arm complementarity results, not standalone passes, and their calibrated TPR (`4.61%`, `6.03%`) remains below the stronger standalone LSTM/VAE (`7.47%`, `10.67%`).
3. A wider pre-registered epoch budget or smoothed convergence rule for the VAE is still needed: E106's 30-epoch sensitivity arm passed baseline (`0.8049 ± 0.0065`) but was pre-registered non-deciding and pinned to `29/30` in 4/4 seeds; E107 gave the same recipe a 120-epoch ceiling and its mean exceeded baseline (`0.8198 ± 0.0049`), but only 2/4 seeds early-stopped before 120, so `converged_budget=false` and `gate_passed=false`. No pass can be claimed until a new protocol tests a converged budget. E108 reused the E107-recipe VAE at a pre-registered fixed 120 epochs for fusion only (`0.8599`) and does not claim convergence. Richer eBPF/Linux traces remain the main fix, and the current Windows DEEP-PC environment cannot capture eBPF. A fixed-FPR tail-preserving fusion/threshold rule that raises operational recall above the stronger standalone VAE remains untested.
4. The dim-127 rule depends on rich trace fields that ADFA-LD lacks; it cannot be credited as anomaly-model performance on ADFA-LD.
5. Host drift monitoring is a synthetic wiring check only; relative thresholds and deployment calibration are open.
6. Strong published ADFA-LD methods (e.g., position-specific scoring, semantic abstraction + attention) were not implemented and cannot be compared directly to these numbers.

---

## 6. Viva Q&A — anticipated questions and evidence-backed answers

### Protocol and metrics

**Q1. Why does the host pillar end in a negative if E98/E101 look better than the SAE?**
Because E98/E101 are on the **split protocol**, where half the attacks choose the best epoch. The Week-8 gate (E104) uses benign-only epoch selection and threshold on all 4,372 benign validation traces, then scores all 746 held-out attacks. Under that clean protocol the best neural arm (LSTM AE) scores `0.7918 ± 0.0097` macro AUROC versus the unigram baseline `0.7949` — a fail. The clean LSTM-VAE follow-up (E106) also fails at its budget-matched 20-epoch primary (`0.7873 ± 0.0083`), while its 30-epoch sensitivity above baseline (`0.8049`) is pre-registered non-deciding and grid-edge truncated; E107's 120-epoch early-stop test beats unigram numerically (`0.8198 ± 0.0049`) but only 2/4 seeds early-stop, so its budget is truncated and `gate_passed=false`. We report the negative rather than quoting the higher split number. E105's fusion of the unigram and LSTM arms reaches `0.8335 ± 0.0039` macro AUROC, showing complementarity, but it is a separate two-arm result and does not change the standalone gate verdict; E108's separate rank-max fusion of unigram and a fixed-120-epoch VAE reaches `0.8599 ± 0.0017` and beats both arms and E105, but it too is complementarity only, with calibrated TPR `6.03%` still below standalone VAE `10.67%`.

**Q2. Why are there two host protocols at all?**
The split protocol (E96–E103) gives a quick, consistent comparison across SAE, sequence models, baselines and scorers on a shared 2,186/2,186 benign split and 372/374 attack split. It uses attack validation labels for early stopping, so it cannot answer the zero-day/held-out-family question. E104 (and its E105 fusion, E106 clean-VAE and E107 epoch-resolution follow-ups, plus E108 rank-max fusion) is the clean gate matching Person A's protocol. Both are recorded with raw JSON; numbers are never mixed.

**Q3. Why choose the 99th percentile of benign validation scores rather than argmax F1?**
The operating point is ~1% benign false-positive rate, which is a deployment budget; argmax F1 is threshold-selection on a class-imbalanced validation mix and leaks label prevalence. The threshold is computed **after** restoring the best checkpoint and is explicitly labelled `99th percentile of benign validation scores`. E104 detection uses `>=` to match Person A's calibrated convention; E96–E103 use strict `>`.

**Q4. Why report macro AUROC and also calibrated TPR?**
AUROC is threshold-free and useful for ranking comparisons, but it can hide poor operating recall. At ~1% FPR the E96 SAE flags only 1/374 attacks (`0.27%`); the clean E104 LSTM AE reaches `7.97%` macro calibrated TPR. Reporting both prevents AUROC from overstating operational usefulness. E105 illustrates the trade-off: macro AUROC rises to `0.8335`, but calibrated TPR (`4.61%`) is below the standalone LSTM (`7.47%`). E108's rank-max fusion raises macro AUROC further to `0.8599` but calibrated TPR (`6.03%`) still trails the standalone VAE (`10.67%`).

**Q5. Why 4 seeds and population std?**
Single-seed host numbers were unstable (e.g. unseeded LSTM runs and the top-8 threshold noise). Four seeds expose bands; `ddof=0` matches the repository convention. Deterministic scikit-learn baselines show zero seed spread, which is recorded as such.

**Q6. Why did the unigram baseline do so well?**
It is a strong, simple 50-D subspace representation of syscall frequency on ADFA-LD. Its `0.7949` macro AUROC beats the rich 128-D block (`0.7128`) and the neural sequence model (`0.7918`). This is exactly why the gate used it: an honest baseline stops a complex model from being promoted on a flattering protocol.

### Baselines and ablations

**Q7. Why is IsolationForest below 0.5 AUROC?**
On these features its anomaly score ranks attack traces as more normal than benign (`0.3720 ± 0.0500` test). We report the sign as measured rather than flipping it post hoc. The `contamination` parameter controls prediction thresholds, not `score_samples`, so all three settings give identical rankings. It is simply a poor detector on this feature block.

**Q8. Why did OneClassSVM only reach ~0.60?**
Raw features with ν=0.10 give the best test AUROC (`0.6039`) but 0% calibrated recall; lower ν gives ~1–3 flagged attacks and slightly lower AUROC. Logged min-max scaling lowers it further. The SAE (`0.7448`) is best of the three on the split protocol, though still weak. The old `0.52`/`0.57` numbers were from a leaky validation split and are superseded by E97.

**Q9. Does bottleneck 4 vs 8 matter?**
No. Test AUROC is `0.7448 ± 0.0062` vs `0.7490 ± 0.0020`, both flag 1/374, and bottleneck 4 is kept only for continuity with the branch/harness. Early stopping picks epoch 0 in most runs, showing the model converges immediately on this feature space and does not benefit from extra capacity.

**Q10. Why didn't security-weighted or top-8 scoring fix mock detection?**
E99 tested all four scorers on all four canonical checkpoints: every scorer flags the mock trace `0/4` seeds. `top8_mean` crosses only in old single-seed threshold noise and lowers test AUROC to `0.7041`; `max_dim` is unstable (`std 0.177`); `sec_weighted` lowers the mock score and changes test AUROC by only `+0.0037`. The bottleneck is features/data, not the scalar error rule.

**Q11. What happened with row z-scoring? You said it flags the mock in some runs?**
That was the `row_z_log_false` arm. The branch used `HostScaler(log=True)`, which clips negative row-z values to 0; that arm still misses mock `0/4` and gets test AUROC `0.7315`. When log-clamping is removed, the mock is flagged `4/4`, but ADFA-LD test AUROC collapses to `0.5526 ± 0.0345` — near chance. Flagging a synthetic trace while destroying real-dataset separation is not a detector. Both arms are reported in E100.

**Q12. Did the feature extractor changes affect the results?**
Yes, which is why we reverted them. The branch derived ADFA-LD context dimensions from syscall presence even though ADFA-LD has no such telemetry; that changed split hashes. E96 restored the frozen constant defaults and verified every tracked split manifest SHA-256 reproduces exactly.

### Sequence models, mock trace and hybrid rule

**Q13. Why did the corrected LSTM AE suddenly detect the mock kill-chain when the branch said it did not?**
The branch checkpoint mapped mock syscall **names** against a **numeric** vocabulary (so every token fell back to UNK) and loaded the model with the wrong token count (`V` vs `V+1` PAD). After fixing name tokens, checkpoint shape, seeding and best-state thresholding, E98 flags the original mock in `4/4` seeds (mean score `6.5269 ± 0.6529` vs threshold `4.5510 ± 0.9303`). The old `1.92 < 3.82` result was a bug, not a calibration-transfer finding.

**Q14. Why does the timing-morph variant score identically to the original in E98/E101?**
Because the sequence models read syscall order and do not consume timestamps; the timing variant changes timestamps without changing the syscall sequence, so the reconstruction error is identical. That is an honest limitation of these models, not evidence that timing evasion was tested. Padding increases the score and is flagged `4/4` (with truncation to `max_len=200` disclosed).

**Q15. Is the LSTM-VAE better than the LSTM AE?**
On the split protocol it has higher mean test AUROC (`0.8258 ± 0.0079` vs `0.8116 ± 0.0078`), tighter recall (`10.29% ± 1.83%` vs `5.88% ± 4.60%`) and flags mock `4/4`. But that split result used 30 epochs vs 20, let validation attacks select the epoch, and reported pooled AUROC. Under the clean E104 protocol with matched 20 epochs, E106's primary LSTM-VAE scores `0.787286 ± 0.008286` macro AUROC — below E104's plain LSTM AE (`0.791779 ± 0.009721`) and below the unigram baseline (`0.794858`) — so it fails the clean gate. E106's 30-epoch sensitivity arm reaches `0.804889 ± 0.006526`, above baseline, but was pre-registered non-deciding and all four best epochs pin to the grid edge (`29/30`). The 120-epoch E107 follow-up reaches `0.819835 ± 0.004947`, above unigram, but only 2/4 seeds early-stop before the ceiling, so it is a truncated-budget NEGATIVE rather than a settled pass. E108 reuses the same VAE recipe with a fixed 120-epoch budget (all seeds `120/120`, no early stop; standalone `0.819245 ± 0.006719`) only as one arm of a pre-registered rank-max fusion (`0.859943 ± 0.001724`, complementarity PASS); that does not establish standalone convergence or change E107's negative. The VAE remains a partial/candidate result, not a promotion.

**Q16. Why not use the hybrid dim-127 rule as the host detector?**
It is a signature-like rule on rich trace arguments/flags: `sec_attack_surface_score >= 0.5` flags the mock and both transforms (score 1.000) while ADFA-LD benign max is 0.30 (`0/4,372` cross 0.5). ADFA-LD attacks also max at 0.30 because ADFA-LD has no args, so the rule cannot raise ADFA-LD AUROC. It is reported separately as an indicator layer, not as zero-day anomaly detection.

**Q17. Why is the mock trace easy? Is it fair evidence?**
The mock kill-chain is synthetic and contains repeated attack patterns/explicit rich fields; it is useful for testing evasion-harness wiring and transfer, not as a benchmark for ADFA-LD zero-day detection. That is why the report does not use mock detection to override the clean held-out gate result.

### Held-out gate and decisions

**Q18. What exactly is the Week-8 gate and did we pass?**
Gate: mean macro AUROC > unigram baseline (`0.794858`) on Person A's held-out-family protocol with 4 seeds. Result: **not passed**. Option A SAE `0.712220 ± 0.008536`; Option B LSTM AE `0.791779 ± 0.009721` (band ±0.009721, mean −0.00308). `gate_passed=false` in `exp_e104_heldout_gate.json`. No attack labels were used for selection or threshold. E105's complementarity fusion is separate and does not change this verdict (`gate_passed=false`), and E106's separate clean-protocol LSTM-VAE primary arm also fails (`0.787286 < 0.794858`).

**Q19. The LSTM AE beats the baseline in some seeds — why not report a pass?**
Seeds 0 and 1 are slightly above baseline (`0.7957`, `0.8059`) and seeds 2 and 3 are below (`0.7821`, `0.7835`). The gate uses the 4-seed mean and requires beating the baseline; a band straddling the baseline with a mean below it is not a pass. Selecting favourable seeds would be cherry-picking.

**Q20. So what is D1's answer?**
The clean gate rejects both neural arms. If one neural arm is carried forward as future work, it is **Option B (LSTM sequence AE)** — best standalone neural macro AUROC (E106's primary LSTM-VAE scores `0.7873`, below it), `7.97%` calibrated TPR, and it beats unigram on Hydra_FTP/Hydra_SSH — but it is **not promoted** to production, and the unigram baseline remains the strongest measured host detector on this protocol. The negative is recorded in the report and archive rather than hidden. E105 shows complementarity with a two-arm fusion, not a standalone neural pass; E106 shows the matched-budget clean VAE also failing at primary; the unigram baseline remains the strongest measured standalone host detector.

**Q21. Does the host negative invalidate the network pillar?**
No. They are separate data and protocols: the network pillar's positive result is `0.9996 ± 0.0001` mean ROC-AUC over seven held-out families with re-run baselines and external replication; the host pillar's negative is on ADFA-LD syscall traces with a weak frozen feature block and no rich telemetry. The honest conclusion is that network detection works strongly while host detection on ADFA-LD does not clear its gate.

**Q22. What would it take for host to pass?**
Richer host telemetry — eBPF/Linux traces with process names, syscall arguments, return values, thread IDs and timing — plus a converged-budget, benign-selected sequence/VAE evaluation and more data. E105 already tests a label-free two-arm fusion and finds complementarity (`0.8335`) but lower calibrated TPR than the LSTM alone; E106 tested a matched 20-epoch clean LSTM-VAE and it failed (`0.7873`), while its 30-epoch sensitivity (`0.8049`) was pre-registered non-deciding and pinned to the grid edge (`29/30` in 4/4). E107 then gave the VAE a 120-epoch early-stop ceiling: the mean `0.819835 ± 0.004947` beats unigram `0.794858` (`+0.024977`), but only 2/4 seeds early-stop before 120, so `converged_budget=false`, `grid_edge_truncated=true`, and `gate_passed=false`. E108 then tested a pre-registered benign-ECDF rank-max fusion of unigram and a fixed-120-epoch VAE (no early stopping, all seeds `120/120`; not a convergence claim): it passed its three-way complementarity gate at `0.859943 ± 0.001724`, beating unigram, same-run standalone VAE `0.819245` and E105 `0.833466`, but its calibrated TPR `6.03%` and PR-AUC `0.1070` still trail the standalone VAE (`10.67%`, `0.1220`). A fixed-FPR tail-preserving fusion/threshold rule and a new pre-registered wider/smoothed-convergence standalone VAE run remain open tests, while richer telemetry remains the main fix. More scorer tweaks or bottleneck changes will not fix the ADFA-LD signal gap; E99/E100/E96 measured that.

### Drift scope and engineering

**Q23. Does the drift monitor detect concept drift?**
No. It is a **saturation gauge**: a rolling-mean rise of +0.05 in the rank-normalised fused network score triggers `drift_detected`; the host version is wired with the same rule and tested with a synthetic +0.06 shift. On the network integration, Infiltration caused a transient `+0.055128` alarm that rolled out (`fused` final drift `0.032552`, stable); on host E103, benign split drift `+0.000257` stable, attack `+0.008601` stable, synthetic `+0.068601` alarms. It is not a distribution-shift test.

**Q24. Why were E03 MMD and E09 threshold re-pinning rejected?**
E03 showed MMD on scores/embeddings was measuring dataset/traffic differences, not environment drift (AUC below 0.5 on most attack families). E09 showed re-pinning the threshold under Gaussian noise moves the threshold correctly (`0.1324 → 0.1877`) but cannot repair destroyed ranking (`F1 0.4745 → 0.2549 → 0.2538`). These negative results bound the drift claim; D2 was dropped from the headline rather than overstated.

**Q25. Why is the host drift test only synthetic?**
DEEP-PC is Windows with no eBPF capture, and ADFA-LD has no temporal stream for real drift. E103 is explicitly a wiring test; stream 3 is labelled synthetic and the report makes no real-data host-drift claim. Deployment-specific baseline calibration is future work.

**Q26. How reproducible is this chapter?**
Every headline number is in a committed JSON under `experiments/E96_*` … `E108_*` with its script, and the model/feature fixes are in `capture/`/`detection/`/`harness/`. Environment (RTX 3090, CUDA, torch `2.11.0+cu128`) is recorded. Core commands appear in section 7. There are minor ~5e-6 platform-precision differences on the fresh unigram baseline rerun vs the old committed Person A artifact; both are disclosed and leave the verdict unchanged. E105, E106, E107 and E108 also document CUDA LSTM run-to-run variance; the conclusions are unchanged.

**Q27. What did E105 change, and why is it not a pass for the host neural model?**
E105 is a separate complementarity experiment under the same clean held-out protocol. A benign-only rank-average fusion of the unigram baseline and the LSTM AE reaches `0.833466 ± 0.003891` macro AUROC vs `0.794858` (delta `+0.038608`, 95% t-CI `[+0.032417, +0.044800]`, all four seeds above baseline), so the two arms are complementary. It does **not** pass E104's standalone-neural gate: the LSTM alone remains `0.791779 ± 0.009721` (< `0.794858`), E104 `gate_passed=false` is unchanged, and the fusion's calibrated TPR (`4.61%`) is lower than the standalone LSTM's (`7.47%`). No host model is promoted on E105.

**Q28. What did E106 add, and why does the 30-epoch VAE score above baseline not count as a pass?**
E106 is a separate pre-registered clean-protocol test of the LSTM-VAE candidate under the identical E104 protocol. The primary 20-epoch arm (budget-matched to E104 Option B) scores `0.787286 ± 0.008286` macro AUROC, below the fresh unigram baseline `0.794858` and below E104's plain LSTM AE (`0.791779`), so `gate_passed=false` and E104 is unchanged. The 30-epoch arm (matching E101's budget) scores `0.804889 ± 0.006526`, above baseline, but it was pre-registered as sensitivity-only and cannot decide the verdict; moreover all four of its best epochs sit at the grid edge (`29/30`), so the budget is truncated rather than converged. Reporting it as a pass would be cherry-picking an unfinished, non-deciding sensitivity arm. No host model is promoted.

**Q29. What did E107 add, and why does its 0.8198 macro AUROC not count as a gate pass?**
E107 is a separate pre-registered epoch-resolution test of the same LSTM-VAE under the exact E104/E106 clean protocol, with the E106 30-epoch beta ramp fixed for every epoch, `MAX_EPOCHS=120`, and benign-only early stopping (`PATIENCE=15`, `MIN_DELTA=0.001`) on deterministic reconstruction CE over the first 2,186 benign val traces. Its 4-seed mean macro AUROC is `0.819835 ± 0.004947`, above the fresh unigram baseline `0.794858` (`+0.024977`), so `mean_exceeds_unigram=true` and `primary_passed=true`; macro PR-AUC is `0.125773 ± 0.002683` and calibrated TPR is `10.96% ± 1.18%`. However, only 2 of 4 seeds early-stopped (seeds 1 and 2 at runs 95 and 101); seeds 0 and 3 ran all 120 epochs without the patience rule firing, so `converged_budget=false`, `grid_edge_truncated=true`, and the pre-registered rule (converged budget AND mean > unigram) gives `gate_passed=false`. The best epochs 108, 79, 85 and 118 are interior, but the pre-registered truncation definition is any seed that does not early-stop before the ceiling. E107's mean is therefore reported as a truncated-budget NEGATIVE, not a clean pass; E104/E106 remain unchanged and no model is promoted. A MiMo first run gave `0.818013 ± 0.003181` with 2/4 early-stopped; the committed main-agent rerun is `0.819835`, and the verdict is unchanged.

**Q30. What did E108 add, and why is its PASS only complementarity?**
E108 is a separate pre-registered clean-protocol follow-up to E105 under the identical E104–E107 held-out-family protocol. The fresh unigram baseline is bit-identical to E104 (`|diff| = 0`). The sequence arm uses the E107-recipe LSTM-VAE at a pre-registered **fixed** 120-epoch budget with no early stopping (all seeds `120/120`; best epochs `108/112/118/101`), so it is not a convergence claim and E107 remains NEGATIVE. Per-arm benign-empirical-CDF midranks are fitted only on the 4,372 benign val scores, and **PRIMARY rank-max fusion** `max(u_uni, u_vae)` (threshold = 99th percentile of fused benign val scores, `>=`) reaches 4-seed mean macro AUROC `0.859943 ± 0.001724`, beating fresh unigram `0.794858` (`+0.065085`), same-run standalone VAE `0.819245 ± 0.006719` (`+0.040698`), and E105's committed rank-average fusion `0.833466` (`+0.026477`), so all three gate conditions hold and `gate_passed=true`. Macro PR-AUC is `0.106996 ± 0.003322`, calibrated TPR `6.03% ± 1.99%`, benign FPR `1.0064%`; the secondary rank-average (`0.842711`), noisy-or (`0.849893`) and Fisher (`0.849893`, monotone-equivalent here) fusions were exploratory and did not decide the verdict. The PASS is complementarity/ranking only: rank-max beats unigram and E105 on PR-AUC and calibrated TPR, but both remain below the standalone VAE (`0.121996`, `10.67%`), so it does not dominate at the fixed-FPR operating point and is not a standalone-neural gate pass or production promotion. E104/E105/E106/E107 are unchanged, and because E108 uses the same ADFA-LD split it is a same-split follow-up, not independent validation.

---

## 7. Evidence index and reproduction

| ID | Folder | Verdict | Key artifact |
|---|---|---|---|
| E96 | `experiments/E96_host_sae_128d/` | NEGATIVE (reference checkpoint) | `exp_e96_sae_128d.json`, four bottleneck-4 checkpoints (bottleneck-8 ablation metrics in JSON), `detection/host_autoencoder_128d.pt` |
| E97 | `experiments/E97_host_baselines_128d/` | NEGATIVE | `exp_e97_baselines_128d.json` (IF/OCSVM grid, raw + scaled) |
| E98 | `experiments/E98_host_lstm_ae/` | PARTIAL | `exp_e98_lstm_ae.json`, per-seed checkpoints, mock 4/4 |
| E99 | `experiments/E99_host_scoring_variants/` | NEGATIVE | `exp_e99_scoring_variants.json` |
| E100 | `experiments/E100_host_row_normalisation/` | NEGATIVE | `exp_e100_row_normalisation.json` (both log arms) |
| E101 | `experiments/E101_host_lstm_vae/` | PARTIAL | `exp_e101_lstm_vae.json`, per-seed checkpoints, deterministic μ eval |
| E102 | `experiments/E102_host_evasion_sae/` | NEGATIVE | `exp_e102_host_evasion.json`, `harness/results/host_evasion_results.{csv,md}` |
| E103 | `experiments/E103_host_drift_monitor/` | PASS (wiring) | `exp_e103_host_drift.json`, `harness/results/host_drift_results.{json,md}` |
| E104 | `experiments/E104_host_heldout_gate/` | NEGATIVE (gate failed) | `exp_e104_heldout_gate.json` |
| E105 | `experiments/E105_host_fusion/` | PASS (complementarity only) | `exp_e105_host_fusion.json`; E104 standalone gate remains failed |
| E106 | `experiments/E106_host_lstm_vae_clean_gate/` | NEGATIVE (primary gate failed) | `exp_e106_host_lstm_vae_clean_gate.json`; 20-ep primary 0.787286 < unigram; 30-ep sensitivity at grid edge, non-deciding |
| E107 | `experiments/E107_host_lstm_vae_epoch_resolution/` | NEGATIVE (budget truncated) | `exp_e107_host_lstm_vae_epoch_resolution.json`; ≤120-ep mean 0.819835 > unigram but 2/4 early-stop → `converged_budget=false`, `gate_passed=false` |
| E108 | `experiments/E108_host_fusion_rankmax/` | PASS (rank-max fusion complementarity only) | `exp_e108_host_fusion_rankmax.json`; 0.859943 > unigram 0.794858, same-run VAE 0.819245, E105 0.833466; calibrated TPR 6.03%/PR-AUC 0.1070 still below standalone VAE |
| E23 | `experiments/E23_host_ae_hmm/` | PASS | 153-D count-AE/HMM reference (separate protocol) |
| E03/E09 | `experiments/E03_drift_mmd/`, `E09_drift_repin/` | NEGATIVE | drift bounds |
| E33/E34 | `experiments/E33_baselines/`, `E34_external_repl/` | CONTROL/PASS | network baselines/external replication |
| Harness | `harness/results/m5b_evasion.{json,md,csv}` | MEASURED | network evasion table |
| Drift | `docs/WEEK7_DRIFT_MONITOR.md`, `detection/week7_integration_results.json` | MEASURED | M6 wiring/saturation evidence |

Reproduction (repo root, Windows PowerShell):

```powershell
python experiments/E96_host_sae_128d/exp_e96_sae_128d.py
python experiments/E97_host_baselines_128d/exp_e97_baselines_128d.py
python experiments/E98_host_lstm_ae/exp_e98_lstm_ae.py
python experiments/E99_host_scoring_variants/exp_e99_scoring_variants.py
python experiments/E100_host_row_normalisation/exp_e100_row_normalisation.py
python experiments/E101_host_lstm_vae/exp_e101_lstm_vae.py
python experiments/E102_host_evasion_sae/exp_e102_host_evasion_sae.py
python experiments/E103_host_drift_monitor/exp_e103_host_drift.py
python experiments/E104_host_heldout_gate/exp_e104_heldout_gate.py
python experiments/E105_host_fusion/exp_e105_host_fusion.py
python experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.py
python experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.py
python experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.py
python -m pytest tests -q
```

Full host pillar summary: `docs/HOST_PILLAR_RESEARCH.md`. Resistance table: `harness/results/WEEK7_RESISTANCE_TABLE.md`. Week-7 validation snapshot with correction notice: `harness/results/WEEK7_VALIDATION_2026-11-27.md`.
