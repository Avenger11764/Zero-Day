# E106 — Pre-registered clean-gate test of the LSTM-VAE host candidate

**Verdict:** **NEGATIVE (primary gate NOT met).** Under the exact E104 clean held-out-family protocol, the pre-registered **PRIMARY** 20-epoch LSTM-VAE arm (budget-matched to E104 Option B's plain LSTM AE) reaches macro AUROC **0.787286 ± 0.008286**, below the fresh unigram baseline **0.794858** (deficit −0.007572) → `primary_passed=false`, `gate_passed=false`. The **SECONDARY** 30-epoch sensitivity arm (E101 budget) scores **0.804889 ± 0.006526**, above the unigram baseline, but it is sensitivity-only, cannot decide the verdict, and **all four of its best epochs pin to the grid edge (29/30)** — a truncated budget. E104's historical `gate_passed=false` is unchanged; passing E106 would not by itself promote a model to production, and this run does not pass anyway.

## Aim

E101 showed the LSTM-VAE improving on the plain LSTM AE **under the split protocol** (pooled test AUROC 0.8258 ± 0.0079), but that protocol lets validation attacks select the best epoch and reports pooled AUROC rather than clean held-out-family macro AUROC, so it is not a clean zero-day gate estimate; E101 explicitly was not gate-evaluated. E104's clean gate then tested the **plain** LSTM AE (Option B), which fell just short of the unigram baseline (0.791779 vs 0.794858). E106 is the missing test: **a pre-registered, separate clean-protocol gate for the LSTM-VAE candidate itself**, under the exact E104 protocol, with a budget-matched primary arm so the comparison to E104 Option B is fair.

E106 is a *new* experiment: it does not modify E104 or E105, and nothing here retroactively changes E104's historical gate result.

## Protocol (pre-registered, identical to E104)

- Train: 833 benign ADFA-LD traces only.
- Benign validation/calibration/eval: all 4,372 `val_benign` traces.
- Attacks: all 746 held-out attack traces across six families — Adduser (91), Hydra_FTP (162), Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell (118).
- **No attack labels for epoch selection or threshold.**
- Tokens: syscall **names**, vocab pinned from benign train via `pin_vocab` (`V=150`, `unk_idx=50`, `vocab_size=151` incl. PAD), `max_len=200`, batch 32, Adam `lr=1e-3`.
- Model: `LSTMVAE(vocab_size=151, embed_dim=32, hidden=64, latent=16)` imported from `detection/exp_host_lstm_vae.py`; loss = reconstruction CE + `β·KL` with the E101 beta ramp `β = β_max · min(1, (ep+1) / max(1, epochs//2))`, `β_max=0.5`.
- Epoch selection: lowest mean benign reconstruction CE on the **first 2,186** `val_benign` traces only (deterministic slice, strict `<` keeps the earlier epoch); best state restored before final scoring.
- Evaluation: deterministic **μ decode** via `score_seqs` / `model.recon_error` (no latent sampling); all 4,372 benign val and all 746 attacks scored after restoring the best state.
- Threshold: 99th percentile of the 4,372 benign val scores; detection flag uses `>=`; benign val FPR recorded.
- Macro AUROC: mean of six per-family AUROCs computed against all 4,372 benign val scores with `compute_roc_metrics` (same `evaluate_family_metrics` logic as E104/E105).
- Seeds 0,1,2,3; `set_seed(sd)` from `detection.host_ae` **before** DataLoader and model creation; DataLoader `shuffle=True`; mean ± population std (ddof=0). Device: CUDA, torch `2.11.0+cu128`; wall time **110.6 s**.

**Arms (pre-registered):**

- **PRIMARY (decides the verdict): 20 epochs**, budget-matched to E104 Option B's plain LSTM AE. Passes iff 4-seed mean macro AUROC > fresh unigram macro AUROC 0.7948576439762051.
- **SECONDARY sensitivity only (cannot decide the verdict): 30 epochs** (the E101 budget; same ramp with `epochs//2 = 15`). Reported separately, including whether best epochs pin to the grid edge (`best_epoch == epochs-1`).

**Fresh unigram baseline (verified):** 128-D `HostFeatureVector` (vocab fitted on benign-train syscall names), first 50 dims, `BenignSubspaceAnomalyDetector(n_components=8)` fitted on benign train, scored on benign val + all attacks. Fresh macro AUROC = **0.7948576439762051**, bit-identical to E104 (|diff| = 0.0 ≤ 1e-5, `matched=true` in the JSON `reproducibility` block).

**Run-to-run note:** CUDA LSTM training is not bit-reproducible even with the fixed seed recipe (see E105). A first run of this script gave PRIMARY 0.786262 ± 0.006092 and SECONDARY 0.806090 ± 0.009092; the committed run (main-agent verification run) gives PRIMARY 0.787286 ± 0.008286 and SECONDARY 0.804889 ± 0.006526. The verdict is unchanged across both runs (primary below unigram; secondary above but sensitivity-only and at the grid edge); exact values vary at roughly the 0.001–0.005 macro-AUROC level. The committed JSON is the second run.

## Results

### Main table (macro over six families, 4 seeds mean ± ddof=0 std)

| Arm | Macro AUROC | Macro PR-AUC | Threshold | Benign val FPR | Macro calibrated TPR | Macro TPR@1%FPR |
|---|---|---|---|---|---|---|
| Unigram 50-D subspace (fresh, deterministic) | **0.794858** | 0.081137 | 0.014286 | 1.0064% | 1.2839% | 1.2839% |
| **PRIMARY: LSTM-VAE, 20 epochs** | **0.787286 ± 0.008286** | 0.100730 ± 0.009015 | 4.039872 ± 0.212562 | 1.0064% ± 0.0000% | 5.9531% ± 2.8604% | 5.9294% ± 2.8489% |
| SECONDARY (sensitivity): LSTM-VAE, 30 epochs | 0.804889 ± 0.006526 | 0.119890 ± 0.005823 | 3.623346 ± 0.052675 | 1.0064% ± 0.0000% | 11.6555% ± 2.0863% | 11.5066% ± 2.1291% |
| *Reference:* E104 clean plain LSTM AE (20 ep) | *0.791779 ± 0.009721* | *0.104641 ± 0.014009* | *3.940882 ± 0.158556* | *1.006% ± 0.000%* | *7.97% ± 3.71%* | *7.49% ± 3.48%* |

Per-seed detail:

| Seed | Primary best ep | Primary macro AUROC | Primary thr | Primary cal. TPR | Secondary best ep | Secondary macro AUROC | Secondary thr | Secondary cal. TPR |
|---|---|---|---|---|---|---|---|---|
| 0 | 19/20 (edge) | 0.798580 | 3.877533 | 6.93% | 29/30 (edge) | 0.812201 | 3.607395 | 12.95% |
| 1 | 19/20 (edge) | 0.787776 | 4.144537 | 8.41% | 29/30 (edge) | 0.808504 | 3.677147 | 12.99% |
| 2 | 19/20 (edge) | 0.787616 | 3.802477 | 7.38% | 29/30 (edge) | 0.804121 | 3.544282 | 8.05% |
| 3 | 19/20 (edge) | 0.775172 | 4.334940 | 1.09% | 29/30 (edge) | 0.794730 | 3.664559 | 12.64% |
| **mean ± std** | 19.0 ± 0.0 | **0.787286 ± 0.008286** | 4.039872 ± 0.212562 | 5.95% ± 2.86% | 29.0 ± 0.0 | **0.804889 ± 0.006526** | 3.623346 ± 0.052675 | 11.66% ± 2.09% |

All four seeds in **both** arms ran every epoch (`epochs_run` = 20 / 30) and all eight best epochs sit at the grid edge (`best_epoch_at_grid_edge_count` = 4/4 in each arm). Mean best benign-val CE: primary 1.5771 ± 0.0360, secondary 1.4356 ± 0.0215; mean final train loss: primary 1.4848, secondary 1.3277; final β = 0.5 everywhere.

### Per-family AUROC (unigram deterministic; VAE arms = 4-seed mean ± std)

| Family | n | Unigram 50-D | PRIMARY: VAE 20 ep | SECONDARY: VAE 30 ep |
|---|---|---|---|---|
| Adduser | 91 | 0.888363 | 0.765025 ± 0.008442 | 0.780279 ± 0.007709 |
| Hydra_FTP | 162 | 0.697203 | 0.840960 ± 0.009061 | 0.858788 ± 0.006763 |
| Hydra_SSH | 176 | 0.646849 | 0.840528 ± 0.006779 | 0.852586 ± 0.006919 |
| Java_Meterpreter | 124 | 0.864148 | 0.746214 ± 0.011847 | 0.768433 ± 0.009091 |
| Meterpreter | 75 | 0.843846 | 0.717743 ± 0.009174 | 0.738907 ± 0.005090 |
| Web_Shell | 118 | 0.828737 | 0.813247 ± 0.006452 | 0.830341 ± 0.005256 |

The family pattern matches E104/E105: the sequence model is strong on Hydra_SSH/Hydra_FTP (where the unigram arm is weak) and weak on Java_Meterpreter/Meterpreter/Adduser (where the unigram arm is strong).

## Gate decision

| Gate rule (pre-registered) | Result |
|---|---|
| Primary (20-epoch LSTM-VAE) mean macro AUROC > fresh unigram 0.794858 | 0.787286 > 0.794858 → **NO** (−0.007572) |
| Primary passed? | **No** |
| Secondary (30-epoch, sensitivity only) mean > unigram | 0.804889 > 0.794858 (reported; does **not** decide the verdict) |
| `gate_passed` (= primary only) | **False** |
| Fresh unigram matches E104 within 1e-5 | **Yes** (|diff| = 0.0) |
| Best epochs at grid edge | Primary 4/4 at 19/20; Secondary 4/4 at 29/30 |

## Honest reading

- **The primary gate fails, and this is the verdict.** The budget-matched 20-epoch LSTM-VAE (0.787286 ± 0.008286) is *below* both the unigram baseline (0.794858) and E104's plain LSTM AE reference under the same budget (0.791779 ± 0.009721). On this protocol the variational objective does not help at 20 epochs — if anything it costs ~0.0045 macro AUROC versus the plain AE — though the seed bands overlap and run-to-run CUDA nondeterminism (documented in E105 and above) means the AE-vs-VAE gap at equal budget should not be over-read.
- **The secondary arm's apparent pass does not rescue the verdict, for two independent reasons.** (1) It was pre-registered as sensitivity-only and cannot decide the gate. (2) Its best epochs pin to the grid edge in 4/4 seeds (29/30), so the 30-epoch budget is *truncated*, not converged: by the archive's standing rule a parameter pinned at the edge of a sweep has not been tested, it has been cut off. The 30-epoch number (0.804889) is a truncated-budget sensitivity estimate from an unfinished trajectory, not a settled result; a wider epoch grid would be needed before treating it as evidence (and whether further training improves or degrades macro AUROC is untested).
- **Calibrated-TPR caveat:** both arms flag ~1.0% of benign val by construction (99th-percentile threshold), and calibrated TPR is noisy across seeds (primary 1.09%–8.41%; secondary 8.05%–12.99%). Ranking metrics (AUROC) are the pre-registered decision statistic; the calibrated numbers are reported honestly but with n=4 seed spread they should not be quoted to one decimal place as stable.
- **Do not quote E101's 0.8258 ± 0.0079 test AUROC as a held-out gate result.** E101 used the split protocol where validation attacks selected the best epoch and reported *pooled* test AUROC; E106 uses the clean all-benign-val/all-attack protocol and reports *macro* AUROC over six families. The two numbers therefore differ in protocol, model-selection information, and aggregation, and the ~0.039 gap cannot be attributed to a single cause. The clean, comparable numbers are E104's plain LSTM AE (0.791779) and E106's primary LSTM-VAE (0.787286).
- **E104 is untouched.** E104's historical `gate_passed=false` stands; E106 is a new clean-protocol test of a new candidate arm and, even had it passed, would not by itself promote a model to production. The defensible thesis statement is unchanged in kind: on ADFA-LD under the frozen held-out-family protocol, the unigram count baseline (0.7949) still beats every standalone benign-only neural arm measured so far — plain AE 0.7918 (E104), LSTM-VAE 20 ep 0.7873 (E106) — while the promising directions remain the benign-calibrated fusion (E105, 0.8335) and, tentatively, a longer-budget VAE that has not yet been run to convergence on this protocol.

## Files

- Script: `experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.py`
- Raw JSON: `experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.json`
- This README: `experiments/E106_host_lstm_vae_clean_gate/README.md`
- Reused (untouched) code: `detection/exp_host_lstm_vae.py` (`LSTMVAE`), `detection/exp_host_lstm_ae.py` (`name_seq`, `pad_seqs`, `tokens_to_ids`, `score_seqs`), `detection/host_held_out_protocol.py` (`compute_roc_metrics`, `BenignSubspaceAnomalyDetector`), `detection/host_features.py`, `detection/host_ae.py` (`set_seed`), `capture/host_feature_extractor.py`
- References (read-only, untouched): `experiments/E104_host_heldout_gate/exp_e104_heldout_gate.json`, `experiments/E101_host_lstm_vae/exp_e101_lstm_vae.json`
- No checkpoints are written; no `detection/*.pt` or E101 checkpoint is created or overwritten.

## Reproduce

```bash
.\venv\Scripts\python.exe experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.py
```

Takes ~111 s on CUDA (torch 2.11.0+cu128). The script prints the E104/E101 reference numbers, the fresh-unigram reproduction check, per-seed metrics for both arms (including grid-edge flags), the final gate line, and writes `exp_e106_host_lstm_vae_clean_gate.json`. CUDA LSTM training is not bit-reproducible even with the fixed seed recipe (see E105 and the run-to-run note above): exact per-seed values may vary at roughly the 0.001–0.005 macro-AUROC level run to run; the gate conclusion here (primary below baseline by ~0.0076) should be re-checked if reruns move the mean across the baseline.

Related: E101 (split-protocol VAE), E104 (clean gate, plain LSTM AE, failed), E105 (fusion, passed complementarity), E96/E98 (split AE), `docs/report/Chapter_Model_Evaluation.md`.
