# E107 — Epoch-resolution test of the LSTM-VAE host candidate (bounded early stopping)

**Verdict:** **NEGATIVE (budget not converged — gate NOT met).** Under the exact E104/E106 clean held-out-family protocol, the pre-registered **PRIMARY** LSTM-VAE arm (E106 30-epoch beta ramp fixed for every epoch, up to `MAX_EPOCHS=120` with bounded early stopping `PATIENCE=15`, `MIN_DELTA=0.001`) reaches macro AUROC **0.819835 ± 0.004947**, *above* the fresh unigram baseline **0.794858** (+0.024977) — but only **2 of 4 seeds early-stopped**; seeds 0 and 3 ran all 120 epochs without the patience rule firing, so the budget is **truncated** (`grid_edge_truncated=true`, `converged_budget=false`). The pre-registered rule requires *both* a converged budget and mean > unigram, so `primary_passed=true`, `gate_passed=false`. E104's historical `gate_passed=false` and E106's `gate_passed=false` are unchanged; passing E107 would not by itself promote a model to production, and this run does not pass anyway.

## Aim

E106's PRIMARY 20-epoch LSTM-VAE fell short of the unigram baseline (0.787286 vs 0.794858), while its SECONDARY 30-epoch sensitivity arm scored higher (0.804889) **but pinned to the grid edge in 4/4 seeds (epoch 29/30)** — a truncated, unfinished trajectory, not a settled result. E107 is the pre-registered follow-up: give the same recipe a much longer budget (`MAX_EPOCHS=120`) with **bounded early stopping on benign-only validation CE** so a converged run can be distinguished from a cut-off one, and gate it under the same clean protocol.

E107 is a *new* experiment: it does not modify E104, E105 or E106, and nothing here retroactively changes their historical gate results.

## Protocol (pre-registered, identical to E104/E106)

- Train: 833 benign ADFA-LD traces only.
- Benign validation/calibration/eval: all 4,372 `val_benign` traces.
- Attacks: all 746 held-out attack traces across six families — Adduser (91), Hydra_FTP (162), Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell (118).
- **No attack labels for early stopping, model selection, or threshold.**
- Tokens: syscall **names**, vocab pinned from benign train via `pin_vocab` (`V=150`, `unk_idx=50`, `vocab_size=151` incl. PAD), `max_len=200`, batch 32, Adam `lr=1e-3`.
- Model: `LSTMVAE(vocab_size=151, embed_dim=32, hidden=64, latent=16)` imported from `detection/exp_host_lstm_vae.py`; loss = reconstruction CE + `β·KL` with the **beta ramp fixed at the E106 30-epoch secondary schedule for every epoch**: `β = 0.5 · min(1.0, (ep+1) / 15.0)` (reaches 0.5 at epoch 15 and stays 0.5; deliberately **not** rescaled to 120 epochs).
- Early stopping / best-state selection: deterministic reconstruction CE on the **first 2,186** `val_benign` traces only (same slice as E104/E106). An epoch is a qualifying improvement iff `val_ce < best_val_ce − MIN_DELTA`; on improvement save the best state (CPU clone), set the best epoch, reset patience to 0; otherwise increment patience; stop when `patience ≥ PATIENCE` after completing that epoch's validation. Best state always restored before final scoring.
- **Pre-registered constants (fixed before the run): `MAX_EPOCHS = 120`, `PATIENCE = 15`, `MIN_DELTA = 0.001`.**
- Evaluation: deterministic **μ decode** via `score_seqs` / `model.recon_error` (no latent sampling); all 4,372 benign val and all 746 attacks scored after restoring the best state.
- Threshold: 99th percentile of the 4,372 benign val scores; detection flag uses `>=`; benign val FPR recorded.
- Macro AUROC: mean of six per-family AUROCs computed against all 4,372 benign val scores with `compute_roc_metrics` (same `evaluate_family_metrics` logic as E104/E105/E106).
- Seeds 0,1,2,3; `set_seed(sd)` from `detection.host_ae` **before** DataLoader and model creation; DataLoader `shuffle=True`; mean ± population std (ddof=0). Device: CUDA, torch `2.11.0+cu128`; wall time **242.4 s**.

**Fresh unigram baseline (verified):** 128-D `HostFeatureVector` (vocab fitted on benign-train syscall names), first 50 dims, `BenignSubspaceAnomalyDetector(n_components=8)` fitted on benign train, scored on benign val + all attacks. Fresh macro AUROC = **0.7948576439762051**, bit-identical to E104 (|diff| = 0.0 ≤ 1e-5, `matched=true` in the JSON `reproducibility` block).

**Run-to-run note:** CUDA LSTM training is not bit-reproducible even with the fixed seed recipe (see E105). Exact per-seed values may vary at roughly the 0.001–0.005 macro-AUROC level run to run, and the exact seeds that trigger early stopping can swap. A MiMo first run gave mean **0.818013 ± 0.003181** with 2/4 early-stopped (seeds 2, 3), best epochs 116/118/96/103, and epochs run 120/120/112/119; the main-agent verification rerun committed in the JSON gave mean **0.819835 ± 0.004947** with 2/4 early-stopped (seeds 1, 2), best epochs 108/79/85/118, and epochs run 120/95/101/120. The verdict is unchanged across both runs (mean > unigram, but budget not converged → gate failed); the committed JSON is the main-agent rerun.

## Results

### Main table (macro over six families, 4 seeds mean ± ddof=0 std)

| Arm | Macro AUROC | Macro PR-AUC | Threshold | Benign val FPR | Macro calibrated TPR | Macro TPR@1%FPR |
|---|---|---|---|---|---|---|
| Unigram 50-D subspace (fresh, deterministic) | **0.794858** | 0.081137 | 0.014286 | 1.0064% | 1.2839% | 1.2839% |
| *Reference:* E104 clean plain LSTM AE (20 ep) | *0.791779 ± 0.009721* | *0.104641 ± 0.014009* | *3.940882 ± 0.158556* | *1.006% ± 0.000%* | *7.97% ± 3.71%* | *7.49% ± 3.48%* |
| *Reference:* E106 PRIMARY LSTM-VAE (20 ep) | *0.787286 ± 0.008286* | *0.100730 ± 0.009015* | *4.039872 ± 0.212562* | *1.0064% ± 0.0000%* | *5.95% ± 2.86%* | *5.93% ± 2.85%* |
| *Reference:* E106 SECONDARY sensitivity (30 ep) | *0.804889 ± 0.006526* | *0.119890 ± 0.005823* | *3.623346 ± 0.052675* | *1.0064% ± 0.0000%* | *11.66% ± 2.09%* | *11.51% ± 2.13%* |
| **E107: LSTM-VAE, ≤120 ep + early stopping** | **0.819835 ± 0.004947** | 0.125773 ± 0.002683 | 3.667159 ± 0.049365 | 1.0121% ± 0.0099% | 10.96% ± 1.18% | 10.91% ± 1.18% |

Per-seed detail (E107, committed main-agent rerun):

| Seed | Best ep | Epochs run | Early stopped | Macro AUROC | Threshold | Cal. TPR | Best benign val CE |
|---|---|---|---|---|---|---|---|
| 0 | 108 | 120/120 | **No (truncated)** | 0.812444 | 3.599956 | 11.08% | 1.208716 |
| 1 | 79 | 95/120 | Yes | 0.818695 | 3.693807 | 11.19% | 1.235160 |
| 2 | 85 | 101/120 | Yes | 0.822430 | 3.644432 | 12.44% | 1.226106 |
| 3 | 118 | 120/120 | **No (truncated)** | 0.825771 | 3.730442 | 9.14% | 1.205798 |
| **mean ± std** | 97.5 ± 16.04 | 109.0 ± 11.20 | 2/4 | **0.819835 ± 0.004947** | 3.667159 ± 0.049365 | 10.96% ± 1.18% | 1.218945 ± 0.012162 |

Budget behaviour: seeds 1 and 2 triggered the patience rule (patience ≥ 15 after the epoch's validation) at epochs 95 and 101; seeds 0 and 3 reached `MAX_EPOCHS=120` with patience still < 15 — their benign-val CE kept making qualifying improvements (`> 0.001`) often enough within every 15-epoch window, so the stop never fired and the trajectory is unfinished. No seed's *best* epoch sits at the literal grid edge (`best_epoch_at_grid_edge_count = 0/4`; best epochs 79–118), but by definition `grid_edge_truncated = not early_stopped` is **true for seeds 0 and 3**. Mean final train loss 1.0001 ± 0.0365; final β = 0.5 everywhere (ramp saturated from epoch 15).

### Per-family AUROC (unigram deterministic; E107 = 4-seed mean ± std; references = 4-seed means)

| Family | n | Unigram 50-D | E107: VAE ≤120 ep | *E104 LSTM AE 20 ep* | *E106 VAE 20 ep* | *E106 VAE 30 ep* |
|---|---|---|---|---|---|---|
| Adduser | 91 | 0.888363 | 0.782758 ± 0.008969 | *0.774903* | *0.765025* | *0.780279* |
| Hydra_FTP | 162 | 0.697203 | 0.870470 ± 0.004083 | *0.845274* | *0.840960* | *0.858788* |
| Hydra_SSH | 176 | 0.646849 | 0.860456 ± 0.004329 | *0.838655* | *0.840528* | *0.852586* |
| Java_Meterpreter | 124 | 0.864148 | 0.798364 ± 0.005831 | *0.742698* | *0.746214* | *0.768433* |
| Meterpreter | 75 | 0.843846 | 0.756857 ± 0.007225 | *0.727633* | *0.717743* | *0.738907* |
| Web_Shell | 118 | 0.828737 | 0.850104 ± 0.004829 | *0.821511* | *0.813247* | *0.830341* |

The family pattern matches E104/E105/E106: the sequence model is strong on Hydra_SSH/Hydra_FTP (where the unigram arm is weak) and weaker on Adduser/Meterpreter/Java_Meterpreter (where the unigram arm is strong). E107 improves over E106's arms on **every** family, most visibly Java_Meterpreter (0.798 vs 0.746/0.768) and Meterpreter (0.757 vs 0.718/0.739), though Adduser and Meterpreter remain below the unigram arm.

## Gate decision

| Gate rule (pre-registered) | Result |
|---|---|
| (a) All 4 seeds early-stopped before `MAX_EPOCHS=120` (`converged_budget`) | 2/4 early-stopped; seeds 0, 3 ran 120/120 → **NO** |
| (b) 4-seed mean macro AUROC > fresh unigram 0.794858 | 0.819835 > 0.794858 → **YES** (+0.024977) |
| `mean_exceeds_unigram` / `primary_passed` | **True** |
| `converged_budget` | **False** |
| `grid_edge_truncated` (any seed hit `MAX_EPOCHS` without early stopping) | **True** (seeds 0, 3) |
| `n_seeds_early_stopped` | 2 |
| `gate_passed` (= converged budget AND mean > unigram) | **False** — budget truncated regardless of the macro AUROC |
| Fresh unigram matches E104 within 1e-5 | **Yes** (|diff| = 0.0) |

## Honest reading

- **The gate fails on the budget condition, and that is the verdict — even though the number looks good.** The 4-seed mean 0.819835 beats the unigram baseline by +0.0250 and also beats every clean-protocol reference (E104 LSTM AE 0.791779, E106 primary 0.787286, E106 secondary 0.804889). But two seeds never converged within 120 epochs, so by the standing archive rule (a parameter pinned at the edge of a sweep has not been tested, it has been cut off) the mean is a **truncated-budget estimate from unfinished trajectories**. The pre-registered rule anticipated exactly this and forces `gate_passed=false`; the numeric mean is reported honestly but labelled truncated.
- **The truncated seeds are not literal best-epoch-at-edge cases.** Their best epochs (108, 118) are inside the grid and the benign-val CE is fluctuating in a shallow plateau (~1.20–1.24) rather than climbing, so 120 epochs may be *close* to enough — but "close" is not "converged", and whether epochs 120+ would improve or degrade macro AUROC is untested. A wider budget (e.g. `MAX_EPOCHS=200+`) or a looser pre-registered `MIN_DELTA` would be the honest next step, as a new pre-registered experiment — E107's constants are fixed and cannot be relaxed post hoc.
- **Calibrated-TPR caveat:** the threshold flags ~1.0% of benign val by construction; calibrated TPR 9.14%–12.44% across seeds is tighter than E106's spread but still a 4-seed band — ranking metrics (AUROC) remain the pre-registered decision statistic.
- **Comparability:** E107 shares E104/E106's protocol, tokens, model, threshold and aggregation, so the clean comparable numbers are unigram 0.794858, plain LSTM AE 0.791779 (E104), LSTM-VAE 20 ep 0.787286 (E106 primary), LSTM-VAE 30 ep 0.804889 (E106 secondary, truncated), and LSTM-VAE ≤120 ep 0.819835 (E107, truncated). The apparent jump from ~0.79–0.80 to 0.820 should be attributed to the longer budget **and** is not yet a converged measurement; it also must not be compared directly to E101's split-protocol 0.8258 pooled test AUROC (different protocol, different aggregation).
- **E104 and E106 are untouched.** E104's historical `gate_passed=false` and E106's `gate_passed=false` stand; E107 is a new candidate test and, even had it passed, would not by itself promote a model to production. The defensible thesis statement is updated in one respect only: a longer-budget benign-only LSTM-VAE *promises* to clear the unigram baseline on this protocol (0.820 vs 0.795, all six families individually tracked), but that promise is not yet gate-grade until a converged run confirms it.

## Files

- Script: `experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.py`
- Raw JSON: `experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.json`
- This README: `experiments/E107_host_lstm_vae_epoch_resolution/README.md`
- Reused (untouched) code: `detection/exp_host_lstm_vae.py` (`LSTMVAE`), `detection/exp_host_lstm_ae.py` (`name_seq`, `pad_seqs`, `tokens_to_ids`, `score_seqs`), `detection/host_held_out_protocol.py` (`compute_roc_metrics`, `BenignSubspaceAnomalyDetector`), `detection/host_features.py`, `detection/host_ae.py` (`set_seed`), `capture/host_feature_extractor.py`
- References (read-only, untouched): `experiments/E104_host_heldout_gate/exp_e104_host_heldout_gate.json`, `experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.json`
- No checkpoints are written; no `detection/*.pt` or E101 checkpoint is created or overwritten.

## Reproduce

```bash
.\venv\Scripts\python.exe experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.py
```

Takes ~242 s on CUDA (torch 2.11.0+cu128; up to 4 × 120 epochs with per-epoch validation). The script prints the E104/E106 reference numbers, the fresh-unigram reproduction check, per-seed metrics (best epoch, epochs run, early-stopped flag, macro AUROC), the final gate line, and writes `exp_e107_host_lstm_vae_epoch_resolution.json`. CUDA LSTM training is not bit-reproducible even with the fixed seed recipe (see E105): exact per-seed values — including which seeds converge within 120 epochs — may vary run to run; the gate conclusion here (2/4 seeds truncated → budget not converged) should be re-checked on reruns.

Related: E101 (split-protocol VAE), E104 (clean gate, plain LSTM AE, failed), E105 (fusion, passed complementarity), E106 (clean VAE gate, primary failed / secondary truncated), E96/E98 (split AE), `docs/report/Chapter_Model_Evaluation.md`.
