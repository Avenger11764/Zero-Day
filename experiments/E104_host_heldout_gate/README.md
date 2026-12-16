# E104 — Week-8 D1 held-out-family gate (clean, benign-only selection)

**Verdict:** **NEGATIVE** — the gate is **not met**. On Person A's held-out-family protocol, neither benign-only neural arm exceeds the unigram subspace baseline (macro AUROC 0.7949): the 128-D SAE scores 0.7122 ± 0.0085 and the LSTM sequence AE scores 0.7918 ± 0.0097. Record the host pillar as a measured negative for the Week-8 gate and do not promote either model on a gate-pass claim.

## Aim

The revised plan's Week-8 gate is: train the chosen host model on Person A's held-out protocol and **beat the unigram baseline** in macro AUROC with a 4-seed band. Decision D1 asked to compare:

- Option A: retrain on the frozen 128-D `HostFeatureVector` block;
- Option B: sequence autoencoder reading ordered syscall streams.

Previous evidence did not settle this cleanly:

- Person A's subsystem `detection/host_held_out_protocol.py` compares a unigram 50-D subspace detector (fresh macro AUROC 0.794858) with a rich 128-D SVD subspace detector (0.712815) — neither is a neural SAE or sequence AE.
- E96/E98's split protocol lets half the attack traces select the best epoch, so its higher test AUROC (LSTM AE 0.8116, SAE 0.7448) is not a clean zero-day held-out gate estimate.

This experiment trains both neural options from scratch using **only benign traces** for epoch selection and threshold calibration, then evaluates all 746 attacks across all six families against all 4,372 benign validation traces.

## Protocol (Person A held-out-family protocol)

- Train: 833 benign ADFA-LD traces only.
- Benign validation/calibration and benign negatives: all 4,372 `val_benign` traces.
- Attacks: all 746 held-out attack traces across six families — Adduser (91), Hydra_FTP (162), Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell (118).
- Threshold: 99th percentile of scores on the 4,372 benign validation traces; calibrated detection uses `>=` threshold (as in Person A's protocol), benign val FPR recorded.
- Macro AUROC: mean of per-family AUROCs computed against the 4,372 benign scores using `compute_roc_metrics` from `detection/host_held_out_protocol.py` (same metric implementation as the Person A baselines).
- **No attack labels used for epoch selection or threshold.**
- Seeds: 0, 1, 2, 3; mean ± population std (ddof=0). Device: CUDA, torch `2.11.0+cu128`; wall time ~59.8 s.

### Option A — 128-D SAE

- Frozen 128-D features (`HostFeatureExtractor` vocab 49 unigrams + 20 bigrams fitted on benign train; constant ADFA-LD context defaults).
- `HostScaler(log=True)` fitted on benign train only; `HostAutoencoder(128, bottleneck=4, hidden=64)`; full-batch Adam `lr=1e-3`, weight decay `1e-4`, MSE loss, up to 40 epochs.
- Epoch selection: lowest benign validation reconstruction MSE (all 4,372 benign val traces; no attacks). All four seeds selected epoch 39 and ran all 40 epochs.

### Option B — LSTM sequence AE

- Syscall-name tokens, vocab pinned on benign train (`V=150`, `unk_idx=50`, `vocab_size=151` incl. PAD), `max_len=200`, batch 32, Adam `lr=1e-3`, masked cross-entropy (`ignore_index=0`), 20 epochs, same `LSTMAutoencoder` as E98 (embed 32, hidden 64, latent 32).
- Epoch selection: lowest benign validation reconstruction CE on the first 2,186 benign validation traces only (no attacks). All four seeds selected epoch 19 and ran all 20 epochs.

## Results

### Subspace baselines (Person A protocol, fresh run)

| Baseline | Macro AUROC | Notes |
|---|---|---|
| Unigram 50-D subspace | **0.794858** | Gate baseline |
| Rich 128-D SVD subspace | 0.712815 | Macro TPR@1%FPR 1.43% |

The committed `detection/held_out_host_results.json` reports 0.794863 / 0.712816; the fresh rerun under current libraries differs by ~5e-6 (floating-point/platform precision). Conclusions are unchanged.

### Neural arms (4 seeds, mean ± ddof=0 std)

| Arm | Macro AUROC | Macro PR-AUC | Threshold | Benign val FPR | Macro calibrated TPR | Macro TPR@1%FPR (rank) |
|---|---|---|---|---|---|---|
| **A: 128-D SAE** | **0.7122 ± 0.0085** | 0.0520 ± 0.0017 | 0.132034 ± 0.019750 | 1.012% ± 0.010% | 0.23% ± 0.09% | 0.23% ± 0.09% |
| **B: LSTM sequence AE** | **0.7918 ± 0.0097** | 0.1046 ± 0.0140 | 3.940882 ± 0.158556 | 1.006% ± 0.000% | 7.97% ± 3.71% | 7.49% ± 3.48% |
| Unigram baseline | 0.7949 | — | — | — | — | — |

Per-seed macro AUROC:

| Seed | A: 128-D SAE | B: LSTM AE |
|---|---|---|
| 0 | 0.7010 | 0.7957 |
| 1 | 0.7107 | 0.8059 |
| 2 | 0.7250 | 0.7821 |
| 3 | 0.7123 | 0.7835 |

Per-family mean AUROC (4 seeds):

| Family | n | A: 128-D SAE | B: LSTM AE |
|---|---|---|---|
| Adduser | 91 | 0.8074 ± 0.0078 | 0.7749 ± 0.0113 |
| Hydra_FTP | 162 | 0.6052 ± 0.0123 | 0.8453 ± 0.0090 |
| Hydra_SSH | 176 | 0.5245 ± 0.0120 | 0.8387 ± 0.0077 |
| Java_Meterpreter | 124 | 0.8194 ± 0.0038 | 0.7427 ± 0.0158 |
| Meterpreter | 75 | 0.7456 ± 0.0116 | 0.7276 ± 0.0098 |
| Web_Shell | 118 | 0.7713 ± 0.0082 | 0.8215 ± 0.0096 |

## Gate decision

| Gate rule | Result |
|---|---|
| Mean macro AUROC > unigram baseline 0.794858 | **NOT MET** |
| A: 128-D SAE passes? | **No** (0.7122 < 0.7949) |
| B: LSTM sequence AE passes? | **No** (0.7918 < 0.7949; −0.0031) |
| Best neural arm by macro AUROC | **B: LSTM sequence AE** |
| Gate passed? | **No** |

Honest reading:

- The 128-D SAE fails by a wide margin (−0.083 macro AUROC) and is weakest on Hydra_SSH (0.5245) and Hydra_FTP (0.6052).
- The LSTM sequence AE is clearly the stronger neural arm: its mean macro AUROC is **0.0031 below** the unigram baseline, and its 4-seed band is ±0.0097. Two seeds (0.7957 and 0.8059) sit slightly above the baseline and two (0.7821 and 0.7835) below; the mean does not beat the baseline, and a band that straddles the baseline is not a pass. Calibrated detection at ~1% FPR is 7.97% macro TPR vs 0.23% for the SAE, so sequence order is the useful host signal even though its ranking still falls just short of the simple unigram subspace detector.
- **Do not quote E98's 0.8116 ± 0.0078 test AUROC as a held-out gate result.** E98 selected the best epoch using validation-attack AUROC on the split protocol; under clean benign-only selection on the full held-out attack set, the same architecture scores 0.7918 ± 0.0097 (E104). The difference (~0.020) is model-selection leakage, not a contradiction.
- Consequently, no neural host arm is promoted to Person C/D's alert path on a gate-pass claim; the host pillar is recorded as a measured negative at Week 8. The defensible thesis statement: on ADFA-LD under the frozen held-out-family protocol, a unigram count baseline (0.7949) beats both the 128-D contextual block (0.7122) and a sequence AE (0.7918), though the sequence AE is the best expected neural candidate if more host data (eBPF args/returns/timing) become available.

## Files

- Script: `experiments/E104_host_heldout_gate/exp_e104_heldout_gate.py`
- Raw JSON: `experiments/E104_host_heldout_gate/exp_e104_heldout_gate.json`
- Reused protocol code: `detection/host_held_out_protocol.py`
- Reference baselines artifact: `detection/held_out_host_results.json` (left untouched)
- Related experiments: E96 (split SAE), E98 (split LSTM AE), E101 (LSTM VAE, not gate-evaluated)

## Reproduce

```bash
python experiments/E104_host_heldout_gate/exp_e104_heldout_gate.py
```

Related: E96, E98, E101, `docs/report/Chapter_Model_Evaluation.md`.
