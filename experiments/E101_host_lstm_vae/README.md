# E101 — LSTM variational autoencoder on syscall sequences (4 seeds, deterministic eval)

**Verdict:** **PARTIAL** — the LSTM-VAE improves on the plain LSTM AE under the split protocol (test AUROC 0.8258 ± 0.0079) and flags the mock trace in 4/4 seeds, but its epoch budget ends at the grid edge (27–29 of 30) and it was not evaluated on the clean held-out gate; not promoted.

## Aim

VLRAE4ID (2024) reports higher AUC with an LSTM variational autoencoder plus static features than with a plain LSTM AE. This experiment tests the variational term alone on dynamic syscall sequences so the delta versus the plain LSTM AE (E98) is attributable.

The branch script had three defects that made its earlier `val 0.784 / test 0.789` result unreliable:

1. no seed control;
2. a global attack permutation split, inconsistent with E96/E98;
3. `recon_error()` sampled `z = μ + σ·randn()` during every evaluation call, so validation/test scores were stochastic from call to call.

It also used numeric syscall vocab keys (breaking name-based mock scoring) and `max_len=400`, whereas E98 used `max_len=200`, confounding the VAE-vs-AE comparison. This rebuild fixes all of these:

- tokens are syscall **names**, vocab pinned on benign train only (`V=150`, `unk_idx=50`, `vocab_size=151` including PAD=0);
- `max_len=200` to match E98;
- training samples `z` with reparameterisation; **evaluation is deterministic**, decoding `μ` directly (`eval_uses_mu=true`, verified identical score on repeated checkpoint scoring).

## Protocol

- Split: `split_traces(traces, seed=0)` — 833 benign train; val 2,186 benign + 372 attacks; test 2,186 benign + 374 attacks.
- Model: `LSTMVAE(vocab_size=151, embed_dim=32, hidden=64, latent=16)`, teacher-forced decoder, masked cross-entropy (`ignore_index=0`).
- Training: Adam `lr=1e-3`, batch 32, 30 epochs, seeds 0–3, `set_seed(seed)` before model/DataLoader creation. Loss = reconstruction CE + `β·KL`, with `β = β_max · min(1, (epoch+1)/(epochs//2))`, `β_max=0.5`.
- Model selection: best validation AUROC (strict `>`, earlier epoch); as in E98 this uses attack validation AUROC (split protocol, not the clean held-out gate).
- Threshold: 99th percentile of benign validation deterministic CE scores after restoring best state; strict `>`.
- Mock transfer: three JSONL traces scored with each seed's checkpoint and deterministic `μ` decoding.
- Mean ± population std (ddof=0).

## Results (4 seeds)

| Metric | Value |
|---|---|
| Val AUROC | 0.8089 ± 0.0084 |
| Test AUROC | 0.8258 ± 0.0079 |
| Threshold (CE) | 3.6287 ± 0.0633 |
| Test benign FPR | 0.96% ± 0.14% |
| Test attack recall | 10.29% ± 1.83% (mean 38.5/374) |

Per-seed detail:

| Seed | Best epoch | Val AUROC | Test AUROC | Threshold | Test benign flagged | Test attacks flagged (recall) |
|---|---|---|---|---|---|---|
| 0 | 29 | 0.8191 | 0.8346 | 3.629298 | 18/2186 | 35/374 (9.36%) |
| 1 | 29 | 0.8102 | 0.8292 | 3.674008 | 21/2186 | 45/374 (12.03%) |
| 2 | 27 | 0.8106 | 0.8262 | 3.525398 | 26/2186 | 29/374 (7.75%) |
| 3 | 29 | 0.7958 | 0.8132 | 3.686254 | 19/2186 | 45/374 (12.03%) |

Every seed flagged 22/2,186 benign validation traces (1.0%).

### Mock transfer

| Trace variant | Mean CE score ± std | Mean threshold | Flagged seeds | Records used |
|---|---|---|---|---|
| `original_kill_chain` | 6.7026 ± 0.4028 | 3.6287 | **4/4** | 167/167 |
| `feature_padding_variant` | 8.2146 ± 0.2762 | 3.6287 | **4/4** | 200/337 |
| `timing_morph_variant` | 6.7026 ± 0.4028 | 3.6287 | **4/4** | 167/167 |

Timing scores equal original because only timestamps change while syscall order is unchanged; padding increases error and stays flagged. The JSON verdict string: `Baseline detected in all 4 seeds; evasion variants flagged 4/4 (padding) and 4/4 (timing).`

## Interpretation

- **Comparing to E98 plain LSTM AE** (20 epochs, max_len 200, same tokens/split): VAE test AUROC 0.8258 ± 0.0079 vs AE 0.8116 ± 0.0078, and calibrated recall 10.3% ± 1.8% vs 5.9% ± 4.6%. The VAE band is also tighter (AE had seed 2 peaking at epoch 1 with 0.53% recall). This is a modest mean improvement (+0.014 AUROC) on one split protocol.
- **Do not overclaim the VAE gain.** Both the AE and VAE budgets end at or near their grid edge (AE best epoch 19/20 for seeds 0,1,3; VAE 27–29/30). The archive's standing rule is that a parameter pinned to the edge of a sweep has not been tested, it has been truncated. The VAE-vs-AE comparison used different epoch budgets (30 vs 20), so the delta is not budget-matched.
- The clean held-out-family gate (E104) evaluated the plain LSTM AE, not this VAE: with benign-only epoch selection the AE reaches macro AUROC 0.7918 ± 0.0097, still below the unigram baseline 0.7949. The VAE remains a split-protocol candidate only and is not promoted. A fair promotion test would require benign-only selection and a wider epoch grid on the held-out protocol.

## Files

- Script: `experiments/E101_host_lstm_vae/exp_e101_lstm_vae.py`
- Implementation: `detection/exp_host_lstm_vae.py`
- Raw JSON: `experiments/E101_host_lstm_vae/exp_e101_lstm_vae.json`
- Per-seed checkpoints: `experiments/E101_host_lstm_vae/ckpt_seed0.pt` … `ckpt_seed3.pt`
- Canonical seed-0 checkpoint: `detection/host_lstm_vae.pt`

## Reproduce

```bash
python experiments/E101_host_lstm_vae/exp_e101_lstm_vae.py
```

Related: E98 (plain LSTM AE), E96 (SAE), E104 (clean held-out gate).
