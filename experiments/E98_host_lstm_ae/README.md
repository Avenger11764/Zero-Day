# E98 — LSTM autoencoder on raw syscall sequences (4 seeds, corrected scoring)

**Verdict:** **PARTIAL** — sequence order is the strongest host signal on the split protocol (test AUROC 0.8116 ± 0.0078, better than the 128-D SAE's 0.7448) and the corrected model now flags the mock kill-chain in 4/4 seeds; however it fails the clean held-out-family gate (E104: 0.7918 vs unigram 0.7949) and is not promoted to production.

## Aim

Following VLRAE4ID's dynamic-feature motivation, test whether an LSTM autoencoder reading **ordered syscall sequences** detects ADFA-LD attacks better than the static 128-D feedforward SAE. The branch's single-seed script had five correctness defects that made its earlier claims unreliable:

1. no seed control for model initialisation or DataLoader shuffling;
2. attack validation/test split was a global permutation, not per-family stratified like E96/E23;
3. the threshold and reported val metrics were computed from the **last** epoch's errors even after restoring the best-AUC state;
4. checkpoint vocabulary keys were numeric syscall IDs while the mock trace scorer looked up syscall **names** — every mock token collapsed to the unknown/rarest token;
5. `score_host_lstm_ae.py` rebuilt the model with `V` tokens while the saved weights had `V+1` slots (PAD), causing a state-dict shape mismatch.

This experiment fixes all five and records 4-seed raw evidence.

## Protocol

- Tokens: syscall **names** derived from ADFA-LD numbers (`nr` map); vocab pinned on benign training traces only: `V=150`, `unk_idx=50` (rarest-train token fallback), `vocab_size=151` with token 0 = PAD, token id = `vocab.get(name, unk_idx) + 1`.
- Sequence length: truncate/pad to `max_len=200`; traces longer than 200 keep the first 200 syscalls.
- Split: `split_traces(traces, seed=0)` from `detection/train_host_128d.py` — 833 benign train; val 2,186 benign + 372 attacks; test 2,186 benign + 374 attacks.
- Model: `LSTMAutoencoder(vocab_size=151, embed_dim=32, hidden=64, latent=32)`, masked cross-entropy (`ignore_index=0`), Adam `lr=1e-3`, batch 32, 20 epochs, seeds 0–3. `set_seed(seed)` resets torch/NumPy/Python RNG and cuDNN determinism before model + DataLoader creation.
- Model selection: best validation AUROC (strict `>`, earlier epoch wins). Note this uses half the attack traces for epoch selection — it is the split protocol, not the clean held-out gate (see E104).
- Threshold: 99th percentile of benign validation reconstruction error, recomputed **after restoring the best state**; flagged if strictly greater.
- Mock transfer: the three JSONL traces (`original_kill_chain`, `feature_padding_variant`, `timing_morph_variant`) scored with each seed's checkpoint and its own threshold.

## Results (4 seeds; mean ± population std, ddof=0)

| Metric | Value |
|---|---|
| Val AUROC | 0.7997 ± 0.0077 |
| Test AUROC | 0.8116 ± 0.0078 |
| Threshold (CE) | 4.5510 ± 0.9303 |
| Test benign FPR | 1.04% ± 0.12% |
| Test attack recall | 5.88% ± 4.60% (mean 22.0/374) |

Per-seed detail:

| Seed | Best epoch | Val AUROC | Test AUROC | Threshold | Test benign flagged | Test attacks flagged (recall) |
|---|---|---|---|---|---|---|
| 0 | 19 | 0.8017 | 0.8204 | 3.929650 | 22/2186 | 37/374 (9.89%) |
| 1 | 19 | 0.8023 | 0.8183 | 3.979405 | 20/2186 | 41/374 (10.96%) |
| 2 | 1 | 0.8079 | 0.8031 | 6.156833 | 26/2186 | 2/374 (0.53%) |
| 3 | 19 | 0.7870 | 0.8045 | 4.138169 | 23/2186 | 8/374 (2.14%) |

Every seed flagged 22/2,186 benign validation traces (1.0%). Seed 2 peaked in AUROC at epoch 1 and stopped improving; its higher threshold (`6.157`) yields only 2 flagged test attacks. The 4-seed band honestly captures this instability (recall std 4.60 points).

### Mock kill-chain transfer (corrected vocab mapping)

| Trace variant | Mean CE score ± std | Mean threshold | Flagged seeds | Records used |
|---|---|---|---|---|
| `original_kill_chain` | 6.5269 ± 0.6529 | 4.5510 | **4/4** | 167/167 |
| `feature_padding_variant` | 7.3728 ± 0.8126 | 4.5510 | **4/4** | 200/337 (truncated at max_len) |
| `timing_morph_variant` | 6.5269 ± 0.6529 | 4.5510 | **4/4** | 167/167 |

- The corrected LSTM AE **does detect the mock kill-chain in all four seeds** (`5.54`, `7.32`, `6.43`, `6.82` vs thresholds `3.93–6.16`). The branch's "1.92 < 3.82, not detected" claim was an artefact of the name/number vocab and model-size bugs, not a real calibration-transfer failure.
- The timing-morph variant has the exact same score as the original because the LSTM reads syscall order and ignores timestamps, and this variant changes timestamps without changing syscall order. Padding raises the score (more reconstruction error) and remains flagged in all seeds; truncation to `max_len=200` is a disclosed limit of this variant test.

## Interpretation

- Sequence order carries a real host signal on this split: test AUROC 0.8116 vs 0.7448 for the 128-D SAE. At ~1% benign FPR, recall rises to 5.9% on average (up to 11% in seeds 0/1).
- That split-protocol number is **not** a clean zero-day gate result: the best epoch was chosen using attack validation AUROC, and the test attacks share families with validation attacks. E104 retrains the same sequence architecture with benign-only epoch selection on Person A's held-out-family protocol and measures macro AUROC 0.7918 ± 0.0097 — below the unigram baseline 0.7949. Therefore the model is **not** promoted to the harness or production path despite being the best neural arm on split AUROC.
- The mock trace is synthetic and easier than ADFA-LD (it contains explicit attack flags in its 167 records and repeated kill-chain patterns); detecting it in 4/4 seeds does not overturn the weak ADFA-LD held-out ranking.

## Files

- Script: `experiments/E98_host_lstm_ae/exp_e98_lstm_ae.py`
- Implementation: `detection/exp_host_lstm_ae.py`
- Mock scorer: `detection/score_host_lstm_ae.py`
- Raw JSON: `experiments/E98_host_lstm_ae/exp_e98_lstm_ae.json`
- Per-seed checkpoints: `experiments/E98_host_lstm_ae/ckpt_seed0.pt` … `ckpt_seed3.pt`
- Canonical seed-0 checkpoint: `detection/host_lstm_ae.pt`
- Mock traces: `harness/results/host_attack_story_trace.jsonl`, `harness/results/evasion_variants/variant_padding.jsonl`, `harness/results/evasion_variants/variant_timing.jsonl`

## Reproduce

```bash
python experiments/E98_host_lstm_ae/exp_e98_lstm_ae.py
python detection/score_host_lstm_ae.py
```

Related: E96 (SAE split protocol), E99 (scoring variants), E101 (LSTM-VAE counterpart), E104 (clean held-out gate).
