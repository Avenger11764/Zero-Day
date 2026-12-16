# E96 — 128-D host SAE rebuilt with integrity (4 seeds, bottleneck ablation)

**Verdict:** **NEGATIVE** for improving host detection. The rebuilt 128-D SAE is a valid, reproducible reference checkpoint, but it detects ADFA-LD attacks weakly and does not beat the earlier count-vector AE or the unigram baseline (E104).

## Aim

The branch's 128-D SAE (`detection/host_autoencoder_128d.pt`) was a single-seed run whose checkpoint metadata called the threshold "argmax F1 on benign/attack val scores" even though the code used the 99th percentile of benign validation MSE. Its feature extractor had also been changed for ADFA-LD context defaults (deriving context dimensions 90–99 from syscall presence), which is semantically unsupported: ADFA-LD has no process, return-value or timing context telemetry, and changing those defaults invalidated Person A's frozen `data/splits` feature manifest.

This experiment rebuilds the 128-D SAE from scratch under the frozen feature contract:

- restore the original constant ADFA-LD context defaults for dims 90–99 (the extractor now reproduces every `data/splits/host_splits_manifest.json` SHA-256 hash);
- pin vocabulary from benign training only (49 unigrams + 20 bigrams);
- use real 4-seed bands and early stopping on validation ROC-AUC;
- compute the threshold honestly as the **99th percentile of benign validation scores** after restoring the best state;
- ablate bottleneck width 4 vs 8 so the branch's bottleneck-4 choice is measured rather than asserted.

## Protocol

- Dataset: ADFA-LD (5,951 traces: 833 benign train, 4,372 benign validation pool, 746 attacks across 6 families).
- Split (`seed=0`): `val_benign` split 50/50 into 2,186 validation + 2,186 test benign; attacks stratified per family 50/50 into 372 validation + 374 test attacks.
- Architecture: `HostAutoencoder(input_dim=128, bottleneck=b, hidden=64)`, `HostScaler(log=True)` fitted on benign train only, full-batch Adam (`lr=1e-3`, weight decay `1e-4`), MSE loss.
- Training: 4 seeds (`0..3`), up to 40 epochs, patience 8 on validation AUROC; ties keep the earlier epoch. Restore best state before scoring.
- Threshold: 99th percentile of benign validation scores; flagged if score strictly greater. Source string: `99th percentile of benign validation scores`.
- Environment: CUDA (NVIDIA RTX 3090), torch `2.11.0+cu128`, device recorded in JSON.

## Results (4 seeds; mean ± population std, ddof=0)

| Bottleneck | Val AUROC | Test AUROC | Threshold | Test benign FPR | Test attack recall (flagged) |
|---|---|---|---|---|---|
| 4 (canonical) | 0.7262 ± 0.0061 | 0.7448 ± 0.0062 | 0.2423 ± 0.0017 | 1.21% ± 0.07% | 0.27% ± 0.00% (1/374 each seed) |
| 8 | 0.7318 ± 0.0037 | 0.7490 ± 0.0020 | 0.2453 ± 0.0011 | 1.14% ± 0.16% | 0.27% ± 0.00% (1/374 each seed) |

Per-seed bottleneck-4 detail:

| Seed | Best epoch | Epochs run | Val AUROC | Test AUROC | Threshold | Test benign flagged | Test attacks flagged |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 9 | 0.7169 | 0.7343 | 0.241245 | 24/2186 | 1/374 |
| 1 | 0 | 9 | 0.7269 | 0.7474 | 0.240984 | 27/2186 | 1/374 |
| 2 | 1 | 10 | 0.7269 | 0.7469 | 0.241720 | 28/2186 | 1/374 |
| 3 | 0 | 9 | 0.7339 | 0.7506 | 0.245257 | 27/2186 | 1/374 |

Every seed flagged 22/2,186 benign validation traces (1.0%) at its own 99th-percentile threshold.

## Interpretation

- The corrected canonical checkpoint is **weaker than the branch's old single-seed claim** (old reported val 0.7120 / test 0.7276 with a changed extractor); honest 4-seed test AUROC is 0.7448 ± 0.0062. The earlier count-vector AE in E23 scored 0.7768 ± 0.0050 on a different (153-D) feature path, and the clean held-out gate in E104 scores this 128-D SAE at 0.7122 ± 0.0085 macro AUROC versus a 0.7949 unigram subspace baseline.
- Bottleneck 4 vs 8 is **not** a meaningful lever: test AUROC differs by 0.0042, and both flag exactly one of 374 attacks at ~1% FPR. The branch's bottleneck-4 canonical is retained only for continuity with the evasion harness; there is no evidence that 4 is better than 8.
- Early stopping picks epoch 0 on 7 of 8 runs and epoch 1 on the remaining run. With full-batch Adam (`lr=1e-3`), one update already peaks validation AUROC and further epochs overfit; the model is therefore close to a lightly trained autoencoder on this feature space.
- At a 1% benign FPR threshold the absolute recall is ~0.27%; AUROC is the honest discrimination summary. ADFA-LD syscall-only traces lack the process/args/return/timing context that would make the frozen 128-D block informative.

## What changed

- `capture/host_feature_extractor.py`: reverted the branch's ADFA-LD context-default heuristic to the frozen constant defaults; rebuilding `data/splits` reproduces the tracked manifest hashes exactly.
- `detection/host_ae.py`: `HostAutoencoder` default bottleneck restored to 8 (matching its docstring and legacy checkpoints); E96 passes bottleneck explicitly. `HostScaler.transform` made device-safe so CUDA scoring works.
- `detection/train_host_128d.py`: rewritten with reusable `run_experiment()`, accurate threshold metadata, multi-seed/multi-bottleneck raw JSON, per-seed checkpoints and canonical seed-0 checkpoint.
- `detection/host_autoencoder_128d.pt`: regenerated canonical checkpoint (seed 0, bottleneck 4, threshold `0.241245`, vocab + bigram vocab + scaler + n_dim=128).

## Files

- Script: `experiments/E96_host_sae_128d/exp_e96_sae_128d.py`
- Raw JSON: `experiments/E96_host_sae_128d/exp_e96_sae_128d.json`
- Per-seed checkpoints (bottleneck 4): `experiments/E96_host_sae_128d/ckpt_b4_seed0.pt` … `ckpt_b4_seed3.pt`
- Canonical checkpoint: `detection/host_autoencoder_128d.pt`
- Reusable trainer: `detection/train_host_128d.py`

## Reproduce

```bash
python experiments/E96_host_sae_128d/exp_e96_sae_128d.py
```

Related: E97 (baseline detectors on the same split), E99 (scoring variants on these four checkpoints), E102 (evasion harness), E103 (drift monitor), E104 (clean held-out gate).
