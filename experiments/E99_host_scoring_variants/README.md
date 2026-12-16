# E99 — Alternative anomaly scorers on the same 128-D SAE checkpoints

**Verdict:** **NEGATIVE** — no scoring rule fixes the 128-D SAE's transfer to the mock kill-chain, and the alternatives either degrade ADFA-LD ranking or leave it unchanged.

## Aim

The canonical SAE scores a trace with mean squared error over all 128 dimensions. The eight security-indicator dimensions (120–127) are sparse, so their error is diluted 1/128. The branch tested four scorers on the single seed-0 checkpoint and reported that top-8 mean error crossed the threshold by `3.5e-5` on the mock trace. This experiment repeats the comparison honestly on **all four E96 bottleneck-4 checkpoints**, with 4-seed bands and raw JSON.

Scorers:

1. `mean_mse`: mean per-dimension squared error (E96 baseline);
2. `max_dim`: maximum per-dimension squared error;
3. `top8_mean`: mean of the 8 largest per-dimension squared errors;
4. `sec_weighted`: security dims 120–127 weighted ×10, divided by the total weight (`128 + 9×8 = 200`).

## Protocol

- Checkpoints: `experiments/E96_host_sae_128d/ckpt_b4_seed{0..3}.pt` (all 128-D, bottleneck 4, identical vocab/bigram vocab from benign train).
- Dataset/split: ADFA-LD, E96 split (`split_traces`, seed 0; 833 train benign, 2,186 val benign + 372 attacks, 2,186 test benign + 374 attacks).
- For each seed and scorer: validation/test AUROC, threshold = 99th percentile of benign validation scores (strict `>`), test benign FPR, test attack recall, flagged counts.
- Mock traces scored by extracting a 128-D vector with the checkpoint's own vocab and `HostScaler`, then applying each scorer against that seed's threshold. Variants: `original_kill_chain`, `feature_padding_variant`, `timing_morph_variant`.
- Mean ± population std across the 4 seeds (ddof=0).

## Results

### ADFA-LD split protocol (4 seeds)

| Scorer | Val AUROC | Test AUROC | Threshold | Test benign FPR | Test attack recall | Attacks flagged (mean/374) |
|---|---|---|---|---|---|---|
| `mean_mse` | 0.7262 ± 0.0061 | 0.7448 ± 0.0062 | 0.2423 ± 0.0017 | 1.21% ± 0.07% | 0.27% ± 0.00% | 1.00 ± 0.00 |
| `max_dim` | 0.5297 ± 0.1745 | 0.5292 ± 0.1766 | 0.3031 ± 0.0053 | 0.86% ± 0.10% | 1.34% ± 1.21% | 5.00 ± 4.53 |
| `top8_mean` | 0.6876 ± 0.0296 | 0.7041 ± 0.0154 | 0.2891 ± 0.0038 | 1.03% ± 0.22% | 0.33% ± 0.29% | 1.25 ± 1.09 |
| `sec_weighted` | 0.7319 ± 0.0081 | 0.7485 ± 0.0086 | 0.2448 ± 0.0034 | 1.21% ± 0.07% | 0.27% ± 0.00% | 1.00 ± 0.00 |

### Mock transfer (4 seeds per scorer; strict > own threshold)

| Scorer | Original score ± std | Flagged | Padding score ± std | Flagged | Timing score ± std | Flagged |
|---|---|---|---|---|---|---|
| `mean_mse` | 0.19293 ± 0.00068 | **0/4** | 0.19917 ± 0.00090 | **0/4** | 0.18810 ± 0.00109 | **0/4** |
| `max_dim` | 0.29557 ± 0.00638 | **0/4** | 0.29558 ± 0.00638 | **0/4** | 0.29561 ± 0.00638 | **0/4** |
| `top8_mean` | 0.28515 ± 0.00258 | **0/4** | 0.28516 ± 0.00257 | **0/4** | 0.28516 ± 0.00258 | **0/4** |
| `sec_weighted` | 0.17664 ± 0.00086 | **0/4** | 0.18431 ± 0.00105 | **0/4** | 0.17355 ± 0.00064 | **0/4** |

## Interpretation

- **No scorer flagged the mock kill-chain in any seed** — original or variants. The branch's single-seed "top-8 barely flags by +3.5e-5" was threshold noise on one seed: on the 4 canonical checkpoints top-8 has 0/4 flagged and its original score stays below its threshold in every seed.
- `max_dim` has huge seed variance (AUROC std 0.177) and mean test AUROC 0.529 — barely above chance; `top8_mean` loses ~0.041 test AUROC versus mean MSE and its mock scores barely move across variants (padding/timing ~0.28516).
- `sec_weighted` gives a tiny improvement in test AUROC (0.7485 vs 0.7448) but identical 1/374 attack recall and **lowers** the mock score (0.1766 vs 0.1929) — farther below threshold. The security dims are not the mock's largest reconstruction errors; weighting them does not solve calibration transfer.
- Together with E97, this confirms the bottleneck is the **feature space / data**, not the scalar scoring rule. Not promoted.

## Files

- Script: `experiments/E99_host_scoring_variants/exp_e99_scoring_variants.py`
- Implementation: `detection/exp_host_scoring_variants.py`
- Raw JSON: `experiments/E99_host_scoring_variants/exp_e99_scoring_variants.json`
- Inputs: `experiments/E96_host_sae_128d/ckpt_b4_seed{0..3}.pt`

## Reproduce

```bash
python experiments/E99_host_scoring_variants/exp_e99_scoring_variants.py
```

Related: E96 (checkpoints/split), E102 (canonical harness evasion run).
