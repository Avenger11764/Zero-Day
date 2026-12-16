# E100 — Per-trace row z-score normalisation (two scaler arms)

**Verdict:** **NEGATIVE** — row-z either preserves a weak ADFA-LD detector that still misses the mock trace (0/4 flagged), or restores mock flagging only by collapsing ADFA-LD separation to near chance (test AUROC 0.5526).

## Aim

The branch hypothesised that the mock kill-chain scores below the ADFA-LD-calibrated threshold because its overall feature magnitude differs from ADFA-LD. Per-trace row z-scoring,

`x_norm = (x − mean(x_row)) / std(x_row)`,

was meant to remove that magnitude/offset difference before the global scaler. Review found a silent method bug in the branch implementation: `HostScaler(log=True)` preprocesses inputs with `log1p(clamp(x, min=0))`, so row-z values (which are negative for below-mean dimensions) were **clamped to zero** before min-max scaling. This experiment runs both arms to expose the defect:

- `row_z_log_true`: row-z → `HostScaler(log=True)` (the branch code path with negative-clipping);
- `row_z_log_false`: row-z → `HostScaler(log=False)` (plain min-max, preserving negative row-z values).

## Protocol

- Same ADFA-LD E96 split (`split_traces`, seed 0; 833 train benign; val 2,186 benign + 372 attacks; test 2,186 benign + 374 attacks).
- Vocab fitted on benign train only (49 unigrams + 20 bigrams). `row_z` applied per trace to raw 128-D vectors before the arm's global scaler; scaler fitted on benign train row-z features only.
- Each arm: `HostAutoencoder(128, bottleneck=4)`, full-batch Adam `lr=1e-3`, weight decay `1e-4`, MSE loss, up to 40 epochs, patience 8 on validation AUROC, seeds 0–3. Best state restored before scoring.
- Threshold: 99th percentile of benign validation scores; strict `>`, source `99th percentile of benign validation scores`.
- Mock traces: 128-D vectors extracted from JSONL records with the train vocab, row-z applied per trace, then arm scaler/model/threshold.
- Mean ± population std (ddof=0).

## Results

| Arm | Val AUROC | Test AUROC | Threshold | Test benign FPR | Test attack recall |
|---|---|---|---|---|---|
| `row_z_log_true` (branch path) | 0.7129 ± 0.0115 | 0.7315 ± 0.0111 | 0.2355 ± 0.0040 | 0.98% ± 0.02% | 0.00% ± 0.00% |
| `row_z_log_false` (plain min-max) | 0.5293 ± 0.0342 | 0.5526 ± 0.0345 | 0.1425 ± 0.0044 | 1.14% ± 0.03% | 0.27% ± 0.00% |
| E96 SAE reference (`mean_mse`) | **0.7262 ± 0.0061** | **0.7448 ± 0.0062** | 0.2423 ± 0.0017 | 1.21% ± 0.07% | 0.27% ± 0.00% |

Mock transfer (4 seeds per arm):

| Arm | Variant | Mean score ± std | Mean threshold | Flagged |
|---|---|---|---|---|
| `row_z_log_true` | original_kill_chain | 0.23378 ± 0.00257 | 0.23551 | **0/4** |
| `row_z_log_true` | feature_padding_variant | 0.23237 ± 0.00272 | 0.23551 | **0/4** |
| `row_z_log_true` | timing_morph_variant | 0.23376 ± 0.00292 | 0.23551 | **0/4** |
| `row_z_log_false` | original_kill_chain | 0.16629 ± 0.00870 | 0.14246 | **4/4** |
| `row_z_log_false` | feature_padding_variant | 0.16657 ± 0.00830 | 0.14246 | **4/4** |
| `row_z_log_false` | timing_morph_variant | 0.17328 ± 0.00728 | 0.14246 | **4/4** |

## Interpretation

- **The branch's row-z test was confounded by the log clamp.** On the `log=True` path, negative row-z entries are zeroed, defeating row centering; ADFA-LD AUROC remains mediocre (0.7315, slightly below E96's 0.7448) and the mock trace is still missed in 0/4 seeds.
- Fixing the scaler to `log=False` preserves row-z values and **flags the mock trace in 4/4 seeds** — but does so while ADFA-LD test AUROC collapses to 0.5526 ± 0.0345 (mean validation 0.5293), essentially near-random ranking. A detector that separates almost none of ADFA-LD's attacks while flagging the synthetic mock trace is not a usable anomaly detector; the flag reflects a shift in the opposite direction, not validated detection capability.
- Therefore the mock calibration-transfer gap is **not** a simple per-trace magnitude/offset problem that can be fixed by normalisation. The branch's single-seed `0.638/0.654` row-z result is superseded by these two 4-seed arms. Not promoted.

## Files

- Script: `experiments/E100_host_row_normalisation/exp_e100_row_normalisation.py`
- Implementation: `detection/exp_host_row_normalisation.py`
- Raw JSON: `experiments/E100_host_row_normalisation/exp_e100_row_normalisation.json`
- Reference summary: `experiments/E96_host_sae_128d/exp_e96_sae_128d.json`

## Reproduce

```bash
python experiments/E100_host_row_normalisation/exp_e100_row_normalisation.py
```

Related: E96 (baseline split/SAE), E99 (alternative scorers), E101 (sequence VAE), E102 (evasion harness).
