# E97 — Leak-free IsolationForest and OneClassSVM baselines on 128-D host features

**Verdict:** **NEGATIVE** — neither alternative baseline beats the 128-D SAE; IsolationForest scores below chance (test AUROC 0.372), OneClassSVM reaches at most 0.604.

## Aim

The branch script `detection/exp_host_detectors.py` reported IsolationForest ~0.52 and OneClassSVM ~0.57 on the 128-D ADFA-LD features. Review found two measurement defects:

1. **Val/test leakage:** `Xval_b` was built from all 4,372 `val_benign` traces while `Xtest_b` was built from the second half of the same list, so benign validation and test overlapped.
2. **Split mismatch:** attack traces were permuted globally instead of per-family stratified, so the comparison was not on the same split as the SAE.

This experiment fixes both, uses the E96 split and benign-train-only vocabulary, and measures both raw features and the E96 `HostScaler(log=True)` features across 4 seeds.

## Protocol

- Same split as E96 (`split_traces(..., seed=0)`): train 833 benign; val 2,186 benign + 372 attacks; test 2,186 benign + 374 attacks.
- Vocab fitted on benign-train only (49 unigrams + 20 bigrams). Two shared scaling modes:
  - `raw`: no scaling;
  - `logged_minmax`: `HostScaler(log=True)` fitted on benign train only.
- `IsolationForest(n_estimators=200, contamination∈{0.01,0.05,0.1}, random_state=seed)`, seeds 0–3. Anomaly score = `-score_samples(x)`.
- `OneClassSVM(kernel="rbf", gamma="scale", nu∈{0.01,0.05,0.1})`, seeds 0–3 (deterministic; repeated to record zero seed band transparently). Anomaly score = `-decision_function(x)`.
- Threshold: 99th percentile of benign validation anomaly scores; flagged if strictly greater.
- Metrics: validation/test AUROC, test benign FPR, test attack recall, flagged counts. Mean ± population std (ddof=0).

## Results

| Model | Scaling | Param | Val AUROC | Test AUROC | Test recall | Test attack flagged |
|---|---|---|---|---|---|---|
| IsolationForest | raw | 0.01/0.05/0.1 | 0.3771 ± 0.0450 | 0.3720 ± 0.0500 | 0.33% ± 0.44% | 1.25 ± 1.50 |
| IsolationForest | logged_minmax | 0.01/0.05/0.1 | 0.3586 ± 0.0642 | 0.3518 ± 0.0575 | 0.27% ± 0.33% | 1.00 ± 1.41 |
| OneClassSVM | raw | ν=0.01 | 0.5727 ± 0.0000 | 0.5776 ± 0.0000 | 0.53% | 2/374 |
| OneClassSVM | raw | ν=0.05 | 0.5893 ± 0.0000 | 0.5936 ± 0.0000 | 0.80% | 3/374 |
| OneClassSVM | raw | ν=0.10 | 0.5961 ± 0.0000 | 0.6039 ± 0.0000 | 0.00% | 0/374 |
| OneClassSVM | logged_minmax | ν=0.01 | 0.5062 ± 0.0000 | 0.5176 ± 0.0000 | 0.27% | 1/374 |
| OneClassSVM | logged_minmax | ν=0.05 | 0.5214 ± 0.0000 | 0.5295 ± 0.0000 | 0.27% | 1/374 |
| OneClassSVM | logged_minmax | ν=0.10 | 0.5398 ± 0.0000 | 0.5467 ± 0.0000 | 0.00% | 0/374 |
| **E96 SAE reference (b=4)** | logged_minmax | — | **0.7262 ± 0.0061** | **0.7448 ± 0.0062** | **0.27% ± 0.00%** | **1.00 ± 0.00** |

Test benign FPR across all configurations is ~0.995–1.14% by construction (99th-percentile benign validation threshold; strict greater-than yields 21–25 of 2,186 benign test traces).

## Interpretation

- **IsolationForest is below chance (test AUROC ≈ 0.37).** On this feature space its anomaly score ranks attacks as *more normal* than benign traces. The sign is reported as measured; flipping the sign post hoc to obtain >0.5 would be a post-hoc reversal not supported by the calibrated threshold, so it was not done. The `contamination` parameter does not change `score_samples`, so all three contamination values produce identical rankings.
- **OneClassSVM peaks at test AUROC 0.6039** with raw features and ν=0.10, and its calibrated recall at 1% FPR is 0% there because ranking and threshold trade-off differ; lower ν gives ~1–3 flagged attacks. Logged/min-max scaling slightly lowers SVM AUROC.
- **The SAE remains the best of the three unsupervised detectors on this split** (test 0.7448 vs 0.6039 SVM and 0.3720 IF), but all three are weak in absolute terms and below the unigram held-out baseline in E104.
- The old branch numbers (~0.52 IF, ~0.57 OCSVM) came from the leaky split and are **superseded** by these leak-free 4-seed measurements.

## Files

- Script: `experiments/E97_host_baselines_128d/exp_e97_baselines_128d.py`
- Module implementation: `detection/exp_host_detectors.py`
- Raw JSON: `experiments/E97_host_baselines_128d/exp_e97_baselines_128d.json`

## Reproduce

```bash
python experiments/E97_host_baselines_128d/exp_e97_baselines_128d.py
```

Related: E96 (same split/SAE checkpoints), E104 (clean held-out gate).
