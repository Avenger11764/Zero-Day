# E102 — Host SAE evasion harness on the rebuilt canonical checkpoint

**Verdict:** **NEGATIVE** — the canonical 128-D SAE does not flag the mock baseline kill-chain, so SAE evasion is not measurable. The separate dim-127 security-indicator rule layer flags the baseline and both variants (no hybrid evasion), but it is a signature-like rule on rich traces, not zero-day anomaly detection.

## Aim

Record the host evasion harness result honestly against the rebuilt canonical E96 checkpoint (`detection/host_autoencoder_128d.pt`, seed 0, bottleneck 4) and verify the dim-127 security-indicator rule calibration on the frozen 128-D feature vector. The harness enforces the method rule: **the baseline trace must be flagged before any evasion claim can be made**. If the anomaly model misses the baseline, the evasion row is recorded as "not measurable" rather than as an evasion success.

## Protocol

- Model: canonical E96 seed-0 128-D SAE, bottleneck 4, threshold `0.2412448674`, threshold source `99th percentile of benign validation scores`, scaler/vocab/bigram vocab from the E96 checkpoint.
- Traces: `harness/results/host_attack_story_trace.jsonl` (167 records) and the two generated variants in `harness/results/evasion_variants/` (`variant_padding.jsonl` 337 records; `variant_timing.jsonl` 167 records), extracted with the checkpoint's own vocabulary via `HostFeatureExtractor.extract_from_records`.
- SAE score: mean reconstruction MSE over 128 dims; flagged if score strictly greater than threshold.
- Security rule layer (reported separately): dim 127 `sec_attack_surface_score` ≥ 0.5. Calibration on the 4,372 `val_benign` traces using the checkpoint vocabulary: max dim-127 = `0.300000` (0/4,372 ≥ 0.5).
- Hybrid flag = SAE flag OR security rule flag.
- Environment: the harness scores via the device-safe `HostScaler` on the checkpoint's stored parameters; raw JSON records the canonical checkpoint metadata (`threshold`, `threshold_source`, vocabulary sizes, calibration).

## Results

| Variant | SAE score | SAE threshold | SAE flag | Security score (dim 127) | Security flag (≥0.5) | Hybrid flag |
|---|---|---|---|---|---|---|
| `original_kill_chain` | 0.192862 | 0.241245 | **NO** | 1.000 | YES | YES |
| `feature_padding_variant` | 0.198940 | 0.241245 | **NO** | 1.000 | YES | YES |
| `timing_morph_variant` | 0.188204 | 0.241245 | **NO** | 1.000 | YES | YES |

Harness verdict string:

> SAE not detected; hybrid security-indicator rule detected baseline; no hybrid evasion (all variants flagged) - SAE evasion not measurable

Across the 4 E96 bottleneck-4 seeds (E99), the SAE also flagged 0/4 seeds on every mock variant (original mean score 0.19293 ± 0.00068), so the seed-0 miss is not a seed artefact.

## Interpretation

- **SAE-only result:** baseline score `0.1929 < 0.2412` threshold, not flagged. Under the method rule, evasion of the SAE is **not measurable**. The rebuilt canonical checkpoint is weak on ADFA-LD and its ADFA-LD-calibrated 99th-percentile threshold is higher than the mock trace's reconstruction error.
- **Hybrid result:** the dim-127 rule flags the baseline and both padding/timing variants (security score 1.000 in all three), so there is **no hybrid evasion** by these transforms. However this rule fires only when rich traces carry arguments/flags (ptrace/rootkit/mount/privileged-port indicators). ADFA-LD traces have no args/flags, so the rule cannot improve ADFA-LD AUROC and is not an anomaly-model improvement; it is reported in separate columns so the zero-day claim is not blurred.
- The earlier branch numbers (`0.1982 < 0.2396`, old threshold `0.239621`) were superseded when the extractor context heuristic was reverted and the checkpoint retrained with E96 (new threshold `0.241245`, scores `0.192862 / 0.198940 / 0.188204`). The interpretation is unchanged and now backed by 4-seed E99 evidence.
- `harness/run_host_evasion.py` markdown interpretation is now generated from the actual result (not hardcoded to "SAE not detected"); the security-rule calibration sentence is retained and checked by the integrity tests.

## Files

- Script: `experiments/E102_host_evasion_sae/exp_e102_host_evasion_sae.py`
- Harness: `harness/run_host_evasion.py`
- Raw JSON: `experiments/E102_host_evasion_sae/exp_e102_host_evasion.json`
- Regenerated harness outputs: `harness/results/host_evasion_results.csv`, `harness/results/host_evasion_results.md`
- Checkpoint: `detection/host_autoencoder_128d.pt`

## Reproduce

```bash
python experiments/E102_host_evasion_sae/exp_e102_host_evasion_sae.py
pytest tests/test_host_sae_integrity.py -q
```

Related: E96 (canonical checkpoint), E99 (4-seed scorer check), E103 (host drift wiring).
