# Host Evasion Scoring Results (Week 5-6)

**Status:** SAE not detected; hybrid security-indicator rule detected baseline; no hybrid evasion (all variants flagged) - SAE evasion not measurable

**Threshold source:** 99th percentile of benign validation scores

SAE score = 128-D autoencoder reconstruction MSE. Security rule = `sec_attack_surface_score` (dim 127) >= 0.5; ADFA-LD benign max is 0.30, so 0/4372 benign cross it. The rule only fires on rich traces (args/flags); it is not the anomaly model.

| Variant | SAE Score | SAE Thr | SAE Flag | Security Score | Sec Flag | Hybrid Flag |
|---|---|---|---|---|---|---|
| original_kill_chain | 0.192862 | 0.241245 | NO | 1.000 | YES | YES |
| feature_padding_variant | 0.198940 | 0.241245 | NO | 1.000 | YES | YES |
| timing_morph_variant | 0.188204 | 0.241245 | NO | 1.000 | YES | YES |

Interpretation: the SAE alone does not detect the mock kill-chain (baseline 0.192862 < 0.241245). The hybrid security rule does, and it also flags both transforms, so padding/timing do not evade it. This is a rule layer, not evidence of zero-day detection.
