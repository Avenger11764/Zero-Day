# harness/results

Outputs of red-team harness runs: evasion, drift and resistance results. Measured results files are marked.

**Owner:** Deep (B), Avinash (D)  ·  **Status:** active

| File | What it is |
|---|---|
| `m5b_evasion.{md,json,csv}` | **Measured:** M5b graph-evasion results |
| `host_evasion_results.{md,csv}` | **Measured:** host evasion scoring results |
| `host_evasion_lstm.json` | **Measured:** padding/timing on the LSTM host models, with attack-removed control (Week 8) |
| `week9_network.json` | **Measured:** evasion gap and hardening on the shipped M5b (Week 9) |
| `host_drift_results.{md,json}` | **Measured:** host drift monitor results (E103) |
| `WEEK7_RESISTANCE_TABLE.md`, `WEEK7_VALIDATION_2026-11-27.md` | **Measured:** week 7 tables (check in-file correction notes) |
| `autoencoder_v2_baseline*.csv`, `host_attack_story_*` | Legacy-M5a harness runs; host scenario spec + trace (input) |
| `evasion_variants/`, `hardening_export/` | Host evasion variant traces; evaded samples for retraining |

**See also:** `harness/README.md`
