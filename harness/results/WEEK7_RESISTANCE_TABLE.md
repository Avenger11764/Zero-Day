# Week 7 Resistance Table — DEEP-PC

Generated: 2026-11-27T05:39Z (UTC) on DEEP-PC; validation update 2026-11-27T06:00Z;
host drift + doc/report fixes 2026-12-11.
Repo: `C:\Users\trex2\Potential-Gold\Zero-Day` (venv Python 3.13.14).
Week 7 refs: `origin/main`, `origin/roleA_week7`.

## 1. Graph / Network (M5b) — MEASURED

Command: `python harness/run_graph_harness.py`
Run: 2026-11-27T05:37:56Z, exit 0.

- Benign input: `data/GeneratedLabelledFlows/TrafficLabelling/Monday-WorkingHours.pcap_ISCX.csv`
- Benign volume: 150,000 flows -> 182 graphs
- Sweep size: 200 hosts
- Detection threshold: `0.000844` (99th percentile of 34,438 benign host-window scores)

| Technique | Evades at | Cost to the attacker | Status |
| --- | --- | --- | --- |
| slow_scan | 5 | sweep stretched over 5 windows (40 hosts/min) | MEASURED |
| distributed_scan | 4 | needs 4 attacker machines | MEASURED |
| cover_traffic | never | detected at every setting tried | MEASURED |
| port_narrowing | never | detected at every setting tried | MEASURED |

Control: M5a stayed at its false-positive floor on 100% of variants. Attacker flows are
real benign flows with only `src_ip` / `dst_ip` / `dst_port` / `timestamp` rewritten, so
M5a is blind to them by construction; any M5b detection is attributable to structure.

Artifacts: `harness/results/m5b_evasion.md`, `.csv`, `.json`.

## 2. Host (`harness/run_host_evasion.py`) — MEASURED (SAE integrity, 2026-11-27, v2)

Status: **MEASURED** (Case A — real scoring, no fabrication). Host SAE trained on
ADFA-LD converted to the 128-D `HostFeatureVector` (vocab pinned from benign train,
V=49 unigrams + 20 bigrams). Checkpoint: `detection/host_autoencoder_128d.pt`
(n_dim=128, threshold=0.239621, 99th pct of benign val; scaler + vocab + bigram_vocab;
bottleneck=4).

Training (seed 0, early-stopped at epoch 1, cuda): train 833 benign; val 2186b+372a;
test 2186b+374a. Val AUC=0.7120, test AUC=0.7276; threshold=0.239621;
flagged benign=22/2186 (~1.0%), attack=1/372 (~0.3%). ADFA-LD attack detection
is weak (AUC 0.71, 1/374 at 1% FPR).

Evasion harness (mock kill-chain, 167 records; method rule: original flagged first):
| Variant | SAE Score | SAE Thr | SAE Flag | Security Score (dim 127) | Sec Flag | Hybrid Flag |
|---|---|---|---|---|---|---|
| original_kill_chain | 0.198212 | 0.239621 | NO | 1.000 | YES | YES |
| feature_padding_variant | 0.204092 | 0.239621 | NO | 1.000 | YES | YES |
| timing_morph_variant | 0.193599 | 0.239621 | NO | 1.000 | YES | YES |

Result (SAE-only): **Baseline trace NOT detected** (0.1982 < 0.2396). SAE evasion
not measurable. The early-stopped model (better ADFA-LD AUC 0.71) does not detect
the mock kill-chain because the threshold calibrated on ADFA-LD benign val is too
high for the mock trace (calibration transfer problem).

Result (hybrid rule layer): the frozen schema carries `sec_attack_surface_score`
(dim 127, 0-1). ADFA-LD benign max is 0.30 (0/4372 cross 0.5); the mock kill-chain
scores 1.000. A rule `dim 127 >= 0.5` therefore flags the baseline and both
variants -> **no hybrid evasion by padding/timing**, but this is a *signature-like
indicator layer on rich traces* (args/flags), not the anomaly model. ADFA-LD has no
args, so the rule cannot improve ADFA-LD AUC (0.71). Reported as a separate column
so the zero-day claim is not blurred. Artifact: `host_evasion_results.md/.csv`.

Note on the 60-epoch overfit model (earlier run): threshold 0.042698, original
0.101747 flagged, padding 0.098223 flagged, timing 0.110205 flagged (all YES, no
evasion). But that model overfits (ADFA-LD AUC 0.28, inverted detection). The
99th-pct threshold was artificially low. Reported honestly as a caveat, not the
primary result.

Caveats (SAE integrity):
- Trained on ADFA-LD->128-D; context/timing/return-value dims (90-127) derived
  from syscall presence (improved from constants), but ADFA-LD lacks timestamps/args/ret.
- ADFA-LD attack detection weak (AUC 0.71, 1/374 at 1% FPR). Early stopping
  prevents overfit but doesn't improve separation beyond epoch 1.
- Calibration transfer problem: ADFA-LD-calibrated threshold (0.2396) is too high
  for the mock kill-chain (0.1982). The mock trace scores lower than ADFA-LD
  benign val, so no ADFA-LD-calibrated threshold catches it.
- Host drift monitoring (M6-equivalent for host) is now wired: `detection/host_drift_monitor.py`
  + `harness/host_drift_smoke.py`, using the project-wide rolling-mean +0.05 alarm rule.
  Baseline 2186 benign ADFA-LD scores (mean 0.201934, std 0.013427); benign test split
  stable (-0.005661), attack stream stable (+0.0052, honest weak-detector result),
  synthetic +0.06 shift alarms (+0.0652, labelled synthetic). `tests/test_host_drift.py`
  6/6 passes.
- LSTM AE on ADFA-LD syscall sequences (dynamic features): val AUC 0.807, test AUC 0.811
  (`detection/exp_host_lstm_ae.py`) — better than the feedforward SAE (0.71). It captures
  sequence order, but the mock kill-chain scores 1.92 vs threshold 3.82 -> still NOT
  detected (calibration transfer problem). Reported honestly; not promoted to the harness.
- Scoring variants (max-dim, top-8 mean, security-weighted MSE) do not help
  (`detection/exp_host_scoring_variants.py`): top-8 crosses the 99th pct by 3.5e-5
  but stays below the benign maximum (0.285234 < 0.287156, i.e. inside the benign
  range), loses ADFA-LD AUC (0.607 vs 0.712), and flags all variants identically.
  Not promoted; the features, not the scorer, are the bottleneck.

- LSTM-VAE (dynamic only, KL annealed) on ADFA-LD: val AUC 0.784, test 0.789
  (`detection/exp_host_lstm_vae.py`, `host_lstm_vae.pt`) — worse than the plain
  LSTM AE (0.807/0.811), so the variational term does not help here. Not promoted.
- Per-trace row z-scoring before the global scaler (calibration-transfer fix):
  val AUC 0.638, test 0.654 (`detection/exp_host_row_normalisation.py`) — worse,
  and the mock still scores 0.2240 < 0.2307. Not promoted.
- Hybrid security-indicator rule for rich traces: `dim 127 >= 0.5` flags the mock
  and both transforms (0/4372 ADFA-LD benign cross it; ADFA-LD max 0.30). Rule
  layer only, not zero-day; see `host_evasion_results.md`.

Method rule applied: SAE baseline not detected -> SAE evasion not measurable;
hybrid indicator rule detects baseline and both variants -> no hybrid evasion,
reported separately so it is not mistaken for zero-day detection. No fabricated
scores. The host SAE is a weak detector on this feature space. Further improvement
requires eBPF data (real host traces) or a different sequence model / richer
syscall fields; scoring and normalisation tweaks are exhausted.

## 3. Drift W7-8 notes

Source: `docs/WEEK7_DRIFT_MONITOR.md` (`origin/main`).

- The M6 drift monitor now self-calibrates three independent baselines from the streams it
  watches: `relational`, `per_flow`, `fused`.
- Public initialiser: `init_drift_monitors(rel, flow, fused)`; calibration mode
  `init_drift_monitors(calibrating=True)` captures from live scoring.
- Alarm rule: fused rolling mean rise of `+0.05` triggers `drift_detected` and recommends
  retraining.
- Smoke-run baselines: relational `0.001355`, per_flow `0.014018`, fused `0.742894`
  (before Week 7: relational/per_flow shared `0.000891`; fused was `no_baseline`).
- Live alarm evidence: `Infiltration` raised `DRIFT ALERT: mean rose by 0.055128`
  (threshold 0.05), then rolled out of the 1000-edge window; final `check_all()` was
  `stable` on all three streams (`fused` drift_amount `0.0326`).
- Tests (2026-11-27, clean `origin/main` worktree, pytest 9.2.0):
  `tests/test_week7_drift.py` 7/7 passing. Full suite: **40 passed, 4 skipped, 0 failed**;
  the four skips are machine-dependent artifacts (`data/splits/` x3 and
  `data/replay/host_attack_replay.jsonl` x1) now marked with clear `skipUnless`
  messages instead of failing. `shap 0.52.0` is installed, so the older
  "shap not installed" note is stale. `tests/test_host_drift.py` 6/6 passes.

## 4. Validation and doc cross-check (2026-11-27)

Full report: `harness/results/WEEK7_VALIDATION_2026-11-27.md`.

- Full suite: **32 passed, 3 failed** (all missing `data/splits/`); drift **7/7**.
- Integration evidence (`origin/main`): single-seed **0.9961**, 4-seed band **0.9980**;
  Infiltration is the only family ending `drift_detected`; final drift is stable on
  all three streams (fused `0.032552` vs baseline `0.742894`).
- Quick smoke (2026-11-27T06:04Z, exit 0): baselines and Infiltration
  `+0.055128` reproduced exactly; 2-seed band **0.9993** (matches the doc);
  single-seed **0.9970** vs canonical 0.9961.
- Host block verified from the artifact: checkpoint `n_dim=153`, `(64,153)` first
  layer, `threshold=None`; schema is 128-D.
- Doc defects found:
  - `detection/week7_integration_test.py` docstring says **0.9409**; evidence is
    **0.9980** (4-seed) / **0.9961** (single).
  - `docs/WEEK7_HOST_THRESHOLD_AND_MAPPING_AUDIT.md` note says MSE macro **0.7525**;
    its own table/JSON say **0.7143** (legacy **0.7512**).
  - `docs/WEEK7_DRIFT_MONITOR.md` says 29 passed / 2 failed with `shap` missing;
    current run is **32/3**, all `data/splits/`, `shap 0.52.0` present.
  - Academic report (`docs/report/ZeroDay_FYP_Report.tex` lines 136, 254, 344) says
    evasion costs **20x time / 16 machines**; measured M5b is **5 windows
    (40 hosts/min) / 4 machines**. Port-hiding and camouflage claims are consistent.

## Summary

| Stage | Status | Evidence |
| --- | --- | --- |
| Graph / Network M5b | MEASURED | `m5b_evasion.md` (threshold 0.000844) |
| Host syscall evasion | MEASURED (SAE weak + hybrid rule) | `host_evasion_results.md` (SAE baseline 0.1982 < thr 0.2396, not detected; hybrid dim-127 rule flags all 3, no evasion; ADFA-LD AUC 0.71, 1/374 at 1% FPR) |
| Host drift M6-equivalent | WIRED (6/6 tests) | `host_drift_results.md` (benign/attack stable; synthetic +0.0652 alarms) |
| Drift M6 W7-8 | PASS (7/7 tests) | `docs/WEEK7_DRIFT_MONITOR.md` + smoke evidence |
| Validation (tests/docs) | PASS WITH CAVEATS | `WEEK7_VALIDATION_2026-11-27.md` |
