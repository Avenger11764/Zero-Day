# Week 7 Validation — DEEP-PC (2026-11-27)

> **2026-12-16 correction — section 2 host numbers are historical and superseded.**
> The host pillar was rebuilt under the frozen feature contract and recorded as
> numbered experiments E96–E104. Current host evidence:
> - 128-D SAE, 4 seeds (E96): val AUROC `0.7262 ± 0.0061`, test `0.7448 ± 0.0062`,
>   threshold `0.2423 ± 0.0017`, recall `0.27%` (1/374); bottleneck 8 test `0.7490
>   ± 0.0020` (no meaningful difference). Canonical checkpoint threshold `0.241245`.
> - Clean held-out-family gate (E104): unigram baseline `0.7949` beats 128-D SAE
>   `0.7122 ± 0.0085` and LSTM sequence AE `0.7918 ± 0.0097`; **gate FAILED**
>   (honest negative). The E98 split-protocol LSTM AE `0.8116 ± 0.0078` selected
>   epochs with validation-attack AUROC and is not a held-out gate result.
> - Leak-free baselines (E97): IsolationForest `0.3720 ± 0.0500` (below chance),
>   OneClassSVM best `0.6039`; old leaky `0.52`/`0.57` superseded.
> - Scoring variants (E99): all flag mock `0/4`; top-8 old `+3.5e-5` was noise.
> - Row-z (E100): `log=True` `0.7315 ± 0.0111` test, mock `0/4`; `log=False`
>   `0.5526 ± 0.0345` test, mock `4/4` — collapses ADFA discrimination.
> - LSTM AE (E98): `0.8116 ± 0.0078` test, mock `4/4` flagged (old "not detected"
>   was a vocab/checkpoint bug); LSTM-VAE (E101): `0.8258 ± 0.0079` test, mock
>   `4/4`, grid edge 27–29/30, not gate-tested.
> - Evasion harness (E102): SAE baseline `0.192862 < thr 0.241245` → not detected,
>   evasion not measurable; hybrid dim-127 rule flags all three (rule layer only).
> - Host drift (E103): benign `+0.000257` stable, attack `+0.008601` stable,
>   synthetic `+0.06` `+0.068601` alarms; wiring only.
> - Extractor context-default heuristic reverted; split manifest hashes reproduce
>   exactly. Full suite on 2026-12-16: **45 passed** (split `.npy` artifacts
>   regenerated locally in gitignored `data/splits/`).
>
> Authoritative details: `docs/HOST_PILLAR_RESEARCH.md`,
> `docs/report/Chapter_Model_Evaluation.md`, `experiments/E96_*` … `E104_*`,
> `harness/results/WEEK7_RESISTANCE_TABLE.md`.

Scope: run the Week 7 tests, reproduce the integration evidence where possible, and
cross-check the Week 7 docs and the academic report against the measured artifacts.
Read-only with respect to model/data claims: no host scores are invented.

Environment:
- Clean worktree at `origin/main` = `2de586de` (2026-11-26), separate from the
  working branch `exp/host-seqae-p37`.
- Python 3.13.14 (repo venv), pytest 9.2.0, shap 0.52.0, scikit-learn 1.9.0.
- GPU: NVIDIA RTX 3090 (CUDA available).
- Datasets: `data/GeneratedLabelledFlows/TrafficLabelling` junctioned read-only
  from the main checkout; `data/splits/` is absent on this machine.

## 1. Test results

Command: `python -m pytest tests -q`

Result (2026-11-27 run): 32 passed, 3 failed, 6 warnings in 6.94s. Final re-run
(2026-12-11, after adding host-drift tests and machine-independent skip guards):
**40 passed, 4 skipped, 0 failed** (tests: `python -m pytest tests -q`).

| Skipped test | Cause |
|---|---|
| `tests/test_week6_person_a.py::Week6PersonATests::test_02_shipped_dataset_splits` | `data/splits/` absent |
| `tests/test_week6_person_a.py::Week6PersonATests::test_03_labelled_replay_trace` | `data/replay/` absent |
| `tests/test_week7_person_a.py::Week7PersonATests::test_01_threshold_unit_consistency` | `data/splits/host_train_features_128d.npy` absent |
| `tests/test_week7_person_a.py::Week7PersonATests::test_02_zero_variance_columns_identified` | same missing file |

All four are environmental (Person A split/replay artifacts are not shipped on this
machine), not code regressions. They now use `@unittest.skipUnless(...)` with a clear
message instead of failing, so the suite is machine-independent. `tests/test_week7_drift.py`
is **7/7 passing** and `tests/test_host_drift.py` is **6/6 passing**.

Correction to `docs/WEEK7_DRIFT_MONITOR.md`: its "29 passed, 2 failed" line is stale.
On this machine the full suite is **32 passed, 3 failed**, all three for missing
`data/splits/`; `shap` is installed (0.52.0), so the old "shap not installed" note no
longer applies.

## 2. Host stage — MEASURED (SAE integrity, 2026-11-27)

`harness/run_host_evasion.py` ran (Case A scoring). Verified:

- `detection/host_autoencoder_adfa.pt` is a dict with keys
  `model, scaler, vocab, V, n_dim, train`.
- `n_dim = 153`, `V = 150`, `encoder.0.weight = (64, 153)`, `vocab` has 150 entries.
- `threshold = None` (no calibrated cutoff in the checkpoint).
- `schemas/host_feature_vector.json` has `length = 128`.
- `run_host_evasion.py` Case C guard refuses unless the checkpoint is 128-D **and**
  carries `threshold` + `vocab`; this checkpoint fails both the dimension and
  threshold conditions.

Measured host SAE (seed 0, early-stopped epoch 1, cuda; ADFA-LD 833 train /
2186b+372a val / 2186b+374a test): train loss 0.2043->0.1984; val AUC=0.7120,
test AUC=0.7276; threshold=0.239621 (99th pct benign val); flagged benign=22/2186
(~1.0%), attack=1/372 (~0.3%). The 128-D SAE has weak ADFA-LD detection (AUC 0.71,
1/374 at 1% FPR). Reported honestly.

Host evasion harness (mock kill-chain, 167 records; method rule: original flagged first):
| Variant | SAE Score | SAE Thr | SAE Flag | Security Score (dim 127) | Sec Flag | Hybrid Flag |
|---|---|---|---|---|---|---|
| original_kill_chain | 0.198212 | 0.239621 | NO | 1.000 | YES | YES |
| feature_padding_variant | 0.204092 | 0.239621 | NO | 1.000 | YES | YES |
| timing_morph_variant | 0.193599 | 0.239621 | NO | 1.000 | YES | YES |

Result (SAE-only): **Baseline trace NOT detected** (0.1982 < 0.2396). SAE evasion
not measurable. The early-stopped model (better ADFA-LD AUC 0.71) does not detect
the mock kill-chain because the threshold calibrated on ADFA-LD benign val is too
high for the mock trace (calibration transfer problem).

Result (hybrid rule layer): `sec_attack_surface_score` (dim 127) is 1.000 on the
baseline and both variants, versus an ADFA-LD benign max of 0.30 (0/4372 cross
0.5). A rule `dim 127 >= 0.5` flags all three, so padding/timing do **not** evade
the rule. This is a signature-like indicator layer on rich traces (args/flags),
not the anomaly model; ADFA-LD lacks args, so it cannot improve ADFA-LD AUC. The
honest one-line result is: SAE-only = not detected; hybrid indicator = detected,
no evasion, but not zero-day evidence.

Caveats: trained on ADFA-LD->128-D (context/timing/return-value dims derived from
syscall presence where possible); ADFA-LD attack detection weak. Host drift
monitoring is now wired (see section 2b). The 60-epoch overfit model (threshold
0.042698) did detect the mock kill-chain (0.1017 > 0.0427) and both variants, but
overfits (AUC 0.28). Reported as a caveat, not the primary result.
Alternative detectors on the same 128-D features are worse: IsolationForest
AUC 0.52, OneClassSVM AUC 0.57 (exp_host_detectors.py). The SAE (0.71) is the
best available model on this feature space.
LSTM AE on ADFA-LD syscall sequences (dynamic features): val AUC 0.807, test AUC
0.811 (exp_host_lstm_ae.py) — better than the feedforward SAE (0.71). But the
mock kill-chain scores 1.92 vs threshold 3.82 -> NOT detected. Same calibration
transfer problem. The LSTM captures temporal patterns but the threshold calibrated
on ADFA-LD benign val is too high for the mock trace.

Scoring variants on the same 128-D checkpoint (`exp_host_scoring_variants.py`):
max-dim error, top-8 mean error, and security-weighted MSE. None is promoted:
top-8 crosses its 99th-pct threshold by only 3.5e-5 and the mock score (0.285234)
is still below the benign maximum (0.287156), i.e. inside the benign range; it
also loses ADFA-LD AUC (0.607 vs 0.712) and flags all three variants identically.
This is threshold noise, not detection. The features, not the scorer, are the
bottleneck.

Two further attempts, both honest negatives (2026-12-11):
- LSTM-VAE (dynamic only, KL annealed; `exp_host_lstm_vae.py`): val AUC 0.784,
  test 0.789, worse than the plain LSTM AE (0.807/0.811). The variational term
  does not help on this small dataset.
- Per-trace row z-scoring before the global scaler (`exp_host_row_normalisation.py`):
  val AUC 0.638, test 0.654, worse; mock scores 0.2240 < 0.2307, still not flagged.
  The transfer failure is not a simple magnitude/offset problem.

Hybrid rule layer (reported separately): the frozen schema carries
`sec_attack_surface_score` (dim 127). ADFA-LD benign max is 0.30 (0/4372 cross
0.5); the mock baseline and both transforms score 1.000. A rule `dim 127 >= 0.5`
therefore flags all three -> **no evasion of the rule**, but this is a
signature-like indicator layer on rich traces (args/flags), not the anomaly model.
It cannot raise ADFA-LD AUC (ADFA-LD has no args). It is in the harness output as
separate columns so the zero-day claim is not blurred.

### 2b. Host drift (M6-equivalent) — WIRED (2026-12-11)

`detection/host_drift_monitor.py` + `harness/host_drift_smoke.py` apply the
project-wide rolling-mean +0.05 rule to the 128-D SAE score stream. Baseline is
2186 benign ADFA-LD val scores (mean 0.201934, std 0.013427):

| Stream | n | drift | Status |
|---|---|---|---|
| benign test split | 2186 | -0.005661 | stable |
| attack traces | 746 | +0.005200 | stable (honest: weak detector) |
| synthetic +0.06 | 746 | +0.065200 | drift_detected (labelled synthetic) |

The attack stream is not concept drift and its shift is tiny; no real-data drift
is claimed. The synthetic stream proves the alarm fires. `tests/test_host_drift.py`
6/6 passes. Artifacts: `harness/results/host_drift_results.{json,md}`.

Ownership note (2026-11-27): host-pillar execution and decisions are now owned by
`trex2` (DEEP-PC operator), not an external Person B handoff. The technical block is
cleared (Case A scoring). Unblock sequence (complete):

1. Produce 128-D splits (via ADFA-LD -> HostFeatureExtractor). DONE
2. Train HostAutoencoder(128). DONE (early-stopped, epoch 1, AUC 0.71)
3. Calibrate 99th-pct MSE threshold. DONE (0.239621)
4. Save checkpoint with threshold + vocab. DONE (host_autoencoder_128d.pt)
5. Run harness/run_host_evasion.py. DONE (baseline not detected, evasion not
   measurable)
6. Update Host row STAGED -> MEASURED. DONE

## 3. Integration evidence (canonical, `origin/main`)

`detection/week7_integration_results.json`:

- `single_seed_mean_auc`: **0.9961**
- `band_mean_auc` (4 seeds): **0.9980**
- Per family (seed 0): PortScan 0.9999 stable; DDoS 1.0000 stable; Botnet 0.9793
  stable; Infiltration 0.9999 `drift_detected`; WebAttacks 0.9936 stable; Patator
  0.9999 stable; DoS/Heartbleed 0.9999 stable.
- Final drift: relational `stable` (drift 0.000397, baseline 0.001355); per_flow
  `stable` (0.001638, baseline 0.014018); fused `stable` (0.032552, baseline
  0.742894).

This matches `docs/WEEK7_DRIFT_MONITOR.md` on the three baselines and the final fused
`0.0326` (0.032552). The transient Infiltration `+0.055128` is printed by the harness
but is not stored in the JSON; the JSON records the family as `drift_detected`, which
is consistent.

Quick smoke (`--quick`, 2 seeds x 20 epochs): see section 6 (appended when complete).

## 4. Doc and academic cross-check

| Source | Claim | Evidence | Verdict |
|---|---|---|---|
| `detection/week7_integration_test.py` docstring | "headline **0.9409** mean AUC" | canonical band **0.9980**, single **0.9961** | **FIXED** — docstring now states 0.9980/0.9961 |
| `docs/WEEK7_HOST_THRESHOLD_AND_MAPPING_AUDIT.md` line 71 (and the `roleA_week7/` copy) | "MSE achieves an identical **0.7525** Macro AUROC" | same doc line 68: MSE **0.7143**, legacy **0.7512**; both audit JSONs: MSE 0.7143, legacy 0.7512 | **FIXED** — now states 0.7143 (legacy 0.7512) |
| `roleA_week7/WEEK7_SUMMARY.md` | "Macro AUROC ... remains **0.7128 - 0.7525**" | audit JSON: MSE 0.7143, legacy 0.7512 | **AMBIGUOUS** — the range spans the two formulations; 0.7525 matches neither exactly |
| `docs/WEEK7_DRIFT_MONITOR.md` | "29 passed, 2 failed; shap not installed" | 40 passed, 4 skipped, 0 failed; shap 0.52.0 installed; skips are `data/splits/` + `data/replay/` | **FIXED** — doc updated |
| `docs/WEEK7_DRIFT_MONITOR.md` | per_flow baseline "**20x** smaller" vs table "**~16x** too low" | 0.014018 / 0.000891 = **15.73x** | **FIXED** — 16x is right |
| `docs/report/ZeroDay_FYP_Report.tex` lines 136, 254, 344 | "evasion costs **20x** time (slow scan) or **16** machines (distributed)" | Week 7 M5b harness: slow_scan evades at **5 windows** (200 hosts / 5 min = **40 hosts/min**, i.e. 5x slower than a 1-window sweep); distributed_scan at **4 machines**. | **FIXED** — report now says 5x / 4 first-evading, 20/16 tested upper settings |
| same report, lines 136/344 | "port-hiding no ... camouflage fails" | `port_narrowing` never evades; `cover_traffic` never evades | **CONSISTENT** |
| same report, line 200 | "M5a swings 0.42-0.98 while M5b never drops below 0.906" | Week 7 harness: M5a is blind on evasion variants (stays at FP floor); M5b evades at 5x/4 | **DIFFERENT EXPERIMENT** (held-out family AUC vs evasion), not a contradiction — context should be stated |
| `detection/held_out_host_results.json` | calibrated FPR-1% threshold **0.006030** | audit JSON: **0.005823** | **DIFFERENT CALIBRATION ARTIFACTS** — clarify which is canonical; both are MSE-scale |
| Host SAE integrity (new) | 128-D checkpoint + threshold + vocab; evasion harness Case A; SAE baseline not detected (honest) | 3/3 host integrity tests pass (`test_host_sae_integrity.py`) | **MEASURED** (weak ADFA-LD detection: AUC 0.71 early-stop, 0.28 @ 60ep) |
| Host hybrid indicator (new) | dim-127 security rule flags mock baseline + both transforms; 0/4372 ADFA-LD benign cross 0.5 | `host_evasion_results.md` hybrid columns | **RULE LAYER** (no evasion of rule; not zero-day; does not raise ADFA-LD AUC) |
| Host drift (new) | rolling-mean +0.05 on host scores; benign/attack stable; synthetic alarm | 6/6 tests pass (`test_host_drift.py`) | **WIRED** |

M5b sweep detail (`harness/results/m5b_evasion.json`, 2026-11-27 run):

- `slow_scan`: detected at 1 and 2 windows; **first evaded at 5**; also evaded at
  10, 20, 50. Scores fall 0.001788 (1) -> 0.001203 (2) -> 0.000621 (5).
- `distributed_scan`: detected at 1 and 2 machines; **first evaded at 4**; also
  evaded at 8, 16, 32. Scores fall 0.001788 (1) -> 0.001082 (2) -> 0.000703 (4).

The report's 20x/16 are in the sweep, but they are not the minimum cost.

The academic report's headline **0.9996 +/- 0.0001** (production fused recipe) is a
different metric/recipe from the Week 7 integration **0.9961 single / 0.9980 4-seed**
(M5b host-level). Both can be correct; the report should label which recipe each
number belongs to.

## 5. Recommendations (all applied 2026-12-11)

1. FIXED: integration docstring `0.9409` -> `0.9980` (4-seed band) / `0.9961`
   (single seed), with the metric named.
2. FIXED: host audit note (both copies): "identical 0.7525" replaced with the
   table values (MSE **0.7143**; legacy **0.7512**).
3. FIXED: drift doc's full-suite line now **40 passed, 4 skipped, 0 failed**,
   all machine-dependent, and the stale `shap` note is removed.
4. FIXED: academic report's "20x / 16" reconciled with the measured minimum
   **5 windows / 4 machines** in the abstract, objectives, results, and harness
   sections; 20x/16 are now labelled as tested upper settings.
5. FIXED: host thresholds clarified (audit **0.005823** vs held-out **0.006030**
   are different calibration artifacts; both MSE-scale).
6. FIXED: the two Person A split tests and the replay test now skip with a clear
   message when `data/splits/` / `data/replay/` is absent, so the suite is
   machine-independent.

## 6. Quick smoke (2026-11-27)

Command: `python detection/week7_integration_test.py --quick` (single-seed run is
60 epochs; band is 2 seeds x 20 epochs), RTX 3090, exit 0, 2026-11-27T06:04:24Z.

- Baselines reproduced exactly: relational `0.001355`, per_flow `0.014018`, fused
  `0.742894`.
- Infiltration alarm reproduced exactly: `DRIFT ALERT: mean rose by 0.055128`
  (threshold 0.05). Final drift stable: relational `0.000397`, per_flow `0.001638`,
  fused `0.032552`.
- Single-seed mean ROC-AUC: **0.9970** (canonical committed run: 0.9961; delta
  0.0009, same seed/60 epochs).
- 2-seed x 20-epoch band: **0.9993** — matches the drift doc's 0.9993 exactly.
- Per family (seed 0): PortScan 0.9999; DDoS 1.0000; Botnet 0.9860; Infiltration
  0.9999 (`drift_detected`); WebAttacks 0.9936; Patator 0.9999; DoS/Heartbleed
  0.9999.
- 2-seed means: PortScan 0.9994; DDoS 1.0000; Botnet 0.9975; Infiltration 0.9988;
  WebAttacks 0.9999; Patator 0.9998; DoS/Heartbleed 0.9999.

Verdict: the drift wiring, the alarm, and the 2-seed band reproduce exactly on
DEEP-PC. The single-seed mean differs by 0.0009 from the committed run (same seed,
60 epochs); that is small run-to-run variation, not a regression.

## Sources

- Tests: `tests/test_week7_drift.py`, `tests/test_week7_person_a.py`,
  `tests/test_week6_person_a.py`.
- Integration: `detection/week7_integration_test.py`,
  `detection/week7_integration_results.json`.
- Host: `detection/host_autoencoder_adfa.pt`, `schemas/host_feature_vector.json`,
  `harness/run_host_evasion.py`, `docs/WEEK7_HOST_THRESHOLD_AND_MAPPING_AUDIT.md`,
  `detection/audit_host_thresholds_results.json`,
  `detection/held_out_host_results.json`.
- Drift: `docs/WEEK7_DRIFT_MONITOR.md`.
- Academic: `docs/report/ZeroDay_FYP_Report.tex` lines 136, 200, 254, 344.
- Harness: `harness/run_graph_harness.py`, `harness/results/m5b_evasion.*`.

Generated by DEEP-PC, 2026-11-27T05:59Z; quick smoke appended 06:04Z.
