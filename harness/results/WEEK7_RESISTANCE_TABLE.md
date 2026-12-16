# Week 7 Resistance Table — DEEP-PC

Generated: 2026-11-27T05:39Z (UTC) on DEEP-PC; validation update 2026-11-27T06:00Z;
host drift + doc/report fixes 2026-12-11; host pillar rebuilt 2026-12-16 (E96–E104, supersedes
all earlier host numbers in this table).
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

## 2. Host pillar (rebuilt 2026-12-16, E96–E104) — MEASURED HONEST NEGATIVE

Status: **MEASURED, gate FAILED**. All numbers in this section are 4-seed
(ADFA-LD, `ddof=0`) from the numbered host experiments E96–E104; they supersede
the 2026-11-27/12-11 single-seed notes. Full detail:
`docs/report/Chapter_Model_Evaluation.md`, `experiments/E96_*` … `E104_*`.

### 2.1 Clean held-out-family gate (E104, Week-8 D1)

Protocol: train 833 benign; all 4,372 `val_benign` for benign threshold/eval;
all 746 attacks across 6 families; epoch selection and threshold use benign
traces only; threshold = 99th percentile benign val; macro AUROC = mean of
per-family AUROCs vs 4,372 benign val traces.

| Arm / baseline (E104) | Macro AUROC | Macro calibrated TPR at ~1% FPR | Gate |
|---|---|---|---|
| Unigram 50-D subspace baseline | **0.794858** | — | reference |
| Rich 128-D SVD baseline | 0.712815 | 1.43% @1% rank FPR | reference |
| Option A: 128-D SAE | 0.712220 ± 0.008536 | 0.23% ± 0.09% | **FAIL** |
| Option B: LSTM sequence AE | 0.791779 ± 0.009721 | 7.97% ± 3.71% | **FAIL** (−0.0031 vs baseline) |

`gate_passed=false`; best neural arm by macro AUROC is Option B (LSTM sequence
AE), still below unigram. Do not quote E98's split-protocol `0.8116` as a
held-out gate result (its epoch selection used validation-attack AUROC).
Fresh baseline rerun differs ~5e-6 from tracked `held_out_host_results.json`
(platform precision); conclusion unchanged.

### 2.2 Split protocol (E96–E103) — reference measurements

Split: 833 benign train; 2,186 benign + 372 attack val; 2,186 benign + 374
attack test; threshold 99th percentile benign val, strict `>`.

| Experiment | Model / setting | Val AUROC | Test AUROC | Test attack recall | Mock baseline | Verdict |
|---|---|---|---|---|---|---|
| E96 | 128-D SAE, bottleneck 4 (canonical) | 0.7262 ± 0.0061 | 0.7448 ± 0.0062 | 0.27% (1/374) | 0.1929 < thr 0.2423 → 0/4 | NEGATIVE |
| E96 | 128-D SAE, bottleneck 8 | 0.7318 ± 0.0037 | 0.7490 ± 0.0020 | 0.27% | — | ablation: no meaningful gain |
| E97 | IsolationForest, raw | 0.3771 ± 0.0450 | 0.3720 ± 0.0500 | 0.33% | — | NEGATIVE (below chance) |
| E97 | OneClassSVM, raw ν=0.1 (best) | 0.5961 ± 0.0000 | 0.6039 ± 0.0000 | 0.00% | — | NEGATIVE |
| E98 | LSTM sequence AE | 0.7997 ± 0.0077 | 0.8116 ± 0.0078 | 5.88% ± 4.60% | 6.5269 > thr 4.5510 → **4/4** | PARTIAL (fails E104) |
| E99 | SAE max-dim scorer | 0.5297 ± 0.1745 | 0.5292 ± 0.1766 | 1.34% ± 1.21% | 0/4 | NEGATIVE |
| E99 | SAE top-8 mean scorer | 0.6876 ± 0.0296 | 0.7041 ± 0.0154 | 0.33% ± 0.29% | 0/4 | NEGATIVE |
| E99 | SAE security-weighted MSE | 0.7319 ± 0.0081 | 0.7485 ± 0.0086 | 0.27% | 0/4 | NEGATIVE |
| E100 | SAE + row-z, `log=True` (clamp bug path) | 0.7129 ± 0.0115 | 0.7315 ± 0.0111 | 0.00% | 0/4 | NEGATIVE |
| E100 | SAE + row-z, `log=False` | 0.5293 ± 0.0342 | 0.5526 ± 0.0345 | 0.27% | **4/4** | NEGATIVE (collapses ADFA) |
| E101 | LSTM-VAE (deterministic μ eval) | 0.8089 ± 0.0084 | 0.8258 ± 0.0079 | 10.29% ± 1.83% | 6.7026 > thr 3.6287 → **4/4** | PARTIAL (grid edge, not gate-tested) |

All E99 scorers flag the padding and timing mock variants `0/4` as well. The old
"top-8 yes by +3.5e-5" was single-seed threshold noise. E98's corrected LSTM AE
detects the mock kill-chain `4/4` after fixing the numeric-vocab/name-vocab and
`V+1` checkpoint-shape bugs; timing scores identically to original because the
model ignores timestamps. E101 best epochs are 27–29 of 30 (truncated grid).
E96/E97/E98/E99/E100/E101 all have 4-seed bands; E98/E101 used validation-attack
AUROC for epoch selection (split protocol only).

### 2.3 Evasion harness (E102) — canonical E96 seed-0 checkpoint

Checkpoint `detection/host_autoencoder_128d.pt`: bottleneck 4, threshold
`0.241245`, threshold source `99th percentile of benign validation scores`.

| Variant | SAE score | SAE thr | SAE flag | Security score (dim 127) | Sec flag | Hybrid flag |
|---|---|---|---|---|---|---|
| original_kill_chain | 0.192862 | 0.241245 | NO | 1.000 | YES | YES |
| feature_padding_variant | 0.198940 | 0.241245 | NO | 1.000 | YES | YES |
| timing_morph_variant | 0.188204 | 0.241245 | NO | 1.000 | YES | YES |

Result (SAE-only): baseline NOT detected → **SAE evasion not measurable**.
E99 confirms across all 4 seeds: 0/4 flag every mock variant.
Result (hybrid rule): `sec_attack_surface_score` (dim 127) ≥ 0.5 flags all three
(ADFA-LD benign max 0.30, 0/4,372 cross 0.5). This is a signature-like rule layer
on rich args/flags, not an anomaly-model improvement and not zero-day detection;
reported separately so the zero-day claim is not blurred.
Artifacts: `harness/results/host_evasion_results.{md,csv}`,
`experiments/E102_host_evasion_sae/exp_e102_host_evasion.json`.

### 2.4 Host drift wiring (E103, PASS wiring only)

`detection/host_drift_monitor.py` + `harness/host_drift_smoke.py`, project-wide
rolling-mean +0.05 alarm rule, canonical E96 checkpoint/vocab, E96 split.
Baseline 2,186 benign val scores (`mean 0.200293`, `std 0.012085`).

| Stream | n | Drift | Status | Note |
|---|---|---|---|---|
| benign_test_split | 2186 | +0.000257 | stable | disjoint benign test split |
| attack_traces | 746 | +0.008601 | stable | not concept drift; weak detector |
| synthetic_plus_0.06 | 746 | +0.068601 | drift_detected | **synthetic**, labelled |

Wiring works, `tests/test_host_drift.py` passes; this is a saturation gauge, not
real-data concept-drift evidence. Artifacts:
`harness/results/host_drift_results.{json,md}`,
`experiments/E103_host_drift_monitor/exp_e103_host_drift.json`.

### 2.5 Corrections to earlier host claims

- `capture/host_feature_extractor.py`: reverted branch-derived ADFA-LD context
  defaults to frozen constants; rebuilding splits reproduces every tracked
  manifest SHA-256 exactly. ADFA-LD has no args/return/timing context.
- Old single-seed SAE numbers (`0.7120`/`0.7276`, threshold `0.239621`), old
  leaky IF/OCSVM (`0.52`/`0.57`), old LSTM "mock not detected" (`1.92 < 3.82`),
  old row-z (`0.638`/`0.654`), and old VAE (`0.784`/`0.789`) are **superseded**.
- The 60-epoch overfit model (threshold `0.042698`, ADFA-LD AUC 0.28) remains a
  caveat only, not a primary result.
- Host gate at Week 8 is a **measured negative**; no neural host arm is promoted
  to the production alert path.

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
| Host syscall detection (E96–E104) | MEASURED NEGATIVE at Week-8 gate | E104: unigram 0.7949 > LSTM AE 0.7918 ± 0.0097 > SAE 0.7122 ± 0.0085; split reference E96 SAE 0.7448, E98 LSTM AE 0.8116; see `docs/report/Chapter_Model_Evaluation.md` |
| Host syscall evasion (E102) | MEASURED (SAE weak + hybrid rule) | `host_evasion_results.md` (SAE baseline 0.192862 < thr 0.241245, not detected; hybrid dim-127 rule flags all 3, no evasion; 4-seed E99 confirms 0/4 flag mock) |
| Host drift M6-equivalent (E103) | WIRED (tests pass) | `host_drift_results.md` (benign +0.000257 / attack +0.008601 stable; synthetic +0.068601 alarms; wiring only) |
| Drift M6 W7-8 | PASS (7/7 tests) | `docs/WEEK7_DRIFT_MONITOR.md` + smoke evidence |
| Validation (tests/docs) | PASS WITH CAVEATS | `WEEK7_VALIDATION_2026-11-27.md` |
