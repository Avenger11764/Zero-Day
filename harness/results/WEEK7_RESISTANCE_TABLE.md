# Week 7 Resistance Table — DEEP-PC

Generated: 2026-11-27T05:39Z (UTC) on DEEP-PC; validation update 2026-11-27T06:00Z.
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

## 2. Host (`harness/run_host_evasion.py`) — STAGED / BLOCKED

Not run. The evaluator's Case C guard refuses to score unless the host checkpoint carries:

- `threshold` — calibrated cutoff on benign data (no default), and
- `vocab` (and optionally `bigram_vocab`) — the syscall vocabulary used at training time.

Blocking evidence from `docs/WEEK7_HOST_THRESHOLD_AND_MAPPING_AUDIT.md` (`origin/main`):

- Person B's checkpoint `detection/host_autoencoder_adfa.pt` expects **153** inputs.
  Verified 2026-11-27: `n_dim=153`, `V=150`, `encoder.0.weight=(64,153)`, `vocab` has
  150 entries, and `threshold=None`.
- The evasion harness needs a **128-D** `HostFeatureVector`; the frozen schema
  `schemas/host_feature_vector.json` has `length=128`.
- The audit verdict is that 153-D and 128-D are fundamentally non-interchangeable; Person B
  must train `HostAutoencoder(128)` on `data/splits/host_train_features_128d.npy`.

On this checkout, `data/splits/` and `harness/results/evasion_variants/` are absent.
No host numbers are reported, per the method rule ("never fabricate or estimate a score").

Ownership (2026-11-27): host-pillar execution and decisions are owned by `trex2`
(DEEP-PC operator), not an external Person B handoff. Unblock sequence: produce the
128-D splits -> train `HostAutoencoder(128)` -> calibrate the 99th-pct MSE threshold
-> save a checkpoint with `threshold` + `vocab` -> run `harness/run_host_evasion.py`
-> update this row from STAGED to MEASURED.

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
  `tests/test_week7_drift.py` 7/7 passing. Full suite: **32 passed, 3 failed**; all
  three failures are missing `data/splits/` artifacts (`test_week6_person_a::test_02`,
  `test_week7_person_a::test_01`, `test_week7_person_a::test_02`). `shap 0.52.0` is
  installed, so the older "shap not installed" note is stale.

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
| Host syscall evasion | STAGED / BLOCKED | Case C guard + Week 7 audit (153-D vs 128-D) |
| Drift M6 W7-8 | PASS (7/7 tests) | `docs/WEEK7_DRIFT_MONITOR.md` + smoke evidence |
| Validation (tests/docs) | PASS WITH CAVEATS | `WEEK7_VALIDATION_2026-11-27.md` |
