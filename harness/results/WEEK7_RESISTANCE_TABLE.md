# Week 7 Resistance Table — DEEP-PC

Generated: 2026-11-27T05:39Z (UTC) on DEEP-PC.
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
- The evasion harness needs a **128-D** `HostFeatureVector`.
- The audit verdict is that 153-D and 128-D are fundamentally non-interchangeable; Person B
  must train `HostAutoencoder(128)` on `data/splits/host_train_features_128d.npy`.

On this checkout, `data/splits/` and `harness/results/evasion_variants/` are absent.
No host numbers are reported, per the method rule ("never fabricate or estimate a score").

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
- Tests: `tests/test_week7_drift.py` 7/7 passing. Full suite on this machine:
  29 passed, 2 environmental failures (`shap` not installed; `data/splits/` absent).

## Summary

| Stage | Status | Evidence |
| --- | --- | --- |
| Graph / Network M5b | MEASURED | `m5b_evasion.md` (threshold 0.000844) |
| Host syscall evasion | STAGED / BLOCKED | Case C guard + Week 7 audit (153-D vs 128-D) |
| Drift M6 W7-8 | NOTED | `docs/WEEK7_DRIFT_MONITOR.md` + smoke evidence |
