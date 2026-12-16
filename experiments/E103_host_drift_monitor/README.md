# E103 — Host M6-equivalent drift monitor wiring test

**Verdict:** **PASS** (wiring test only) — the host rolling-mean drift monitor stays stable on benign and attack streams and raises `drift_detected` on a labelled synthetic `+0.06` shift. This is not evidence of real-world host concept drift.

## Aim

Wire the project-wide M6 drift rule (rolling-mean rise of `+0.05` over a 1,000-score window → `drift_detected`, recommendation `retrain model`) to 128-D host SAE reconstruction scores, and verify:

1. a disjoint benign test stream from the same distribution stays `stable`;
2. an attack stream does **not** trigger a drift alarm (it is not concept drift, and the host detector is weak);
3. a labelled synthetic `+0.06` score shift does trigger the alarm, proving the wiring works end to end.

## Protocol

- Model: canonical E96 seed-0 128-D SAE (`detection/host_autoencoder_128d.pt`, bottleneck 4, threshold `0.2412448674`, threshold source `99th percentile of benign validation scores`).
- Feature extractor: built from the checkpoint's stored `vocab` and `bigram_vocab` (not re-fitted).
- Split: E96 `split_traces(traces, seed=0)`.
  - Baseline: `val_b` benign traces (`n=2,186`), mean `0.200293`, std `0.012085`.
  - Stream 1 `benign_test_split`: disjoint `test_b` benign traces (`n=2,186`).
  - Stream 2 `attack_traces`: all ADFA-LD attack traces (`n=746`), not concept drift — included to show the weak score shift honestly.
  - Stream 3 `synthetic_plus_0.06`: same 746 attack scores with `+0.06` added, explicitly labelled `synthetic=true`.
- Monitor: `HostDriftMonitor` / `detection/drift_monitor.py` alarm rule `threshold=0.05` on current mean minus baseline mean (window size 1000). Streams shorter than 100 samples would return `insufficient_data`; all three have ≥746.

## Results

| Stream | n | Baseline mean | Current mean | Drift amount | Threshold | Status | Recommendation | Synthetic |
|---|---|---|---|---|---|---|---|---|
| `benign_test_split` | 2186 | 0.200293 | 0.200550 | +0.000257 | 0.05 | **stable** | no action needed | no |
| `attack_traces` | 746 | 0.200293 | 0.208894 | +0.008601 | 0.05 | **stable** | no action needed | no |
| `synthetic_plus_0.06` | 746 | 0.200293 | 0.268894 | +0.068601 | 0.05 | **drift_detected** | retrain model | **yes** |

## Interpretation

- **Wiring works:** the benign test stream drifts by only `+0.000257`, the attack trace distribution by `+0.008601` (both far below `0.05` and `stable`), and the injected `+0.06` shift triggers `+0.068601 → drift_detected` with `retrain model`.
- **Scope limits (must accompany any citation):**
  - This is a **saturation / wiring gauge**, not a statistical concept-drift detector. The `+0.05` rule is absolute and tuned for the project's rank-normalised fused stream; host MSE sits near 0.20, so an absolute +0.05 shift is arbitrary until calibrated against host traffic over time.
  - The attack stream is **not** drift evidence. Its small `+0.0086` change mirrors the weak detector gap (E96 test AUROC 0.7448) and shows that attack traffic does not masquerade as distribution drift here.
  - Stream 3 is **synthetic** (scores + 0.06). No real-data host drift claim is made.
  - The earlier branch baseline (`mean 0.201934`, benign drift `-0.005661`, attack `+0.0052`, synthetic `+0.0652`) used a non-shuffled half split of ordered `val_benign`; this E103 version uses the E96 split with checkpoint vocab and supersedes it (`mean 0.200293`, `+0.000257`, `+0.008601`, `+0.068601`).

## Files

- Script: `experiments/E103_host_drift_monitor/exp_e103_host_drift.py`
- Implementation: `harness/host_drift_smoke.py`, `detection/host_drift_monitor.py`
- Raw JSON: `experiments/E103_host_drift_monitor/exp_e103_host_drift.json`
- Regenerated harness outputs: `harness/results/host_drift_results.json`, `harness/results/host_drift_results.md`
- Tests: `tests/test_host_drift.py`

## Reproduce

```bash
python experiments/E103_host_drift_monitor/exp_e103_host_drift.py
pytest tests/test_host_drift.py -q
```

Related: E96 (canonical checkpoint/split), E102 (evasion harness).
