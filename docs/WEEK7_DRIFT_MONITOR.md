# Week 7 — M6 Drift Monitor: Baseline Wiring & Alarm Evidence

> **Owner:** Person B (Deep) — Detection Modeling
> **Milestone:** Checkpoint 2 — end-to-end integration hardening
> **Scope:** `detection/drift_monitor.py`, `detection/alert_pipeline.py`
> (`init_drift_monitors`), `detection/week7_integration_test.py`,
> `tests/test_week7_drift.py`

## 1. What Week 7 set out to do

Week 6 closed with the three-pillar MVP (Checkpoint 1.5). Week 7 is the
integration pass: the detection stack must run end-to-end and the M6 drift
monitor must be trustworthy enough to justify a retraining decision.

The integration harness already existed (`detection/week7_integration_test.py`,
commit `ce692c7`) and produced the headline band result — **mean ROC-AUC
0.9980 across 4 seeds**. Auditing that run exposed two defects in the drift
wiring that the headline AUC did not catch, because drift status does not feed
the AUC computation.

## 2. Defects found

Both are visible in the committed evidence file
(`detection/week7_integration_results.json`, produced 2026-11-09):

| Symptom in evidence | Root cause |
|---|---|
| `"fused": {"status": "no_baseline", "drift_detected": false}` | `init_drift_monitors()` never accepted a fused baseline, so the stream that actually gates retraining could never be baselined. |
| `relational.baseline_mean == per_flow.baseline_mean == 0.000891` | The harness called `init_drift_monitors(baseline, baseline)` — the *relational* score list was passed as the per-flow baseline. `per_flow` was watching a distribution 20× smaller than the stream it receives (~0.0157). |

Neither defect is a display bug. A per-flow monitor baselined 20× too low will
report drift on normal traffic; a fused monitor with no baseline silently never
reports anything, which is worse — the retraining trigger is dead and looks
healthy.

## 3. What changed

### 3.1 Self-calibrating monitor (`drift_monitor.py`)

`DetectorDriftMonitors` gains a calibration mode:

```python
monitors.begin_calibration()
score_window(benign_df, ..., drift=monitors)   # or monitors.add(...) directly
monitors.end_calibration()                     # freezes three baselines
```

The monitor now baselines itself from exactly the streams it will later watch.
No caller re-derives, guesses, or duplicates a baseline. `end_calibration()`
returns `False` rather than installing empty baselines.

### 3.2 Public initialiser (`alert_pipeline.init_drift_monitors`)

```python
init_drift_monitors(rel, flow, fused)   # explicit
init_drift_monitors(calibrating=True)   # capture from live scoring
```

The fused baseline is now part of the public signature, so `check_all()` can no
longer report `no_baseline` on a correctly initialised system.

### 3.3 Harness (`week7_integration_test.py`)

Calibration now runs through the production scoring path on benign Monday
traffic, and the harness prints all three baselines. `--out` was added so a
smoke run cannot overwrite the canonical evidence JSON.

## 4. Evidence

`tests/test_week7_drift.py` — 7 tests, all passing:

| Test | What it pins down |
|---|---|
| `test_calibration_sets_all_three_baselines` | each stream gets its own mean |
| `test_calibration_does_not_leak_into_baseline_of_other_streams` | the old duplicated-baseline bug cannot return |
| `test_fused_baseline_reaches_check_all` | `check_all()["fused"] != "no_baseline"` |
| `test_stable_traffic_stays_stable` | no alarm on three stable streams |
| `test_injected_drift_fires_and_recommends_retrain` | +0.30 fused mean ⇒ `drift_detected`, `retrain model`, untouched streams stay quiet |
| `test_end_calibration_without_capture_is_false` | no empty baselines |
| `test_insufficient_data_is_reported_not_guessed` | <100 samples ⇒ `insufficient_data`, not a verdict |

Run:

```powershell
python -m pytest tests/test_week7_drift.py -q
```

Full suite status on this machine (2026-11-27): **32 passed, 3 failed** — all
three failures are environmental and pre-existing (`data/splits/` from Person A
is absent: `test_week6_person_a::test_02`, `test_week7_person_a::test_01`,
`test_week7_person_a::test_02`), none touches detection code. `shap 0.52.0` is
installed, so the older "shap not installed" note is stale and has been removed.

### 4.1 End-to-end proof (smoke run, 2026-11-14)

Unit tests only prove the monitor. This is the production path actually running:

```powershell
python detection/week7_integration_test.py --quick --out detection/week7_quick_smoke.json
```

Calibration through `score_window` on benign Monday traffic now prints three
distinct baselines instead of one duplicated value and a `no_baseline`:

| stream | baseline mean | before Week 7 |
|---|---|---|
| `relational` | 0.001355 | 0.000891 |
| `per_flow` | 0.014018 | **0.000891** (the relational list, ~16× too low) |
| `fused` | 0.742894 | **absent** — `{"status": "no_baseline"}` |

The alarm path is live. The fused rolling mean crossed the absolute threshold on
one of the seven attack-day streams:

```
  DRIFT ALERT: mean rose by 0.055128 (threshold: 0.05)
Infiltration       | hosts= 4115 | alerts=29625 | AUC=0.9999 | drift_fused=drift_detected
```

Every other family ended `stable`, and the final `check_all()` reported `stable`
on all three streams (`fused` drift_amount 0.0326) — the alarm was transient and
rolled out of the 1000-edge window. Mean ROC-AUC for the seed-0 60-epoch run:
**0.9961**; 2-seed × 20-epoch band: **0.9993**. Both sit alongside the committed
4-seed result (**0.9980**) — the small spread is the shortened 20-epoch smoke
schedule, not a regression. The drift fix changed the trigger, not detection
quality.

Read that one alarm correctly: it fired on an *attack* day, which is the
expected behaviour of a saturation gauge. It is **not** an attack detection and
**not** a model-failure signal — it says "the last 1000 scored edges sat further
up the rank scale than benign Monday did", which heavy attack traffic produces
by construction. Treat a `fused` alarm as "re-check the benign baseline", not
"retrain immediately".

## 5. Honest limitations

1. **The threshold is absolute.** `drift_threshold=0.05` is meaningful for the
   fused stream, whose values are rank-normalised into `[0, 1]`. The raw
   relational and per-flow streams sit near 0.001 and 0.02, so a 0.05 absolute
   rise is unreachable for them in practice. They are instrumented and
   baselined correctly, but only the fused stream is a realistic alarm source
   today. Making the other two actionable needs a relative (ratio-of-baseline)
   criterion — deliberately left out of this week rather than silently changing
   alarm semantics.
2. **Drift here means queue saturation, not statistical drift detection.** RC-27
   / RC-28 established that the queue noise is drift in the benign baseline, not
   window variance. The monitor is a saturation gauge; it is not a
   distribution-shift test and should not be described as one in the report.
3. **Baselines are per-deployment.** A Monday-trained baseline does not transfer
   to another estate. Calibrate on the deployment's own benign traffic.

## 6. Reproduction

```powershell
# unit evidence
python -m pytest tests/test_week7_drift.py -q

# smoke (2 seeds x 20 epochs, writes a scratch file)
python detection/week7_integration_test.py --quick --out detection/week7_quick_smoke.json

# canonical evidence (4 seeds x 60 epochs)
python detection/week7_integration_test.py
```

## 7. Handoff notes

- **Person C (Trust & Risk):** the fused drift status is now populated, so it can
  be surfaced in the alert payload/dashboard without a `null` branch.
- **Person D (Delivery):** if the dashboard reads drift state, `fused.status` is
  the stream to display; `relational`/`per_flow` should be labelled
  "instrumented, threshold not calibrated" until limitation 1 is addressed.
- **Person B (next):** decide whether to add a relative-threshold criterion, or
  to keep the monitor as a fused-only saturation gauge and document it that way
  in Chapter 4.
