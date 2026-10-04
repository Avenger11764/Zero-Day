# E62 / E63 — Epoch-selection audit on LID-DS (one script, two protocols)

**Verdict: CVE-2014-0160 CONFIRMED selection-free (seq-AE wins 9/9 budgets).
CVE-2012-2122 uninformative (saturated). Both selection criteria found defective.**
· 2026-10-03

One script, two runs, because the second exists to fix the first. `exp_e62_rerun.py`
takes `--select test|val`; results land in `exp_e62_rerun.json` (leaky) and
`exp_e63_valselect.json` (corrected).

> **E62 is retracted. E63 supersedes it, but its own selector is also defective —
> which is the finding.** Both retractions are on the record rather than edited
> away, because the sequence is what produced the one result that survives.

## The chain of events, since the sequence is the substance

| | What was wrong | Cost |
|---|---|---|
| E58/E60 | Whole traces; **trace length is a near-perfect label proxy** on LID-DS (raw length-only AUC 1.0000 on CVE-2012-2122, 0.1850 → **0.815 inverted** on CVE-2014-0160, beating both arms) | absolute AUCs void |
| E61 | Grid still edge-pinned; run lost to a server restart | CVE-2014-0160 half lost |
| E62 | Fixed the edges **and the restart**, but **selected the epoch by maximising test AUC** | reported +0.1079 |
| E63 | Replaced the leak with benign-overfitting bias | drove count-AE below chance |

## Defect 1 — test-set epoch selection (E62)

```python
if best is None or row["auc_max"] > best["auc_max"]
```

`auc_max` is computed from `tb_i + ta_i`, the held-out test split. Maximising a
noisy test metric over 9 grid points inflates each reported AUC. Measured on one
cell: **+0.031** (0.6730 → 0.6424), about a third of the effect claimed — and it
moved the selected epoch from 5 to 320, so **the reported model was a different
model**, not merely a different score.

## Defect 2 — benign-overfitting selection (E63)

Replaced with: minimise mean anomaly score on **validation benign** windows. No
attack labels, never touches test — and **wrong for the count-AE**:

| CVE-2014-0160 count-AE | ep 2 | ep 40 | ep 80 | ep 160 | ep 320 | ep 640 |
|---|---|---|---|---|---|---|
| AUC_max | 0.481 | 0.512 | 0.527 | **0.555** | 0.500 | **0.463** |
| val_mean_score | 0.104 | 0.070 | 0.030 | 0.013 | 0.007 | **0.005** |

The validation error falls **monotonically** while detection peaks near 160–320 and
then **inverts below the 0.50 chance floor**. The criterion cannot see the
inversion, because it only ever looks at benign data. It selected ep 640 on **4 of
4 seeds** and reported the count-AE at 0.4634 — worse than chance.

**Neither selector is usable for per-corpus epoch tuning.** They fail on
*different arms*: test-selection destabilised the seq-AE (640 edge, 3 of 4 seeds on
CVE-2012-2122); val-selection broke the count-AE (640 edge, 4 of 4 seeds).

## The result that survives: a selection-free comparison

Because every epoch was swept and logged, both arms can be read at **every shared
budget** with no selection at all. This is the comparison that no criterion can
distort.

### CVE-2014-0160 (heartbleed) — seq-AE wins **9 of 9** budgets

| Epoch | seq-AE | count-AE | Δ |
|---|---|---|---|
| 2 | 0.6455 | 0.4809 | +0.1646 |
| 5 | 0.6708 | 0.4783 | +0.1925 |
| 10 | 0.6396 | 0.4729 | +0.1666 |
| 20 | 0.5882 | 0.4679 | +0.1202 |
| 40 | 0.5689 | 0.5116 | +0.0572 |
| 80 | 0.5879 | 0.5269 | +0.0610 |
| 160 | 0.6070 | 0.5546 | **+0.0524** |
| 320 | 0.6215 | 0.4998 | +0.1218 |
| 640 | 0.6364 | 0.4634 | +0.1730 |

**Not one budget favours the count vector.** The conclusion does not depend on
which selector is used — which is the point, given that both available selectors
are defective. At a matched, defensible budget of 160 the effect is **+0.052**;
across the grid, +0.052 to +0.193.

Length-blind by construction: raw length-only AUC 0.1850 → **0.5000** on windowed
samples.

### CVE-2012-2122 (memcached) — seq-AE wins 8/9, but **saturated**

Δ decays monotonically as both arms approach the ceiling:

| Epoch | 2 | 40 | 80 | 160 | 320 | 640 |
|---|---|---|---|---|---|---|
| Δ | +0.2672 | +0.1126 | +0.0983 | +0.0166 | +0.0014 | **−0.0023** |

Both arms reach ≥0.99 — roughly **1% of headroom** — and the winner flips at 640.
A metric with that little range cannot discriminate between representations, so
this family is reported as **uninformative, not as a loss**. It is counted as
neither supporting nor contradicting the representation finding.

## What we understood

**A budget-transfer protocol (the planned E64) turned out to be unnecessary for
CVE-2014-0160.** It existed to sidestep the selector problem, but a result that
holds at all 9 grid points is already immune to it. The plan was dropped in favour
of reporting the grid.

**Two bad selectors agreeing is stronger evidence than one good selector.** The
leaky selector and the broken selector disagree about *which epoch* is best — 5
versus 320 — yet both put the seq-AE above the count-AE on heartbleed at every
budget. The disagreement was located in the epoch; the agreement survived it.

**The host pillar's load-bearing number is now consistent across two corpora at a
matched budget:** ADFA-LD +0.058 (E01) and LID-DS CVE-2014-0160 +0.052. Two
attack families, two capture methods, and on the LID-DS side with the length
shortcut removed by construction and no selection criterion involved.

## Limitations

- **CVE-2014-0160 seq-AE curves are seeds 1–3 only** — seed 0 was cached from an
  earlier launch and its curve was never printed. All 9 deltas above use 3 vs 4
  seeds. Consistent across the grid regardless.
- **`exp_e63_curves.json` is transcribed from stdout**, which the server deletes on
  restart. Labelled as such in the file; re-run to regenerate natively if any number
  becomes load-bearing.
- **W=1024 windowing, not whole traces.** Absolutes are not comparable to E01's ADFA
  numbers. Short traces are dropped, which selects on length: 45 of 120 heartbleed
  attack traces were too short, so the population is not the whole-trace population.
- **K=3 evenly-spaced windows per trace** — a sparse exploit in a narrow span could
  be missed.
- **Caps of 500 train / 600 test-benign windows**, identical for both arms; every
  attack window kept.
- One attack family per CVE; no within-family breakdown.
- det@10%FPR is **not** quoted as a headline here: at ep 320 the seq-AE reaches 0.488
  and the count-AE 0.209 on heartbleed, but the count-AE's own optimum (ep 160) sits
  at a different operating point, so a matched-threshold comparison needs its own
  design.
- 4 seeds, single grid, no repeats of the whole experiment.

## Files

- `exp_e62_rerun.py` — one script, `--select test|val`, checkpointed and resumable
- `exp_e62_rerun.json` — E62, **leaky selector**, retained unmodified
- `exp_e63_valselect.json` — E63, validation selector, 16/16 cells
- `exp_e63_curves.json` — full per-epoch sweeps (transcribed from stdout)
- Supersedes both families in [E60](../E60_lidds_lengthblind/) and the
  CVE-2012-2122 half of [E61](../E61_lidds_grid_ext/)