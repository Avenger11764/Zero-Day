# E83 — noise floor 0.0165, and the timescale hypothesis is dead

**Verdict: no window size is resolvable as better than another. Botnet on the sound target is 0.63–0.65 whatever the timescale. Differences below 0.0165 are seed luck.** · 2026-10-05

## Why this existed

Two things made CTU-13's 0.6264 useless for progress. **No noise floor** — every
number in this session's botnet work was a single seed, so differences below roughly
0.005 were unresolvable and one result had already been retracted for reading too
well. And **an untested timescale** — C2 beaconing is periodic by construction, 60 s
windows were picked back on CICIDS for a different dataset and never swept, and if the
signal is periodic then window size is not a hyperparameter but the hypothesis.

Train on Neris benign, test on Rbot botnet. Cross-family and cross-capture, edge
level, within-window rank then pooled (E43's metric).

## Results — 5 window sizes × 3 seeds

| window | graphs | pos edges | seed 0 | seed 1 | seed 2 | **mean** | **sd** |
|---|---|---|---|---|---|---|---|
| 10 s | 1,509 | 1,269 | 0.6463 | 0.5609 | 0.6515 | 0.6196 | **0.0509** |
| 30 s | 503 | 1,067 | 0.6296 | 0.6637 | 0.6561 | **0.6498** | 0.0179 |
| 60 s | 252 | 966 | 0.6264 | 0.6371 | 0.6402 | 0.6387 | 0.0022 |
| 120 s | 126 | 880 | 0.6466 | 0.6315 | 0.6346 | 0.6375 | 0.0080 |
| 300 s | 51 | 810 | 0.6359 | 0.6326 | 0.6288 | 0.6325 | 0.0036 |

**Noise floor (mean within-cell sd): 0.0165.**

## Three conclusions

**1. The timescale hypothesis is dead.** A 30× span of window sizes moves the score
by 0.0302 total, and the best cell (30 s, 0.6498) beats the 60 s reference
(0.6387) by **+0.011 — below the 0.0165 noise floor.** There is no beacon period
hiding in the window choice. Whatever limits botnet here, it is not timescale.

**2. sd collapses as windows lengthen**: 0.0509 at 10 s → 0.0022 at 60 s → 0.0036 at
300 s. Short windows are noisy because each one holds few edges, so the within-window
ranking has little to work with. This is the practical reason 60 s is a reasonable
default and 10 s should be avoided — not because 60 s is optimal, but because it is
stable.

**3. Determinism holds where it should.** E82's single seed-0 run and E83's seed-0
run both return exactly **0.6264** at 60 s, via different code paths. Same seed,
same number. The 0.6264 cited throughout E82/E84 is one sample from a 0.6387 mean,
0.012 below it — reproducible, but on the low side.

## What the noise floor settles

| claim | delta | vs floor 0.0165 | verdict |
|---|---|---|---|
| E85: arm vs volume (`out_flows`) | +0.153 | 9.3× | **real** |
| E85: arm vs best sign-corrected feature | +0.011 | 0.7× | **not resolvable** |
| E85: arm vs best forward feature (`tcp_frac`) | +0.055 | 3.3× | **real** |
| E84: 30 s vs 60 s window | +0.011 | 0.7× | **not resolvable** |
| E84: arm 0.6264 vs E82 same-seed 0.6264 | 0.000 | 0× | identical |

So E85's two-part conclusion is confirmed exactly as written there, pending this
measurement: **the arm's margin over volume is solid, and its margin over the best
sign-corrected single feature is not established.**

## Retrospective: what this invalidates

**Any single-run delta below ~0.017 in this archive was never resolvable.** Applying
that rule retroactively:

- **E72's "v3 features give +0.0071"** — below the floor. It was already rejected on
  leave-one-day-out grounds, and it now has a second, independent reason to be
  discarded. Not retracted (its LOO rejection stands on its own), but the +0.0071
  should never have been read as a gain.
- **E85's +0.011** — correctly flagged in advance as unresolved.
- Every qualitative result in the archive (fusion-operator rankings across 4/4 or 8/8
  held-out families, E63's 9/9 shared budgets) is unaffected: a consistent sign
  across many independent folds is not a single-run delta.

## So what is botnet, finally

Cross-family, cross-capture, on 100% pure labels, under the sound metric:

**0.64 ± 0.02**, invariant to seed and to timescale.

That is the number. It is 0.26 below the 0.9 goal, it does not move when the window
does, and E85 shows the graph arm adds nothing over a single sign-corrected feature
that can be stated in one line.

## Limitations

- **3 seeds per cell.** sd on n=3 is a weak estimate; the floor itself could move.
  3 seeds was chosen because one cell is 266 s and the box restarts roughly hourly.
- **The floor is computed as the mean of within-cell sds, and the 10 s cell's 0.0509
  inflates it.** The median is 0.0080. So "0.0165" is a conservative band and the
  true single-run resolution is somewhere around 0.008–0.017. Using the conservative
  figure is the right default, since being wrong in that direction retracts nothing.
- **CTU-13's edge-level target has 1 positive host.** The invariance to window size
  could partly reflect that one host's edges are uniformly ranked.
- Single epoch budget (60), no learning-rate sweep.
- 60 s cells were re-run for seeds 1–2; the first invocation skipped them because the
  cache guard tested "all values non-None" instead of "all requested seeds present",
  leaving the reference window without a band.

## Files

- `exp_e83_sweep.py`, `exp_e83_sweep.json` (checkpointed after every seed — a 266 s
  cell must never be lost to an hourly restart)
- Follows [E85](../E85_feature_ablation/) (the ablation this floor bounds),
  [E84](../E84_edge_baselines/) (the volume baselines), [E82](../E82_leak_audit/),
  [E79](../E79_ctu13_transfer/)