# E92 — final: Botnet 0.7200 → 0.9645 at k=30 with `mean_m5a_rep`

**Verdict: PASS. Three seeds, t=18.8, sd 0.0004, control reproduces E74 on all three arms.** · 2026-10-06

## Result

| operator | k=5 (n=6) | **k=30 (n=3)** | paired Δ |
|---|---|---|---|
| `repfuse` (old production rule) | 0.9203 | 0.9482 ± 0.0023 | +0.0279 (t=8.0) |
| **`mean_m5a_rep`** | 0.9292 | **0.9645 ± 0.0004** | **+0.0353 (t=18.8)** |
| `mean3` | 0.9182 | 0.9570 ± 0.0012 | |
| `single_m5b` | 0.8767 | 0.9253 ± 0.0049 | |

Paired `mean_m5a_rep` − `repfuse` at k=30: **+0.0163, t=12.4** (it was +0.0089, t=22.8 at k=5).

**Full arc: Botnet 0.7200 → 0.9645.** Two independent changes, each validated separately:
`k` 0→30, and the fusion operator `repfuse`→`mean_m5a_rep`.

## Three independent confirmations

**1. Control reproduces E74** at k=0, all three checkable arms:
`single_m5b` 0.4664 vs 0.468 · `single_m5a` 0.5831 vs 0.580 · `repfuse` 0.7156 vs 0.723.

**2. Paired k=5→k=30** at t=18.8 on seeds 0–2, so the gain is not seed drift.

**3. sd = 0.0004** at k=30 — the tightest cell in the study. Compare k=0's `single_m5b`
sd of 0.0440. Stability of this order is not something a lucky seed produces.

## The k curve is a plateau, so k=30 is not a tuned value

| k | `single_m5b` | `mean_m5a_rep` | other-fam |
|---|---|---|---|
| 0 | 0.3953 | 0.7005 | 0.8474 |
| 5 | 0.8862 | 0.9295 | 0.9498 |
| 12 | 0.9102 | 0.9471 | 0.9600 |
| 20 | **0.9269** | 0.9595 | 0.9690 |
| 30 | 0.9266 | 0.9649 | 0.9738 |
| 45 | 0.9255 | 0.9667 | 0.9774 |
| 60 | 0.9172 | 0.9673 | 0.9783 |
| 80 | 0.9271 | 0.9660 | 0.9794 |

`single_m5b` **peaks at k=20** and then declines (0.9269 → 0.9172). The fused number
**plateaus from k=30 to k=80 with a total spread of 0.0024** — below any noise floor
measured in this project. There is no peak to find, so k=30 is the cheap end of a flat
region rather than a tuned optimum, and **no claim is made that k=30 beats k=45 or
k=60**; those differences are not resolvable.

The degenerate complete-graph limit predicted in E91 does not bite in this range: at
k=80 with ~137 nodes the graph is ~58% dense, and full connectivity is k≈136.

## What the mechanism turned out to be

Three corrections, recorded rather than smoothed over:

1. **E86–E89 claimed cosine *similarity*.** Unsupported.
2. **E90 claimed *density*, not similarity** — from a confounded matched-`k`
   comparison (cosine 832 edges vs random 1367 at k=5, because cosine's mutual
   selections collide).
3. **E91 found a sign reversal** once matched on *edge count* instead: random wins
   below ~1600 edges (by up to 0.14), cosine wins above ~1600 (by ~0.02).

So the shipped operating point at k=30 sits in the regime where cosine is genuinely
better than random — the crossover has been crossed, and the configuration is on the
right side of it. But the size of the similarity effect at this density is ~0.02, and
the bulk of the +0.24 gain is the arm becoming useful at all.

**E91's own verdict logic was also wrong** and was fixed: it threshold-tested the
*mean* gap against the noise floor, and that mean (−0.0109) is a −0.14 effect
cancelling a +0.021. Averaging across a sign reversal and reporting "no effect" is
invalid.

## What this does NOT establish

**E80 stands untouched.** The Botnet target's flow-evidence ceiling is **0.5169**:
99.43% of positive edges carry no botnet traffic, because the label marks a host as
positive and the 5 infected machines were infected for 736 of ~26,000 flows. A perfect
per-flow botnet detector still scores 0.5169 there.

Nothing in E86–E92 changed that, and none of the gain came from better botnet-*flow*
evidence. It came from using graph **structure**. So this is a real, reproducible,
control-validated improvement to the shipped metric, and it is **not** evidence that the
detector now recognises botnet traffic. Both statements are true and the second is not
optional.

E80's re-baselining recommendation — measure botnet at flow level, where the attack is
trivially detectable — remains the honest way to characterise the *attack*.

## Limitations

- **3 seeds at k=30**; 6 at k=5. Adjacent-k comparisons are unresolvable and are not
  claimed.
- k=12…80 are n=1, so the plateau's *shape* is from single observations. The swing
  k=0→5 is large enough to trust; fine ordering inside the plateau is not.
- E91 used 2 seeds on the graph arm under E86's 60-epoch trainer; transfer to E89's
  400-epoch fused pipeline is not directly shown.
- PortScan and DDoS share a file and label set, so they are not independent evidence.
- Neither `k` nor the operator has been validated **outside** CICIDS2017. The k=5→30
  choice rests on CICIDS only, which is exactly the kind of single-dataset tuning this
  project has avoided elsewhere.

## Files

- `exp_e89_ops.py`, `exp_e89_ops.json` — the fused operator × k table
- Follows [E91](../E91_edge_count_sweep/) (edge-count crossover),
  [E90](../E90_random_edge_control/) (confounded control),
  [E87](../E87_k_family_matrix/) (k chosen on non-Botnet families),
  [E80](../E80_verify_purity/) (the ceiling that stands)