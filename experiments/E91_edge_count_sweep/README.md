# E91 — the effect reverses sign with density. Neither "similarity" nor "density alone" is right.

**Verdict: a crossover. Random edges win below ~1600 edges, cosine wins above. E90's
"density, not similarity" conclusion was wrong, and so was my own verdict logic here.** · 2026-10-06

## What this fixes

E90 compared cosine against random at matched **`k`** and found no advantage for
cosine — but its control was confounded, because cosine's mutual selections collide
and matched `k` yields different edge counts (832 vs 1367 at k=5). E91 matches on
**edge count** instead, sweeping both rules over a wide range and recording the
measured `mean_edges` for each cell, then comparing the two curves on a shared
edge-count grid.

Random's `k` ladder is shifted down (1,2,3,4,6,9,14,22 vs cosine's 1,2,3,5,8,12,20,30)
precisely because random collides less and so reaches a given edge count at lower `k`.
That is E90's confound designed out.

## The sweep (Botnet, graph arm, 2 seeds)

| cosine k | edges | AUC | | random k | edges | AUC |
|---|---|---|---|---|---|---|
| 1 | 286 | 0.7537 | | 1 | 273 | **0.8942** |
| 2 | 422 | 0.8543 | | 2 | 547 | 0.8987 |
| 3 | 559 | 0.8700 | | 3 | 820 | 0.9025 |
| 5 | 832 | 0.8927 | | 4 | 1094 | 0.9028 |
| 8 | 1242 | 0.8616 | | 6 | 1641 | 0.8994 |
| 12 | 1779 | 0.9218 | | 9 | 2461 | 0.9022 |
| 20 | 2808 | 0.9216 | | 14 | 3828 | **0.9060** |
| 30 | 4088 | **0.9270** | | 22 | 6015 | 0.8622 |

## The gap by density region — it reverses sign

Interpolated onto matched edge counts:

| edge range | cosine − random | reading |
|---|---|---|
| 250–600 | **−0.0691** (min −0.1405) | **random ahead, decisively** |
| 600–1000 | −0.0190 | random ahead |
| 1000–1600 | −0.0207 | random ahead |
| 1600–2500 | **+0.0169** | **cosine ahead** |
| 2500–4200 | **+0.0211** | **cosine ahead** |

**Both mechanisms are real and they oppose each other.** At a sparse edge budget,
cosine selection is actively *harmful* — up to 0.14 worse than random. At a dense
budget, cosine is modestly better.

The plausible reading, offered as interpretation rather than measured fact: cosine
spends a scarce budget connecting each node only to its nearest peers, which builds
homogeneous clusters that reconstruct well for *everybody*, attackers included. Random
spreading is indiscriminate and leaves unusual hosts less able to hide inside a tight
cluster. Once edges are plentiful that advantage disappears and the mild benefit of
genuinely similar neighbours takes over.

## My verdict logic was wrong, and that is the second correction

The script printed:

```
mean cosine-minus-random gap -0.0109 (range -0.1407 to +0.0262)
  -> DENSITY ALONE. Selection rule does not matter
```

The threshold test compared the **mean** gap against the 0.0165 noise floor. The mean
is −0.0109 because a −0.14 effect and a +0.021 effect cancel. **Averaging across a
sign reversal and reporting "no effect" is simply invalid** — the effect is not small,
it is two large effects pointing opposite ways in different regimes.

So: E90's "density, not similarity" was wrong (it ignored the high-density cosine
advantage), and E91's "density alone" is also wrong (it averaged away the low-density
random advantage). The honest statement is the crossover above.

## What this means for the shipped operating point

At the shipped `k=5` cosine setting (832 edges) the comparison is **random 0.9025 vs
cosine 0.8927** — random marginally ahead at roughly 2 sd. E89's Botnet 0.9219–0.9309
was therefore measured at a point where the selection rule mildly *hurts*.

| rule | peak AUC | edges needed |
|---|---|---|
| cosine (k=30) | **0.9270** | 4088 |
| random (k=14) | 0.9060 | 3828 |

Cosine reaches a higher ceiling but needs a much denser graph. Since k=5 cosine is
what E89 ships and sits at 832 edges, **a denser cosine configuration (k≈12–30, 1779–4088
edges) is the untested candidate that E86's unresolvable k-sweep pointed at.** The graph
arm's ceiling rises to 0.9270 there, but E89's fused result at those settings has never
been measured.

## Caveats that limit all of the above

- **2 seeds per cell.** Cosine k=8 returned 0.8616 ± 0.0534 — an sd four to ten times
  its neighbours — so parts of the cosine curve are not well determined.
- **Cosine's curve is non-monotonic**: 0.8700 (k=3) → 0.8927 (k=5) → 0.8616 (k=8) →
  0.9218 (k=12). That dip is larger than most of the gaps being interpreted, so single
  cells should not be over-read.
- **Graph arm only.** These are m5b numbers under E86's 60-epoch trainer, not fused
  numbers under E89's 400-epoch E17 trainer. E91 has not been shown to transfer to the
  fused pipeline.
- The interpolation-based gaps assume each curve is locally smooth between sampled `k`;
  with 8 points and a non-monotonic cosine curve that is optimistic.
- E80 stands untouched: the Botnet target's flow-evidence ceiling is 0.5169.

## Files

- `exp_e91_sweep.py`, `exp_e91_sweep.json`
- Supersedes [E90](../E90_random_edge_control/)'s conclusion, which rests on the
  confounded matched-`k` comparison E91 was written to fix. E89's measured result is
  unaffected.