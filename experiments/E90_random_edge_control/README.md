# E90 — the random-edge control: the gain is density, not similarity

**Verdict: the mechanism claim in E86–E89 is NOT supported. Random neighbours do as
well as cosine-similar ones. My explanation was wrong; the numbers stand.** · 2026-10-05

## What this was for

E86's `k` sweep is monotone upward and never turned over: m5b 0.4663 (k=0) → 0.8929
(k=5) → 0.9143 (k=15), mean edges 149 → 832 → 2165 over ~137 nodes. Every README
from E86 onward explained that as *similarity* — a host whose behaviour vector matches
nothing in benign training should gain few or poor nearest-neighbour edges, so its
reconstruction error should rise.

That story had a competing explanation nobody tested: **adding `k` edges per node makes
the graph denser and more uniform, and a graph autoencoder reconstructs dense uniform
graphs well.** The gain could be density, in which case the mechanism is wrong even
though the number is right.

## The control

Identical graphs, identical `k`, identical training — only the neighbour *choice rule*
changes from cosine-similarity to uniform-random.

| k | cosine | random | gap |
|---|---|---|---|
| 5 | 0.8929 | **0.9081** | **−0.0152** |
| 15 | 0.9143 | 0.9096 | +0.0047 |

**Random is better at k=5 and tied at k=15.** Cosine selection buys nothing over
arbitrary selection. The k=5 gap (−0.0152) sits just inside E83's 0.0165 noise floor,
so the honest reading is *no detectable advantage*, not *random is strictly better*.

## The comparison is confounded, and my script's claim was wrong

`exp_e90_control.py` printed "Edge counts are matched by construction". **They are
not.**

| k | cosine mean edges | random mean edges |
|---|---|---|
| 5 | 832 | 1367 |
| 15 | 2165 | 4102 |

Cosine's selections collide — A picks B and B picks A is one undirected edge counted
twice — so matched `k` yields *fewer* unique edges. Random picks rarely collide. So
random received ~1.6× and ~1.9× the edges at each `k`.

This does not rescue the similarity claim; it weakens it further, since random got
**more** edges and still matched cosine. But it does mean this is not the clean
matched-k test the script describes. The rigorous version holds **edge count** fixed
and varies only the selection rule, which requires tuning random's `k` per cosine `k`
until edge counts agree. Not done.

## What survives and what does not

**Survives — the measured result.** E89 ships Botnet `repfuse` 0.7200 ± 0.01 →
0.9203 ± 0.00 at `k=5`, cosine edges, 3 seeds, all five families improved, `k=0`
reproducing published values, `k` chosen on the four non-Botnet families. None of
that depends on the mechanism being similarity.

**Does not survive — the explanation.** "A host that matches nothing gains few or poor
similarity edges, so reconstruction error rises" is not supported. Random edges work
as well. The correct description is that **auxiliary edges help, and the effect tracks
edge count**, not neighbour quality.

This is the session's dominant error class arriving one more time: a plausible
mechanism asserted without testing the alternative. E90 is the test, and the
alternative won.

## What this opens

If density is the driver, `k` is the wrong knob — **edge count** is the right one, and
the cosine implementation is an awkward way to reach a given density because mutual
selections waste edges. Concretely worth trying:

1. **Random edges with `k` swept to match each cosine `k`'s edge count** — the clean
   version of this control.
2. **A direct edge-count sweep on cosine**, decoupling density from `k` entirely.
3. Since random edges at k=5 (1367 edges) scored 0.9081 versus cosine k=15 (2165
   edges) at 0.9143, a matched test would say whether the remaining ~0.006 is density
   or anything at all. Both are far inside noise.

## Also unchanged

E80 still stands: the Botnet target's flow-evidence ceiling is 0.5169. Nothing in
E86–E90 changed that, and none of the gain came from better botnet-flow evidence.

## Limitations

- 3 seeds per cell, matching the rest of the session.
- **Edge counts unmatched** (see above) — the central caveat of this experiment.
- Random edges are seeded from a call counter, so the graph set is reproducible for a
  given build order, but the random condition still carries one extra source of
  variance relative to the cosine condition that cosine does not have.
- Cosine's k=5 mean here (0.8929) reproduces E86's exactly, so the two runs are
  consistent.

## Files

- `exp_e90_control.py`, `exp_e90_control.json`
- Corrects the mechanism claims in [E86](../E86_similarity_edges/), [E87](../E87_k_family_matrix/),
  [E88](../E88_fused_k/) and [E89](../E89_operators_k5/). The measured results in
  those are unaffected.