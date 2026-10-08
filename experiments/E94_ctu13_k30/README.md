# E94 â€” the k finding on a second dataset: CTU-13, graph arm only

**Verdict: PASS for the graph-arm half of E92. The `k` gain replicates cross-capture
and cross-family on a different dataset with 100% label purity.** Â· 2026-10-06

## What this tests, and what it cannot

E92/E93 established k=30 on CICIDS2017: Botnet 0.7200 â†’ 0.9660, paired t=37.9,
replicated across 4 benign training days. The named residual risk was "one dataset".

The natural test is CTU-13 â€” different capture, different labelling, different malware.
But the **full fusion cannot run there**: E74's twelve operators need the `m5a` seq-AE
and the reputation arm, and CTU-13 has neither, which is why E79 had to build its own
edge-level harness in the first place. Building both arms on CTU-13 is a project, not a
run.

What *can* run is the graph arm alone â€” and that is where the load-bearing part of E92
lives. E92's +0.245 decomposes roughly as +0.21 graph arm and +0.035 operator, so this is
a genuine test of the larger half.

| component | validated on a second dataset? |
|---|---|
| `k=30` on the graph arm | **yes** |
| `mean_m5a_rep` over `repfuse` | **no â€” structurally cannot be** |

## Result â€” Neris â†” Rbot, n=2 seeds

| direction | k=0 | k=5 | k=30 | k30 âˆ’ k0 |
|---|---|---|---|---|
| Neris â†’ Rbot | 0.6318 | **0.8662** | 0.8275 | **+0.1957** |
| Rbot â†’ Neris | 0.7942 | 0.9315 | **0.9570** | **+0.1628** |

Every cell is simultaneously cross-capture **and** cross-family: benign-only training on
one capture, evaluation on the other, so no cell ever trains and tests on the same
capture. Edge level, within-window rank then pooled â€” E43's metric, and specifically not
the host-level collapse that produced E76's spurious 0.9957.

## Two things this settles

**1. The k gain is not a CICIDS artefact.** +0.1957 and +0.1628 on a different capture
with 100% label purity, where CICIDS's Botnet target is 0.57% pure (E80). The
cross-capture design means it also cannot be single-host memorisation.

**2. k=30 is not universally the right value â€” and that is the interesting part.**
On Nerisâ†’Rbot, **k=5 beats k=30** (0.8662 vs 0.8275); on Rbotâ†’Neris, k=30 wins
(0.9570 vs 0.9315). The two captures sit at very different densities: CTU-13 graphs carry
**8â€“15 edges** at k=0 where CICIDS Friday carries **149**, so k=30 lands CTU-13 at
69â€“253 edges â€” *below* the ~1600-edge crossover E91 identified as the point where cosine
starts beating random.

That is E91's crossover showing up on a second dataset, and it means the transferable
claim is **"higher edge count helps,"** not **"k=30 is right."** The best k is
density-dependent, and CICIDS's k=30 should not be transplanted to CTU-13 unchanged.

## Data added

Two further CTU-13 captures downloaded, verified by reading each file's own `Label`
column rather than trusting a scenarioâ†’family table (the CTU-13 README served at that
path is a 482-byte stub with no mapping, so this report labels by scenario and claims no
family names):

| capture | flows | botnet | normal | infected hosts |
|---|---|---|---|---|
| B-43 | 1,808,122 | 20,941 | 9,120 | 1 (`147.32.84.165`) |
| **B-44** | 4,710,638 | 26,822 | **116,887** | **2** (incl. `38.229.70.20`) |
| B-45 | 1,121,076 | 2,580 | 25,268 | 1 (`147.32.84.165`) |
| B-47 | 558,919 | 4,630 | 7,494 | 1 (`147.32.84.165`) |

**B-44 is the valuable one.** It carries a second infected host on a *different* IP â€”
every host-level conclusion in this project so far rested on effectively one machine â€”
and 116,887 normal flows, roughly 12Ã— the benign training data of any other capture.
It is the first real test of whether `k=30` holds when the arm has plenty of benign to
learn from.

## Limitations

- **2 seeds.** Enough for direction and rough size; the individual cells are not precise.
- **`n_flows` baseline â€” RESOLVED in [E95](../E95_ctu13_all_scenarios/).** This limitation
  originally read that the baseline had not been run and that "until it is, the B-44 cells
  should not be read as evidence of anything." It has now been run on identical records for
  all 12 directions: the arm is **below** `n_flows` in **12/12**, and E95's finding 3 is
  that the B-44 cells here are precisely the 3 that *regress* under k=30. Read this
  directory's B-44 rows alongside E95, not on their own.
- **B-44's extra infected host cuts both ways.** It strengthens host-level evidence, but
  with 2 positives the within-window rank must separate the two infected hosts from each
  other as well as from 116k benign flows. A *lower* score there would be information
  rather than a failure â€” the first hint that single-host results were partly luck. E95
  found precisely that: B-44 is the one capture where k=30 hurt (âˆ’0.0355 mean over 3
  directions vs +0.2178 on the sparse captures).
- Scenario numbers, not malware family names, for the reason above.
- PortScan/DDoS in the CICIDS results share a file and label set and are not
  independent evidence.

## Files

- `exp_e94_ctu13.py`, `exp_e94_ctu13.json`
- Extends [E92](../E92_final_k30/) and [E93](../E93_cross_day_k30/) (the CICIDS result
  this re-tests on a second dataset), informed by [E91](../E91_edge_count_sweep/) (the
  density crossover), alongside [E80](../E80_verify_purity/) (the 0.5169 ceiling, still
  standing) and [E84](../E84_edge_baselines/) (the `n_flows` control to be run)
