# E84 — within-window rank does not remove volume, it *amplifies* it. And a one-line count beats the graph arm

**Verdict: the 0.9 target is trivially reachable and meaningless; the 19-feature AE is beaten by `n_flows` on the only sound target; E79's transfer claim is overstated.** · 2026-10-05

## The hypothesis, and why it was backwards

E79 claimed the representation generalises across malware families (98.6% transfer
retention), and I accepted that partly *because* E79 measured at edge level with
within-window rank — reasoning that ranking edges against other edges in the same
window "discards raw volume, so E79's 0.6299 and E82's 0.6264 are volume-free."

**That reasoning is wrong.** The ranking is over **edges**, not hosts.

A host with 50 flows in a window contributes **50 edges**, and inside that window
every one of those edges outranks every edge belonging to a host with 2 flows. So
volume raises a host's *average* within-window rank directly. Within-window rank
**amplifies** volume rather than removing it.

E84 tests this with pure-count baselines — no model, no training — each isolating
one scoreable quantity under the exact ranking E43/E79/E82 use.

## Results

| pure-count baseline (no model) | **CTU-13 Rbot**<br>(100% label purity) | **CICIDS2017 Friday**<br>(control, 0.57% pure) |
|---|---|---|
| **`n_flows`** — flows per host per window | **0.9018** | 0.5561 |
| `n_dst` — distinct destinations per host per window | 0.8337 | 0.6184 |
| `n_edges` — edges out per host per window | 0.9018 | 0.5561 |
| `proto_entropy` — protocol mix entropy | 0.5732 | 0.6155 |
| **graph arm (E82 / E43)** | **0.6264** | **0.709** |
| perfect per-flow botnet detector (E80) | 1.0000 | 0.5169 |

## Three consequences, and none of them is good

**1. The 0.9 target is reached by a one-line count with no model at all.**
`n_flows` alone scores **0.9018** on the sound target. The project's stated goal was
to push Botnet to 0.9 without overfitting. It is reached — by counting flows. That is
the definition of a metric that does not measure the attack.

**2. The 19-feature graph AE is beaten by 0.275 on the only sound target in the
project.** E82's 0.6264 is *below* both `n_flows` (0.9018) and `n_dst` (0.8337).
Every hour spent on the v3 features, VAE architecture, fusion rules and
reputation weighting was spent on a representation that cannot match two
arithmetic aggregations on CTU-13.

**3. On CICIDS the arm *does* beat every baseline** (0.709 vs 0.5561 / 0.6184 /
0.6155). So the arm is not useless — but its only convincing margin is on the
target E80 proved is broken. Volume does not separate there (0.5561) because the
infected hosts are merely the 3rd–8th largest talkers while benign `172.16.0.1`
carries 254,342 flows. The dataset where volume fails is the one the arm wins on;
the dataset where volume works is the one the arm loses on.

## Correction to the record

**The archive's "~8,920 60 s windows" for `friday.csv` is wrong.** Measured:

| file | time span | 60 s windows |
|---|---|---|
| friday.csv | 28,971 s = **8.05 h** | **483** |
| monday.csv | 8.09 h | 485 |
| tuesday.csv | 8.11 h | 486 |
| wednesday.csv | 8.46 h | 507 |
| thursday.csv | 8.09 h | 485 |

No day, and no sum of spans (2,448 windows), produces 8,920. Confirmed directly:
`build_graphs(friday, window=60)` returns **483 graphs**, `window=30` returns 966,
`window=300` returns 97. Friday yields **5,983** (window, host) rows, **2,083** of
them positive, and the 5 infected hosts appear in **all 483** windows — so the
recorded "each present in ~427 of ~8,920 windows" is wrong on both figures.

This does not change any published AUC, but it invalidates the stated denominator
for Botnet's CI and the "5 hosts × ~26,000 flows" framing that E80 built on.

## E79's claim, restated

E79's measurement is **not wrong** — retention really was 98.6%. But its
*interpretation* ("the graph arm learns botnet behaviour rather than one host's
habits") is **overstated**: the metric it used rewards volume, and volume transfers
across captures trivially. Retention of 98.6% is consistent with "volume transfers",
which is uninteresting.

The residual question this leaves, which no experiment here has answered: **does the
graph score carry any signal after `n_flows` is regressed out?** At host level
Spearman(graph, `n_flows`) = 0.7429 (E82), so the raw correlation is high. Partial
AUC of the graph score given `n_flows` is the next thing to measure, and it is the
only version of "the arm adds something" that would be worth claiming.

## What this means for the project

- **Botnet 0.9 is not a modelling target.** It is a property of counting flows on a
  dataset whose one infected host is the busiest one.
- **The honest Botnet report is the CICIDS number with its ceiling** (0.709, ceiling
  0.5169, 0.57% pure), **plus** the E84 baselines showing what trivial counts score
  on it. Those baselines are what make 0.709 interpretable.
- **The graph arm's real claim is on CICIDS**, where it beats n_flows/n_dst/
  proto_entropy by 0.09–0.15. That is a modest, defensible margin, and it is a
  *better* paper claim than any CTU-13 number, because on that dataset the arm
  demonstrably adds something over arithmetic.
- The v3 features, VAE tuning and fusion-rule work are unaffected in principle but
  were all tuned against a metric this experiment shows is partly volume.

## Limitations

- 1 seed, single window (60 s), single 60-epoch budget. The baselines have no seed
  by construction; the graph-arm comparison uses E82's single seed and E83's sweep
  is still running.
- CTU-13's edge-level target has **1 positive host**. That is what makes `n_flows`
  0.9018 — the infected host's edges outrank everything in every window it is in.
  With multiple infected hosts of mixed volume the baseline would likely fall.
- CICIDS Friday's edge-level target has **2,083 positive rows**, a much better-
  behaved denominator than the 8,920 the record claimed.
- Baselines are computed over (window, source host) rows, which is what the edge
  metric ranks over; `n_edges` equals `n_flows` here because each flow contributes
  one directed edge in both datasets.

## Files

- `exp_e84_baselines.py`, `exp_e84_baselines.json`
- Follows [E82](../E82_leak_audit/) (the host-level retraction), [E80](../E80_verify_purity/)
  (the mislabelled-target ceiling), [E79](../E79_ctu13_transfer/) (transfer), and
  E83 (noise floor and window sweep)