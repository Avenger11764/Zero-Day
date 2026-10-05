# E77 — The same-day explanation is REFUTED for Botnet (at edge level)

**Verdict: NEGATIVE. Training on Friday's benign prefix makes Botnet *worse*
(−0.0256). The cross-day protocol we already ship is the best of the three.** ·
2026-10-05

[E76](../E76_botnet_why/) appeared to confirm that a same-day benign training set
explains Botnet's low score, reporting 0.9957. **That number was invalid** — the
harness collapsed the evaluation to host level, where raw flow count alone scores
0.8727. This re-runs it correctly.

## The fix was an injection point, not a rewrite

E43's `run_family(fam, m5b, sc_b, rev, ra, device)` already accepts the graph model
and its scaler as arguments. Retraining M5b on a different benign set and passing it
in **reuses E43's entire scoring path unchanged** — same edge records, same
within-window rank, same operators. Only the graph arm's training data varies.

## Result — Botnet at edge level, E43's metric, mean ± sd over 4 seeds

| protocol | m5b | m5a | repfuse | mean3 | max2 |
|---|---|---|---|---|---|
| **cross_day** (Monday benign, **shipped**) | 0.4422 | 0.5856 | **0.7092 ± 0.0246** | 0.6177 | 0.4925 |
| same_day_prefix | 0.4578 | 0.5856 | **0.6836 ± 0.0378** | 0.6133 | 0.5064 |
| same_day_all | 0.4598 | 0.5856 | **0.6977 ± 0.0451** | 0.6131 | 0.5059 |

**Deltas against the shipped protocol: −0.0256 and −0.0115. Both negative.**

## What we understood

**The same-day advantage does not exist for Botnet, even though E74 measured
+0.2198 on average.** The family-level average is dominated by families whose graph
arm already works. Botnet's does not — `m5b` sits at **0.44, chance** — and no
amount of same-day benign training fixes that. Retraining on Friday moves it 0.4422 →
0.4578, still chance.

**The mechanism is now clear and it is not protocol.** Three facts, each measured:

1. **The graph features do not encode Botnet.** `m5b` ≈ 0.44 with Monday *or* Friday
   training. There is no signal in the 19 host-aggregate features for this attack.
2. **All the Botnet performance comes from reputation** (`repfuse` 0.709 vs `m5b`
   0.442), and reputation is already in the shipped rule.
3. **The per-flow arm is unaffected by training day** (`m5a` = 0.5856 in all three
   rows) because it is an unsupervised reconstruction score with no day dependence.

So the +0.2198 same-day effect is real *for families the graph can see* and **absent
for Botnet**, which the graph cannot see at all. Averaging over families concealed
that; this measurement exposes it.

**Contamination check, since same-day training is the worry.** Fraction of training
flows inside Friday's own window range: `same_day_prefix` **1.000**,
`same_day_all` **1.000**, `cross_day` 0.995. So the same-day sets are wholly inside
the test range — and they still **lose**. The contamination concern does not rescue
the same-day hypothesis.

## Why this closes the line

Three mechanism candidates tested, all negative:

| candidate | result |
|---|---|
| C2 beaconing periodicity | absent — botnet CV 6.1–8.0 vs benign 5.89 (E75) |
| Presence memory | **0.387, below chance** (E75) |
| Same-day benign training | **−0.0256** (this experiment) |

And E74 swept twelve fusion operators; the shipped `repfuse` is the best of them on
Botnet. **Botnet at 0.709 is not an under-tuned, under-featured, or
under-protocolled case.** The graph representation does not see this attack, and no
fusion rule recovers what the features never encoded.

That is a negative result about the *representation*, which is consistent with E71's
finding on the VAE and E52's earlier one on the edge layer. Three independent
experiments now point at the same wall.

## Limitations

- One capture. All 5 Botnet hosts come from Friday, so the honest CI on 0.709 is
  roughly ±0.11 (E76's host-level bootstrap: [0.591, 0.815]). **−0.0256 is inside
  that interval** — so this refutes a *large* same-day advantage, not a small one.
- `m5a` identical across protocols because the M5a checkpoint is fixed; only the
  graph arm was retrained. That is the intended contrast.
- 4 seeds; `same_day` rows carry visibly larger SDs (±0.038, ±0.045) than
  `cross_day` (±0.025), consistent with the smaller training set.
- Single epoch budget (60) for the retrained arm, matching `evaluate_gnn.py`'s
  default rather than a swept value.

## Files

- `exp_e77_edge.py` / `exp_e77_edge.json`
- Reuses [E43](../E43_fusion_rule/) unchanged; corrects [E76](../E76_botnet_why/)
- Data request for the blocking limitation: [DATA_REQUEST.md](../DATA_REQUEST.md)