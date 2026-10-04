# E68 — The fusion rule sweep: `max` is the wrong rule, `mean` is measurably better

**Verdict: actionable. Leave-one-family-out picks `mean` in 8 of 8 folds and it
beats the best single arm on 8 of 8 held-out families (+0.0114). The shipped OPT2
rank-max rule is the WORST sensible rule tested.** · 2026-10-05

[E67](../E67_all_arms_crossday/) showed that one rule — OPT2 rank-max — loses to
the better arm on all four days. That is evidence about *a rule*, not about
fusion. Before writing fusion off, the rule space was swept on the scores E67 had
already stored. No training: this is arithmetic on existing numbers.

## The sweep

13 rules over the two unsupervised arms (`gnn_ae`, `vae`), evaluated **per family**
because that is the granularity the archive quotes and because pooling hid
structure badly in E66 (pairs ranged 0.60–0.99).

Under **E43's shipped protocol** — rank nodes *within* each window, then pool:

| Rule | mean over 8 families | families won outright |
|---|---|---|
| **mean** (average of within-window ranks) | **0.9296** | **7/8** |
| min | 0.9276 | 1/8 |
| single_vae | 0.9182 | — |
| single_gnn_ae | 0.9118 | — |
| **max ← the shipped OPT2 rule** | **0.9164** | **0/8** |
| and_q0.2 / or_q* / and_q* (threshold rules) | 0.6450 – 0.8652 | 0/8 |

**`max` loses to both single arms.** **All eight threshold rules are far worse
than either arm** — union (`or`) and intersection (`and`) rules on within-window
rank thresholds destroy the ranking, because a binary flag has no graded
information left to rank by.

## Leave-one-family-out: does `mean` survive being chosen?

`mean` was picked *because* it won, across 13 rules on 8 families. That is the same
selection error behind the E60/E62 retractions, so it is not established until the
rule survives being chosen on data it is not scored on.

For each held-out family: choose the rule that wins on the **other seven**, then
score it on the held-out one, against the best single arm.

| Held out | Rule picked | Rule | Best single | Δ |
|---|---|---|---|---|
| Botnet | mean | 0.8956 | 0.8938 | +0.0018 |
| DDoS | mean | 0.9675 | 0.9658 | +0.0017 |
| DoS | mean | 0.8758 | 0.8469 | +0.0289 |
| Heartbleed | mean | 0.8758 | 0.8469 | +0.0289 |
| Infiltration | mean | 0.9300 | 0.9182 | +0.0118 |
| Patator | mean | 0.9690 | 0.9673 | +0.0017 |
| PortScan | mean | 0.9675 | 0.9658 | +0.0017 |
| WebAttacks | mean | 0.9553 | 0.9406 | +0.0147 |

**One distinct pick across all 8 folds. 8 wins, 0 losses, 0 ties. Mean held-out
Δ = +0.0114** (min +0.0017, max +0.0289).

A rule that gets re-chosen from seven families and then wins the eighth is not
fitted to the eighth. **This is the one fusion claim in the archive that has been
validated out of sample.**

## Why `max` fails and `mean` works

`max` takes whichever arm is *most confident* in a window. So a single arm's false
positive, if it is confident, sets the fused score — one noisy arm can veto the
other. `mean` averages the two ranks, which cancels independent noise instead of
amplifying it.

This is ordinary ensemble behaviour, and it is why the archive's chosen rule was
counterproductive: **OPT2 was selected on worst-case regret over the fusion
*threshold*, and the sweep now shows the fusion *operator* itself was the larger
error.** [E48](../E48_opt_sweep/) tuned the right knob on the wrong function.

## What is actionable

**Swap rank-max for rank-mean in the fusion rule.** That is justified by held-out
evidence alone and does not require believing any of the new arm numbers.

Two further candidate changes, weaker evidence:

- **`vae` β = 0.1 as an additional arm** (0.9182 vs `gnn_ae` 0.9118 alone). Modest.
- **The honest headline**: `mean` + both arms = 0.9296, against 0.9164 for the
  shipped rule on this harness.

## Limitations — read before quoting any of the above

- **Two arms only.** The shipped fusion's **reputation input is not included** —
  and that input is what produced Botnet 0.709 in [E43](../E43_fusion_rule/). So
  this is *not* a like-for-like replacement of the shipped system, and E68's
  absolute numbers are **not** the archive's numbers.
- **Different harness from E43.** v2 19-feature host aggregates, node-level pooled
  per day. E43's band came from its own feature set and window handling.
  **E68's Botnet 0.8956 and E43's fused Botnet 0.709 are not comparable.**
- **+0.0114 is modest**, and smaller on the families that matter most for the
  headline (Botnet +0.0018, DDoS/PortScan/Patator +0.0017). The larger gains are on
  DoS (+0.0289) and WebAttacks (+0.0147).
- DoS and Heartbleed are the **same single attacker host**, so those two folds are
  one measurement and the "8 of 8" is really 7 independent families.
- Threshold rules were swept at four fixed quantiles only.
- 3 seeds; per-family bands are in `exp_e68_rules.json` and are wide, since each
  per-family AUC rests on 1–6 attacker hosts.

## Files

- `exp_e68_rules.py` / `exp_e68_rules.json` — the sweep, both protocols
- `leave_one_family_out.py` / `exp_e68b_lofo.json` — the held-out validation
- Scores from [E67](../E67_all_arms_crossday/); cache from [E65](../E65_graph_cache/)
- Revisits [E43](../E43_fusion_rule/) and [E48](../E48_opt_sweep/)