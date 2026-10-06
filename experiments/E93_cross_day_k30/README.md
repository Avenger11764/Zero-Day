# E93 — cross-day validation: the k=30 result is not a Monday artefact

**Verdict: PASS for Botnet (4/4 training days). Partially qualified for the non-Botnet
families.** · 2026-10-06

## The weakness this was written to test

E92 shipped Botnet 0.7200 → 0.9645 and named its own residual risk: **every number in
the k sweep came from a graph arm trained on Monday benign.** Not "Monday is
representative" — literally one day's benign distribution, 486 graphs, following E17's
convention, never varied across E86–E92. Single-dataset training was the one untested
assumption left.

If the gain were a Monday artefact, the headline needed rewriting.

## Result

Paired per-seed `mean_m5a_rep` − `repfuse`, k=30, everything else identical to E89
(E17's 400-epoch last-20%-windows val holdout, E74's operators imported unchanged, the
same M5A checkpoints):

| benign training day | n | Botnet Δ ± sd | 4 non-Botnet Δ ± sd |
|---|---|---|---|
| monday | 2 | +0.0168 ± 0.0012 | +0.0057 ± 0.0027 |
| tuesday | 2 | +0.0156 ± 0.0026 | +0.0063 ± 0.0032 |
| wednesday | 2 | +0.0158 ± 0.0012 | +0.0073 ± 0.0038 |
| thursday | 2 | +0.0165 ± 0.0013 | **−0.0024 ± 0.0022** |

Absolute Botnet `mean_m5a_rep` by training day: 0.9639 / 0.9652 / 0.9650 / 0.9652.

## Reading

**Botnet replicates on all four days.** +0.0156 to +0.0168 is a 0.0012 spread with sds
of 0.0012–0.0026. The operator gain and the k=30 configuration are properties of the
representation, not of Monday's benign traffic. This retires E92's named weakness, and
it firms the `k=30` choice indirectly — the k sweep itself was done on Monday, but the
fused operator result, which is the larger half of the +0.245, is training-day invariant.

**The Thursday non-Botnet cell is negative and must not be read as a failure.** For a
Thursday-trained arm, Infiltration and WebAttacks are flagged `INVALID`: those attacks
live in `thursday.csv` and E65 found only 23 attack-free graphs of 486 there. That cell
is therefore measured on **PortScan and DDoS only** — a different and easier subset than
the other three rows carry. It is not a like-for-like comparison.

The flag was not decorative. Those leaked cells read **0.9601 and 0.9793**, *higher than
any legitimate value in the table*. Averaged in silently they would have inflated the
non-Botnet column rather than depressing it — the failure mode would have looked like a
win.

## Scope, stated precisely

This is **within-CICIDS** cross-day validation. It holds the dataset, the labelling, the
windowing and the attack families fixed, and varies only the benign training
distribution. That is a real generalisation test and it is available today, but it is
weaker than validating on a second dataset.

**CTU-13 remains unusable for this**, and the reason is structural rather than
methodological: the fusion operators require both the `m5a` seq-AE and the reputation
arm, and CTU-13 has neither. Building them is a project, not a run. So "generalises"
currently means "generalises across benign training days on one dataset."

## Limitations

- **2 seeds per training day.** Enough to show the sign and rough size hold; not enough
  to rank the days against each other, and the 0.0012 spread between days should not be
  read as a meaningful ordering.
- **The non-Botnet claim rests on three comparable days** (Mon/Tue/Wed), not four.
- Thursday's row is not comparable to the others in the non-Botnet column, by
  construction.
- Thursday benign is a weak training set (23 attack-free graphs of 486), so its arm is
  trained on far less data than the other three. That it still produces +0.0165 on
  Botnet is mildly reassuring, but it is not a like-for-like training budget.
- No k sweep was repeated per training day — only k=30. So this validates the shipped
  configuration, not the choice of k.

## Files

- `exp_e93_crossday.py`, `exp_e93_crossday.json`
- Extends [E92](../E92_final_k30/) (the n=3 result this takes to cross-day),
  [E89](../E89_operators_k5/) (the operator table),
  [E87](../E87_k_family_matrix/) (k chosen on non-Botnet families),
  [E80](../E80_verify_purity/) (the 0.5169 ceiling, still standing)