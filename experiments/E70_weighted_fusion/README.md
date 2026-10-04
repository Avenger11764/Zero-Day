# E70 — Weighted fusion: down-weighting does NOT rescue the reputation arm

**Verdict: NEGATIVE for weighting, and it closes E69's opening. The reputation
arm's best weight is ZERO. Equal weights need no tuning at all.** · 2026-10-05

[E69](../E69_three_arm_fusion/) found the reputation arm scores 0.7810 alone and
drags every **unweighted** fusion below the two-arm mean of 0.9296. It left one
opening: 0.7810 is not zero, so a weak member might still contribute if it is
down-weighted rather than averaged equally.

**It does not.** Swept the full weight simplex (66 points at 0.1 granularity) plus
E68/E69's discrete rules and all three single arms, with leave-one-family-out
selection throughout.

## In-sample leaders — all with reputation weight 0.0

| Weights (gnn, vae, rep) | mean | Botnet | DoS | Infiltr. | WebAtt. |
|---|---|---|---|---|---|
| **0.4 / 0.6 / 0.0** | **0.9301** | 0.900 | 0.873 | 0.932 | 0.956 |
| 0.5 / 0.5 / 0.0 | 0.9296 | 0.896 | 0.876 | 0.930 | 0.955 |
| 0.3 / 0.7 / 0.0 | 0.9293 | 0.902 | 0.869 | 0.932 | 0.955 |
| 0.6 / 0.4 / 0.0 | 0.9281 | 0.890 | 0.877 | 0.927 | 0.953 |
| **0.4 / 0.5 / 0.1** | 0.9273 | **0.908** | 0.882 | 0.931 | 0.942 |
| 0.3 / 0.6 / 0.1 | 0.9272 | **0.911** | 0.879 | 0.932 | 0.942 |
| noisy-or, all 3 (E43 ships) | 0.9251 | 0.906 | 0.889 | 0.916 | 0.914 |

**Every leader has `rep = 0.0`.** The reputation arm's *best* weight is zero — it
helps on Botnet alone (0.911 at w=0.1) and costs more on DDoS, PortScan and
WebAttacks than it gains. There is no weighting that keeps its Botnet benefit
without the losses.

## Leave-one-family-out

| Held out | Picked | Rule | Best single | Δ | **vs 50/50** |
|---|---|---|---|---|---|
| Botnet | 0.5/0.5/0.0 | 0.8956 | 0.8938 | +0.0018 | +0.0000 |
| DDoS | 0.4/0.6/0.0 | 0.9686 | 0.9658 | +0.0028 | +0.0011 |
| DoS | 0.4/0.6/0.0 | 0.8731 | 0.8469 | +0.0262 | −0.0027 |
| Heartbleed | 0.4/0.6/0.0 | 0.8731 | 0.8469 | +0.0262 | −0.0027 |
| Infiltration | 0.4/0.6/0.0 | 0.9316 | 0.9182 | +0.0134 | +0.0016 |
| Patator | 0.4/0.6/0.0 | 0.9699 | 0.9673 | +0.0026 | +0.0009 |
| PortScan | 0.4/0.6/0.0 | 0.9686 | 0.9658 | +0.0028 | +0.0011 |
| WebAttacks | **noisy-or-3** | 0.9140 | 0.9406 | **−0.0266** | −0.0413 |

**Held-out: 7 wins, 1 loss. Mean Δ vs best single arm +0.0061. Mean Δ vs equal
weight −0.0053.**

## What that means

**Weighting is worse out-of-sample than not weighting.** The in-sample optimum
(0.4/0.6, 0.9301) beats equal weights by **+0.0005** — noise. Out-of-sample the
tuned weights average **−0.0053 against 50/50**. The sweep is fitting noise in the
weight, which is the expected outcome of fitting 66 parameters on 7 families.

**Fusion still beats the single arm** (+0.0061, 7 of 8) but by less than E68's
+0.0114, because a 69-candidate pool makes out-of-sample selection strictly harder
than a 13-candidate one. That is the honest price of the bigger search, and worth
recording rather than quoting the better number from the smaller sweep.

**The practical outcome is the good kind:** the default needs **no tuned parameter
at all**. Equal-weight mean over the two strong arms, reputation excluded. Nothing
to overfit.

**WebAttacks is the one family where fusion loses**, under every rule tried
(noisy-or 0.9140 vs single_vae 0.9406). A per-family "fuse or trust the single
arm" choice would beat a fixed rule — but [E50](../E50_route_predictability/)
measured that no label-free observable predicts which to use (corr with best-k
−0.25), so it is **not actionable without labels** and is not proposed.

## Two bugs in my own harness

- **Value used as a key.** The equal-weight reference stored its *score* and then
  used that score to index the table, so every comparison missed and returned
  `nan` — which is why the first LOFO printed no fold lines at all.
- **A trailing conditional swallowed the whole print statement**, suppressing every
  per-fold line for the same reason.

Both caught by noticing the output was empty where numbers were expected, rather
than by reading it carefully.

## Limitations

- **Not the archive's numbers.** v2 19-feature node-level, pooled per day.
  **E70's Botnet 0.900 and E43's fused Botnet 0.709 are not comparable.** Swapping
  the rule into the shipped system requires bridging E43's edge-level pipeline,
  which is still not done.
- **Reputation here is a node-level proxy** (label-free persistence), not E43's
  edge-level running mean. "Weight zero is best" is a statement about this proxy.
- DoS and Heartbleed are the **same single attacker host**, so 8 folds are 7
  independent families.
- 3 seeds; per-family bands are wide (1–6 attacker hosts each).
- Grid at 0.1 granularity only; a finer grid might find a better interior point,
  though the out-of-sample result suggests it would not generalise.

## Files

- `exp_e70_weighted.py` / `exp_e70_weighted.json` / `exp_e70b_lofo.json`
- Follows [E69](../E69_three_arm_fusion/) ← [E68](../E68_fusion_rules/)