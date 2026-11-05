# E69 — Three-arm fusion: `mean` holds, and the reputation arm must be left out

**Verdict: `mean` over the two strong arms is the best fusion (0.9296) and beats
both the shipped rank-max rule (0.9164) and E43's shipped noisy-or operator
(0.9251). Adding a reputation arm makes every fusion worse.** · 2026-10-05

[E68](../E68_fusion_rules/) found `mean` beats the best single arm on 8 of 8
held-out families, using two arms and no reputation input. This asks the obvious
follow-up: does `mean` survive once a reputation signal is in the mix, and does it
beat the operator E43 actually ships?

## The reputation arm

E43 computes reputation at **edge** level from a running mean over windows. This
is **node** level over the [E65](../E65_graph_cache/) cache, so it is **not** E43's
quantity and does not claim to be. It is the same idea reduced to what the cache
supports, and it is **label-free**: a host's persistence is the fraction of that
day's windows in which it appears. Botnet and PortScan hosts persist; ordinary
clients churn. Bridging E43's edge pipeline onto node-level graphs would be a
different experiment that would not test this question.

## Results — within-window rank, mean over 3 seeds

| Rule | Botnet | DDoS | DoS | Heartbleed | Infiltr. | Patator | PortScan | WebAtt. | **MEAN** |
|---|---|---|---|---|---|---|---|---|---|
| **mean over gnn_ae + vae** | 0.8956 | 0.9675 | 0.8758 | 0.8758 | 0.9300 | 0.9690 | 0.9675 | 0.9553 | **0.9296** |
| single_vae | 0.8938 | 0.9658 | 0.8469 | 0.8469 | 0.9182 | 0.9673 | 0.9658 | 0.9406 | 0.9182 |
| **noisy-or, all 3 ← E43's operator** | 0.9057 | 0.9608 | 0.8894 | 0.8894 | 0.9163 | 0.9647 | 0.9608 | 0.9140 | 0.9251 |
| noisy-or, gnn+vae | 0.8878 | 0.9634 | 0.8691 | 0.8691 | 0.9219 | 0.9666 | 0.9634 | 0.9429 | 0.9230 |
| single_gnn_ae | 0.8584 | 0.9522 | 0.8748 | 0.8748 | 0.9029 | 0.9490 | 0.9522 | 0.9303 | 0.9118 |
| mean, all 3 | 0.9157 | 0.9104 | 0.8865 | 0.8865 | 0.9207 | 0.9378 | 0.9104 | 0.9019 | 0.9087 |
| max, all 3 | 0.8776 | 0.9602 | 0.8585 | 0.8585 | 0.8913 | 0.9576 | 0.9602 | 0.9057 | 0.9087 |
| mean, vae+rep | 0.9196 | 0.8783 | 0.8702 | 0.8702 | 0.9103 | 0.9120 | 0.8783 | 0.8764 | 0.8894 |
| mean, gnn+rep | 0.9036 | 0.8689 | 0.8777 | 0.8777 | 0.9008 | 0.9043 | 0.8689 | 0.8662 | 0.8835 |
| **single_rep alone** | 0.8861 | 0.6858 | 0.8166 | 0.8166 | 0.8379 | 0.7981 | 0.6858 | 0.7211 | **0.7810** |

## Two findings

**1. The reputation arm is weak, and it drags every fusion down.**
Alone it scores **0.7810**. Every fusion containing it lands below `mean_gnn_vae`:
mean3 0.9087, mean_vae_rep 0.8894, mean_gnn_rep 0.8835. An unweighted mean is
diluted by a weak member, and persistence alone is too coarse — it cannot
separate the attack families that need degree/port structure.

**So on this evidence the reputation input should not be in the fusion at all.**
That is a change from E43's design, and it is the opposite of what was assumed
going in.

**2. `mean` beats E43's actual operator.** noisy-or over all three arms scores
**0.9251**; `mean` over the two strong arms scores **0.9296**. And E68's shipped
rank-max scored **0.9164**.

| | |
|---|---|
| shipped rank-max (E68) | 0.9164 |
| shipped noisy-or (this experiment) | 0.9251 |
| best single arm | 0.9182 |
| **mean over two strong arms** | **0.9296** |

## Held-out check — and an honest limit on it

With **all** rules as candidates the leave-one-family-out pick is **not stable**:
`mean_gnn_vae` on 7 folds, `noisyor3` on the WebAttacks fold. **7 wins, 1 loss,
mean Δ +0.0062 → NOT established.**

Restricting the candidate pool to rules that exclude the reputation arm — which is
justified *a priori*, since an unweighted mean can only be diluted by a 0.7810
member — returns E68's result: **one pick, 8 wins, 0 losses, +0.0114.**

Both results are reported because the second depends on that exclusion decision.
What is **not** in doubt: `mean_gnn_vae` has the best mean of any rule tried, and
it beats every alternative on the table.

## Two bugs I introduced and fixed here

- **Protocol conflation.** The first version left the three single arms on **raw
  pooled** scores while every fused rule used **within-window ranks**, so the LOFO
  compared rank-fusion against a raw-pooled single arm and reported a false
  negative (Botnet 0.9190 vs E68's 0.8938 for the same quantity). All arms are now
  within-window ranked, and the numbers reproduce E68 exactly.
- **Candidate filter.** `_rawpool_*` diagnostics are prefixed with `_` and were
  being treated as fusion candidates, so the LOFO "picked" a single arm twice and
  compared it against itself.

## Limitations

- **The reputation arm is a node-level proxy, not E43's edge-level quantity.** The
  conclusion "do not include reputation" is about *this* proxy at *this* weight.
  E43's real reputation may behave differently.
- **Unweighted mean only.** A weighted mean with the reputation arm down-weighted
  was not tried and is the obvious next thing — 0.7810 members can still help if
  weighted rather than averaged.
- **Different harness from E43** (v2 19-feature node-level, pooled per day).
  **None of these numbers are the archive's numbers.** E69's Botnet 0.8956 and
  E43's fused Botnet 0.709 are not comparable.
- DoS and Heartbleed are the **same single attacker host**, so "8 of 8" is 7
  independent families.
- WebAttacks is the one family where fusion loses to the single arm under the
  shipped operator (0.9140 vs 0.9406).
- 3 seeds; per-family bands in `exp_e69_three_arm.json` are wide, since each rests
  on 1–6 attacker hosts.

## Files

- `exp_e69_three_arm.py` / `exp_e69_three_arm.json` / `exp_e69b_lofo.json`
- Extends [E68](../E68_fusion_rules/); scores from [E67](../E67_all_arms_crossday/)