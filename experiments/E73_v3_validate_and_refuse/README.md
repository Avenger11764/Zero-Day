# E73 — v3 features do NOT generalise, and they make fusion redundant

**Verdict: NEGATIVE on both counts. Keep v2 features and keep the fusion.** ·
2026-10-05

[E72](../E72_v3_features/) found v3 (19 + 12 packet-shape and active/idle features)
beat v2 by +0.0071 over four unseen days, with WebAttacks jumping +0.0498. But the
feature set was designed *after* seeing which families were weak, so that needed a
held-out test of the design. This runs it, then re-fuses.

## Part A — leave-one-day-out on the feature choice

| Held day | Picked | That day | Other | Δ |
|---|---|---|---|---|
| Tuesday | v3 | 0.9709 | 0.9755 | −0.0046 |
| Wednesday | v3 | 0.9096 | 0.9169 | −0.0073 |
| **Thursday** | **v2** | 0.9354 | 0.9707 | **−0.0353** |
| Friday | v3 | 0.9517 | 0.9464 | +0.0052 |

**v3 picked on 3 of 4 days — and the mean delta when picked is −0.0105.** On two of
those three picks v3 was actually *worse* on the day it was chosen for.

**The entire v3 advantage is one day: Thursday, +0.0353.** Thursday is where
Infiltration and WebAttacks live, so v3 is an **Infiltration/WebAttacks-specific
gain, not a general improvement** — exactly the shape of a design that was aimed at
the weak families and duly found them.

**Do not adopt v3.**

## Part B — re-fusing on v3

Equal-weight mean of within-window ranks, gnn_ae + VAE(v3), reputation excluded —
the rule E69/E70/E71 settled on.

| Rule | Botnet | DDoS | DoS | Infiltr. | Patator | PortScan | WebAtt. | **MEAN** |
|---|---|---|---|---|---|---|---|---|
| **single_vae_v3** | 0.9126 | 0.9712 | 0.9096 | 0.9496 | 0.9709 | 0.9712 | **0.9918** | **0.9483** |
| fused_v3 | 0.9029 | 0.9697 | 0.9043 | 0.9444 | 0.9715 | 0.9697 | 0.9814 | 0.9435 |
| single_gnn_ae | 0.8584 | 0.9522 | 0.8748 | 0.9029 | 0.9490 | 0.9522 | 0.9303 | 0.9118 |

**Leave-one-family-out picks `single_vae_v3` in 8 of 8 folds.** The fusion loses to
the single arm on **every family**.

## What we understood

**The two "improvements" are alternatives, not complements.** Fusion's earlier
advantage (+0.0061 in E70, +0.0114 in E68) was measured against a *weaker* VAE.
Give the VAE better features and it no longer needs the second opinion — mean fusion
becomes redundant and then harmful, because averaging a 0.9118 arm with a 0.9483 arm
drags the stronger one down.

That reframes E68–E70 honestly: **fusion was partly compensating for a weak arm**
rather than extracting independent signal from two. The rule change (max → mean) is
still correct and still validated; what it buys is smaller than the headline +0.0114
suggests.

**The shipped configuration is unchanged and is the one that validated:**

> **v2 features. VAE β = 0.1, hidden 64, latent 16. Equal-weight mean of
> within-window ranks over gnn_ae + VAE. Reputation excluded. No tuned parameter.**

## Limitations

- Same harness caveat as E68–E72: **not the archive's numbers.** v2 19-feature
  node-level, pooled per day. None of these are comparable to E43's band, and
  bridging E43's edge-level pipeline is still not done.
- Part B's LOFO is degenerate by construction: the candidate pool held only
  `fused_v3`, `single_vae_v3` and `single_gnn_ae`, so a tie-free comparison picks
  the same rule every fold. It is reported as "fusion adds nothing", not as a
  validated win for the single arm.
- v3's extras were designed once and evaluated once; no attempt was made to
  generalise them across families.
- DoS and Heartbleed are the same single attacker host, so 8 folds are 7 families.
- 3 seeds; per-family bands are wide (1–6 attacker hosts each).

## Files

- `exp_e73.py` / `exp_e73.json`
- Follows [E72](../E72_v3_features/) ← [E71](../E71_vae_arch/) ←
  [E70](../E70_weighted_fusion/)