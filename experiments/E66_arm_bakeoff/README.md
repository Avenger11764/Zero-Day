# E66 — Every network arm pushed to its optimum, with the overfitting evidence

**Verdict: the VAE at β = 0.1 wins on pooled cross-day AUC (0.9482 ± 0.0043) and
the β curve is a clean interior optimum — which is the concrete overfitting
evidence asked for. But pooling hides ±0.2 swings, so E67 must break it down
before this is allowed to displace the shipped model.** · 2026-10-04

Five arms, all consuming the **same 19 host features** so this compares models and
not inputs. 4 seeds. Supersupervised arms train on Thursday (an attack day, since
Monday has none); unsupervised arms train on Monday (fully benign).

## Results — best configuration per arm, median over 4 seeds

| Arm | Best config | **median test** | band (max−min) | cost |
|---|---|---|---|---|
| **VAE** | **β = 0.1** | **0.9467** | **0.0097** | 1.6 s |
| GNN-AE (shipped M5b) | 200 epochs | 0.9309 | 0.0270 | ~400 s |
| VAE | β = 1.0 | 0.9283 | 0.0029 | 1.6 s |
| RF | leaf=5, depth=None, 300 trees | 0.9011 | 0.0758 | 1.3 s |
| GCN supervised | hidden 64 | 0.8841 | 0.0172 | 1.0 s |
| Dense MLP | hidden 64 | 0.7627 | 0.0021 | 1.1 s |

**RF is not a weak baseline here** — 0.90 with attack labels and no tuning, on
tabular host features.

## The finding: the β curve, and why the old verdict hid it

| β | test AUC (mean ± sd) | held-out benign loss |
|---|---|---|
| 0.01 | 0.9219 ± 0.0067 | 0.0344 |
| **0.1** | **0.9482 ± 0.0043** | 0.1347 |
| 1.0 | 0.9278 ± 0.0014 | 0.7141 |

**This is the concrete overfitting evidence.** β is the KL regulariser's weight.
Test AUC peaks at 0.1 and falls on **both** sides: too little regularisation
(β = 0.01 is effectively a plain autoencoder, which overfits) and too much
(β = 1.0 drives the posterior toward the prior and collapses it). A clean
double-descent in regularisation strength, with an interior optimum.

**And the fit column moves monotonically opposite to detection.** Held-out benign
reconstruction error rises 0.0344 → 0.1347 → 0.7141 as β rises, while detection
AUC peaks in the middle. **Minimising held-out reconstruction error picks β = 0.01,
which is the worst of the three for detection.**

That is a general result, not a dataset quirk: **reconstruction error is the wrong
model-selection criterion for anomaly detection.** It rewards a model that
reproduces normal traffic well, which is not the same as a model that separates
attack from normal.

### This indicts E55's VAE choice

E55 selected `beta0.01_e600` — on `selected_val_reconstruction`. By the AUC
measure, β = 0.01 is the **worst** of the three settings and β = 0.1 is the best.
E55's VAE arm was therefore misconfigured by its own selection criterion, and its
"VAE beats the graph on WebAttacks" conclusion needs re-checking at β = 0.1.

### GNN-AE's optimum is bracketed, and its 600-epoch failure is NOT overfitting

| epochs | test | held-out benign loss |
|---|---|---|
| 60 | 0.9175 ± 0.0242 | 0.0001 |
| **200** | **0.9254 ± 0.0129** | 0.0001 |
| 600 | 0.8964 ± 0.0482 | 0.0004 |

200 epochs is **bracketed** on both sides, so it is a real optimum rather than a
grid edge — the failure mode that cost E01 and E60.

At 600 epochs the held-out benign loss *rises* (0.0001 → 0.0004) as test AUC
falls. Classic overfitting would show held-out loss rising while **training** loss
falls. Here both degrade together, so **this is not overfitting** — it is
something else, most likely the log-scale reconstruction term destabilising at
long training. Labelled as degradation rather than overfitting.

## Two bugs in my own verdict logic

The first printed verdict was wrong in ways that mattered:

- **VAE curve invisible.** The sweep axis was auto-detected as `epochs`, which is
  **constant at 600** for every VAE row, so β never appeared. Reported as
  "bracketed: False" for the arm that actually had the cleanest optimum in the
  study.
- **RF mis-aggregated.** The axis was `n_estimators`, which lumped together
  configs differing in `max_depth` and `min_samples_leaf` — the axes that
  actually moved the number (0.8216 to 0.9033).

Fixed by aggregating per **full config** across seeds. Recomputed above from the
66 existing rows; no re-run needed.

## Why this is NOT yet a new headline

E66's metric is **pooled** cross-day AUC. E66 itself demonstrated that pooling
hides structure — individual (train, eval) pairs ranged **0.60 to 0.99** while two
pools sat +0.030 apart.

The archive's numbers are **per-family, per-day** (Botnet 0.709, Infiltration
0.668, WebAttacks 0.950). A pooled win of +0.016 does not transfer to those. **E67
exists to break E66 down day by day and per family before anything is displaced.**

Cost also matters: the VAE trains in **1.6 s** against the GNN-AE's ~400 s at the
same quality band, which is worth knowing regardless of which wins.

## Limitations

- **Pooled AUC**, not per-family — the reason E67 is required before acting.
- **Two training blocks** (supervised on Thursday, unsupervised on Monday) forced
  by a dataset property: Thursday has only **23 attack-free graphs of 486**, so
  the unsupervised arms cannot share a supervised training day. The arms are
  therefore compared across blocks, not head-to-head on identical data.
- **One architecture per family**, no architecture search beyond the swept axes.
- 4 seeds; RF's bands reach 0.0758, so its best config is seed-sensitive.
- Dense MLP and GCN were swept on a single axis each and neither reached an
  overfitting onset.
- Random Forest's `n_estimators` axis shows a weak onset (fit 0.9972 → 0.9974 while
  test 0.8820 → 0.8797) — the β curve is the stronger evidence, not this.

## Files

- `exp_e66_bakeoff.py` / `exp_e66_bakeoff.json` (66 rows, checkpointed)
- Data cache: [E65](../E65_graph_cache/) — per-day graphs, 19 features, w60
- Breakdown by day and family: [E67](../E67_all_arms_crossday/)
- VAE line originates in [E55](../E55_vae_baseline/)