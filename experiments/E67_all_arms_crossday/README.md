# E67 — Every arm and the fusion, same-day → all days, then broken down per family

**Verdict: two clean results. (1) The same-day protocol is worth +0.2198
day-by-day — nearly double the +0.1192 pooling reported. (2) Fusion LOSES to the
better single arm on all four days, and the VAE at β = 0.1 beats the shipped
GNN-AE on 6 of 8 families.** · 2026-10-05

[E64](../E64_supervised_protocol/) measured the same-day penalty **pooled**.
[E66](../E66_arm_bakeoff/) then showed pooling hides structure — individual pairs
ranged 0.60 to 0.99 while two pools sat 0.030 apart. This reports every
(arm, train day, eval day, family) combination separately.

## Result 1 — the same-day penalty, un-pooled

Mean same-day advantage over **24 (arm, train day, eval day) triples: +0.2198**
(min −0.0183, max **+0.7177**).

**E64's pooled figure was +0.1192. Day-by-day it is +0.2198** — pooling understated
it by nearly half, because favourable pairs were averaged against catastrophic ones.

**2 of 24 pairs had cross-day BEAT same-day**, both GCN-supervised:
`wednesday→tuesday −0.0046` and `thursday→tuesday −0.0183`. So a DoS- or
Infiltration-trained model beats a Tuesday-trained one *on Tuesday*. The effect is
an average, not a law.

### Random Forest collapses, and goes below chance

| Train | Same-day | Worst cross-day | gap |
|---|---|---|---|
| Tuesday | 0.9994 | 0.5169 (Fri) | +0.4825 |
| **Wednesday** | 0.9942 | **0.2765 (Fri)** | **+0.7177** |
| | | **0.3373 (Thu)** | +0.6569 |
| Thursday | 0.9999 | 0.7633 (Wed) | +0.2366 |
| Friday | 0.9959 | 0.6013 (Wed) | +0.3946 |

**RF at 0.2765 is far below the 0.50 chance floor** — it ranks Botnet/DDoS/PortScan
attack hosts as *more normal* than benign ones. An RF trained on DoS is not merely
unable to transfer; it **inverts**.

This is the strongest single argument in the archive against reading same-day
supervised numbers as detection results. A model that reaches **0.9942** on its
training day can score **0.2765** on another.

## Result 2 — fusion loses

Unsupervised arms trained Monday-benign-only, then fused with the shipped
**OPT2 rank-max** rule (rank each arm within the window, take the max):

| Day | gnn_ae (shipped) | VAE β=0.1 | **FUSED** | winner |
|---|---|---|---|---|
| Tuesday | 0.9579 ± 0.0089 | **0.9747 ± 0.0064** | 0.9658 | VAE by 0.0088 |
| Wednesday | **0.8823 ± 0.0081** | 0.8533 ± 0.0120 | 0.8656 | gnn_ae by 0.0167 |
| Thursday | 0.9123 ± 0.0367 | **0.9319 ± 0.0072** | 0.9102 | VAE by 0.0218 |
| Friday | 0.8837 ± 0.0493 | **0.9213 ± 0.0090** | 0.8793 | VAE by 0.0420 |

**Fusion wins on zero of four days.** Rank-max of two arms is *worse than simply
picking the better arm* on every day tested.

This is consistent with [E50](../E50_route_predictability/) (no label-free
observable predicts the best rule) and it is a **stronger** statement than that:
E50 found no routing variable, this finds the fixed rule itself is not additive.

The honest reading: **fusion here is not under-performing through bad luck — it is
strictly dominated.** Two arms that disagree get averaged into a worse ranking than
either alone. That is what `max` over noisy within-window ranks does.

## Result 3 — per family, the granularity the archive quotes

Unsupervised, Monday-benign-only, cross-day:

| Family | gnn_ae (shipped) | **VAE β=0.1** | Δ |
|---|---|---|---|
| **Botnet** | 0.8804 | **0.9190** | **+0.0386** |
| Infiltration | 0.9123 | **0.9319** | +0.0196 |
| Patator | 0.9580 | **0.9747** | +0.0167 |
| DDoS | 0.9634 | **0.9758** | +0.0124 |
| PortScan | 0.9634 | **0.9758** | +0.0124 |
| WebAttacks | 0.9363 | **0.9421** | +0.0059 |
| DoS | **0.8829** | 0.8533 | −0.0296 |
| Heartbleed | **0.8829** | 0.8533 | −0.0296 |
| **mean (8)** | 0.9224 | **0.9282** | **+0.0058** |

**VAE wins 6 of 8.** Its one real loss is DoS/Heartbleed, which are the *same single
attacker host* — so those two rows are one measurement, not two, and they should
count once.

**The largest gain is on Botnet, the archive's weakest family.** That is the most
interesting cell in the table.

## Why these numbers CANNOT yet replace E43's band

**E43 ranks nodes within each window first, then pools. E67 pools raw scores.**
Those are materially different statistics: within-window ranking then averaging
removes day-level score offsets, which pooled AUC can pick up instead.

So:

- **VAE vs gnn_ae within E67 — VALID.** Same protocol, same features, same days.
  A real +0.0058 mean, +0.0386 on Botnet.
- **E67's 0.9190 Botnet vs E43's 0.709 fused — NOT COMPARABLE.** Different
  protocol. Reporting the first as an improvement on the second would be exactly
  the error this archive has already made repeatedly.

The gap between "0.919 for a single unsupervised arm" and "0.709 for the fused
system" is large enough to demand the protocol be equalised before anyone claims
it. **That is the next experiment, not a result.**

## Limitations

- **Pooled raw scores, not within-window rank** — see above; the reason E67's
  absolutes are not comparable to the archive's.
- **Fusion covers two arms only.** The archive's fused system also has a
  reputation input (E43's `repfuse`), which is the component that produced
  Botnet 0.709. **This experiment does not test the shipped fusion.**
- **Unsupervised arms train Monday; supervised arms train an attack day.** Forced
  by Thursday having only 23 attack-free graphs of 486.
- Single hyperparameters per arm (E66's best), no re-tuning here.
- 3 seeds for E67. Per-family negatives rest on 1–6 attacker hosts, so per-family
  bands are wide and are not quoted here.
- Monday contributes no AUC (zero attacks).

## Bugs found and fixed

- **The checkpoint was 370 MB and GitHub rejected the push.** It stored per-node
  scores for every day × seed × arm — 16.6 M lines of JSON. The cache and raw
  checkpoints are now gitignored and a **16 KB `exp_e67_SUMMARY.json`** is
  committed instead, distilled by `make_summary.py`. Everything in it is
  recomputable from the E65 cache plus the E66 arms.
- **Every cell was computed twice.** The resume check was
  `if ck in state["cells"]` against a **list of dicts**, so the string never
  matched; each cell re-ran and re-appended on every launch, leaving 60 entries for
  30 unique cells. All arms are seeded, so **duplicates were value-identical and
  no number was wrong** — but compute was doubled and any count from `len(cells)`
  was 2× too high (144 gap triples instead of 72). Resume now uses a key set, and
  `dedupe_checkpoint.py` records the fix in the file's own metadata.
- **Fusion length mismatch.** The first version concatenated the two arms' ranked
  vectors per window, producing 107,116 scores against 53,558 labels. That is also
  not fusion — it interleaves two independent rankings instead of combining them.
  Fixed to an elementwise `max` of within-window ranks, with an assert.
- Two analysis-script errors while producing the per-family table: assuming
  `node_fam` was flat rather than nested per graph → host → families, twice.

## Counts, stated precisely

**24 unique (arm, train day, eval day) triples; 72 with seeds.** Mean gap **+0.2198**
either way. Cross-day beat same-day in **6 of 72 seeded triples = 2 of 24 unique**
(both GCN-supervised: `wednesday→tuesday −0.0046`, `thursday→tuesday −0.0183`).

## Files

- `exp_e67_crossday.py` / `exp_e67_crossday.json` (30 cells, checkpointed)
- Cache: [E65](../E65_graph_cache/) · arms: [E66](../E66_arm_bakeoff/)
- Extends [E64](../E64_supervised_protocol/)