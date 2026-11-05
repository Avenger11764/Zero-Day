# E74 — max → mean replicates in E43's own pipeline; Botnet was already optimal

**Verdict: the operator change is confirmed (+0.017 mean over families), but NO
operator beats the shipped `repfuse` on Botnet. Botnet is not improvable from the
rule space tested here.** · 2026-10-05

Every number from E68–E73 came from the **node-level** harness. E43 — which chose
OPT2 — is **edge-level** with a real reputation arm. This imports `E43.run_family`
and takes its arm scores **verbatim**, changing only the operator, under the same
within-window rank then pool metric and E43's own `require_window_groups` guard.
Bands over all 4 seeds.

## Two bugs of mine, both found by disagreeing with a known number

1. **Rank-then-average vs average-then-rank.** I built `rep_fuse` as
   `(rank(rep_b) + rank(rep_a))/2`. E43 does `(rep_b + rep_a)/2` on the **raw**
   values and only then ranks. Different operators. This reported Botnet `repfuse`
   at **0.526 against E43's published 0.709** — i.e. it misrepresented E43 rather
   than reproducing it. Fixed; the corrected run gives **0.709 ± 0.025, matching
   E43 exactly.** The `m5b`/`m5a` rows were never affected.
2. A stray `for x in f` in a comprehension, and a `mean2_rep` expression that was
   effectively a no-op multiply.

## Results — mean ± sd over 4 seeds

| Operator | Botnet | PortScan | DDoS | Infiltr. | WebAtt. | **mean** |
|---|---|---|---|---|---|---|
| **mean3** | 0.618 | **0.976** | **0.976** | **0.687** | **0.909** | **0.8334** |
| mean_m5b_rep | 0.600 | 0.975 | 0.975 | 0.686 | 0.900 | 0.8271 |
| mean_m5a_rep | 0.689 | 0.963 | 0.963 | 0.666 | 0.847 | 0.8254 |
| max2_rep | 0.636 | 0.962 | 0.962 | 0.662 | 0.888 | 0.8218 |
| **repfuse ← shipped** | **0.709** | 0.953 | 0.953 | 0.668 | 0.799 | 0.8163 |
| max3 | 0.563 | 0.950 | 0.950 | 0.651 | 0.911 | 0.8050 |
| noisyor | 0.504 | 0.966 | 0.966 | 0.650 | 0.908 | 0.7986 |
| mean2 | 0.521 | 0.968 | 0.968 | 0.648 | 0.884 | 0.7979 |
| **max2** | 0.493 | 0.950 | 0.950 | 0.639 | 0.900 | 0.7864 |
| min2 | 0.543 | 0.959 | 0.959 | 0.622 | 0.841 | 0.7849 |
| single_m5b | 0.442 | 0.961 | 0.961 | 0.633 | 0.893 | 0.7782 |
| single_m5a | 0.586 | 0.914 | 0.914 | 0.594 | 0.780 | 0.7575 |

## Finding 1 — mean beats max, confirmed on the real pipeline

| | 2-arm | 3-arm |
|---|---|---|
| max | 0.7864 | 0.8050 |
| **mean** | **0.7979** | **0.8334** |
| **Δ** | **+0.0115** | **+0.0284** |

Both sides use E43's own `m5b`/`m5a` scores. This is the transferable result.

## Finding 2 — Botnet cannot be improved from this rule space

**The shipped `repfuse` is the best Botnet operator of the twelve tested: 0.709.**
Second best is `mean_m5a_rep` at 0.689, then `max2_rep` 0.636, then `mean3` 0.618.

The trade-off is explicit:

| | Botnet | 4-family mean |
|---|---|---|
| `repfuse` (shipped) | **0.709** | 0.8163 |
| `mean3` | 0.618 (**−0.091**) | **0.8334 (+0.017)** |

`mean3` improves PortScan and DDoS (+0.023 each), Infiltration (+0.019) and
WebAttacks (**+0.110**) — and costs 0.091 on Botnet. `mean_m5a_rep` is the middle
point: **−0.020 on Botnet for +0.009 overall.**

**So: if Botnet is the priority, the shipped rule is already the right choice and I
found nothing better.** If overall mean is the priority, `mean3` wins.

## Why I am not tuning on Botnet

**Botnet appears on Friday only.** Friday also carries DDoS and PortScan, and the
other two families are Thursday. There is therefore **no held-out split for Botnet** —
any parameter chosen on Botnet is chosen on its only test data, which is precisely
the overfitting the brief forbids.

The only defensible Botnet route is a rule chosen on *cross-family* grounds and then
checked on Botnet. `mean3` is such a rule — it wins on 4 of 5 families — and on
Botnet it **loses**. That is the measurement, not a reason to keep searching for a
setting that happens to favour Friday.

## Limitations

- Botnet's reward is concentrated in one host group on one day; SDs across 4 seeds
  are ±0.018–0.028 and do not cover seed-to-seed capture variation.
- **No leave-one-family-out on the operator** — it was compared on all 5 families,
  so a selection check is still owed. This is the main methodological gap.
- Per-family positives remain single-digit hosts, so all per-family numbers are
  wide regardless of seed banding.
- PortScan and DDoS return identical numbers on every row — same day, same host
  group, so they are close to one measurement rather than two.

## Files

- `exp_e74_edge.py` / `exp_e74_edge.json`
- Reuses [E43](../E43_fusion_rule/); follows [E73](../E73_v3_validate_and_refuse/)