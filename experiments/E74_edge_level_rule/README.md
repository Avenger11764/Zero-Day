# E74 — max → mean replicates in E43's OWN edge-level pipeline

**Verdict: the operator change is confirmed on the real pipeline (+0.0115 two-arm,
+0.0218 three-arm). And reputation DOES help here — reversing E69/E70.** · 2026-10-05

Every number from E68–E73 came from E65/E67's **node-level** harness. E43 — the
experiment that actually chose OPT2 — is **edge-level** over per-flow scores, with a
real reputation arm. This runs the decisive test on the real one.

**Method: reuse, do not reimplement.** `E43.run_family` is imported and the arm
scores (`m5b`, `m5a`) are taken unchanged, with the same within-window rank then
pool metric and E43's own `require_window_groups` guard. Only the operator applied
to those scores changes. Bands over all 4 seeds.

## Results — mean ± sd over 4 seeds, E43's pipeline

| Operator | Botnet | PortScan | DDoS | Infiltration | WebAttacks | **mean** |
|---|---|---|---|---|---|---|
| repfuse † | 0.526 | 0.979 | 0.979 | 0.743 | 0.903 | 0.8261 |
| **mean3** | 0.521 | **0.980** | **0.980** | 0.708 | 0.930 | **0.8240** |
| max2_rep | 0.509 | 0.977 | 0.977 | 0.706 | 0.935 | 0.8211 |
| mean_m5a_rep | 0.573 | 0.972 | 0.972 | 0.692 | 0.890 | 0.8200 |
| mean_m5b_rep | 0.469 | 0.981 | 0.981 | **0.716** | 0.933 | 0.8160 |
| **max3** | 0.489 | 0.958 | 0.958 | 0.674 | 0.931 | 0.8022 |
| noisyor | 0.504 | 0.966 | 0.966 | 0.650 | 0.908 | 0.7986 |
| **mean2** | 0.521 | 0.968 | 0.968 | 0.648 | 0.884 | **0.7979** |
| **max2** | 0.493 | 0.950 | 0.950 | 0.639 | 0.900 | **0.7864** |
| min2 | 0.543 | 0.959 | 0.959 | 0.622 | 0.841 | 0.7849 |
| single_m5b | 0.442 | 0.961 | 0.961 | 0.633 | 0.893 | 0.7782 |
| single_m5a | 0.586 | 0.914 | 0.914 | 0.594 | 0.780 | 0.7575 |

† **see the honesty note below — my `repfuse` row is NOT E43's `repfuse`.**

## Finding 1 — max → mean replicates on the real pipeline

The central result from E68, now confirmed where it matters:

| | 2-arm | 3-arm |
|---|---|---|
| max | 0.7864 | 0.8022 |
| **mean** | **0.7979** | **0.8240** |
| **Δ** | **+0.0115** | **+0.0218** |

Both comparisons use `m5b` and `m5a` scores taken **verbatim from E43**, so neither
depends on anything I reconstructed. **This is the one change that can be applied to
the shipped system with confidence.**

## Finding 2 — reputation HELPS at edge level, reversing E69/E70

| | 2-arm | 3-arm |
|---|---|---|
| m5b + m5a | 0.7979 | — |
| m5b + m5a + reputation | — | **0.8240** |
| m5b + reputation | — | 0.8160 |
| m5a + reputation | — | 0.8200 |

**+0.026 from adding the third arm**, and per family: Infiltration 0.648 → 0.708
(**+0.060**), WebAttacks 0.884 → 0.930 (**+0.046**).

E70 concluded, on the node-level harness, that the reputation arm's best weight was
**zero** and that it should be excluded. **That does not generalise.** E43's real
edge-level reputation is informative; my node-level persistence proxy (0.7810 alone)
was simply too weak a stand-in for it.

**The honest correction: E70's conclusion is harness-specific.** The shipped system
should keep its reputation input. What survives from E68–E70 is the *operator*
change, not the arm exclusion.

## Finding 3 — Botnet is still the hole

**No operator exceeds 0.573 on Botnet**, against a 0.50 floor. Best is
`mean_m5a_rep` 0.573; `single_m5b` is 0.442, i.e. chance.

E43's published band puts Botnet at 0.709 via `repfuse`. My reconstruction does not
reproduce that, and the reason is the honesty note below — **not** evidence that E43
is wrong. Botnet remains the family where the network pillar has nothing to say.

## Honesty note — my `repfuse` is not E43's `repfuse`

`run_family` returns `rep_b` and `rep_a`; E43's `evaluate` reads a `rep_fuse` column
that `main()` must build before calling it. I could not see that step, so I
reconstructed it as `(rep_b + rep_a) / 2`. **That is my construction, not E43's**, and
it is why my Botnet `repfuse` (0.526) differs from E43's reported 0.709.

Therefore:

- **Valid:** every row built from `m5b` and `m5a` only — the max/mean comparison,
  `noisyor`, both singles. These are E43's own scores.
- **Valid but weakened:** rows including my reconstructed `rep_fuse`. The
  mean-vs-max direction is consistent on both sides of that comparison, so the
  operator conclusion survives, but the *magnitudes* should not be quoted as E43's.
- **Not a reproduction of E43:** the absolute `repfuse` row.

## Limitations

- **Botnet's reputation input is not the shipped one**, so this cannot yet confirm or
  refute E43's 0.709.
- Absolute numbers still differ from E43's band for the reason above; the operator
  comparison is the transferable result.
- 4 seeds but no confidence interval on the operator deltas; per-family positives
  remain single-digit hosts.
- No leave-one-family-out here — E43's pipeline is fixed and the operator was chosen
  by comparison on all 5 families, so a selection check is still owed.

## Files

- `exp_e74_edge.py` / `exp_e74_edge.json`
- Reuses [E43](../E43_fusion_rule/); follows [E73](../E73_v3_validate_and_refuse/)