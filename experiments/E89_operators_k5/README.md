# E86 → E89 — the similarity edges: `k=0 → k=5` takes Botnet from 0.720 to 0.920

**Verdict: PASS, and it is the first real gain of the session. One parameter, never previously exercised, improving all five families with no rule change.** · 2026-10-05

> **MECHANISM CORRECTION — see [E90](../E90_random_edge_control/).** Every "why"
> below attributes the gain to *cosine similarity* of neighbours. **That is not
> supported.** A random-edge control at matched `k` does as well (k=5: cosine 0.8929 vs
> **random 0.9081**; k=15: 0.9143 vs 0.9096). The effect tracks auxiliary-edge
> **density**, not neighbour selection.
>
> **The measured result is unaffected.** Botnet 0.7200 → 0.9203 at k=5 stands, because
> it does not depend on the mechanism being similarity.

## The gap

`build_graph(window_df, k=0, ...)` and `build_graphs(df, window_seconds=60, k=0, ...)`
both default to `k=0`, and E43 — the shipped pipeline — calls
`build_graphs(w, window_seconds=60, feature_set="v2")` without `k`. So
`add_sim_edges`, the k-nearest-neighbour auxiliary-edge constructor documented in
`graph_builder`, had **never been exercised by a single experiment in this project.**

Each node additionally connects to its `k` most cosine-similar peers on
log1p-normalised node features, bidirectionally.

Why it should matter here specifically: the graph arm sat at **0.442 — chance** on
Botnet. Structure is the one axis the representation work never touched. E71 swept
capacity, E72/E73 swept features, E83 swept the timescale, E85 swept features
individually. Auxiliary edges change the structure an autoencoder reconstructs
*without changing any feature*.

## The gain (E89, 3 seeds, Botnet, mean ± sd)

| operator | k=0 | **k=5** | Δ |
|---|---|---|---|
| single_m5b | 0.4427±0.04 | 0.8799±0.01 | **+0.4372** |
| max2 | 0.4898±0.03 | 0.8961±0.00 | +0.4063 |
| noisyor | 0.5008±0.03 | 0.9034±0.00 | +0.4026 |
| mean2 | 0.5178±0.03 | 0.9062±0.00 | +0.3884 |
| min2 | 0.5405±0.02 | 0.9083±0.00 | +0.3678 |
| max3 | 0.5676±0.02 | 0.9024±0.00 | +0.3348 |
| single_m5a | 0.5820±0.00 | 0.9150±0.00 | +0.3330 |
| mean_m5b_rep | 0.6070±0.02 | 0.9077±0.00 | +0.3008 |
| mean3 | 0.6210±0.01 | 0.9172±0.00 | +0.2962 |
| max2_rep | 0.6449±0.01 | 0.9128±0.00 | +0.2679 |
| mean_m5a_rep | 0.6942±0.01 | **0.9292**±0.00 | +0.2351 |
| **repfuse ← production rule** | **0.7200±0.01** | **0.9203±0.00** | **+0.2003** |

**All 12 operators improve. No family regresses.** Mean over the four non-Botnet
families rises from 0.80–0.88 to 0.93–0.96.

**sd collapses from 0.01–0.04 to ~0.00.** k=5 is not only better, it is far more
stable across seeds — which matters more than usual given E83's finding that
single-seed deltas below 0.0165 are unreadable.

## The production operator is NOT settled — earlier claim withdrawn

> **CORRECTION ([CHECKPOINT.md](../CHECKPOINT.md)).** This section previously read:
> "`mean_m5a_rep` tops Botnet at 0.9292, but its **+0.0089 over `repfuse` is below
> E83's 0.0165 noise floor** — a tie. `repfuse` stays."
>
> **That justification is withdrawn.** E83's floor was measured on **CTU-13** with
> `gnn_model.train(epochs=60)`; E89 measures **CICIDS** with E17's
> `train_e17(epochs=400)`. It is not the right instrument for these numbers.
>
> Paired **within** E89, `mean_m5a_rep` − `repfuse` is **+0.0095 / +0.0092 / +0.0080**
> across the three seeds: mean **+0.0089**, sd **0.0008**, **19.2 SE from zero**. Not
> a tie.
>
> Corrected sds (this file printed `±0.00` through a truncating format): k=5 `repfuse`
> **0.0037**, `mean_m5a_rep` 0.0031, `single_m5b` 0.0055; k=0 `repfuse` 0.0100,
> `mean_m5a_rep` 0.0066, `single_m5b` 0.0440.
>
> Two defensible choices point different ways: E87's own non-Botnet rule picks
> **`mean3`** (+0.0141 non-Botnet, **−0.0031 Botnet**); **`mean_m5a_rep`** is the only
> operator improving both. More seeds required before deciding. `repfuse` remains the
> zero-risk default simply because nothing has yet justified a change.

## `k` was not chosen on Botnet (E87)

Sweeping `k` on Botnet and then reporting the Botnet gain would be tuning on the
target. E87 fixed the rule **before** looking: maximise the mean over the **four
non-Botnet families**, and let Botnet take what it gets.

| k | mean over PortScan, DDoS, Infiltration, WebAttacks |
|---|---|
| 0 | 0.7287 |
| 5 | **0.9026** |

`k=5` wins on the families that are *not* the one being improved, so the choice is
defensible independently of the Botnet number it also happens to lift.

## Harness validation — two failures, both mine

E88's first run reported Botnet OPT2 = 0.5583 against a recorded "E43 published
0.7090", so the k=5 fused numbers were not reportable.

1. I blamed the training procedure. That part was real — E43's checkpoint metadata
   reads `epochs=400, val_frac=0.2`, and with `val_frac>0` E17 does **not** call
   `gnn_model.train` at all; it runs its own loop holding out the last 20% of
   Monday windows, MSELoss, Adam, best-val epoch. Replicated faithfully, along with
   E17's exact benign filter (uppercase `== "BENIGN"` and both endpoints `str`, not
   `label != "Botnet"`).
2. **Still mismatched (0.5394). The constant was wrong, not the harness.** E43's
   README table reads `m5b 0.442 | m5a 0.586 | noisyor 0.504 | repfuse 0.709 |
   OPT1 0.638 | OPT2 0.543`. **0.709 is `repfuse`, not OPT2**, and E43's own OPT2 on
   Botnet is 0.543 — which the harness produced on its first attempt.

Final control, `k=0` vs E74's published Botnet operators:

| arm | here | E74 | |
|---|---|---|---|
| single_m5b | 0.4427 | 0.468 | MATCH |
| single_m5a | 0.5820 | 0.580 | MATCH |
| repfuse | 0.7200 | 0.723 | MATCH |

## Correction to E88's reframing

E88 stated that Botnet's shipped 0.709 is "graph-free". **Half of that is wrong.**
`repfuse` never reads the graph *arm* (`m5b`) — that part holds, and it is why a
chance-level `m5b` went unnoticed for the whole project. But `repfuse` is **not
graph-independent**: `run_family` builds `rep_b` per graph **edge**,

```python
b = [(hm[g.hosts[ei[0, e]]] + hm[g.hosts[ei[1, e]]]) / 2.0 for e in range(g.num_edges)]
```

so auxiliary edges change how the reputation views are aggregated. At `k=5` the
graph carries 832 edges instead of 149. That is a **second, independent mechanism**
for the gain, and it explains why `repfuse` moved +0.200 while `m5b` moved +0.437.

## What this does NOT establish

**E80's finding is untouched: the Botnet target's flow-evidence ceiling is 0.5169.**
A perfect per-flow botnet detector still scores 0.5169 on this target, because
99.43% of "positive" edges carry no botnet traffic. Nothing in E86–E89 changed
that, and none of it came from better botnet-*flow* evidence — it came from better
use of graph **structure**.

So this is a real, reproducible, 3-seed, no-family-regressing improvement to the
shipped metric, and it is **not** evidence that the detector now recognises botnet
traffic. Both statements are true and the second is not optional.

E80's re-baselining recommendation (measure botnet at flow level, where the attack
is trivially detectable) remains the honest way to characterise the *attack*. E86–E89
improve the *system*.

## Limitations

- **3 seeds.** Matches E83's protocol, and sd at `k=5` is ~0.00, but n=3 is a weak
  sd estimate. The k=0 cells match published values, which is the stronger check.
- **Only `k ∈ {0, 5}` on the fused pipeline.** E86 swept `{0,1,3,5}` on the graph arm
  alone and the curve was monotone with `k=5` at the edge of the sweep, so `k > 5` is
  untested and may be better or may degrade. `k=8` was queued and not run.
- `k` is fixed at one value for all families. Per-family `k` was not tried.
- PortScan and DDoS are near-identical in every cell (0.963/0.963, 0.953/0.953);
  they share a file and label set, so they are not independent evidence.
- E80's caveat means the Botnet number should still ship **with** its ceiling stated.

## Files

- `E86/exp_e86_k_sweep.py` — first k sweep, graph arm alone
- `E87/exp_e87_matrix.py` — family × k matrix, k chosen on non-Botnet families
- `E88/exp_e88_fused.py` — E43 harness validation, k=0 baseline
- `E89/exp_e89_ops.py` — the 12-operator sweep at k=5, 3 seeds
- Follows [E85](../E85_feature_ablation/), [E84](../E84_edge_baselines/),
  [E83](../E83_window_seed_sweep/), [E80](../E80_verify_purity/)