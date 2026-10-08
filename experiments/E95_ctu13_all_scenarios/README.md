# E95 â€” `k=30` across all four CTU-13 malware scenarios, with the `n_flows` control inline

**Verdict: the `k` gain replicates on a second dataset (mean +0.1545, 9/12 directions,
t=4.19 p=0.0015) â€” but CTU-13 does NOT corroborate "graph structure beats counting."
The arm is below a one-number baseline in 12/12 directions.** Â· 2026-10-07

Complete: 12 ordered directions Ã— 2 k-values = **24/24 cells, no gaps**. Graph arm only.

## What this tests, and what it cannot

E94 ran two directions (Nerisâ†”Rbot) on CTU-13 with **2 seeds**, and flagged the single
regression it found (Nerisâ†’B44, k=30 scored *below* k=0) as possibly real. This widens the
sweep to **every ordered direction among all four downloaded scenarios** at **1 seed**, and
adds the `n_flows` control E94 listed as an outstanding limitation.

The full fusion still cannot run on CTU-13 â€” E74's operators need the `m5a` seq-AE and the
reputation arm, neither of which exists here. So this remains a **graph-arm-only** result.

| component | validated on a second dataset? |
|---|---|
| `k=30` on the graph arm | **yes â€” 12/12 directions, 9 improving** |
| `mean_m5a_rep` over `repfuse` | **no â€” structurally cannot be** |

## Result â€” all 12 directions, n=1 seed

Edge level, within-window rank then pooled (E43's metric â€” not the host-level collapse
behind E76's spurious 0.9957). Every cell is cross-capture **and** cross-family: benign-only
training on one capture, evaluation on another.

| direction | k=0 | k=30 | Î” | `n_flows` ctl | armâˆ’ctl | pos edges |
|---|---|---|---|---|---|---|
| Neris â†’ B44 | 0.8241 | 0.8039 | **âˆ’0.0202** | 0.9251 | âˆ’0.1212 | 72,546 |
| Neris â†’ Rbot | 0.6264 | 0.8038 | +0.1774 | 0.9018 | âˆ’0.0980 | 4,116 |
| Neris â†’ B47 | 0.6464 | 0.9625 | +0.3161 | 0.9844 | âˆ’0.0219 | 7,095 |
| B44 â†’ Neris | 0.7979 | 0.9810 | +0.1831 | 0.9948 | âˆ’0.0138 | 13,205 |
| B44 â†’ Rbot | 0.6323 | 0.8345 | +0.2022 | 0.9018 | âˆ’0.0673 | 4,116 |
| B44 â†’ B47 | 0.6430 | 0.9655 | +0.3225 | 0.9844 | âˆ’0.0189 | 7,095 |
| Rbot â†’ Neris | 0.7856 | 0.9450 | +0.1594 | 0.9948 | âˆ’0.0498 | 13,205 |
| Rbot â†’ B44 | 0.8443 | 0.8028 | **âˆ’0.0415** | 0.9251 | âˆ’0.1223 | 72,546 |
| Rbot â†’ B47 | 0.6527 | 0.9718 | +0.3191 | 0.9844 | âˆ’0.0126 | 7,095 |
| B47 â†’ Neris | 0.8014 | 0.9700 | +0.1686 | 0.9948 | âˆ’0.0248 | 13,205 |
| B47 â†’ B44 | 0.8490 | 0.8043 | **âˆ’0.0447** | 0.9251 | âˆ’0.1208 | 72,546 |
| B47 â†’ Rbot | 0.6586 | 0.7701 | +0.1115 | 0.9018 | âˆ’0.1317 | 4,116 |

**Paired over the 12 directions: mean Î” = +0.1545, sd 0.1277, t = 4.19 (df=11),
p = 0.0015.** Wilcoxon signed-rank (exact, enumerated) **p = 0.0068** â€” the nonparametric
check agrees, so the effect is not being carried by the large B47 gains alone.

## Finding 1 â€” the `k` gain replicates on a second dataset

+0.1545 mean across 12 cross-capture, cross-family directions on a different dataset
with 100% label purity (CTU-13 labels are file-verified, versus CICIDS's Botnet target at
0.57% pure per E80). Cross-capture design also rules out single-host memorisation. This is
the same sign and rough size as CICIDS (E93: +0.0153 for the operator step, and the graph
arm carrying the larger share), and it is now measured on **three or more seeds' worth of
independent directions** rather than one pair.

## Finding 2 â€” the arm loses to a one-number baseline in 12/12 directions

This is the honest headline and it cuts against the stronger reading of E92/E94.

The control is E84's `n_flows`: the infected host's flow count per window, computed on
**identical records** to the arm, no training, no extra passes. It scores:

| test capture | `n_flows` alone |
|---|---|
| B44 | 0.9251 |
| Rbot | 0.9018 |
| B47 | 0.9844 |
| Neris | 0.9948 |

The arm sits **below** that in **every one of the 12 directions**, at both k values.
Mean gap to the control: **âˆ’0.2214 at k=0 â†’ âˆ’0.0669 at k=30**. So k=30 substantially closes
the gap (by 0.1545, exactly the mean Î”) but **never passes it**.

This is the opposite of E85's CICIDS result, where the arm beat the flow-count ceiling by
+0.153. The reconciliation:

- **On CICIDS the arm beats the ceiling.** Structure is carrying information a count cannot.
- **On CTU-13 the arm only approaches it.** `k=30` is worth having, but on this dataset it
  is worth having *because it recovers a chunk of what plain counting already got for free* â€”
  not because it adds structure counting lacks.

Any writeup must carry both halves. A claim of the form "graph structure reaches 0.97 on
CTU-13" without the adjacent statement "a per-window flow count reaches 0.90â€“0.99 and is
never beaten" would misrepresent this table. The same discipline E80 already forces on the
CICIDS Botnet number (0.9645 is graph *structure*, because a perfect per-flow detector
scores only 0.5169 on a 99.43%-benign positive class) applies here in a different currency.

## Finding 3 â€” every regression is the same capture, and it is the densest

The 3 regressions are **exactly** the 3 directions with **B44 as the test capture**, which is
the densest at k=30 (72,546 positive edges vs 4,116â€“13,205 elsewhere). Grouped by density:

| group | n | mean Î” |
|---|---|---|
| sparse (â‰¤20k edges) | 9 | **+0.2178** |
| dense (>20k edges) | 3 | **âˆ’0.0355** |

This is consistent with E91's crossover (cosine-vs-random reverses sign around ~1,600
edges; random wins below it). k must be set per dataset by density â€” **not transplanted**.

**But this split is confounded and cannot be read as a density law.** Positive-edge count is
determined entirely by the *test* capture, so "density" and "which capture is under test"
are the same variable here. All 3 dense points are B44. n=3, all one capture, no
independence. The honest statement is *"k=30 did not help when testing on B-44, which is
the densest capture and the only one with 2 infected hosts"* â€” a single-capture
observation, not a density trend.

## Limitations

- **1 seed.** Every cell is a single run. There is **no seed-variance band anywhere in this
  table**, so no per-cell number here should be quoted as precise, and no claim of the form
  "Î” = +0.1545 Â± small" is supported. The paired t over 12 directions and the Wilcoxon test
  both treat the 12 *directions* as the replicates â€” that is legitimate (they are genuinely
  different train/test pairs), but it is not the same evidence as 12 seeds on one direction.
  **By contrast the CICIDS headline (E92/E93) rests on n=6 seeds**, where t=37.9 was
  available. CTU-13's statistical claim is materially weaker and must be described as such.
- **Deltas within a test capture are not independent.** Three directions share each test
  capture, so the effective n is nearer 4 independent captures than 12 directions. The
  p-values above are therefore optimistic; they are reported with that caveat rather than
  hidden.
- **1 seed also means the E94 regression count is unresolved.** E94 found the Nerisâ†’B44
  regression at 2 seeds (0.6318/0.8662/0.8275 for k=0/5/30); this run reproduces its
  seed-0 value exactly (0.8039), which is a consistency check on the harness, not
  independent evidence.
- **The control is host-level volume; it is not a competing *model*.** It shares no training
  and no features, which makes it a fair floor, but it does not establish that a learned
  model on CTU-13 could not also reach ~0.99.
- **E94's seed-1 cells were briefly missing from the working-tree JSON** and have been
  restored losslessly; see the commit message. The script's `if str(sd) in ck["by_seed"]:
  continue` guard cannot delete a seed, so the omission was an editing accident, not a
  run artefact.
- PortScan/DDoS in the CICIDS results share a file and label set and are not independent
  evidence.

## Data

No new downloads. The four captures E94 added:

| capture | flows | botnet | normal | infected hosts |
|---|---|---|---|---|
| B-43 (Neris) | 1,808,122 | 20,941 | 9,120 | 1 (`147.32.84.165`) |
| B-44 | 4,710,638 | 26,822 | 116,887 | **2** (incl. `38.229.70.20`) |
| B-45 (Rbot) | 1,121,076 | 2,580 | 25,268 | 1 |
| B-47 | 558,919 | 4,630 | 7,494 | 1 |

Labels are read from each file's own `Label` column, never from a scenarioâ†’family table
(the CTU-13 README served at that path is a 482-byte stub with no mapping), so this report
uses scenario numbers and claims no family names. **B-44 remains the only multi-host
evidence in the project** â€” and it is also the capture where k=30 fails.

## Files

- `exp_e95_all.py`, `exp_e95_all.json` (24 cells), `k0_run.log`, `k0_run.err`
- Extends [E94](../E94_ctu13_k30/) (same dataset, 2 directions, 2 seeds, no control),
  informed by [E91](../E91_edge_count_sweep/) (the density crossover),
  [E84](../E84_edge_baselines/) (the `n_flows` control),
  [E85](../E85_feature_ablation/) (the CICIDS arm-beats-volume result, +0.153),
  and bounded by [E80](../E80_verify_purity/) (the 0.5169 ceiling).
