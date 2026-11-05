# Checkpoint — verified state and open issues

Audit of the session's work at `c43ec9d`. Everything below was re-derived from the
committed JSON, not from the printed summaries.

## Verified clean

| check | result |
|---|---|
| working tree | 0 uncommitted, local `c43ec9d` == remote |
| shipped code | `detection/`, `training/`, `evaluate.py` — **zero diff** since `58aeba8` |
| data | CICIDS 5 files 1.07 GB, CTU13 2 files 0.67 GB |
| markdown links | no broken links |
| E89 headline | recomputed from raw per-seed values, matches reported 0.9203 |
| E89 control | `single_m5a` 0.5820 vs 0.580, `repfuse` 0.7200 vs 0.723 — match |

`single_m5b` control is 0.4427 vs E74's 0.468 (Δ −0.0253), inside that cell's own sd
of 0.0440 but the weakest of the three checks.

## Three errors of mine, found by this audit

**1. The noise floor I judged E89 by does not apply to E89.**

E89's README says `mean_m5a_rep`'s +0.0089 over `repfuse` is "below E83's 0.0165 noise
floor — a tie". **That floor is the wrong instrument.** E83 measured it on **CTU-13**
using `gnn_model.train(epochs=60)`; E89 measures **CICIDS** using E17's
`train_e17(epochs=400, val holdout)`. Different dataset, different trainer.

The correct comparison is paired *within* E89:

| seed | `mean_m5a_rep` − `repfuse` |
|---|---|
| 0 | +0.0095 |
| 1 | +0.0092 |
| 2 | +0.0080 |

mean **+0.0089**, sd **0.0008**, SE 0.0005 → **19.2 SE from zero. Not a tie.**

**2. The sd I reported as `±0.00` is not zero.** A `{e:<4.2f}` format truncated it.
Actual k=5 sds: `repfuse` **0.0037**, `mean_m5a_rep` 0.0031, `single_m5b` 0.0055 —
versus k=0's 0.0100 / 0.0066 / 0.0440. The reduction is real; "zero" was a printing
artefact and I repeated it.

**3. E90's control is confounded, as its own README records.** Random edges at k=5
produced 1367 edges against cosine's 832. Random received ~1.6–1.9× the edges and
still matched, which weakens the similarity claim further but means the matched-k
test was never run.

## Open issues, ranked

### 1. RESOLVED — the production operator should be `mean_m5a_rep`

*Closed at n=6 seeds, after training the missing `m5a_revived_improved_s4/s5.pt`
checkpoints (E18's recipe, 60 epochs, improved-Monday canonical). Paired per seed,
k=5:*

| operator | Botnet Δ ± sd (t) | 4 non-Botnet Δ ± sd | 5-family mean |
|---|---|---|---|
| **`mean_m5a_rep`** | **+0.0089±0.0010 (t=22.8)** | +0.0116±0.0019 | **+0.0111** |
| `mean3` | −0.0038±0.0032 (t=−2.9) | **+0.0144±0.0020** | +0.0108 |
| `max2_rep` | −0.0081±0.0031 | +0.0083±0.0008 | +0.0050 |
| `mean_m5b_rep` | −0.0133±0.0041 | +0.0091±0.0026 | +0.0046 |
| `max2` | −0.0244±0.0048 | −0.0007±0.0042 | −0.0055 |
| `single_m5b` | −0.0417±0.0074 | −0.0061±0.0038 | −0.0132 |

Botnet absolute: `repfuse` 0.9219±0.0032 → **`mean_m5a_rep` 0.9309±0.0028**.

`mean_m5a_rep` is the only operator that improves **both** Botnet and the four
non-Botnet families, and it ranks **first on the 5-family mean**. `mean3` edges it on
the non-Botnet families alone (+0.0144 vs +0.0116) but pays −0.0038 on Botnet at
t=−2.9, so under a no-regression rule it loses.

Note the honest tension: E87's strict criterion — maximise the **non-Botnet** mean
alone — still selects `mean3`. `mean_m5a_rep` wins on the combined 5-family mean and
on the no-regression rule. Both readings are defensible; `mean_m5a_rep` is
recommended because it is the only choice that does not sacrifice a family.

**Not yet shipped.** `detection/` remains untouched; adopting `mean_m5a_rep` and `k=5`
together is still a deliberate decision.

### 2. `k` is the wrong knob if density is the driver

E90 showed random neighbours match cosine ones, so the effect tracks edge count. But
the control was confounded (issue 3), so even the density reading rests on imperfect
evidence. The right experiment is an **edge-count sweep**, not a larger `k`.

### 3. Everything rests on n=3

Every headline this session — E83's floor, E86's curve, E87's family matrix, E89's
operators — is 3 seeds. The k=0 control reproducing published values is the strongest
evidence available, and it holds.

### 4. E80's ceiling is untouched

Botnet's flow-evidence ceiling remains **0.5169**; 99.43% of positive edges carry no
botnet traffic. The 0.720 → 0.920 gain is graph **structure**, not better botnet-flow
evidence. Any writeup must carry this.

### 5. `k=5` is not wired in

`detection/` is byte-identical to before the session. Nothing ships until this is a
deliberate decision, and it interacts with issue 1 (which operator, if any).

## Experiments worth running, in order

1. **More seeds on the operator table at k=5** (5+ seeds, all 12 operators, paired
   stats). Settles issue 1, which is currently the only thing blocking a decision.
2. **Edge-count-matched random control** — tune random's `k` so edge counts equal
   cosine's, then compare. Turns E90's suggestive result into a clean one.
3. **Edge-count sweep on cosine** — decouples density from `k` entirely and finds the
   real optimum, which the k sweep could not resolve (k=5 vs k=15 was +0.021 against
   sds of 0.011–0.045).
4. **Extend the noise-floor measurement** to the shipped configuration (CICIDS, E17
   trainer) so future comparisons have a valid yardstick instead of borrowing E83's.

Items 1–3 are all cheap on the graph-arm harness (~25 min per 3 k values) and only
item 1 needs the full fused pipeline.