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

### 1. The production operator is genuinely undecided (needs more seeds)

At k=5, paired difference vs `repfuse`, per seed:

| operator | Botnet Δ ± sd | 4 non-Botnet Δ ± sd |
|---|---|---|
| **mean3** | −0.0031±0.0028 | **+0.0141±0.0020** |
| **mean_m5a_rep** | **+0.0089±0.0008** | +0.0103±0.0019 |
| mean_m5b_rep | −0.0126±0.0037 | +0.0094±0.0023 |
| max2_rep | −0.0075±0.0032 | +0.0085±0.0008 |
| max2 | −0.0242±0.0044 | −0.0018±0.0053 |
| single_m5b | −0.0405±0.0071 | −0.0046±0.0031 |

Two defensible choices point different ways:

- **E87's own rule** — maximise the mean over the four *non-Botnet* families — picks
  **`mean3`**, which is +0.0141 there and **−0.0031 on Botnet**.
- **`mean_m5a_rep`** is the only operator that improves **both**, and it is the only one
  positive on Botnet (+0.0089, 19 SE).

Keeping `repfuse` is the zero-risk option. I previously justified it with a floor that
was not applicable, so that justification is withdrawn. This needs more seeds before it
is decided — n=3 with sds of 0.0008–0.0028 is suggestive, not settled.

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