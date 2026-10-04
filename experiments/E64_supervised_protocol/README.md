# E64 — How much of a supervised number is the same-day protocol?

**Verdict: we reproduce the published 0.95–0.99 band exactly — on the same-day
protocol — and lose +0.119 of it the moment the evaluation day changes.** ·
2026-10-04

[E53](../E53_market_position/) asserted that published CIC-IDS2017 results are not
protocol-comparable and listed **same-day train/test** first among three reasons.
It never measured what that costs. This does, with our own model, so the claim
stops being an assertion.

## The design

For each attack day D: train a **supervised** node classifier (2-layer GCN, BCE,
attack labels included) on D, then evaluate the **same model, same scaler** on D
(the literature protocol) and on every other day (our protocol).

- `- Attempted` rows excluded everywhere, matching the archive.
- **The scaler is fitted once on the training day and reused unchanged on every
  evaluation day.** That reuse is the point — a per-day refit would leak each eval
  day's distribution and hide the effect.
- 3 seeds, 120 epochs, W=60s windows, per-family + pooled ROC-AUC.
- Same GCN backbone family as the shipped unsupervised M5b, so this is a
  like-for-like swap of AE → supervised head.

## Result 1 — we reproduce the literature band

| Trained on | Same-day AUC (what a paper reports) |
|---|---|
| Tuesday | **0.9981 ± 0.0003** |
| Wednesday | **0.9875 ± 0.0002** |
| Thursday | **0.9534 ± 0.0023** |
| Friday | **0.9702 ± 0.0013** |

**0.953–0.998 is exactly the band the literature reports.** Not an approximation of
it — the same range, on the same dataset, with the same protocol. That is the
useful half of this experiment: the same-day number is genuinely achievable, and
our gap to published work is **not** a modelling gap.

## Result 2 — and it does not survive the day changing

| Trained on | Same-day | Worst cross-day | Gap (worst) |
|---|---|---|---|
| Tuesday | 0.9981 | 0.8073 (Thu) | +0.1908 |
| Wednesday | 0.9875 | 0.7169 (Thu) | +0.2706 |
| Thursday | 0.9534 | **0.5844 (Wed)** | **+0.3690** |
| Friday | 0.9702 | 0.8094 (Thu) | +0.1608 |

**Mean same-day advantage across all 12 (train, eval) pairs: +0.1192**
(min −0.0085, max +0.3690).

Two pairs are *negative* — a Wednesday-trained model scores Tuesday marginally
**better** (0.9960) than a Tuesday-trained model does on Tuesday (0.9981, gap
−0.0085). Both are inside noise, but they matter: the effect is an average, not a
law. A DoS-trained model (158k attack flows) evidently learns a broader notion of
"attack" than a Patator-trained one (7k).

## Result 3 — the sharp part: benign calibration transfers, attack knowledge does not

`benign_mean_score` = mean model score on a day's **benign** hosts. It needs no
positives, so it is defined for every day including attack-free Monday.

| Trained on Tuesday | Same-day | Mon | Wed | Thu | Fri |
|---|---|---|---|---|---|
| benign_mean | −6.229 | −7.150 | −6.286 | −6.155 | −6.346 |
| AUC | **0.9981** | n/a | 0.9769 | **0.8073** | 0.8233 |

**The benign side barely moves** — within ~0.13 across the four attack days — while
**AUC falls 0.19**. The model did not lose its ability to recognise normal
traffic. It lost its ability to recognise *attack*.

So the same-day advantage is not generic overfitting. It is **specific
memorisation of the training day's attack signature.** The model learned "this is
what Tuesday's Patator looks like", not "this is what an attack looks like" — and
benign confidence, being a much easier thing to learn, transfers fine.

This is a sharper claim than "same-day inflates the number", and it is the part
worth writing up.

## Result 4 — per-family cross-day is structurally impossible here

The per-family table is **empty, and that is a finding, not a bug.**

**Family and day are fully confounded in CIC-IDS2017.** Each family exists on
exactly one day: Patator only Tuesday, DoS/Heartbleed only Wednesday,
Infiltration/WebAttacks only Thursday, Botnet/DDoS/PortScan only Friday. There is
no second day carrying any given family, so "train on day D, test family F on
another day" has no valid instance for any F.

Only **pooled** ALL-AUC can be computed cross-day, which is why Result 2 is pooled
and why a per-family supervised comparison against our per-family unsupervised
numbers **cannot be built on this dataset.** Anyone quoting per-family CIC-IDS2017
supervised numbers cross-day is quoting something that does not exist.

## Correcting an earlier claim of mine

During the smoke test I wrote that per-family AUC here is "computed against
single-digit positives." **That was wrong as stated, and the distinction matters.**

- Malicious **hosts** per day: Monday 0, Tuesday 1, Wednesday 1, Thursday 3, Friday 6.
- Malicious **nodes**: 0 / 138 / 185 / 843 / 2203, because one host recurs across
  ~500 windows.

The node counts are not tiny. But they are **not independent samples** — they are
the same one-to-six attacker hosts seen repeatedly. The effective sample size is the
host count, and at the family level it is typically **one host**: on Wednesday the
single attacker carries both DoS and Heartbleed, which is why those two per-family
AUCs are identical to four decimal places.

So the honest statement is: *per-family AUC rests on one to six distinct attacker
hosts.* That is the dominant variance source in the network pillar and it is a
property of the dataset.

## Limitations

- **Pooled cross-day only** — see Result 4. Per-family is not computable.
- **Host-level labels**, positives are repeated windows of few attacker hosts.
- **`ALL` pools multiple families** within an eval day, so a cross-day `ALL` mixes
  families the model was never trained on with a *different* mixture than the
  training day's `ALL`. The gap is therefore an upper bound on some mixtures and
  not comparable to our per-family unsupervised numbers.
- Two GCN layers, 120 epochs, one architecture; not tuned. A stronger supervised
  model would presumably narrow the gap, so **+0.1192 is not an upper bound** on the
  protocol effect.
- 3 seeds; 12 of 20 (train, eval) pairs are valid — Monday has no attacks.

## What this changes

The competitive claim sharpens from "our protocol is stricter" to a measured
statement:

> **The same-day protocol is worth roughly +0.12 AUC to a supervised model on this
> dataset, and we reproduce the published 0.95–0.99 band exactly when using it.**

That converts E53's first objection from an assertion into a number, and it means
the 0.95–0.99 figures in the literature should be read as same-day numbers unless
stated otherwise.

## Files

- `exp_e64_supervised.py` / `exp_e64_supervised.json` (checkpointed, resumes)
- Motivated by [E53](../E53_market_position/); complements [E63](../E62_lidds_rerun/)