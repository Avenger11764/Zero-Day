# Data request — a second Botnet capture

**Why this is the only thing that unblocks the 0.9 target.** · 2026-10-05

## The problem, in one number

Botnet's honest confidence interval on CICIDS2017 is about **0.22 wide**:

| resampling unit | sd | 90% CI at 0.709 |
|---|---|---|
| negatives only (iid) | 0.008 | [0.696, 0.721] |
| **host level — the correct unit** | **0.069** | **[0.591, 0.815]** |

The limit is **not** too few positives. With ample negatives, a 5-positive AUC is
measured to ±0.008. The limit is that **all 5 Botnet attacker hosts live in one
Friday capture** and move together, so their scores are correlated and the effective
sample size is closer to 1 than to 5.

Consequence: **0.709 and 0.900 are 1–2 SD apart on that scale.** A botnet-specific
arm would reach 0.9 on Friday. It could not be *shown to be real* from Friday alone.
That is the overfitting the brief forbids, arriving through the front door.

## What was already ruled out, so this is the only remaining move

| candidate | tested | result |
|---|---|---|
| C2 beaconing periodicity | E75 | absent — botnet inter-arrival CV 6.1–8.0 vs benign median 5.89 |
| Presence / lifespan memory | E75 | **0.387**, below chance |
| Same-day benign training | E77 | **−0.0256** (worse) |
| 12 fusion operators | E74 | shipped `repfuse` 0.709 is the best of them |
| Feature-set additions (v3) | E72/E73 | fails leave-one-day-out |

The diagnosis is settled: **the graph representation does not encode Botnet.** `m5b`
sits at 0.44 — chance — whether trained on Monday or Friday. The 19 host-aggregate
features carry no Botnet signal, and no fusion rule recovers what was never encoded.
That is a representation result, consistent with E71 (VAE capacity) and E52 (edge
layer).

**More feature engineering on CICIDS2017 will not fix it.** What is needed is
evidence from a different capture.

## What to acquire

### Primary — CTU-13 (Neris / Rbot / Virut)

The reference botnet capture, and the one the literature's high numbers come from.
The project's own Chapter 2 review cites [7] (Garcia, Grill, Stiborek, Zunut,
*Comput. Secur.* 45:100–123, 2014, doi 10.1016/j.cose.2014.05.011).

| | |
|---|---|
| Scenarios | 13 |
| Botnet families | **Neris, Rbot, Virut** |
| Address columns | yes, with a documented column map |
| Training discipline | background flows strictly before the first botnet-labelled flow |

**Why this one first:** it has three botnet families rather than one, so it is the
only source that could give both a second capture *and* a within-capture family
split. That is what would let a botnet-specific representation be validated instead
of fitted.

### Secondary — any second CICIDS-style capture with botnet

CSE-CIC-IDS2018 has botnet among its 5 families, but note the review's warning:
**only 1 of its 10 processed files can build a host graph** (9 lack Internet Protocol
columns). Verify graph-buildability before planning around it.

## Acceptance criteria — what would count as resolving this

1. **Two independent captures containing botnet**, so the CI on any reported AUC is
   computed across captures rather than across windows of one.
2. **Botnet present in ≥2 distinct capture sessions**, giving a real effective
   sample size.
3. A botnet feature or representation chosen **on capture A and evaluated on capture
   B** — the test that Friday alone cannot support.
4. If Botnet remains at chance under a representation that works on other families,
   that is a **publishable negative result** and should be reported as one, not
   tuned away.

## What is NOT needed

- **More seeds.** The ±0.11 CI is a capture-level effect; 4 seeds already band every
  operator tightly (E74: ±0.018–0.045). More seeds narrow nothing that matters.
- **More CICIDS2017 tuning.** E74 swept 12 operators, E70 swept 66 weightings, E71
  swept 14 architectures, E72/E73 tested new features. All negative or
  already-adopted.
- **Pillar 3 (host syscalls).** ADFA-LD and LID-DS contain **no botnet family**, and
  they are a different data modality. Fusing them in requires a shared decision
  space that does not exist today, and would not produce a botnet result regardless.

## Interim position to quote meanwhile

> Botnet is at **0.709 ± 0.025 (4 seeds)**, from a rule (`repfuse`) selected by a
> protocol that could not see Botnet, on a single capture whose CI is ~0.22 wide.
> No representation, feature set, fusion operator, training protocol, or capacity
> tested here improves it, and the graph arm is at chance on it — so the limit is
> the representation's coverage of this attack, not the tuning.

That is defensible as it stands. It is not 0.9, and the honest reason is now
measured rather than assumed.