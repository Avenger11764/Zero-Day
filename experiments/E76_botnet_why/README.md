# E75 / E76 — Why Botnet sits at 0.709, and one finding that is not what it looks like

**Verdict: two mechanism checks. C2-beaconing is absent from the data. Presence
memory fails. And a same-day training set exists but is NOT the explanation.** ·
2026-10-05

The brief: get Botnet from 0.709 to ~0.9 without overfitting. Both experiments below
were run to test whether a defensible mechanism exists. **Neither found one**, and
the more important result is a measurement of what cannot be established on Friday
alone.

---

## E75 — presence memory, and the C2 hypothesis

**Measured first, built second.** Botnet is 736 flows from **5 attacker hosts**,
each present in ~427 of ~8,920 windows; the median benign host is present in 2.

So persistence-as-a-count looked like the missing signal: E43's reputation is a
running *mean* of scores, which is a different quantity from "how long has this host
been here". Three label-free arms were added — `presence`, `presence_f`, `span` —
scored through E43's own pipeline with its arm scores verbatim.

| arm | Botnet | PortScan | Infiltr. | WebAtt. |
|---|---|---|---|---|
| **repfuse (shipped)** | **0.709** | 0.953 | 0.668 | 0.799 |
| presence only | **0.387** | 0.606 | 0.349 | 0.752 |
| span only | 0.449 | 0.241 | 0.470 | 0.486 |
| mean(rep, presence) | 0.572 | 0.837 | 0.511 | 0.847 |
| single_m5b | 0.442 | 0.961 | 0.633 | 0.893 |

**Presence alone scores 0.387 — below chance.** The premise was wrong: long-lived
hosts are not distinctive, because benign infrastructure (servers, gateways) lives
longer and quieter than the botnet hosts. Presence selects the wrong hosts.

### The C2-beaconing hypothesis is dead on this data

| | inter-arrival CV to top destination (lower = more periodic) |
|---|---|
| Botnet hosts | 6.11, 6.43, 6.79, 7.19, 7.99 |
| Benign median | **5.89** |

**Botnet traffic is *less* periodic than benign.** The most-cited Botnet detection
mechanism — periodic C2 callbacks — has no signal to find here. Not unused: absent.

### The selection result that matters

Ranking operators on the **four non-Botnet families only** (Botnet never optimised
against, because it cannot be):

1. `single_m5b` — 0.8622 on non-Botnet → **Botnet 0.442**
2. **`repfuse` (shipped)** — 0.8431 → **Botnet 0.709**

**The operator that is best on every family I can validate is the worst on Botnet.**
A rule tuned to improve the measurable families would actively damage Botnet. That is
the clearest evidence yet that Botnet is a separate regime, not an under-tuned case.

---

## E76 — same-day training exists, and it changes nothing

The project's own Chapter 2 review records the discipline used by the botnet
literature ([7], CTU-13): *background flows strictly before the first botnet-labelled
flow*. Measured on our Friday file:

- first Botnet flow at **3864 s = window 64 = 13.3%** into the capture
- **42,846 flows before it, all benign** (asserted at runtime)

So Friday splits cleanly into a same-day benign segment and the attack remainder.
E74 already showed the same-day protocol is worth **+0.2198** on average, so this
was the leading explanation for Botnet's low number. **It does not hold** — see the
metric problem below.

### The 0.9957 is NOT an improvement, it is my harness measuring a different task

A first run reported Botnet at **0.9957** under all three protocols. That is not a
result. Diagnosed rather than reported:

- E43/E74 score at **EDGE** level (`y = 1` if the edge's source host is malicious),
  rank **within each 60 s window**, then pool.
- E76's first version collapsed to **HOST** level — mean score per host across the
  whole day — which is a far easier question.

At host level the task is close to trivial: raw **flow count alone** gives
**AUC 0.8727** on Friday, and the 5 botnet hosts are unremarkable in volume relative
to a single benign host with 254,342 flows.

**So 0.9957 measures "can we spot high-volume odd hosts", not "can we detect Botnet".**
It is not comparable to 0.709 and must not be quoted. The corrected harness must
score at edge level under E43's metric before any same-day claim can be made.

## Why published work reports higher — the three checkable reasons

1. **Same-day protocol.** E74 measured +0.2198 mean, and for RF trained Wednesday,
   +0.7177 with a cross-day score *below chance*. This is real and measured. E76
   cannot yet quantify it for Botnet specifically, because its harness was wrong.
2. **A different capture.** The literature's botnet results come from **CTU-13**
   ([7], 13 scenarios, Neris/Rbot/Virut), not Friday. That capture is **not present
   locally**. Any direct comparison is between different attacks in different
   conditions.
3. **A different metric.** Published tables usually report pooled multiclass F1 or
   per-attack accuracy. Ours is per-family ROC-AUC at edge level with within-window
   ranking. These are not interchangeable — the archive has refused to build a
   comparison table on that basis since E53.

---

## The finding that constrains the goal

Botnet's 5 attacker hosts all live in **one Friday capture**. Simulating the sampling
spread of a 5-positive AUC (n ≈ 2,203):

| Resampling unit | sd | 90% CI |
|---|---|---|
| Negatives only (iid) | 0.008 | [0.696, 0.721] |
| **Host-level — the correct unit** | **0.069** | **[0.591, 0.815]** |

**The limit is not "too few positives."** With ample negatives a 5-positive AUC is
measured to ±0.008. The limit is that all 5 positives move together because they come
from one capture, giving a CI roughly **0.22 wide**.

**0.709 and 0.900 are ~1–2 SD apart on that scale.** A jump to 0.9 could be produced
on Friday, but it could not be *shown to be real* from Friday alone. That is the
overfitting the brief forbids, arriving through the front door.

**The one thing that would change this: a second Botnet capture.** With two
independent captures the CI narrows and 0.709 vs 0.9 becomes decidable. Nothing else
substitutes.

## Limitations

- **E76 produced no usable Botnet result.** Its harness measured host level, not edge
  level. The same-day question is **still open** and needs re-running under E43's
  metric.
- E75's presence arms are one mechanism; other temporal memories (e.g. time-of-day
  profile, burst-period co-occurrence) were not tried.
- The CV measurement is per-host to its single top destination; a real beacon detector
  would test all destinations and periods.
- No second capture exists locally, so the CI width is a simulation, not a measurement.
- DoS/Heartbleed and PortScan/DDoS are respectively the same host group and same day,
  so several "families" are close to one measurement.

## Files

- `../E75_presence_memory/exp_e75_presence.py` / `.json`
- `exp_e76_botnet.py` / `exp_e76_botnet.json`
- Literature protocol from `docs/report/Chapter2_Literature_Review.md` ([7], [5])