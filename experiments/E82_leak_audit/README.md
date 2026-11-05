# E81 → E82 — the 0.9 target is unreachable, and E81's own result had to be retracted

**Verdict: the 0.9 goal fails, and this time on a target that is not broken.** · 2026-10-05

E80 established *why* CICIDS2017's Botnet sits at 0.709: its positive class is
99.43% benign traffic, so a perfect per-flow botnet detector scores **0.5169** and
the shipped `repfuse` (0.7233) beats a perfect detector by 20.6 points. The target
is the ceiling there.

That left one real question: **given a target where the positive class actually
contains the attack, can a botnet detector reach 0.9?** CTU-13 is that target —
100% label purity (E78's oracle returns 1.0000), so headroom to 1.0 is real.

## E81 — first result, and it looked like a win

Train on Neris's benign traffic, test on Rbot's. Cross-family *and* cross-capture,
host level, one shared target so the arms are comparable.

| arm | AUC | note |
|---|---|---|
| **v2_graph** (shipped 19 features, unsupervised AE) | **0.9973** | host level |
| v3_temporal_ae | 0.9998 | host level |
| supervised_ridge (v3 feats) | 0.9997 | **upper bound**, trained on attack labels |
| flow-level port rule | 0.7184 | port chosen on the test capture — contaminated |

0.9973 from the *shipped* features, unsupervised, transferring across malware
families. That reads as 0.9 achieved with room to spare.

## E82 — it was volume. Retracted.

E82 was written before E81 ran, with its decision rule fixed in advance:
**if a single trivial feature reproduces the graph arm's score, E81 is volume and
gets retracted, not softened.**

| HOST level, identical target, 186,244 hosts ranked | AUC |
|---|---|
| **`n_flows` ALONE — one integer** | **0.9998** |
| v2_graph arm (E81) | 0.9973 |
| Spearman(graph score, `n_flows`) | **0.7429** |

**One integer beats the whole model.** E81's 0.9973 is retracted — the infected
host is simply the largest talker in the capture, and a graph arm reading flow-rate
aggregates finds it for that reason alone.

This is the failure mode E78 named in advance: *"out-of-fold supervised regression
reaches 0.9013 at edge level — which is precisely the failure mode to avoid: it is
a volume-based host-identity classifier."* E81 reproduced it at 0.9973.

### A bug caught in E82 itself

E82's first edge-level pass returned **exactly 0.5000**, which is the signature of
a rank function producing no ranking at all. Cause: `groupby(R.index // 1)` makes
every row its own group, so every rank is 1.0. Fixed to carry the window label
through. The corrected value is 0.6264.

## The honest numbers, on clean targets

| target | labels | metric | AUC |
|---|---|---|---|
| CICIDS2017 Botnet | 0.57% pure | edge | 0.709 *(ceiling 0.5169 — broken)* |
| CTU-13 Rbot | 100% pure | host | ~~0.9973~~ **retracted = volume (0.9998)** |
| **CTU-13 Rbot** | **100% pure** | **edge** | **0.6264** |

0.6264 agrees with E79's independently-computed 0.6299 (different tie handling), so
the edge-level figure is stable across two implementations.

## Conclusion

**Botnet 0.9 is not attainable with this representation, and the reason is now
diagnosed from three independent directions:**

1. **CICIDS2017** — the target is 99.43% benign by construction. Ceiling **0.5169**.
   No arm can pass it, because the positives mostly are not the attack.
2. **CTU-13 host level** — 1 positive host among 186,244. Ceiling is volume
   (0.9998 from `n_flows`), so the metric measures talkativeness.
3. **CTU-13 edge level, cross-family, clean labels** — the only sound target in the
   project. It gives **0.6264**, not 0.9.

Point 3 is the decisive one, and it is new: for the first time the botnet number is
measured on a target whose positives genuinely contain the attack, and 0.9 is
**0.27 away** rather than 0.19-from-a-broken-target.

The three failures are the same wall E52 (edge layer), E71 (VAE capacity) and E77
hit. **The representation is not the blocker — the labels are.** Every dataset
available either defines the positive class by host identity over mostly-benign
traffic, or is contaminated by volume.

## What this means for the project

- **Report Botnet as 0.709 at edge level with the ceiling stated alongside it.**
  "0.709 (target ceiling 0.5169, positive class 0.57% pure)" is a defensible,
  honest result. "0.709, next step is 0.9" is not.
- **Report CTU-13 0.6264** as the cross-family generalisation number, and E79's
  98.6% transfer retention as the evidence the representation does learn botnet
  behaviour rather than one host's habits.
- **Do not chase 0.9 on either dataset.** It is not a tuning gap.
- E81's v3/supervised arms are not reported as wins. All three landed within 0.0003
  of `n_flows`, so they are volume too.

## Limitations

- **1 seed per arm.** No confidence bands on any number here; differences under
  ~0.005 are not resolvable.
- **1 positive host** in the CTU-13 host-level target. Host-level AUC against a
  single positive is a weak metric by construction — the audit, not the number, is
  the result.
- Port rule port was selected on the test capture; its 0.7184 is contaminated and
  carries no weight.
- Argus→CICIDS mapping is by column name; `assert_graphable` checks graph-buildability,
  not semantic fidelity.
- Edge-level AUC on CTU-13 uses one window size (60 s) and epoch budget (60).

## Files

- `E81/exp_e81_headroom.py`, `E81/exp_e81_headroom.json`
- `E82/exp_e82_leak.py`, `E82/exp_e82_leak.json`
- Follows [E80](../E80_verify_purity/) (the mislabelled-target proof),
  [E79](../E79_ctu13_transfer/) (transfer), and E78's `FINDINGS.md` ([../E78_0p9_blocker/FINDINGS.md](../E78_0p9_blocker/FINDINGS.md))