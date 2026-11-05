# E78 — What blocks 0.9 on Botnet

**Verdict: the block is not the representation. It is the label definition
combined with the metric.** The Botnet target E43/E74/E77 score is
"this edge's source host is one of 5 machines", and **99.32% of that positive
class carries no botnet traffic at all**. A *perfect* per-flow botnet detector
scores **0.5032** on that target (tie-safe) / **0.6065** (E43's tie-breaking
`r01`) — i.e. chance. The shipped `repfuse` scores **0.7233** on the same edge
records with the same ranking code. **The shipped arm already beats a perfect
botnet detector by 12–22 points**, which is only possible because it is
detecting *which host is infected*, not *which traffic is attack*. Botnet is not
a hard attack that the features miss; on Friday it is a question that cannot be
scored above ~0.5 by any flow-level evidence, and the 0.709 that exists is a
host-identity artifact. 0.9 is not attainable on this data as a botnet-detection
result. On CTU-13 the same metric on the same code returns **1.0000** for the
perfect detector, because there the positive class is 100% attack — which is the
proof that the ceiling is the label, not the features.

Every number below was measured in this session. Scripts: `s1`–`s7`, outputs
`_host_battery.csv`, `_edge_battery.csv`, `_leak_audit.csv`, `s7.log`.

---

## 1. The measurement that settles it

`data/CICIDS2017_improved/friday.csv`, E43's exact cleaning (drop `- Attempted`):

| | measured |
|---|---|
| rows after cleaning | 543,490 (raw 547,557) |
| label counts | BENIGN 288,544 · Portscan 159,066 · DDoS 95,144 · Botnet 736 · Botnet-Attempted 4,067 (dropped) |
| windows / span | 483 × 60s, 8.05 h |
| positive source hosts | 5: `192.168.10.{5,8,9,14,15}` |
| flows out per positive host | 21,809 – 29,413 |
| Botnet flows per positive host | 109 – 220 |
| **attack fraction inside positive hosts** | **0.0057** (736 / 129,032) |
| largest host overall | `172.16.0.1`, 254,342 flows — **benign** |
| edges (win, src, dst) | 53,082 |
| positive edges | 26,382 |
| flows inside positive edges | 129,768, of which Botnet-labelled **736** |
| **positive edges with ≥1 Botnet flow** | **179 / 26,382 = 0.68%** |
| **positive edges that are 100% benign** | **26,203 / 26,382 = 99.32%** |
| Botnet flows in any negative edge | **0** |
| Botnet destination | exactly **1** IP (`205.174.165.73`), exactly **1** port (**8080**), TCP only |

The 5 infected hosts are 99.43% ordinary workstations by volume. They are
labelled positive for all of their traffic, including the ~129,000 benign flows,
because 736 of their flows were infected. E43's target (`y = 1 if s_ in bad_src`)
therefore asks *"is this edge from one of these 5 specific IP addresses?"* — a
host-identity question with 26,382 positives.

### The flow-oracle, on E43's own edge records and E43's own ranking code

`s7_apples_to_apples.py` calls `E43.run_family("Botnet", ...)` unchanged, runs
`E43.evaluate()` unchanged (reproduces `repfuse` 0.7233 on seed 0 vs E43's
published 0.7092 4-seed mean), then scores the **same edge records** with other
vectors under the **same `r01`**:

| scorer on E43's Botnet edge records | edge AUC (E43 `r01`) | tie-safe rank |
|---|---|---|
| `repfuse` — **shipped, published 0.7092** | **0.7233** | 0.7237 |
| `m5b` | 0.4675 | 0.4677 |
| `m5a` | 0.5800 | — |
| host total flow count (label-free) | 0.5079 | 0.5030 |
| host windows present (label-free) | 0.5059 | — |
| host botnet-flow fraction (**oracle**) | 0.5217 | 0.4885 |
| **PERFECT flow detector, per-edge mean pool** | **0.6065** | **0.5032** |
| **PERFECT flow detector, per-edge max pool** | **0.6065** | **0.5032** |

A perfect detector that is told the label of every single flow and pools it to
the edge scores **≈0.50 tie-safe**. The shipped arm scores 0.7233. There is no
representation that can raise the flow-evidence ceiling on this target, because
the ceiling is already below the number being reported.

For completeness, on the **honest** sub-target (the 179 edges that actually
contain a botnet flow, vs all 26,700 negatives), `repfuse` gets **0.7600**,
the perfect flow detector 0.6186, host flow count 0.4512. So even the honest
sub-target is not won by flow evidence.

### Bug found in existing code (reported, not fixed)

`exp_e43_fusion_rules.r01` is `np.argsort(np.argsort(x))`, which assigns a
distinct rank to every element **in position order** and does not average ties.
Any host-constant score (all of a host's edges share a value) therefore receives
ranks determined by row order rather than by its value. Measured deltas on
Botnet: host botnet-fraction oracle **0.5217 → 0.4885** (−0.0332), host flow
count 0.5079 → 0.5030, `m5b` +0.0002, `repfuse` +0.0004. It does not move
`repfuse` (continuous scores, few ties) so the shipped number is unaffected, but
it inflates any tied scorer by up to ~0.03–0.10 and would matter for any
proposed discrete feature. **Left unmodified per instructions.**

---

## 2. Candidate battery — 60 features, both framings

`graph_builder`'s 19 `v2` node features plus everything the brief named
(rate/burstiness, packet-size distribution, protocol mix, dst-port entropy,
lifetime structure, distinct-destination churn) plus 4 new destination-
concentration features. Each measured at **HOST** (27 hosts, 5 positives) and at
**EDGE** (E43's metric). Full tables in `_host_battery.csv`, `_edge_battery.csv`.

| candidate | host AUC | edge AUC | verdict |
|---|---|---|---|
| `n_dst` / `log_n_dst` / `n_ext_dst` | **0.9727** | **0.8280** | best of both, but leak (see below) |
| `srcport_ent` (NEW) | 0.9636 | 0.7822 | volume-correlated |
| `proto_ent` | 0.9545 | 0.7633 | volume-correlated |
| `burst_max`, `burst_p99` (NEW) | 0.9182 | 0.7607 / 0.7556 | **ρ=0.93 vs volume** |
| `mean_Total Length of Bwd Packet` | 0.9091 | 0.6542 | |
| `med_Flow Bytes/s` | 0.9091 | 0.7132 | |
| `iqr_Flow Packets/s` | 0.9091 | 0.7895 | |
| `mean_ACK Flag Count` | 0.9000 | 0.6255 | |
| `flows_per_dstport` | 0.8909 | 0.6632 | **ρ=0.95 vs volume** |
| `log_med_bytes`, `med_Total Length of Fwd Packet` | 0.8909 | 0.7298 | |
| `log_flows` / `flows` / `ext_flows` / `flows_per_win` | 0.8727 | 0.7518 | **ρ=1.00 vs volume** |
| `log_bytes` | 0.9636 | — | |
| `top1_port_global_share` (NEW) | 0.8636 | 0.5635 | |
| `top1_dstport_frac` (NEW) | 0.7818 | 0.5660 | |
| `top1_dst_frac` (NEW) | 0.7545 | 0.5448 | |
| `dur_med_over_mean` (NEW) | 0.8091 | 0.4983 | |
| `top1_ext_dstport_frac` (NEW) | 0.8000 | 0.5509 | |
| `mean_SYN Flag Count` | 0.8000 | 0.5804 | |
| `revisit` (NEW, dst:port reuse) | 0.7273 | 0.5306 | |
| `win_frac` | 0.7091 | 0.6470 | |
| `burst_cv` (NEW) | 0.7091 | 0.5341 | |
| `mean_RST Flag Count` | 0.7091 | 0.7478 | |
| `churn` (NEW, dst per flow) | 0.6909 | 0.5235 | |
| `flows_per_dst` | 0.6909 | 0.5235 | |
| `mean_Flow Bytes/s` | 0.6818 | **0.8550** (flipped) | |
| `dur_cv` (NEW) | 0.6333 | 0.5906 | |
| `mean_Flow Packets/s` | 0.6364 | **0.8615** (flipped) | |
| `bytes_ratio` | 0.6000 | 0.5598 | |
| `mean_Flow Duration` | 0.5455 | 0.6542 | |
| `ext_dst_frac` (NEW) | 0.5227 | 0.5197 | |
| `mean_Packet Length Std` | 0.5159 | 0.5159 | |
| `med_Flow Duration` | 0.6727 | 0.5156 | |
| `med_Packet Length Mean` | 0.7773 | 0.4482 | |
| `med_Packet Length Std` | 0.8000 | 0.4471 | |
| `port_ent` (dst-port entropy) | 0.6545 | **0.8038** (flipped) | |
| `down_up` | 0.5000 | 0.4992 | |
| `tcp_frac` (protocol mix) | 0.7727 | 0.6391 | |
| `syn_per_flow` (NEW) | 0.7545 | 0.6204 | |
| `iqr_*` (packet-size distribution) | 0.7545–0.8636 | 0.5550–0.7209 | all volume-linked |
| **PERFECT flow oracle** | 1.0000 | **0.5032 / 0.6065** | ceiling |

**No candidate exceeds 0.87 at edge level, and every one above 0.75 is either
volume-correlated or needs its sign flipped.**

### Leak audit — why the top features are not candidates

Spearman ρ against host flow-count rank, for features with host AUC > 0.8
(`_leak_audit.csv`): **18 of 22 have |ρ| > 0.7**, including `flows`/`log_flows`/
`ext_flows` at **ρ = 1.000**, `flows_per_dstport` 0.950, `burst_p99` 0.928,
`n_dst` 0.883. They work because the 5 infected hosts are the **3rd–8th largest
talkers on the day** and a benign host (`172.16.0.1`, 254,342 flows) sits
outside that range. That is the same artifact E76 diagnosed in its 0.9957.

Supervised ceiling, leave-one-positive-host-out (negatives fixed; only the 5
positives rotate — the only honest CV available with 5 positives), logistic
regression on all 41 features:

| | AUC |
|---|---|
| HOST, out-of-fold | 0.9909 |
| EDGE, out-of-fold, E43 `r01` | 0.8741 |
| EDGE, out-of-fold, tie-safe | **0.9013** |
| EDGE, in-sample (leaky, reported for contrast) | 0.8987 |

So 0.9 **is** reachable at edge level — but by out-of-fold logistic regression
on 41 host-aggregate features that are 82% volume proxies, on a target where a
perfect flow detector scores 0.5032. That is a host-identity classifier, not a
botnet detector, and it is exactly the overfitting DATA_REQUEST forbids: any
such number is selected on Botnet's only test data.

---

## 3. CTU-13 — same code, same metric, and the answer is 1.0

`data/CTU13/`, Argus `.binetflow.2format`. Labels are directional strings:
`flow=From-Botnet-V43/V45-...` is the attack class (botnet is source);
`flow=To-Background-...` is the victim's own background traffic. Measured:

| | capture 43 (2011-08-11) | capture 45 (2011-08-15) |
|---|---|---|
| flows / windows / span | 1,808,122 / 252 / 4.19 h | 1,121,076 / 255 / 4.47 h |
| `From-Botnet` flows | 20,941 | 2,580 |
| `To-Background` flows | 674,697 | 496,480 |
| distinct botnet labels | 89 | 14 |
| infected source hosts | **1** (`147.32.84.165`) | **1** (`147.32.84.165`) |
| **attack fraction inside that host** | **1.0000** | **1.0000** |
| edges / positive edges | 964,426 / 7,085 (0.7%) | 449,105 / 966 (0.2%) |
| **positive-edge purity** | **100.00%** | **100.00%** |
| positive edges with ≥1 botnet flow | 7,085 / 7,085 | 966 / 966 |
| **edge AUC, PERFECT flow detector** | **1.0000** | **1.0000** |
| edge AUC, host flow count (label-free) | 0.8899 | 0.6092 |
| first botnet flow | t=2264.4 s (win 37); 353,034 non-botnet flows strictly before it | t=1040.3 s (win 17); 996 before |
| infected-host rows in that clean prefix | **0** | **0** |

Flow-level separability on CTU-13 (no single trivial rule): top dst port
0.7052 / 0.7180, top dst IP 0.5672 / 0.7518. So the attack there is *not*
trivially separable — and the perfect-flow oracle still scores 1.0000 on the
edge metric, because the label is per-flow and clean.

Cross-capture: infected-host intersection = union = `{147.32.84.165}`. Both
captures share one host, so CTU-13 gives **two captures but one positive host** —
it does not by itself fix the sample-size problem for host-level statistics, but
it does give a per-flow-labelled botnet target with a clean pre-attack prefix.

**This is the control that identifies the block.** Identical metric, identical
ranking code, 100%-pure positive class → perfect detector = 1.0000. Friday's
0.68%-pure positive class → perfect detector = 0.5032. The 0.4 gap is entirely
label purity.

### Cross-reference: E79, which ran concurrently

[E79](../E79_ctu13_transfer/) trained the real graph arm on these same two
captures and reports within-capture edge AUC **0.8021** (Neris, 7,085 positive
edges) and **0.6387** (Rbot, 966), with cross-family transfer retaining 98%.
Those are *learned-arm* numbers and are consistent with mine: my label-free
host-flow-count baseline on the same captures gives 0.8899 and 0.6092, so the
learned arm is roughly at the trivial-feature level on both. E79's 0.6387 on
Rbot is below CICIDS2017's 0.709.

Two consequences for this report:

- The **1.0000 is an oracle ceiling**, not a prediction of what the shipped
  architecture reaches on CTU-13. E79's measured 0.64–0.80 is the realistic
  figure. The ceiling is what makes the *comparison* valid: on CTU-13 a perfect
  detector has 0.5 of headroom, on Friday it has none.
- E79 independently confirms **one positive host per CTU-13 capture**
  (`147.32.84.165`), so CTU-13 does not fix Friday's host-level sample size. My
  §4 statistical argument stands unchanged.

---

## 4. Is 0.9 distinguishable from 0.709? The statistical argument

27 hosts, 5 positives, all 5 from one capture, one C2 endpoint, one port
(`205.174.165.73:8080`), 109–220 botnet flows each. Resampling units compared
on the **same** quantity (a label-free host-flow-count scorer, edge AUC 0.7679
tie-safe / 0.7518 under E43's `r01`):

| unit | sd | 90% CI | note |
|---|---|---|---|
| U0b negatives-only iid, **edge** metric | **0.0018** | [0.7650, 0.7708] | the number DATA_REQUEST quotes as 0.008 — same story, it measures nothing |
| U2 window block bootstrap, edge metric | 0.0091 | [0.7526, 0.7825] | windows are not independent either |
| U3 **leave-one-infected-host-out**, edge | **0.0318** | folds [0.7754, 0.7270, 0.7390, 0.8078, 0.7658] | removes one positive at a time |
| U1 host-level bootstrap, **host** metric | **0.0677** | [0.7545, 0.9727] | |
| U0 negatives-only iid, host metric | 0.0651 | [0.7545, 0.9727] | identical to U1 — resampling negatives already moves it |
| **U1b host block bootstrap, edge metric** | **0.1108** | **[0.5568, 0.9036]** | widest; resamples whole hosts incl. positives |

Two corrections to numbers currently in `DATA_REQUEST.md` / `E76`:

1. **`sd 0.008` for negatives-only is not a host-level quantity.** At edge level
   I measure **0.0018**; at host level negatives-only gives **0.0651**, i.e. the
   same as the full host bootstrap. The "ample negatives ⇒ ±0.008" premise holds
   only for the edge metric, where the 26,382 positives are not 5 independent
   draws but 5 hosts × ~5,000 edges.
2. **Host-level bootstrap sd is 0.068, close to the 0.069 already recorded** —
   reproduced, not corrected. Host **block** bootstrap on the edge metric is
   wider still (0.111) because it removes positives entirely.

Consequence, stated precisely:

- **Within Friday, 0.709 and 0.900 are not separable.** U3 (leave one infected
  host out) moves the edge AUC by sd **0.032** per host; the host-block
  bootstrap is **0.111** wide with a 90% CI of **[0.557, 0.904]** that already
  contains 0.9. A 0.9 edge-level AUC measured on Friday would be inside the
  noise band of the existing 0.709.
- **The stronger statement: 0.9 is not merely unverifiable, it is not a botnet
  result at all.** The flow-oracle ceiling is 0.5032 tie-safe. 0.709 already
  exceeds a perfect detector's score by 22 points. Any edge-level AUC ≥ 0.9 on
  Friday is a host-identity classifier by construction, and host identity is
  decided by volume, fan-out and persistence — 18 of the top 22 features have
  |ρ| > 0.7 against host flow count.
- **P(host-level AUC ≥ 0.9) ≈ 0.404** under both U0 and U1 bootstraps of the
  observed scorer. Roughly a coin flip whether a fixed scorer measures above 0.9
  on a resample of the same capture. That is the operative reason "it could be
  produced on Friday but not shown to be real" (`DATA_REQUEST`) — and the reason
  is not only width: the target itself is mislabelled.

### "Hard attack" or "unrepresentable attack"?

**Neither. It is a mis-specified target.** The evidence is three-way and
mutually consistent:

1. On Friday, a perfect flow detector scores **0.5032** (tie-safe) on the shipped
   edge metric, while the shipped arm scores **0.7233**. A representation
   cannot beat an oracle that is already below it.
2. On CTU-13, the identical metric on identical code gives the perfect detector
   **1.0000**, because the positive class is 100% attack instead of 0.68%.
   The representation is not the limit; the label-to-metric alignment is.
3. All 60 candidate features top out at 0.87 edge / 0.99 host, and the host-level
   results are volume proxies (ρ = 0.88–1.00), so there is no signal that a
   better encoder would unlock.

Note this **contradicts DATA_REQUEST.md's stated diagnosis.** That document
concludes "the graph representation does not encode Botnet … more feature
engineering on CICIDS2017 will not fix it". The measured reason is different and
stronger: the 19 features *do* separate the 5 hosts (host AUC up to 0.9727), and
`m5b` sitting at 0.442 is consistent with the arm being an unsupervised
reconstruction score that has no reason to encode "is this IP one of five".
The binding constraint is that 99.32% of the edge-level positives are benign
traffic, so flow-level botnet evidence contributes ~0 to the score and only
host-identity proxies move it. The DATA_REQUEST conclusion (a second capture is
required) is right; its stated *mechanism* is wrong and should be corrected,
because it points future work at the encoder instead of at the labels.

---

## 5. Recommendation

1. **Stop trying to reach 0.9 on the Friday Botnet number.** It is not
   attainable as botnet detection: the flow-oracle ceiling on that target is
   0.5032. Report 0.709 ± 0.025 (4 seeds) with the ceiling and the leak audit
   attached, and state that the number exceeds a perfect detector's score.

2. **Fix the target definition first — this is the only representation change
   worth making on CICIDS2017.** Score Botnet at **flow level** (y = the 736
   Botnet-labelled flows), where the attack is trivially detectable
   (`dst port == 8080` → flow AUC **0.9998**, `dst == 205.174.165.73` → 1.0000)
   and the honest question is answerable. This will produce a number near 1.0,
   and it must be reported as a *different metric*, not as an improvement to
   0.709 — the archive has refused metric-mixing since E53. Then re-baseline the
   other four families the same way so the comparison is consistent.

3. **Fix the tie bug in `exp_e43_fusion_rules.r01`** before any new feature is
   proposed. Double-argsort breaks ties by position; measured −0.0332 on a tied
   oracle and up to ~0.1 on coarse features. `repfuse` is unaffected (+0.0004),
   so this changes no published number, but it invalidates any evaluation of a
   discrete/categorical feature.

4. **Move Botnet evaluation to CTU-13 as the primary, Friday as secondary.**
   CTU-13 has what Friday structurally lacks: per-flow labels, a 100%-pure
   positive class, and a verified clean pre-attack prefix (353,034 non-botnet
   flows strictly before the first botnet flow, 0 infected-host rows in it). It
   already yields 0.8899 (capture 43) and 0.6092 (capture 45) from raw flow
   count alone. Download the remaining 11 scenarios for a genuine ≥3-family,
   ≥2-capture split as DATA_REQUEST specifies — note that the two files present
   share **one** positive host, so they do not yet fix the host-level sample size.

5. **Do not tune on Friday's Botnet.** There is no held-out split, and §2's
   out-of-fold 0.9013 shows what tuning there produces: a volume-based
   host-identity classifier that would not detect botnet traffic.

### Limitations of this session

- Friday is one capture with 5 positive hosts; the host-block CI (0.111) is the
  widest unit I could construct, and it already contains 0.9. It cannot be
  narrowed without a second capture.
- The CTU-13 files present cover 2 of 13 scenarios and share one positive host,
  so the cross-capture transfer test in `s6` cannot yet run a real A→B split.
  [E79](../E79_ctu13_transfer/) has since done that transfer for the *learned*
  arm; its numbers are cross-referenced in §3 and do not change any conclusion
  here, because this report's claim is about the **oracle ceiling**, not about
  what the shipped architecture scores on CTU-13.
- CTU-13's `To-C&C` label class is empty in both files (0 flows); the C2
  direction is only present as `From-Botnet-*CC*` sub-labels.
- The supervised LOOCV in `s4` fixes negatives and rotates only the 5 positives,
  which is the strongest honest protocol available but is still a 5-fold estimate.
- `r01`'s tie behaviour was measured, not fixed; no existing file was modified.