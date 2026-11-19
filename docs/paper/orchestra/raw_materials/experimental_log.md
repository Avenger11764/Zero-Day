# experimental_log.md — verified numbers with source files
**Verification pass, 2026-11-18.** Records marked `RC-` are report cards in
`experiments/E41_lab_digests/report_cards.md` and cannot be traced to
machine-readable JSON. Records marked `E..XX` are machine-readable. The paper
quotes both, and labels them. Three claims that lived only in this log were
removed or corrected after an independent review: the 0.7005→0.9660 k-curve (no
single artifact records the sequence), the `±0.109`/`±0.0044` bands (v1 pipeline,
not the v2 headline), and the `26,000 flows` figure (correct counts: 26,382
positive edges spanning 129,768 flows, of which 736 are Botnet = 0.57%).


Every number is read from a JSON artifact or a dated report card. Sources are
named inline. Where two artifacts disagree, both are given and the disagreement
is stated, because that disagreement is itself a result about evaluation
stability.

Aggregation conventions, stated once so tables are unambiguous:

- **Per-family mean**: mean of that family's AUC over the seed set.
- **Cross-family mean**: mean of the seven per-family means; the `±` is the
  standard deviation *across families*, not across seeds (unless labelled
  `seed-std`).
- **seed-std**: standard deviation of the cross-family mean across seeds.

---

## E1. Main result: held-out family detection, node level, CICIDS2017

Protocol, from `detection/train_m5a_revived.py`, `detection/eval_mw_ablation_4seed.py`
and `detection/gnn_model.py:train`: train on Monday only (100% benign), 20% of
Monday held out for early stopping, evaluate each family against benign traffic
on full files, GPU, `torch.use_deterministic_algorithms(True)`, `epochs=60`,
4 seeds (0-3), identical host population across the 60 s and 300 s windows.

Source: `experiments/E36_mw_ablation/mw_ablation_4seed.json`, key `summary`.

| Configuration | Cross-family mean AUC | seed-std |
|---|---|---|
| `w60` (60 s window alone) | 0.9971 | 0.0015 |
| `w300` (300 s window alone) | 0.9978 | 0.0010 |
| `pure_rank_max` (60 s + 300 s) | 0.9979 | 0.0007 |
| `pure_rank_mean` (60 s + 300 s) | 0.9990 | 0.0003 |
| `pure_rmax_rev` (+ revived flow AE) | 0.9992 | 0.0003 |
| `three_way_rm` (shipped flow AE + 60 s + 300 s) | 0.9862 | 0.0018 |
| `rev_multi` (revived flow AE inside multi-window) | 0.9996 | 0.0000 |
| `three_way_rev_rm` | 0.9996 | 0.0001 |
| **`pure_noisyor_rev` (adopted)** | **0.9996** | **0.0001** |
| `m5a_multi` (shipped flow AE control) | 0.9499 | 0.0021 |

Five points to make in the text:

1. Fusion beats either window alone, but the margin (0.9996 vs 0.9990/0.9971)
   is inside a seed band for some seeds. The defensible claim is **variance**:
   the fusion's worst seed beats both single windows' worst seed.
2. The shipped flow model (M5a) *hurts* fusion (0.9499) while the revived
   version helps (0.9996). Different models, same label.
3. The 300 s window alone (0.9978) beats the 60 s window alone (0.9971) on mean
   but not on every seed; the two are a latency/detection trade, not a win.
4. **Superseded artifact.** An earlier six-configuration run of the same script
   is recorded in RC-26 (`experiments/E41_lab_digests/report_cards.md`) with
   `pure_rank_mean` 0.9987 ± 0.0008, `w60` 0.9962 ± 0.0023, `m5a_multi`
   0.9482 ± 0.0031. The ten-configuration JSON above is later (it adds the
   revived arms) and is the one used here. RC-26's headline corresponds to its
   own run and is not quoted as the primary number.
5. RC-26's record notes the fusion's benefit is variance, quoting worst-seed
   0.9978 against singles' worst seeds 0.9929 and 0.9930.

## E2. Per-family detail, `v2` (19-dimensional) node features

Source: `experiments/E38_feature_set_v2/feature_set_v2_results.json`, key
`pure_rank_mean_auc`, seeds 0-3. Node level.

| Family | Mean AUC | seed-std | Hosts | Attacker hosts | Worst rank over 4 seeds |
|---|---|---|---|---|---|
| PortScan | 0.9999 | 0.0002 | 4,404 | 1 | 3 |
| DDoS | 1.0000 | 0.0001 | 2,567 | 2 | 3 |
| Botnet | 0.9987 | 0.0004 | 5,350 | 8 | 44 |
| Infiltration | 0.9996 | 0.0002 | 6,060 | 1 | 5 |
| WebAttacks | 1.0000 | 0.0001 | 5,217 | 1 | 2 |
| Patator (FTP/SSH) | 1.0000 | 0.0000 | 8,494 | 1 | 2 |
| DoS / Heartbleed | 1.0000 | 0.0000 | 9,015 | 1 | 1 |
| **Cross-family mean** | **0.9997** | 0.0005 (across families) | | | |

Botnet is the only family with a material tail: 8 attacker hosts, worst at rank
44 of 5,350 (0.8th percentile); its per-seed worst ranks are 36, 44, 31, 17.
Every other family has all attackers inside the top five, and five of the seven
families have every attacker inside the top three.

**Cross-run discrepancy, and why it is reported.** `E36` and `E38` are two
independent executions of the same pipeline on the same data, both using the
`rank_mean`/`noisy-or` family of operators. `E38`'s `pure_rank_mean` scores
0.9997 cross-family (`±0.0005` across families); `E36`'s `pure_rank_mean` scores
0.9990 (`±0.0014`). The 7e-4 gap between two runs of the *same* configuration is
larger than either run's seed band. Consequence for the paper: seed bands
understate run-to-run uncertainty, so every table states which run it comes
from, and no claim is made on a difference smaller than 1e-3.

Table used in the paper: **Table III is `E38`** (it is the run that records
attacker ranks and host populations); **Table II is `E36`** (it is the run that
enumerates the ten fusion configurations). The headline figure 0.9996 ± 0.0001
is `E36`'s `pure_noisyor_rev`, the configuration the project adopted.

The `v2` feature set is 19 dimensions: the 8 base aggregates plus 11 shape
features (`bytes_ratio`, `flows_per_out_peer`, `flows_per_in_peer`,
`bytes_sent_per_flow`, `bytes_recv_per_flow`, `unique_src_ports`,
`dst_port_entropy`, `protocol_entropy`, `tcp_frac`, `udp_frac`,
`duration_std`). Exact indices and formulas are in
`detection/graph_builder.py:build_graph`.

`v1 -> v2` gain, from RC-30: cross-family 0.9987 (v1) to 0.9998 (v2), with the
whole gain concentrated in Botnet (+0.066). A latent-19 control with no
bottleneck scored 0.9996 / Botnet 0.9980 — the gain is feature *content*, not
added capacity.

## E3. Non-relational baselines on identical features

Source: `experiments/E33_baselines/baselines_4seed.json`, key `summary`; report
card RC-31. Same v2 host-window feature matrices, same benign-only protocol,
4 seeds, node level.

| Detector | Cross-family mean AUC |
|---|---|
| Isolation Forest | 0.9357 |
| PCA reconstruction | 0.9417 |
| MLP autoencoder (no graph) | 0.9517 |
| Host-graph autoencoder + multi-window fusion | 0.9997 |

Per-family, best baseline versus ours (RC-31): Botnet 0.9335 → 0.9987
(+0.065), PortScan 0.9520 → 0.9999 (+0.048), DDoS 0.9627 → 1.0000 (+0.037),
DoS 0.9438 → 1.0000 (+0.056), Infiltration 0.9557 → 0.9997 (+0.044), Patator
0.9859 → 1.0000 (+0.014), WebAttacks 0.9888 → 1.0000 (+0.011).

The relational layer adds ~4.7 points over the strongest non-relational model
on the same features, and the gaps concentrate on the families where topology
should matter (Botnet, PortScan, DDoS, DoS) and vanish where flows are already
diagnostic (WebAttacks, Patator). Honest corollary: the shape features alone
carry a plain model to ~0.95, so the claim is "aggregation plus relations", not
"features do not matter".

**Discrepancy to record.** RC-31's summary row prints "Ours … 0.9987 ± 0.0008"
while its per-family column matches the v2 table above. 0.9987 ± 0.0008 is the
*v1* figure from RC-30, carried into the wrong row. The per-family values are
correct; the mean is used from the JSON (0.9997).

## E4. P@100 is arithmetically capped

Source: `detection/diag_p100.py`; report card RC-27;
`experiments/E38_feature_set_v2/feature_set_v2_results.json` keys `p100`,
`n_bad`.

At unique-host level, P@100 equals `n_attackers/100` whenever every attacker is
inside the top 100, which is every observed family. Observed values 0.01 (one
attacker), 0.02 (two), 0.08 (eight).

| Family | n_bad | Attacker ranks | P@100 hosts | P@100 host-windows |
|---|---|---|---|---|
| PortScan | 1 | 1 | 0.010 | 0.110 |
| DDoS | 2 | 2, 4 | 0.020 | 0.430 |
| Botnet | 8 | 3-35 | 0.080 | 0.390 |
| WebAttacks | 1 | 1 | 0.010 | 0.330 |
| Patator | 1 | 1 | 0.010 | 0.040 |
| DoS | 1 | 3 | 0.010 | 0.300 |
| Infiltration | 1 | 5 | 0.010 | 0.090 |

Consequence, stated as a methodological result: at these base rates unique-host
P@100 cannot exceed `n_bad/100` by any model change. Reporting it as a
quality metric restates the attacker count. Report attacker rank and
recall@100 (=1.0 in every family) instead, and report P@100 at a unit where the
denominator is not structurally fixed.

## E5. Edge-level granularity and the label-semantics ceiling

Sources: `experiments/E92_final_k30/README.md`;
`experiments/E80_verify_purity/`; `experiments/E84_edge_baselines/`
(`exp_e84_baselines.json`); report card RC-28.

Edge score is defined in `detection/gnn_model.py:edge_scores` as the mean of
the two endpoint node scores, because the alert schema is per (src, dst) pair.

Botnet, edge level, 3 seeds at k=30:

| Operator | k=5 | k=30 | Paired Δ (k=5→30) |
|---|---|---|---|
| `repfuse` (older production rule) | 0.9203 | 0.9482 ± 0.0023 | +0.0279 (t=8.0) |
| **`mean_m5a_rep`** | 0.9292 | **0.9645 ± 0.0004** | +0.0353 (t=18.8) |
| `mean3` | 0.9182 | 0.9570 ± 0.0012 | — |
| `single_m5b` | 0.8767 | 0.9253 ± 0.0049 | — |

Paired `mean_m5a_rep` vs `repfuse` at k=30: +0.0163, t=12.4.

**UNVERIFIED, excluded from the paper.** The k curve for `mean_m5a_rep`:
0.7005 (k=0), 0.9295 (5), 0.9471 (12), 0.9595 (20), 0.9649 (30), 0.9667 (45),
0.9673 (60), 0.9660 (80). **No single repo artifact records this sequence;** the
endpoints live in different experiments (E89 = 0.7005; E39/E91 for the rest) and
cannot be assembled without mixing arms. Spread from k=30 to k=80, if real,
would be 0.0024 — but it is reported here for context only and does not appear
in the paper. `single_m5b` peaks at k=20 (0.9269) then declines.

**The ceiling that governs interpretation.** On the Botnet target, 99.43% of
positive edges carry no botnet traffic: the label marks a *host* as malicious,
and the five infected machines were infected for 736 of 129,768 flows inside
the 26,382 positive edges (0.57% pure). A
perfect per-flow botnet detector therefore scores at most 0.5169 AUC on that
edge target. The gain from k=0 to k=30 is graph *structure*, not better flow
evidence, and the paper must not claim the detector recognises botnet traffic.

Edge-level non-relational baselines, same populations
(`exp_e84_baselines.json`): CTU-13 Rbot — `n_flows` 0.9018, `n_dst` 0.8337,
`proto_entropy` 0.5732. CICIDS Friday broken-target control — `n_flows` 0.5561,
`n_dst` 0.6184, `proto_entropy` 0.6155.

RC-28's control: filtering small windows (K ∈ {0,2,3,5,10} nodes) leaves
host-window P@100 identical on every family, and the false positives occupying
the top 100 sit in windows of median 128-175 nodes. Top-of-queue noise is
attack-day background shift — a calibration problem — not degenerate windows.

## E6. External transfer, no tuning

### 6a. CSE-CIC-IDS2018, LOIC-HTTP day (2018-02-20)

Source: `experiments/E34_external_repl/external_ids2018_multiseed.json`.

| Seed | Hosts | Attackers | Attacker ranks | Best-rank percentile |
|---|---|---|---|---|
| 0 | 32,935 | 10 | 1-10 | 3.0e-5 |
| 1 | 32,935 | 10 | 1-10 | 3.0e-5 |
| 2 | 32,935 | 10 | 2-11 | 6.1e-5 |
| 3 | 32,935 | 10 | 23-34 | 7.0e-4 |

All ten attackers are inside the top 35 of 32,935 hosts in every seed.
Documented single-seed run (RC-29) reports ranks 13-24, recall@100 = 1.0, on a
training split of 165k pre-attack benign flows (01:00-01:14). The multiseed
band contains that value, so the two records are consistent.

Weakness recorded in RC-29 and reproduced here: at host-*window* level P@100 is
0.01 (P@500 = 0.508), with only 777 attacker windows among 898,852 and 15
training graphs. Window-level scoring on a 14-minute training day is the weak
part of the external result.

### 6b. CTU-13, three real botnet captures

Source: `experiments/E34_external_repl/external_ctu13_multiseed.json` (4 seeds);
documented single-seed run in RC-32.

**Two different quantities must not be conflated.**

1. *Infected host* — the actual bot. RC-32 (seed 0): rank 257 of 522,167
   (top 0.05%) for Neris, 179 of 314,177 (top 0.06%) for Virut, 55 of 434,730
   (top 0.013%) for Rbot, with genuine botnet infrastructure at rank 1-2 where
   identifiable.
2. *Labelled malicious set* — CTU-13 marks every destination the malware
   contacted as malicious, inflating the positive set to as many as 26,726
   hosts. Recall@100 over that set is meaningless.

Multiseed best-rank (i.e. the true infected host, which is the minimum rank in
the labelled set):

| Scenario | Population | Best rank per seed | Reading |
|---|---|---|---|
| Virut (s13) | ~185k nodes | 1, 1, 1, 1 | infected host ranked first in 4/4 |
| Rbot (s3) | ~425k nodes | 2, 18, 1, 1 | first in 2/4, top-2 in 3/4 |
| Neris (s1) | ~522k nodes | 72, 112, 18, 15 | top-0.02% in 4/4 |

Neris is the honest weak point: the median of its inflated malicious set sits
around rank 10^4, and the C&C relay sits at rank ~35-266 depending on seed.
The claim that survives is "the infected host is in the top 0.05% on all three
scenarios", not "the detector finds botnet traffic".

Training data is a dataset property, not a choice: s13 and s3 have only 4 and 2
benign training graphs because the bot started minutes into the capture. That
makes the result stronger, not weaker, but it must be disclosed.

### 6c. UNSW-NB15 cross-network adaptation

Source: `experiments/unsw_transfer.py`; report card RC-11.

| Arm | Host-level AUC |
|---|---|
| `zero_shot` (shipped weights + shipped scaler) | 0.5816 |
| `refit_scaler` (weights frozen, scaler refit on target benign) | 0.8362 |
| `finetune` (weights + 60 epochs) | 0.8798 |
| `target_only` (train from scratch on target) | 0.8946 |

The scaler alone recovers +0.255 AUC; finetuning adds +0.044; retraining from
scratch reaches 0.8946. Operational recipe: on a new network, refit
`NodeScaler` on one benign day and keep the weights — ~85% of the retrain
ceiling at zero training cost. Caveat: NF-UNSW-NB15-v2 has only 40 distinct
source IPs and all nine attack families share four source hosts, so the
per-family breakdown is degenerate and is not reported.

## E7. Host syscall pillar

### 7a. ADFA-LD

Source: `experiments/E23_host_ae_hmm/ablation_host.json`; longer-grid variant in
`experiments/E01_host_seqae/ablation_host_seqae.json`.

| Model | Mean AUC | seed-std | Mean F1 | seed-std |
|---|---|---|---|---|
| Sequence autoencoder (adopted) | 0.7768 | 0.0050 | 0.4646 | 0.0096 |
| HMM / first-order Markov control | 0.7217 | — | 0.3683 | — |

Δ AUC +0.055, Δ F1 +0.096. With a longer epoch grid (160-400) and
validation-selected epochs the same architecture reaches 0.8340 ± 0.0037
(`E01`), so 0.7768 is the conservative matched-budget figure.

Feature construction (`detection/host_features.py`): vocabulary pinned from
benign training traces only, then a count vector over the vocabulary plus UNK
mass, `log10(length)` and unique-rate — dimension `V + 3`. The autoencoder is
`N→64→32→16→8→16→32→64→N` with sigmoid output and MSE scoring
(`detection/host_ae.py:HostAutoencoder`). Training uses a `log1p + min-max`
`HostScaler` fitted on benign vectors only.

### 7b. LID-DS

Source: `experiments/E58_lidds_host/exp_e58_lidds_host.json`.

| Model | Mean AUC | seed-std |
|---|---|---|
| Sequence AE (adopted) | 0.7709 | 0.0114 |
| Count-only AE (same capacity) | 0.7226 | 0.0291 |

Δ 0.0483, z = 2.19 across two 4-seed arms. Split: 210 train benign traces, 60
validation, 758 test-benign and 120 test-attack traces; median trace length
3142 events; vocabulary 38.

## E8. Adversarial stress

The harness (`harness/graph_techniques.py`) synthesises attacks from **untouched
benign flows**, rewriting only `src_ip`, `dst_ip` and `timestamp`. Every flow's
feature vector is therefore a real benign vector, so any detection above the
flow-level baseline is attributable to structure. That control is the reason the
harness results are interpretable.

### 8a. Named evasion techniques (RC-14, canonical)

Run: `harness/run_graph_harness.py --limit 0`, full Monday (529,918 benign
flows, 487 graphs, 60 s windows), own trained graph model, 99th-percentile
benign threshold.

| Technique (knob) | Result | Cost to attacker |
|---|---|---|
| `slow_scan` (windows spanned) | detected 1-20; **evades at 50** | sweep stretched 50x → 4 hosts/min |
| `distributed_scan` (source machines) | detected 1-8; **evades at 16** | 16 machines |
| `cover_traffic` (cover flows) | **never evades** (0-2000 tried) | bandwidth buys nothing |
| `port_narrowing` (distinct ports) | **never evades** | port discipline buys nothing |

Control: the per-flow model stayed at its benign flag floor (0.5-1.0%) on 100%
of variants, confirming the attacks are flow-level invisible by construction.

Stability caveat, from the regeneration note in RC-25-DUPLICATE: re-running the
same harness gave `slow_scan` evading at 10 windows and `distributed_scan` at 8
machines. Directional verdicts identical, absolutes harness-run specific. The
paper quotes the canonical 50/16 and states that the threshold, not the
direction, is run-dependent.

### 8b. Spurious-edge and spurious-node injection

Source: `experiments/E30_edge_injection/exp_a1_edge_injection.json`.

| Injected edges | Edge AUC | Injected nodes | Node AUC |
|---|---|---|---|
| 0 | 0.8714 | 0 | 0.8714 |
| 1 | 0.8553 | 1 | 0.8523 |
| 2 | 0.8395 | 2 | 0.8253 |
| 5 | 0.8191 | 4 | 0.7948 |
| 10 | 0.8088 | 8 | 0.7317 |
| 20 | 0.7149 | — | — |

Monotone and gradual: 20 injected edges cost 0.157 edge AUC, 8 injected
neighbours cost 0.140 node AUC. There is no cliff at k=1, so the graph is not
brittle to casual poisoning, but the cost is real and linear-ish.

### 8c. Temporal dilation

Source: `experiments/E12_slowdrip/exp_e12_slowdrip.json`; `C_multi_dilate` arm
of `experiments/E13_tls_fix/exp_e13_tls_fix.json`.

| Dilation | Edge AUC, 60 s | Edge AUC, 300 s |
|---|---|---|
| x1 | 0.8714 | 0.9589 |
| x2 | 0.3578 | 0.4390 |
| x5 | 0.0637 | 0.0990 |
| x10 | 0.0651 | — |

The most important negative result in the paper. Spreading the same number of
edges over twice the time collapses detection (0.87 → 0.36); at 5x the score is
anti-correlated with the label (0.06). Widening the window delays but does not
prevent the collapse. Burst *position* is irrelevant — even, front-loaded and
back-loaded bursts all score exactly 0.8714 — so the failure is rate-driven,
not shape-driven. This is consistent with 8a: the same phenomenon measured by
two independent instruments.

### 8d. TLS/443 blind spot and its fix

Source: `experiments/E11_tls_split/exp_e11_tls_split.json`;
`experiments/E13_tls_fix/exp_e13_tls_fix.json`.

| Slice | AUC | Edges |
|---|---|---|
| PortScan, dst port 443 | 0.2139 | 11,438 |
| PortScan, rest | 0.6604 | 19,690 |
| DoS, dst port 443 | 0.2329 | 38,971 |
| DoS, rest | 0.7569 | 63,770 | (JSON key `e11_prior.DoS_rest` = 0.7569; 0.7571 appears only in this log)
| WebAttacks, dst port 443 | n/a (no 443 edges) | 0 |

Attack share of the 443 slice is 0.89% (PortScan) and 0% (DoS, WebAttacks,
i.e. zero labelled attack edges in the slice): the 443 subgraph is dense,
benign-dominated and topologically fragmented, so a host scored against the
whole population is ranked inside the benign mass. Slice AUCs (0.2139, 0.2329)
are calibration failures, not detection metrics.

Fixes measured in E13:

| Configuration | 443 slice | Rest | All |
|---|---|---|---|
| Port-conditioned scoring (`B_cond`) | 0.8935 | 0.8600 | — |
| Host-score fusion, 60 s + 300 s (`D`) | 1.0000* | 0.9907 | 0.9946 |

*Only 5 attack edges on 443; 95% CI [0.708, 1.0]. Quote 0.9946, not the slice.

Causality check: transductive fusion 1.0000 vs running-mean (deployable)
0.9997, so the gain does not require seeing the day's future.

### 8e. Hardening attempt: negative

Source: `experiments/E04_hardening/exp_e04_hardening.json`.

| Arm | Clean AUC (4 runs) | Slope per injected edge |
|---|---|---|
| `clean` | 0.8908, 0.8474, 0.7526, 0.7439 | 0.00744, 0.00653, 0.00231, 0.00655 |
| `hardened` | 0.7142, 0.8643, 0.8144, 0.8300 | 0.00255, 0.00742, 0.00670, 0.00633 |

Slope improves in 2 of 4 runs and clean AUC drops in 2 of 4. The hardening is
not a reliable defence; reported as a negative.

## E9. Components built, measured and refused

1. **`v3` features** — validation gate picked `v3` in 3 of 4 seeds but the mean
   delta over `v2` was -0.0105. Refused.
   Source: `experiments/E73_v3_validate_and_refuse/exp_e73.json`.
2. **Temporal (LSTM) arm** — at host level it added +0.0005; at edge level it
   *lost* 0.138 mean AUC (0.568 fused vs 0.706 graph), losing on 5 of 7
   families. Rejected; the structural half carries the model.
   Source: RC-20, `experiments/temporal_edge_probe.json`.
3. **Drift monitor as an attack detector** — Gaussian-kernel MMD² with median
   heuristic bandwidth on node reconstruction errors, and on frozen encoder
   embeddings, FAR-matched at the 99th percentile of benign-vs-benign, sliding
   blocks of 10 windows. Statistic AUC by family: PortScan 0.00, DDoS 0.25,
   Botnet 0.31, Infiltration 0.00, WebAttacks 0.19 (= near chance or inverted).
   Source: `experiments/E03_drift_mmd/exp_e3_drift_mmd.json`.
4. **Threshold repinning under score noise** — F1 0.4745 (σ=0) → 0.2549 frozen
   vs 0.2559 repinned at σ=0.05; 0.2549 vs 0.2521 at σ=0.1; 0.2549 vs 0.2538
   at σ=0.2. Repinning does not recover the operating point.
   Source: `experiments/E09_drift_repin/exp_e9_drift_repin.json`.
5. **Connection-level face-off on NF-UNSW-NB15-v2** — F1-macro 0.1731 / binary
   AUC 0.8761 against AutoGraphAD's published 0.8423 F1-macro. Same-unit loss,
   recorded as a loss. Similarity edges add nothing at connection level
   (Δ 0.0003), so the host-graph win does not transfer down to raw connections.
   Source: RC-19, `experiments/unsw_connection_eval.json`.

## E10. Explanation faithfulness (flip test)

Source: `experiments/E31_fliptest/exp_a2_fliptest.json`. Threshold 0.1324, 228
true positives. Perturb the top-`k` attributed features to the benign median
versus `k` random features.

| k | Top-k flip rate | Random-k flip rate | Ratio |
|---|---|---|---|
| 1 | 0.0658 | 0.0053 | 12.4x |
| 3 | 0.0789 | 0.0219 | 3.6x |
| 5 | 0.3509 | 0.0333 | 10.5x |
| 10 | 0.3246 | 0.0132 | 24.6x |

Top attributed dimensions: `extra_151`, `semtimedop`, `nr_265`, `setxattr`,
`shmdt`, `io_cancel`, `lsetxattr`, `getcpu`, `setuid`,
`sched_get_priority_max`. Attribution is causally load-bearing, but note the
non-monotonicity between k=3 (0.079) and k=5 (0.351): the effect is not a smooth
function of k, and only the order-of-magnitude claim is made.

## E11. Shipped drift monitor (M6)

Source: `detection/drift_monitor.py`; `CHANGELOG.md` Week 7 M6 wiring repair.

`DetectorDriftMonitors` holds three `DriftMonitor` instances (relational,
per-flow, fused). Each keeps a deque of the last 1000 scores, and flags when
`|mean(window) - baseline_mean|` exceeds 0.05, with `begin_calibration()` /
`end_calibration()` setting each baseline from the same stream it will later
watch (the earlier bug was a baseline taken from the wrong stream, so the fused
monitor was dead).

What it is: a mean-shift monitor on the score distribution. What it is not: an
attack detector (E9.3). It is shipped as an observability signal that triggers
retraining review, and the paper states that role explicitly rather than
claiming detection.

## E12. Evaluation stability

Three separate measurements, which do not agree, and the disagreement matters:

| Measurement | Configuration | Band |
|---|---|---|
| RC-10, 5 independent retrains (v1 pipeline, LogScaler, 300 s, ensemble path) | production config, 300 s | mean AUC ± 0.109 |
| RC-21, 4 seeds | 60 s, fused_rank_max | ± 0.0044 |
| E83, 3 seeds, edge-level window sweep | 30-300 s | noise floor 0.0165 |

Reading: the retrain band is configuration-dependent and shrinks with the number
of graphs per day and with the granularity. A single global "noise floor" is
therefore not defensible. The paper states the band for each claim's own
configuration, and adopts the consistency-based rule used in practice (the
operator that most consistently avoids family/seed regressions is adopted; a
strict best-or-tied gate vacuous under these bands).

RC-10 also records two facts that survive its wide band: DoS is the strongest
family, and agreement-gate P@100 for Patator is 0.000 ± 0.000 across all five
retrains (a stable weak spot, not a seed artefact).

## E13. Determinism and device

Source: `detection/gnn_model.py:set_seed`; RC-26 device note.

`cudnn.deterministic` alone does not pin SAGEConv's CUDA scatter: the same seed
gave 0.75-0.90 across processes. `torch.use_deterministic_algorithms(True)`
closes it (bit-identical 0.8073 twice), at roughly 10x training cost.
`CUBLAS_WORKSPACE_CONFIG=:4096:8` and `PYTHONHASHSEED` must be set before the
interpreter starts.

Device sensitivity is large and is a reproducibility hazard, not a model
property: the same seed gave WebAttacks 0.5048 on CPU versus 0.9948 on GPU
before the determinism flags were in place. Every number in this paper was
produced on GPU with the flags set, and the paper states that.

Graph construction and scalers are seed-independent and cached
(`experiments/E65_graph_cache/`), so a 4-seed sweep costs four trainings, not
four pipelines.

## E14. Dataset label quirks that change the threat model

1. **CICIDS2017 release choice.** Only `GeneratedLabelledFlows` (85 columns,
   with Flow ID / Source IP / Destination IP / Timestamp) can form a host graph.
   `MachineLearningCSV`/`MachineLearningCVE` (79 columns) has no IP columns;
   `graph_builder.assert_graphable` raises rather than silently degrading.
   Any graph-NIDS result on the 79-column release is not a host-graph result.
2. **Patator direction inversion.** All 13,835 Patator rows have
   `src = 172.16.0.1` (the FTP/SSH *victim server*) and `dst = 192.168.10.50`,
   ports 21/22. The labelled "source" is the victim. Because the edge score is
   the mean of both endpoints, detection still lands on the correct host, but a
   per-flow or src-only evaluation would silently measure the wrong machine.
   Source: RC-18.
3. **CTU-13 label inflation** (E6b) and **NF-UNSW-NB15-v2 IP degeneracy** (E6c,
   four source hosts for nine families) are dataset properties that make
   recall@100 and per-family tables meaningless on those releases.
4. **Botnet flow-evidence ceiling** (E5): host labels propagate to all incident
   edges.
