# idea_dense.md — Zero-Day / Pillar 1 + host pillar

## One sentence

An unsupervised, drift-aware, explainable detector that learns normal *host
behaviour* on network and host telemetry and flags attacks it has never seen,
evaluated with a held-out-attack-family protocol that separates model quality
(node level) from alert-queue quality (edge level).

## Problem

Signature matching cannot detect an attack family that has never been labelled.
Unsupervised anomaly detection is the standard answer, but the standard
evaluation is not: most published results train on a mixture that contains
attack traffic, or evaluate on a random split of the same attacks, so the
detector is never asked to generalise to an unseen family. CICIDS2017 makes
this failure easy — a random split leaks the attack into the training window.

## Core claim of this paper

On a strictly benign-only training regime, an unsupervised host-graph
autoencoder separates all seven CICIDS2017 attack families from benign traffic
at node level (mean AUC 0.9997 +- 0.0005 over 4 seeds), but the corresponding
*edge-level* alert queue is far weaker (0.71-0.96 depending on family and
configuration). We show that a large part of that node/edge gap is a property
of the *label semantics* rather than of the model: a host label makes every
edge incident to that host positive, and on the Botnet family 99.43% of such
edges carry no botnet flow at all, capping any per-flow detector at AUC 0.5169
on that target. Reporting node-level AUC as if it were an operational result
is therefore the single most misleading practice in this literature.

## Method components

### 1. Host-communication graph

Per time window (60 s and 300 s), each CICIDS2017 `GeneratedLabelledFlows` CSV
is read with `detection/graph_builder.py`. Nodes are internal hosts (source
and destination addresses); edges are aggregated bidirectional flows between a
host pair.

The base node representation (`v1`) has eight per-host aggregates over the
window: `out_degree`, `in_degree`, `out_flows`, `in_flows`, `bytes_sent`,
`bytes_recv`, `unique_dst_ports`, `mean_duration`. The `v2` representation
appends eleven shape features because raw counts alone cannot separate a busy
fileserver from a scanner — both have many peers, many flows and many ports:

- `bytes_ratio` (sent / (sent + recv)) — exfiltration vs download asymmetry;
- `flows_per_out_peer`, `flows_per_in_peer`;
- `bytes_sent_per_flow`, `bytes_recv_per_flow`;
- `unique_src_ports`;
- `dst_port_entropy`, `protocol_entropy`;
- `tcp_frac`, `udp_frac`;
- `duration_std`.

`v2` is therefore 19-dimensional, all of it derived from the window's own
flows with no label information.

The separate flow model ("M5a", revived) is not a graph model: it is an MLP
autoencoder `87 -> 256 -> 128 -> 32 -> 128 -> 256 -> 87` over 76 pinned
CICIDS2017 flow columns plus 11 window-context dimensions, with a sigmoid
output. It enters only as an additional arm in the multi-window fusion and is
calibrated within the window so that it cannot overwrite the other arms.

### 2. Graph autoencoder

`detection/gnn_model.py` defines the detector:

- encoder: two `SAGEConv` layers, `in_dim -> 32 -> 8` latent, ReLU;
- decoder: MLP `8 -> 32 -> in_dim`;
- score: per-node mean squared reconstruction error.

Two-layer GraphSAGE rather than GCN because host degree is extremely uneven
(median degree in the low tens, maxima above 10^3) and GCN's symmetric
normalisation over-smooths high-degree hubs.

Training uses Monday only (100% benign in CICIDS2017), 20% of Monday held out
for early stopping, and a `LogScaler`/`NodeScaler` fitted on training nodes
only. `log1p` is applied to heavy-tailed byte/packet/duration features before
min-max scaling; without it the latent space collapses onto a handful of
high-volume hosts.

### 3. Multi-window fusion

Two graphs are built per day (60 s, 300 s). Each host gets two scores. Fusion
operators over within-window percentile ranks:

- `rank_mean`, `rank_max` — arithmetic combination of the two window ranks;
- `noisy_or` — `1 - prod(1 - p_i)`, the non-regression rule;
- `rev_*` — the same operators applied after adding the revived 87-dim flow
  autoencoder (M5a) as a third arm, re-calibrated so it is not saturated.

`noisy_or` over *within-window ranks* is batch-only: it needs a window
population to rank against, so it cannot score a single alert in isolation.
This is stated as a deployment constraint, not hidden.

An earlier single-seed variant of the same fusion was reported at 0.9925; it is
superseded by the 4-seed band and is not used as a headline number.

### 4. k-nearest-neighbour cosine edge augmentation

On the Botnet family the flow graph is too sparse for message passing to help:
the five infected hosts talk to a botnet controller but rarely to each other.
Adding `k` cosine-similarity edges among host embeddings (computed from the
same node features, no labels) makes the arm useful. `k = 30` is the code
default (`detection/graph_builder.py:build_graph`) and is chosen from a plateau
(`k` from 30 to 80 spans 0.0024 AUC, below the measured noise floor); it is
*not* a tuned optimum and no claim is made that it beats `k = 45` or `k = 60`.

The effect is family-dependent and mechanistically coherent. At `k = 5` the
pooled edge-level gain is +0.020 (0.8284 → 0.8481), reproduced in 3 of 3
independent repeats; the gain is concentrated on sparse families (Botnet
+0.057, WebAttacks +0.037, Patator +0.032) and is slightly negative on families
that already have dense real neighbourhoods (DDoS -0.008, DoS -0.010). A
matched-edge-count control with random edges shows cosine only wins above
~1600 edges, by ~0.02 — so at low density the bulk of the gain is the arm
becoming usable at all, not superior similarity.

### 5. Port-conditioned scoring

Scoring every host in one population hides a systematic blind spot: hosts whose
attack traffic is concentrated on TCP/443 are ranked inside the benign mass,
because the TLS/443 subgraph is dense and topologically fragmented. Conditioning
the score on destination-port group (443 vs rest) restores the 443 slice from
AUC 0.2139 to 0.8935 while holding the rest at 0.86. Fusing the host score
across 60 s and 300 s windows lifts the whole-family figure to 0.9946.

### 6. Host syscall pillar

`detection/host_ae.py` reuses the autoencoder on syscall *sequences* rather than
graphs. Each process trace is turned into a fixed-length vector by
`detection/host_features.py`: a vocabulary is pinned from *benign training
traces only*, and the vector is the vocabulary histogram plus unknown-syscall
mass, `log10(trace length)` and unique-rate — dimension `V + 3` (ADFA-LD is run
at 128 dimensions; LID-DS has a 38-symbol vocabulary). The model is
`N -> 64 -> 32 -> 16 -> 8 -> 16 -> 32 -> 64 -> N` with a sigmoid output, scored
by MSE, and its input is scaled by a `log1p + min-max` scaler fitted on benign
vectors only. Evaluated on ADFA-LD (4 seeds) and LID-DS (4 seeds) with the same
benign-only protocol. Controls: a first-order Markov / HMM sequence model, and a
count-only autoencoder of the same capacity.

### 7. Drift monitoring

`detection/drift_monitor.py` is shipped as a mean-shift monitor, not a detector.
`DetectorDriftMonitors` holds three instances — relational, per-flow and fused —
each keeping the last 1000 scores and flagging when the window mean departs from
the baseline mean by more than 0.05. Baselines are captured from the same stream
they will later watch, which is the fix for the earlier dead-monitor bug.

A stronger statistic was also built and measured: Gaussian-kernel MMD² with a
median-heuristic bandwidth, applied both to node reconstruction errors and to
frozen encoder embeddings, FAR-matched at the 99th percentile of
benign-versus-benign and evaluated on sliding blocks of ten windows. It does not
work as an attack detector, and the paper reports that rather than the shipped
surface. The shipped monitor is described for what it is: an observability
signal that prompts retraining review.

### 8. Explanation

`detection/shap_explainer.py` attributes each alert to per-flow features with
SHAP. Faithfulness is measured with a flip test: for each true positive, the
top-`k` attributed features are perturbed to their benign median and the
fraction of alerts that fall below threshold is compared against perturbing `k`
random features.

## Evaluation protocol (the part that is the contribution)

1. **Benign-only training.** Only Monday. No attack row ever enters training,
   early stopping, or scaler fitting.
2. **Held-out family.** Each of the seven families is evaluated as a separate
   binary problem against benign traffic, full files, no sampling.
3. **Two granularities.** Node level (does the model rank hosts correctly) and
   edge level (does the alert queue rank alerting pairs correctly). Never
   report one as the other.
4. **Seeds.** At least 4 seeds for any headline claim; mean +- std. Differences
   below the measured noise floor (~0.016 AUC on the edge-level k-sweep, ~0.06
   on early single-seed sweeps) are not claimed.
5. **No-regression rule.** A configuration is only adopted if it is best or
   tied on every family across every seed. Anything with a family regression is
   disqualified regardless of its mean.
6. **Paired tests.** Improvements are reported with a paired t-statistic over
   seeds, not a difference of means.
7. **External transfer.** The same trained configuration is applied without
   tuning to CSE-CIC-IDS2018 (LOIC-HTTP) and CTU-13 (Neris, Virut, Rbot).
8. **Negative results are reported.** Three components were built, measured and
   refused: v3 features, the drift monitor as an attack detector, and
   threshold repinning.

## What is deliberately not claimed

- That the detector recognises *botnet traffic*. It recognises botnet-*hosts*
  through graph structure; the flow-evidence ceiling on that target is 0.5169.
- That 0.9997 transfers to a real network. CICIDS2017 is a testbed capture and
  the absolute numbers are inflated relative to CTU-13, where the same
  configuration on the Neris scenario places the median attacker around rank
  10^4 of 5 x 10^5 hosts.
- That `k = 30` is optimal. It is the cheap end of a plateau.
- That the drift monitor catches attack-induced drift. It does not (AUC 0.0 to
  0.31 across families).
