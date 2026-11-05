# E85 — per-feature ablation: the arm beats volume by a lot, but the best single feature by almost nothing

**Verdict: the graph arm is real but its margin is +0.011 over the best single feature, not the +0.09–0.15 E84 implied.** · 2026-10-05

## What this was for

E84 left one question open: the arm scores 0.709 on CICIDS while `n_flows` scores
0.5561, but is that margin *real signal* or a side effect of volume that the AE
happens to exploit? E85 answers it with **no training at all** — `build_graphs`
already returns the node features the edge-level metric ranks over, so all 19 v2
features can be scored directly under the identical ranking.

The tidy fact that framed it: **v2 feature index 2 is `out_flows`**, which *is* the
`n_flows` baseline. The AE's own input already contains the baseline it beats.

## A bug in this experiment's first version

The first pass scored **every** entry of `g.hosts` as a row and produced
`out_degree` = **0.9547** over **48,528** rows.

Both numbers were impossible. Friday has only **27 distinct `src_ip`**, and
`build_graphs(friday, 60)` returns 483 graphs. Verified directly on window 0:

```
graph hosts == src|dst ?   True     (18 = 7 src + 13 dst, 2 shared)
nodes with >=1 OUT edge: 7          <- equals the src count
```

**`g.hosts` is `src | dst`.** The first version was scoring *destination* nodes as if
they were sources. Fixed by keeping only nodes appearing in `edge_index[0]` — a
membership test that stays correct even if `build_graph`'s bookkeeping changes.

Row count then fell to **5,983** and the cross-check against E84's independent
implementation agreed exactly:

```
graph_builder out_flows = 0.5561   E84 groupby n_flows = 0.5561   AGREE
```

Two independent code paths now produce the same number, so the corrected table below
is trustworthy. (This is the same host-level/edge-level confusion class that produced
the spurious 0.9957 in E76 — it recurred in fresh code, which is why the row count
was checked against `src_ip` cardinality before any of it was written down.)

## Corrected per-feature results

CICIDS2017 Friday · 60 s windows · 5,983 (window, host) rows · 2,083 positive ·
within-window rank then pooled · no training.

| # | feature | AUC | sign-corrected |
|---|---|---|---|
| 0 | out_degree | 0.6184 | 0.6184 |
| 1 | in_degree | 0.3023 | **0.6977** |
| 2 | out_flows *(the volume baseline)* | 0.5561 | 0.5561 |
| 3 | in_flows | 0.3021 | **0.6979** |
| 4 | bytes_sent | 0.4962 | 0.5038 |
| 5 | bytes_recv | 0.4962 | 0.5038 |
| 6 | unique_dst_ports | 0.5647 | 0.5647 |
| 7 | mean_duration | 0.5456 | 0.5456 |
| 8 | bytes_ratio | 0.4962 | 0.5038 |
| 9 | flows_per_out_peer | 0.5414 | 0.5414 |
| 10 | flows_per_in_peer | 0.3021 | **0.6979** |
| 11 | bytes_sent_per_flow | 0.4962 | 0.5038 |
| 12 | bytes_recv_per_flow | 0.4962 | 0.5038 |
| 13 | unique_src_ports | 0.3021 | **0.6979** |
| 14 | dst_port_entropy | 0.5769 | 0.5769 |
| 15 | protocol_entropy | 0.6155 | 0.6155 |
| 16 | tcp_frac | **0.6545** | 0.6545 |
| 17 | udp_frac | 0.4069 | 0.5931 |
| 18 | duration_std | 0.5954 | 0.5954 |

Two patterns worth recording. **Four features are strongly inverted** (in_degree,
in_flows, flows_per_in_peer, unique_src_ports all ≈ 0.302) — the infected hosts
receive markedly *fewer* inbound flows than normal workstations, which is a real
behavioural signal and a better one than any forward-direction feature. And **five
byte features are degenerate**, all scoring exactly 0.4962, which is what you get
when the column is near-constant and the rank is essentially arbitrary; they carry
no information in either direction.

### Naive aggregation is worse than useless

| unsupervised aggregate (no training) | AUC |
|---|---|
| all 19, mean \|z\| | 0.3736 |
| 18 without `out_flows`, mean \|z\| | 0.3723 |
| all 19, mean within-window rank | 0.4788 |
| 18 without `out_flows`, mean within-window rank | 0.4699 |
| **trained graph arm (E43/E82)** | **0.7090** |

Every untrained aggregate lands **below chance** and all four degrade when
`out_flows` is dropped. So the arm's 0.709 is emphatically *not* explained by
feature averaging — the trained reconstruction objective is doing real work.

## The honest margin, corrected

E84 reported the arm beating "baselines by 0.09–0.15", comparing against
`n_flows` 0.5561, `n_dst` 0.6184 and `proto_entropy` 0.6155. That comparison was
incomplete, because it never checked the features in their favourable direction.

| comparison | arm 0.7090 minus |
|---|---|
| vs volume (`out_flows`) | **+0.153** |
| vs best forward feature (`tcp_frac`) | +0.055 |
| vs best **sign-corrected** feature (`in_flows`, 1−0.3021) | **+0.011** |

So the defensible claims are:

- **The arm beats volume decisively: +0.153.** The representation is not a volume
  detector, and E84's central point stands.
- **The arm beats the best single feature by only +0.011.** Whether that is signal at
  all depends on the noise floor, which E83 is measuring. Until then +0.011 is
  indistinguishable from zero.

**This narrows the claim E84 was building and I am recording the correction rather
than quietly superseding it.** "The arm beats trivial baselines" is true and worth
having. "The arm adds 0.09–0.15 over features" is not.

## Why CTU-13 and CICIDS disagree

On CTU-13 the arm scores 0.6264 against `n_flows` 0.9018. On CICIDS it scores 0.7090
against `out_flows` 0.5561. Both are edge level, same ranking, same feature set.

The difference is the target's volume structure. CTU-13's **single** infected host is
also its busiest, so volume ranks it top in every window it occupies (0.9018). Friday's
**five** infected hosts are merely the 3rd–8th largest talkers while benign
`172.16.0.1` carries 254,342 flows, so volume is near-useless there (0.5561) and the
arm has room to show something.

So neither dataset is a clean test: CTU-13 rewards volume, CICIDS needs a model. The
correct conclusion is **the arm helps when volume does not already solve the problem**,
which is a narrower and more defensible claim than either dataset supports alone.

## Limitations

- 1 seed, single window (60 s), no epoch sweep — the trained arm's 0.7090 is E43's
  published single-run value, and E85 adds no seeds of its own. **+0.011 vs the best
  sign-corrected feature is not resolvable until E83's noise floor lands.**
- Five byte features appear degenerate (0.4962 exactly); not investigated further.
- Friday only. E84's CTU-13 baselines came from a separate path and are not re-derived
  here, since `g.hosts` would need the same source-node fix.
- Feature directions were chosen by inspection after seeing the table. Reporting
  sign-corrected AUCs for all 19 is the price of not cherry-picking, and it is what
  exposes the +0.011.

## Files

- `exp_e85_ablation.py`, `exp_e85_ablation.json`
- Follows [E84](../E84_edge_baselines/) (the volume baselines), [E82](../E82_leak_audit/)
  (host-level retraction), [E80](../E80_verify_purity/) (target ceiling),
  and [E83](../E83_window_seed_sweep/) (noise floor)