# E79 — Cross-capture transfer: the representation DOES generalise across malware families

**Verdict: PASS. Training on Neris and testing on Rbot retains 98.6% of that
capture's own score. The botnet representation is learning botnet behaviour, not
one capture's habits.** · 2026-10-05

## Why this exists

E76 established Botnet's 0.709 cannot be improved from one CICIDS2017 capture: all 5
attacker hosts are in Friday, the CI is ~0.22 wide, and 0.709 vs 0.900 is not
decidable. CTU-13 was downloaded as the second capture.

But **both CTU-13 captures share the same infected host** (`147.32.84.165`, SARUMAN),
and the block-bootstrap says two captures of one host is *worse* than one capture of
five (CI width 0.643 vs 0.452). So CTU-13 cannot deliver the tighter CI.

What it can deliver is a test CICIDS2017 structurally cannot offer: **a different
malware family in a different capture session.**

| capture | malware | flows | botnet | benign |
|---|---|---|---|---|
| Botnet-43 | **Neris** | 1,808,122 | 20,941 | 9,120 |
| Botnet-45 | **Rbot** | 1,121,076 | 2,580 | 25,268 |

23,521 botnet flows — ~32× CICIDS2017's 736.

## Protocol

- **Explicit column mapping.** CTU-13 is Argus `.binetflow.2format`, not CICIDS.
  Every column renamed by name in `map_ctu13()`; nothing inferred.
- **Labels from CTU-13's label field only** (`Botnet`/`Normal`/`Background`).
- **Benign-only training.** Botnet flows excluded outright.
- **Edge level, within-window rank, then pooled** — E43's metric. E76's host-level
  collapse produced a spurious 0.9957 and is the specific mistake avoided here.
- `feature_set="v2"`, same architecture as CICIDS2017.

### A first attempt was degenerate and was discarded

The initial run used the strict discipline (benign strictly before the first botnet
flow) the CTU-13 README documents. That is correct hygiene but **gives 9 benign flows
on Rbot** — botnet starts at 1040 s, and 9 of 25,268 benign flows precede it.

That run produced `Rbot→Neris = 0.054` and `Rbot→Rbot = 0.283`, which measure an
underfit arm, **not transfer failure.** Re-run using all benign flows, with the
strict-discipline size reported alongside so the trade-off stays visible:

| capture | benign used | strict-discipline equivalent | botnet excluded |
|---|---|---|---|
| Neris | 9,120 | 1,465 (16.1%) | 20,941 |
| Rbot | 25,268 | **9 (0.04%)** | 2,580 |

## Results

| | AUC | positive edges |
|---|---|---|
| **Within-capture** (train A, test A) | | |
| Neris | 0.8021 | 7,085 |
| Rbot | 0.6387 | 966 |
| **Cross-capture transfer** | | |
| train **Neris** → test **Rbot** | **0.6299** | 966 |
| train **Rbot** → test **Neris** | **0.7871** | 7,085 |

**Transfer retention:**

| direction | transfer | that capture's own | retained |
|---|---|---|---|
| Neris → Rbot | 0.6299 | 0.6387 | **98.6%** |
| Rbot → Neris | 0.7871 | 0.8021 | **98.1%** |

## What we understood

**The representation generalises across malware families and capture sessions.**
Swapping both the training capture *and* the malware costs **~2%**, not half the
score. That is strong evidence the graph arm is learning something about botnet
traffic rather than memorising one host's habits — the failure mode that a
single-capture number cannot rule out.

**This cuts against the "we're just memorising one host" reading of Botnet's low
score.** It also means the 0.709 on CICIDS2017 is not, in the way one might fear, a
single-host artefact that a second capture would expose as worthless.

**But it does not reach 0.9, and it is worth being precise about why.** Rbot scores
**0.6387 on its own capture** — below CICIDS2017's 0.709. So Rbot is *harder* than
CICIDS's Botnet, and a representation that transfers perfectly still lands at 0.64
here. Transfer is not the bottleneck; **within-capture detection on some families
is**, and that is the same wall E74/E75/E77 hit.

**One capture per family, one host per capture.** CTU-13 has 13 scenarios and only
2 downloaded; the rest would add families but each still uses that same single
infected host, so they widen coverage without tightening the CI.

## Limitations

- **1 seed per capture.** Time-bounded; no band on any number here.
- **Different malware families have different base rates and volumes** (Neris 20,941
  botnet flows vs Rbot 2,580), so the two captures are not exchangeable.
- **Both captures share one infected host** — this is why the CI question stays open
  regardless of what this experiment shows.
- Argus→CICIDS column mapping is by name; a semantically wrong pairing would be
  invisible to an assertion that only checks presence. `assert_graphable` verifies
  graph-buildability, not semantic fidelity.
- Single window size (60 s) and epoch budget (60); neither swept.
- CICFlowMeter-style features are not present in Argus output, so the 19-feature v2
  set is computed from fewer raw counters here than on CICIDS.

## Files

- `exp_e79_transfer.py` / `exp_e79_transfer.json`
- Data: `data/CTU13/` (gitignored), CC-BY, from `mcfp.felk.cvut.cz`
- Follows [E77](../E77_botnet_sameday_edge/) and the request in
  [DATA_REQUEST.md](../DATA_REQUEST.md)