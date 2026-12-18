# E114 — LID-DS 2021 rich host-telemetry gate

**Verdict:** **PASS (`gate_passed=true` on the pre-registered macro-AUROC gate) —
narrow and one-scenario-driven, ranking only; no production or frozen-schema
promotion.** On the four-scenario LID-DS 2021 rich-telemetry protocol, the
128-D `rich_128` arm scores **0.679546** macro AUROC versus **0.662213** for
the 50-D `unigram_50` baseline (gain **+0.017334**, strict gate PASS). The
gain is entirely a `CVE-2012-2122` effect: rich wins there by `+0.140081`
(`0.687144` vs `0.547063`) but loses on all three other scenarios
(`CVE-2014-0160` `-0.038532`, `Bruteforce_CWE-307` `-0.025613`,
`CVE-2020-23839` `-0.006602`). Rich also has lower macro PR-AUC (`0.481190`
vs `0.501217`), lower macro calibrated TPR at the benign-validation-99th
threshold (`7.22%` vs `8.14%`), higher test-normal FPR (`1.0113%` vs
`0.8317%`) and higher pre-attack FPR (`2.1176%` vs `1.1645%`). Absolute
performance is below the ADFA-LD clean-protocol arms. This PASS is same-data,
offline, window-level evidence for a modest rich-feature ranking signal, not
an operational detector; no production or frozen-schema promotion.

## What this tests

E104–E113 diagnosed the host pillar's bottleneck as data/features: ADFA-LD has
only syscall names, so the frozen 128-D vector's process/argument/return/thread/
timing fields are constants, and same-split epoch, fusion and threshold changes
plateaued. E114 leaves ADFA-LD and tests whether **real rich telemetry fields**
carry signal beyond syscall-name frequencies under the same benign-only subspace
detector family.

This is **not** the repository's first LID-DS experiment. E58/E60/E61/E62/E63
used `CVE-2014-0160` (and later `CVE-2012-2122`) through
`detection/lid_ds_extract.py` + `detection/lid_ds_loader.py`, treating every
`.sc` line (entry and exit) as a syscall-name token and labeling whole
`exploit:true` recordings as attack. E114 instead pairs entry/exit lines into
logical syscalls, segments attack recordings at the metadata attack timestamp,
uses the rich `.sc` fields, includes raw recording directories and adds two
archives not used before. Its numbers supersede none of E58–E63.

## Corpus

- **Source:** official public LID-DS 2021 Proton Drive share linked from the
  project README, `https://drive.proton.me/urls/BWKRGQK994#fCK9JKL93Sjm`,
  downloaded 2026-12-18 through installed Chrome (client-side decryption).
- **Selection rule fixed before scoring:** the four smallest official scenario
  archive zips by reported share size (15 zips listed):
  1. `CVE-2014-0160` (391.91 MB; Heartbleed) — prior repo LID-DS archive
  2. `CVE-2012-2122` (677.70 MB; MySQL auth bypass) — prior repo LID-DS archive
  3. `Bruteforce_CWE-307` (1.26 GB; web login brute force) — new to repo
  4. `CVE-2020-23839` (1.39 GB) — new to repo
  The next smallest archive is `CWE-89-SQL-injection` at 3.68 GB. Selection was
  by download feasibility, not attack type or results; all four archives were
  present and parsed, with no replacements.
- **Splits:** official `training/`, `validation/`, `test/normal/` and
  `test/normal_and_attack/` directories; both inner-zip recordings and raw
  recording directories are supported. Only `.json` metadata and `.sc` traces
  are read; `.pcap` and `.res` payloads are ignored. Data stays local/untracked
  under `data/host_telemetry/lid_ds/` (never committed); archive sizes and
  SHA-256 hashes are recorded in the raw JSON.
- **Example `.sc` line fields:**
  `timestamp_ns uid pid process_name thread_id syscall_name direction params`
  with `>` entry, `<` exit and `key=value` parameters. Example:
  `1640100561259556017 33 129947 apache2 129947 read > fd=10(<4t>...) size=8000`.

## Logical events, windows and labels

- Pair each exit `<` with the oldest unmatched entry `>` of the same
  `(thread_id, syscall_name)` (FIFO). The logical event takes the exit
  timestamp, duration `max(exit_ns - entry_ns, 0)`, entry params overridden by
  exit params, and return value parsed from exit params. Unmatched exits become
  events with zero duration and no entry params; entry-only events at recording
  end are dropped.
- Non-overlapping windows of **64 consecutive logical syscall events** per
  recording; trailing partial windows are dropped, so every vector has the same
  event count (no per-sample raw trace-length feature).
- Windows from `training/`, `validation/` and `test/normal/` are benign. For
  `test/normal_and_attack/`, the JSON metadata's `exploit[0].absolute`
  timestamp (Unix seconds -> ns) separates labels: pure benign iff the window's
  last event is strictly before the attack timestamp; pure attack iff its first
  event is at or after it; mixed windows are discarded. No attack labels enter
  vocabulary fitting, detector fitting, scaling, thresholding or selection.
- Primary evaluation: per scenario, pure attack windows (positive) versus all
  pooled benign validation windows (negative); macro AUROC is the unweighted
  mean over the four scenarios. Threshold is the 99th percentile of pooled
  benign validation scores (flag if `score >= threshold`).

## Fixed 128-D feature vector (experimental; clipped to [0,1])

Vocabularies are fit only on pooled benign training windows, ties broken
lexicographically. Group sizes: unigram 50, bigram 15, process name 12,
process/thread context 10, arguments/security 15, return/error 12, timing 14.

| Group | Dims | Features |
|---|---:|---|
| 1. Unigram syscall profile | 50 | Top 49 benign-train syscall names + OOV, counts/64. This prefix **is** the baseline vector. |
| 2. Bigram syscall profile | 15 | Top 14 benign-train adjacent syscall-name bigrams + OOV, counts/63. |
| 3. Process-name profile | 12 | Top 11 benign-train `comm` names + OOV, counts/64. |
| 4. Process/thread context | 10 | unique comms/16, comm entropy/log2(16), process switch rate, dominant-comm share, unique pids/32, unique tids/32, tid entropy/log2(32), thread switch rate, same-pid-thread-switch rate, root-uid fraction. |
| 5. Arguments/security | 15 | arg presence rate; unique param keys/24; mean and max value length/64 and /256; path-arg rate; sensitive-system-path rate (`/etc/shadow`, `/etc/passwd`, `/etc/sudoers`, `/.ssh`, `/root`); volatile-path rate (`/tmp`, `/var/tmp`, `/dev/shm`); procfs/sysfs path rate; distinct paths/64; exec, shell/tool comm, file-mutation, privilege-change, network and kernel-tamper syscall rates. |
| 6. Return/error | 12 | parseable return rate (exit `res=` else `fd=` leading integer); zero, positive and negative/error rates; error entropy `H(abs(return))/log2(16)`; unique abs(errno)/8; fractions with errno 1, 2, 13, 17, 111 and other negative returns. |
| 7. Timing | 14 | log1p exit-delta mean/std/median/min/max /16; mapped burstiness `((std-mean)/(std+mean)+1)/2`; log1p(window events/span seconds)/12; 8-bin log1p-delta histogram entropy; log1p(duration) mean/std/max /20; duration >1 ms and >100 ms rates; log1p(span_us)/20. |

## Detectors, gate and diagnostics

- **Baseline `unigram_50`:** `BenignSubspaceAnomalyDetector(n_components=8, metric="mse")`
  on the 50-D unigram prefix, fit on benign training windows only.
- **Rich `rich_128`:** same detector with `n_components=16, metric="mse"` on
  the full 128-D vector.
- **Primary gate:** PASS iff `rich_128` macro AUROC > `unigram_50` macro AUROC
  (strictly greater; no post-hoc feature rescue). Otherwise NEGATIVE.
- Three deterministic repeats refit/score primary arms; max absolute score and
  metric discrepancy is reported (NumPy SVD expected 0.0).
- Secondary only: per-scenario AUROCs, PR-AUC, calibrated TPR, validation /
  test-normal / pre-attack FPR at the validation-99th threshold, counts,
  runtime, and `rich_nonunigram_78_diagnostic` (columns 50–127, k=16, one
  repeat).

## Results

### Primary arms

All metrics are measured on the fixed output of
`exp_e114_host_lid_ds_rich_telemetry.py`. Thresholds are the 99th percentile
of pooled benign validation scores (`>=`); all primary repeats are
bit-identical (`repeat_max_abs_diff = 0.0`).

| Arm | Macro AUROC | Delta vs unigram | Macro PR-AUC | Macro TPR@val99 | Val benign FPR | Test-normal FPR | Pre-attack FPR | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unigram_50` (k=8) | 0.662213 | — | 0.501217 | 8.1429% | 1.0002% | 0.8317% | 1.1645% | 0.000798287 |
| **`rich_128` (k=16, PRIMARY)** | **0.679546** | **+0.017334** | **0.481190** | **7.2208%** | **1.0002%** | **1.0113%** | **2.1176%** | **0.000817047** |
| `rich_nonunigram_78` (k=16, diagnostic) | 0.669054 | +0.006841 | 0.482923 | 3.7747% | 1.0002% | 1.0856% | 2.1844% | 0.000706760 |

- **Gate:** `rich_128` macro AUROC `0.679546` > `unigram_50` `0.662213` by
  `+0.017334` -> **PASS (`gate_passed=true`)** under the pre-registered strict
  rule. All three primary repeats are bit-identical (`0.0` max absolute score
  or metric discrepancy).
- **Overall attack-window TPR at val99** (weighted by attack windows, so
  dominated by the 190,540 `CVE-2012-2122` windows): unigram `21.0328%`,
  rich `20.4415%`, non-unigram diagnostic `9.5064%`. The primary prototype
  therefore gains macro ranking but not calibrated tail recall.
- **Non-unigram diagnostic:** columns 50–127 alone (no unigram prefix)
  reach macro AUROC `0.669054`, beating unigram by `+0.006841` but below the
  full rich vector; per-scenario it again wins only on `CVE-2012-2122`
  (`0.709978` vs `0.547063`, `+0.162915`) and loses on the other three. Thus
  some non-unigram telemetry signal is present, but the macro gain remains
  concentrated in one scenario.

### Per-scenario breakdown

| Scenario | Attack windows | Unigram AUROC | Rich AUROC | Rich - unigram | Unigram PR-AUC | Rich PR-AUC | Rich TPR@val99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CVE-2014-0160` | 650 | 0.617953 | 0.579422 | -0.038532 | 0.035932 | 0.020485 | 0.3077% |
| `CVE-2012-2122` | 190,540 | 0.547063 | 0.687144 | +0.140081 | 0.888631 | 0.918068 | 23.2135% |
| `Bruteforce_CWE-307` | 15,991 | 0.850670 | 0.825057 | -0.025613 | 0.742154 | 0.624439 | 0.1438% |
| `CVE-2020-23839` | 12,514 | 0.633164 | 0.626562 | -0.006602 | 0.338150 | 0.361767 | 5.2182% |

- All four scenarios have the same 37,393 pooled benign validation negatives
  for the primary AUROC; each scenario contributes equally to the macro mean.
- `CVE-2014-0160` is small in pure-attack coverage: 121 attack recordings have
  metadata, but only **97/121** contribute at least one 64-event pure-attack
  window (650 windows total). `CVE-2012-2122` contributes 120/120 attack
  recordings and 190,540 attack windows; `Bruteforce_CWE-307` 139/139 and
  15,991; `CVE-2020-23839` 120/120 and 12,514.
- Rich AUROC also remains below unigram against the held-out `test/normal`
  pool on three scenarios (per-scenario `auroc_vs_test_benign` is reported in
  the raw JSON), consistent with the validation-negative table above.

### Data and window counts

| Scenario | Recordings | Completed logical events | Train windows | Val windows | Test-normal windows | Pre-attack windows | Attack windows | Mixed discarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CVE-2014-0160` | 1,150 (1,148 zip + 2 raw) | 1,905,523 | 5,660 | 1,447 | 20,615 | 715 | 650 | 117 |
| `CVE-2012-2122` | 1,152 | 20,695,840 | 25,821 | 6,542 | 96,319 | 3,469 | 190,540 | 118 |
| `Bruteforce_CWE-307` | 1,177 | 9,467,638 | 25,835 | 6,647 | 95,342 | 3,399 | 15,991 | 137 |
| `CVE-2020-23839` | 1,147 | 33,876,579 | 97,952 | 22,757 | 376,063 | 19,381 | 12,514 | 119 |
| **Total** | **4,626** | **65,945,580** | **155,268** | **37,393** | **588,339** | **26,964** | **219,695** | **491** |

Unmatched exit events (retained with zero duration): `199,503` across all
scenarios; entry-only events dropped at recording end: `341,764`; malformed
lines: `0`. The benign-training vocab had 841 recordings scanned, 59 distinct
syscalls, 2,057 distinct bigrams and 3 distinct process names; the fixed slots
are top 49 syscalls + OOV, top 14 bigrams + OOV and all 3 process names + OOV
(the remaining process-name slots are zero). Wall time was `900.0 s`
(vocabulary `32.2 s`, window build `833.0 s`, evaluation `34.8 s`) on CPU
NumPy `2.4.4` / Python `3.13.14` on Windows 11.

### Interpretation

This is a genuine pre-registered positive on the exact gate written before
scoring: replacing the trivial unigram prefix with the full rich vector raises
unweighted four-scenario macro AUROC by `+0.017334`. It is **not** a claim that
rich telemetry solves host detection: the gain is driven by one scenario
(`CVE-2012-2122`), rich loses on the other three scenarios, macro PR-AUC and
macro calibrated TPR both fall, false-positive rates on benign test-normal and
pre-attack windows rise, and absolute AUROC (`0.680`) remains far below the
ADFA-LD clean-protocol plateau (`0.854–0.865`). The non-unigram diagnostic
(`0.669054`) also exceeds unigram macro AUROC, so process/arguments/return/
thread/timing features do carry some signal, but only the full vector clears
the strict gate and only because of the MySQL scenario. No feature, threshold
or detector was tuned after seeing these scores.

## Honest caveats

- Four of 15 LID-DS 2021 scenarios are used, chosen by download size; not the
  full benchmark and not a same-victim ADFA-LD replication. Numbers are not
  directly comparable to ADFA-LD E104–E113.
- E114 pools windows, not recordings. Windows from the same recording share
  process/system state and are correlated; scenario macro AUROC treats each
  scenario equally, but attack-window counts are very uneven (e.g. MySQL
  attack recordings are much longer than test-normal recordings). No naive
  window-independent confidence interval is claimed.
- The rich event fields are those present in the LID-DS victim-container
  `.sc` traces; process names are limited to the victim containers (only three
  distinct names in benign training: `apache2`, `mysqld`, `<NA>`), not
  attacker-host processes. Arguments are represented by summaries/path
  indicators rather than raw tokens, so this is not a complete raw-argument
  model.
- The pre-registered gate is a ranking gate (macro AUROC) and is the only basis
  for the PASS; no claim of PR-AUC, calibrated-TPR, FPR or operational
  superiority is made. Per-scenario `CVE-2012-2122` attack windows dominate the
  overall attack-TPR figure but each scenario receives equal weight in macro
  averages. Repeating windows from long recordings inflate apparent sample
  counts and are not independent samples.
- Windows are offline `score >=` detections, not online per-syscall detection
  or a production IDS. Syscall durations reflect the recording environment.
- The 128-D vector is experimental, not the frozen
  `schemas/host_feature_vector.json` contract. No production code, checkpoint
  or prior gate is changed, and no model is promoted.

## Reproduction

Raw results: `exp_e114_host_lid_ds_rich_telemetry.json`. Data archives are not
committed; place the four official zips in `data/host_telemetry/lid_ds/` (or use
`--data-dir`) and run:

```powershell
.\venv\Scripts\python.exe experiments\E114_host_lid_ds_rich_telemetry\exp_e114_host_lid_ds_rich_telemetry.py
```

Add `--repeats 3` (the default) to reproduce primary repeat determinism. The script
reads only `*.zip` scenario archives and their inner `.sc`/`.json` members.
`PREREGISTRATION.md` records the protocol before any scoring, including the
provenance amendment acknowledging E58–E63.
