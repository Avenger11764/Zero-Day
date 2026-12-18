# E114 Pre-registration — LID-DS 2021 rich host-telemetry gate

**Status:** pre-registered before extracting any feature vectors, fitting any
model, or computing any detection score on LID-DS 2021. Written
2026-12-18 after inspecting only the LID-DS 2021 recording/line schema and
recording/event counts from the first downloaded archive (`CVE-2014-0160`) to
choose a practical window size. No AUROC/score had been computed at
pre-registration time.

**Provenance amendment (before any scoring):** this is **not** the repository's
first LID-DS host experiment. E58/E60/E61/E62/E63 already used LID-DS 2021
`CVE-2014-0160` (and E60+ `CVE-2012-2122`) through
`detection/lid_ds_extract.py` + `detection/lid_ds_loader.py`. Those prior
experiments read **every `.sc` line as a syscall-name token** (entry and exit
lines both become tokens, without pairing or fields), labeled whole
`exploit:true` recordings as attack (no attack-timestamp segmentation), used
only inner-zip recordings, and did not use process names, arguments, return
values, thread IDs, timing, or raw recording directories. E60/E61 also showed
that whole-trace length is a near-perfect label proxy on these archives and
fixed it with fixed-length windows. E114 is a new **rich-telemetry, logical
entry/exit-paired, timestamp-segmented, four-scenario** protocol; it must be
described as such, not as the first LID-DS use.

## Question

Do real host-telemetry fields that ADFA-LD lacked — process names, syscall
arguments/paths, syscall return values/errno, thread IDs, and syscall timing —
carry detection signal beyond syscall-name unigram frequencies under the same
benign-only subspace detector family used by E104/E109?

This is a **new data/feature test**, not a same-split epoch/fusion/threshold
sweep on ADFA-LD. It does not change E104–E113, does not modify the frozen
`schemas/host_feature_vector.json`, and makes no production-promotion claim.

## Data (two previously used archives; two new archives)

- Source: official public LID-DS 2021 Proton Drive share linked from the
  LID-DS project README: `https://drive.proton.me/urls/BWKRGQK994#fCK9JKL93Sjm`
  (downloaded 2026-12-18).
- Scenario selection rule fixed a priori: the **four smallest scenario
  archives** listed on the official share by reported archive size:
  1. `CVE-2014-0160` (Heartbleed)
  2. `CVE-2012-2122` (MySQL authentication bypass)
  3. `Bruteforce_CWE-307` (web login brute force)
  4. `CVE-2020-23839` (next smallest remaining scenario archive)
  Selection is by download feasibility, not by attack type or results. If an
  archive cannot be downloaded/parsed, it is reported as missing and excluded;
  no replacement is chosen after seeing scores. The 2026-12-18 share listing
  showed 15 scenario zips; the four selected are the four smallest listed
  archives (reported sizes 391.91 MB, 677.70 MB, 1.26 GB, 1.39 GB; the next
  smallest is CWE-89-SQL-injection at 3.68 GB). Two of the four archives
  (`CVE-2014-0160`, `CVE-2012-2122`) were used by prior repo experiments
  E58/E60/E62/E63 under a different syscall-token-only protocol; the other two
  are new to the repo.
- Preserve official per-scenario splits: `training/`, `validation/`,
  `test/normal/`, and `test/normal_and_attack/` (plus any other official
  test subdirectories present, handled by metadata/label rule below).
- Support both inner-zip recordings and raw recording directories inside each
  official scenario archive; ignore `__MACOSX/`, AppleDouble `._*`, and
  `.DS_Store` entries.
- Data files stay untracked under `data/host_telemetry/` and are never
  committed; SHA-256 hashes and byte sizes are recorded in the results JSON.

### Event parsing and window construction

- `.sc` line format (LID-DS 2021):
  `timestamp_ns uid pid process_name thread_id syscall_name direction params`.
  `>` = syscall entry, `<` = syscall exit. Parameters are space-separated
  `key=value` tokens (LID-DS `Syscall2021` split rule).
- Pair each exit `<` with the oldest unmatched entry `>` of the same
  `(thread_id, syscall_name)` (FIFO). A logical syscall event uses the exit
  timestamp and duration `exit_ts - entry_ts` (clamped at 0). Merge entry
  parameters then exit parameters (exit wins on duplicate keys). Unmatched
  exits become events with no entry parameters and zero duration; entry lines
  with no exit before recording end are ignored.
- Non-overlapping windows of **64 consecutive logical syscall events** per
  recording; drop the trailing partial window. Event order is file order.
- Labels:
  - Windows from `training/` and `validation/` recordings and from
    `test/normal/` (and `test/idle/` if present) are benign. No attack labels
    are used in training, validation, or vocabulary fitting.
  - For recordings whose JSON metadata has `exploit: true` and an
    `exploit[0].absolute` timestamp (float Unix seconds -> `round(absolute*1e9)`
    ns): a window is **pure benign** iff its last event timestamp is strictly
    before the attack timestamp; it is **pure attack** iff its first event
    timestamp is at or after the attack timestamp; mixed windows are discarded.
- Windows from all selected scenarios are pooled. Validation benign windows
  from all selected scenarios form the negative pool for the primary AUROC
  and the calibration set for the operating threshold.

## Fixed feature vectors (128-D experimental vector)

All features are clipped to `[0, 1]` (non-finite -> 0). Vocabularies are fit
**only** on pooled benign training windows, with ties broken lexicographically:

1. **Unigram syscall profile — 50 dims.** Top 49 benign-training syscall names
   + one OOV bin; window counts divided by 64. This group is exactly the
   baseline vector.
2. **Bigram syscall profile — 15 dims.** Top 14 benign-training adjacent
   syscall-name bigrams + one OOV bigram bin; counts divided by 63.
3. **Process-name profile — 12 dims.** Top 11 benign-training process names
   (`comm`) + one OOV bin; counts divided by 64.
4. **Process/thread context — 10 dims.** `min(unique comms/16, 1)`,
   `min(H(comm)/log2(16), 1)`, process switch rate over the 63 adjacent pairs,
   dominant-comm share, `min(unique pids/32, 1)`, `min(unique tids/32, 1)`,
   `min(H(tid)/log2(32), 1)`, thread switch rate, same-pid-thread-switch rate,
   root-uid (`uid == 0`) fraction.
5. **Arguments/security — 15 dims.**
   - arg presence rate (event has any non-empty combined param value);
   - `min(unique param keys/24, 1)`;
   - `min(mean(param value length)/64, 1)`;
   - `min(max(param value length)/256, 1)`;
   - path-arg rate (any non-empty value for keys `name`, `path`, `filename`,
     `oldpath`, `newpath`, `exe`, `cwd`);
   - sensitive-system-path rate (path value contains `/etc/shadow`,
     `/etc/passwd`, `/etc/sudoers`, `/.ssh`, or `/root`);
   - volatile-path rate (path value is `/tmp`, `/var/tmp`, `/dev/shm` or below);
   - procfs/sysfs-path rate (path value is `/proc`, `/sys` or below);
   - `min(distinct path values/64, 1)`;
   - exec-syscall (`execve`/`execveat`) rate;
   - shell/tool process-name fraction (`sh,bash,dash,zsh,ksh,csh,tcsh,python,
     python3,perl,ruby,php,nc,ncat,netcat,socat,curl,wget,msfconsole,
     meterpreter`, case-insensitive);
   - file-mutation syscall rate (`unlink,unlinkat,rename,renameat,renameat2,
     chmod,fchmod,fchmodat,chown,fchown,fchownat,lchown,truncate,ftruncate,
     creat,mkdir,mkdirat,rmdir,symlink,symlinkat,link,linkat,setxattr,
     lsetxattr,fsetxattr,removexattr,lremovexattr,fremovexattr`);
   - privilege-change syscall rate (`setuid,setgid,setreuid,setregid,
     setresuid,setresgid,seteuid,setegid,setfsuid,setfsgid,capset,chroot,
     pivot_root`);
   - network syscall rate (`socket,socketpair,connect,accept,accept4,bind,
     listen,sendto,recvfrom,sendmsg,recvmsg,shutdown,getsockopt,setsockopt,
     sendmmsg,recvmmsg`);
   - kernel-tamper syscall rate (`init_module,finit_module,delete_module,
     mount,umount2,pivot_root,unshare,setns,ptrace,process_vm_readv,
     process_vm_writev,kexec_load,kexec_file_load,bpf,perf_event_open,keyctl,
     add_key,request_key`).
6. **Return/error — 12 dims.** Return value parsed from the exit `<` line:
   leading integer of `res=` if present, else leading integer of `fd=`
   (e.g. `-2(ENOENT)` -> -2, `12(<4t>...)` -> 12). Features: parseable-return
   rate, zero rate, positive rate, negative/error rate, error entropy
   `H(abs(errno))/log2(16)`, `min(unique abs(errno)/8, 1)`, and fractions of
   all events with errno 1 (EPERM), 2 (ENOENT), 13 (EACCES), 17 (EEXIST),
   111 (ECONNREFUSED), and other negative returns.
7. **Timing — 14 dims.** Exit-timestamp deltas in microseconds
   (`max(delta_ns,0)/1000`, 63 deltas) and paired syscall durations in
   microseconds (0 for unmatched exits). Features: mean/std/median/min/max of
   `log1p(delta_us)` divided by 16 and clipped; mapped burstiness
   `((std-mean)/(std+mean)+1)/2`; `log1p(n/span_seconds)/12` clipped;
   8-bin histogram entropy of `log1p(delta_us)` over [0,16] divided by
   `log2(8)`; mean/std/max of `log1p(duration_us)` divided by 20 and clipped;
   duration >1 ms rate; duration >100 ms rate; `log1p(span_us)/20` clipped.

## Fixed detectors and decision rule

- **Baseline (`unigram_50`)**: `BenignSubspaceAnomalyDetector(n_components=8,
  metric="mse")` from `detection/host_held_out_protocol.py`, fit on the
  50-D unigram training matrix (same as E104/E109 baseline settings).
- **Rich arm (`rich_128`)**: same detector with `n_components=16,
  metric="mse"`, fit on the full 128-D experimental rich vector.
- No attack windows, validation windows, or test windows are used to fit
  vocabularies, detector components, feature scaling, or thresholds.
- Threshold: 99th percentile of pooled benign validation scores, flag if
  `score >= threshold` (same calibration convention as E104).
- Primary metric: for each selected attack scenario, tie-aware ROC AUROC
  (Mann-Whitney with average ranks) of that scenario's pure attack windows
  (positive) versus all pooled benign validation windows (negative); macro
  AUROC is the unweighted mean over selected scenarios.
- **Primary gate:** PASS iff `rich_128 macro AUROC > unigram_50 macro AUROC`
  (strictly greater). Otherwise NEGATIVE. No margin or post-hoc alternative
  feature selection is permitted to rescue a failed gate.
- Deterministic repeats: refit/score the fixed matrices 3 times and report
  max score/AUROC discrepancy (expected 0.0 with deterministic NumPy SVD).
- Secondary diagnostics only (never change the gate): per-scenario AUROCs,
  PR-AUC, calibrated TPR / benign-validation FPR / benign-test FPR /
  pre-attack FPR at the 99th-percentile benign-validation threshold,
  window/recording/event counts, runtime, and a non-gating
  `rich_nonunigram_78` arm (full rich vector minus its first 50 columns, same
  k=16 detector) plus leave-one-group-out diagnostics if reported.

## Honest caveats fixed in advance

- Four of 15 LID-DS 2021 scenarios are used, selected by download size; this
  is not the full benchmark and not a same-victim ADFA-LD replication.
- Prior repo LID-DS experiments E58/E60/E62/E63 are distinct: they used
  unpaired `.sc` lines as syscall-name tokens on one/two families, so E114's
  numbers supersede none of them and are not comparable to their absolute
  numbers. E114 windows are fixed-length (64 logical events), avoiding the
  per-sample trace-length shortcut documented by E60/E61, but E114 evaluates
  pooled windows rather than the prior fixed-W/K-window trace-level protocol.
- LID-DS 2021 is a separate dataset with different victim containers and
  attack scenarios; numbers are not directly comparable to ADFA-LD E104–E113.
- Window-level offline scoring, not per-syscall online detection or a
  production IDS. Sysdig syscall durations reflect the recording environment.
- The 128-D vector is an experimental feature set, not the frozen
  `schemas/host_feature_vector.json` contract; E114 must not be cited as a
  frozen-schema or production gate pass.
