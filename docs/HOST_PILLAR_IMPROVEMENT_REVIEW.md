# Host pillar — improvement review (2026-12-19)

Read-only review of the host pillar, asked for by Deep (B). It lists what has
**not** been tried, so nothing obvious is left out. Prepared by Avinash (D) with an
AI reviewer (Opus 5.5). It reads the docs and code only: no models were trained
and no results were produced.

Sources: `docs/HOST_PILLAR_RESEARCH.md` (main + `upstream/experiments`),
`docs/report/Chapter_Model_Evaluation.md`, `docs/HOST_ATTACK_SCENARIO.md`,
`harness/host_attack_scenario.py`, `harness/results/host_attack_story_trace.jsonl`,
`detection/exp_host_lstm_ae.py`, `detection/exp_host_lstm_vae.py`.

## Key fact for the Week 8 blocker

Only the **SAE** misses the mock kill-chain. The **LSTM AE and LSTM-VAE already flag
it in 4/4 seeds** (HOST_PILLAR_RESEARCH.md, E98/E101). The reason the evasion test is
"not measurable" is that the SAE is the one checkpoint the harness uses, not that every
host model misses the trace.

## 1. Why the pillar is stuck

- **One score per trace, and the sequence models only see the first 200 syscalls.**
  - All LSTM runs use `MAX_LEN = 200` and truncate (`s = s[:max_len]`,
    `exp_host_lstm_ae.py:41,98`).
  - The count models average over the whole trace.
  - A short attack burst inside a long trace therefore gets diluted or cut off.
  - No experiment scores windows and then aggregates them per trace. (E99's "max" was
    over feature dimensions, not over time.)
- **The model family is narrow.** The work has used subspace, SAE, LSTM AE/VAE,
  IF/OC-SVM and CoAD. The classic syscall baseline (STIDE / n-gram lookahead / Markov
  likelihood) has never been run: no mention of it in `docs/` or `detection/` on either
  branch.
- **The LID-DS protocol doesn't match how the dataset is meant to be used.**
  - E114 pooled all 4 scenarios into one model.
  - It labelled every window after the exploit time as an attack, even though most of
    those windows are normal application activity. That caps window AUROC near 0.6.
  - E115/E116 test cross-application transfer, which a host detector never faces in
    deployment.
- **The mock trace is out of distribution for every model.**
  - It has 167 events but only 8 distinct syscalls, and none of the
    read/write/mmap/brk calls that dominate ADFA.
  - It comes from a 12-tracepoint collector, while the models trained on full ADFA
    syscall streams.
  - So neither the SAE miss nor the LSTM hit means much.
  - There is no benign-only "twin" trace to compare against. The generator has
    `--no-benign` but no "no attack" option.
- **The threshold is set and scored on the same data.**
  - The threshold is the 99th percentile of the same `val_benign` set it is evaluated
    on, so the ~1% FPR holds by construction.
  - The calibrated TPRs have no confidence intervals.

## 2. Untried ideas, ranked by value per effort

| # | Idea | Effort | Honest test / pass rule |
|---|---|---|---|
| 1 | **STIDE / t-STIDE / n-gram Markov likelihood**, plus TF-IDF kNN over count vectors. Classic host-IDS baselines (the Forrest / Hofmeyr / Warrender line of work); they explain themselves ("unseen 6-gram containing ptrace"). | S, ~1 day CPU | E104 clean protocol, n fixed in advance (e.g. 6, plus one sensitivity arm). Pass = macro AUROC > unigram 0.7949; also report calibrated TPR. A loss is still a required, publishable baseline. |
| 2 | **Score sliding windows, then take the max or mean of the top 3 per trace** (e.g. window 100, stride 50), using the E109 subspace, E111 VAE and STIDE. Removes the 200-syscall cutoff. | S–M, ~2 days | E104 protocol; fix window size and aggregator first; add a trace-length control (max over more windows inflates long benign traces). Pass = calibrated TPR at 1% held-out FPR > standalone VAE (~10.8%) without macro AUROC dropping below 0.8549. |
| 3 | **Calibration hygiene**: split `val_benign` 50/50 into calibrate and evaluate halves, or use split-conformal p-values; report TPR at 1% FPR with bootstrap CIs. No retraining, no AUROC change. | S, ½ day | Re-score saved outputs only. |
| 4 | **LID-DS per scenario, scored per recording**: fit each scenario on its own benign recordings; a recording's score is the max over its windows; detection measured on exploit recordings, false alarms on normal recordings (as the dataset authors measure it). Compare unigram vs rich_128 vs STIDE. | S–M, ~2 days | Pre-registered pass = rich beats unigram on recording-level AUROC in ≥3 of 4 scenarios. Only ~120 attack recordings per scenario, so CIs will be wide. |
| 5 | **Rebuild the evasion test** (harness = D, model = B): (a) a benign-twin control trace (same background, no attack), scored as a difference; (b) restrict ADFA/LID-DS training to the 12 hooked syscalls and retrain, to see whether the deployed telemetry carries any signal; (c) padding/mimicry evasion (Wagner & Soto-style) on **real** ADFA attack traces (Meterpreter, Web_Shell, Adduser) against the winner of ideas 1–2. | S–M, ~2 days | Unblocks the red-team measurement without the dim-127 hand rule, which stays a separate signature layer. |
| 6 | **Per-block ablation of the 128-D vector on LID-DS**: leave out one block at a time (bigram, process, args, return/errno, timing). Never reported. Unverified guess: return/errno drives the CVE-2012-2122 gain, since that attack is an auth bypass made of many failed logins. | S, ½ day | Report-chapter material. |
| 7 | **Next-syscall prediction model** (small causal GRU/Transformer, DeepLog family), scored as per-window surprisal. It has no autoencoder bottleneck to learn the identity map, and it can point to where in the trace the anomaly is. | M, 3–4 days GPU | Only if idea 2 shows the signal is local. Device-sensitive: record the device (gotcha #24). |
| 8 | **Argument-aware tokens** (`syscall\|ret_class\|path_prefix`) fed into STIDE or the subspace detector. LID-DS only. | M | Needs an explicit new HostFeatureVector schema version. |

**Lower value:**
- Deep SVDD and contrastive one-class models: too close to the IF/OC-SVM negatives.
- Seed ensembles: small gains.
- More LID-DS scenarios: L effort; the next archive is 3.7 GB.
- Live eBPF in WSL2: L effort, and it belongs to A.

## 3. Already tried — don't repeat

- More VAE epochs or budget.
- New fusion rules or thresholds on the ADFA split (it has plateaued at 0.864–0.865).
- More benign ADFA data (E112).
- Per-family thresholds.
- Row-z normalisation.
- Other SAE scorers.
- IF/OC-SVM.
- CoAD.
- Cross-scenario rich features with pooled or fold-specific vocabularies (E115/E116).
- Miningbeat PCA.
- Widening the SAE.

## 4. Suggested plan for the remaining weeks

1. **Week 9, E118:** ideas 1 + 3 (STIDE family + calibration split) on the E104 protocol.
2. **Weeks 9–10, E119:** idea 2 (windowed max / top-k scoring, with the length control).
3. **Week 10, E120:** ideas 4 + 6 (LID-DS per scenario, per recording, plus block ablation).
4. **Week 11, E121:** idea 5 (evasion rebuild) with the best model so far.
5. **Week 12:** writing only.

**Stop rule:**
- One pre-registered gate per experiment; no retuning after seeing results.
- If E118 and E119 both fail to beat E111's ranking **and** the VAE's calibrated TPR,
  stop ADFA model work and freeze the headline.
- No new ADFA experiments after week 10.
- Idea 7 only if E119 passes.

**Honest headline today:**
- **Ranking:** held-out ADFA-LD families reach 0.8645 macro AUROC (fusion).
- **Detection rate:** about 11% at 1% benign FPR (standalone VAE).
- **Rich telemetry:** helps on one LID-DS scenario and does not transfer across
  scenarios.
- **Mock kill-chain:** a demo, not evidence.

## Not verified by this review

- How the mock trace's syscall names map onto ADFA's numeric IDs in the feature mapper.
- E114's per-scenario training splits, beyond what the doc says.
- Literature references: named by method family only, with no numbers attached.
