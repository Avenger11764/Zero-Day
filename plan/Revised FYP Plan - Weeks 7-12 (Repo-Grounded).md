# Revised FYP Plan - Weeks 7-12 (Repo-Grounded)

Organised by person, then by week. Based on the repo as of the 2026-11-14 changelog. The code was not run: torch is not installed in the review environment and the data folder is not in the zip.

## Where the repo stands

| Area | Status | Source |
| --- | --- | --- |
| Network pillar (M5b graph AE, LogScaler) | Done. Production is graph-only M5b. M5a fusion measured as unhelpful. | CLAUDE.md gotchas 14, 20, 22 |
| Week 6 schemas and splits | Frozen. Collector overhead 0.91% CPU. | Changelog 2026-10-31 |
| Week 7 drift monitor | Wired and self-calibrating. 29 tests pass; 2 environmental failures as of 2026-11-14. | Changelog 2026-11-14 |
| Host model (Pillar 3) | Blocked. Checkpoint is 153-dim; frozen host block is 128-dim. | REQUEST\_TO\_PERSON\_B.md, WEEK6\_HARNESS\_EVASION.md |
| Host detection on held-out families | Below baseline. 128-dim macro AUROC 0.7525 vs unigram 0.7873. | detection/held\_out\_host\_results.json |
| Three-pillar live demo (Checkpoint 1.5) | Not met. Dashboard shows staged host values. | WEEK6\_HARNESS\_EVASION.md |
| Pillar 2 (identity UEBA) | Runs on synthetic data only. | UEBA/Synthetic\_Dataset/ |

## Corrections to the earlier plan

1. FeatureVector is 87-dim: 76 flow dims plus 11 context dims. The host block is a separate 128-dim vector.
2. The GNN-temporal model did not win (RC-20, E40). Checkpoint 2 as first written is wrong.
3. Drift cannot be a headline claim. MMD (E03) and threshold re-pinning (E09) both failed. The monitor is a queue-saturation gauge.
4. Structural adversarial hardening was negative (E04). The hardening loop is a measured test, not a promised gain.
5. Every botnet table needs the n\_flows control: on CTU-13 the graph arm is below it in all 12 directions (E95).
6. No dataset has aligned labels across pillars, so learned cross-pillar calibration is unsupported.
7. The README headline of 0.9996 is stale. Do not quote it.
8. The RL attacker is out of scope. Use the existing graph and host variants.
9. DATA\_REQUEST.md is out of date. CTU-13 captures were acquired (E94, E95).

## Person A (Saharsh): Data and Capture

| Week | Task | Why it matters | Dependency or boundary |
| --- | --- | --- | --- |
| 7 | Check the held-out threshold values, which look unit-inconsistent (calibrated FPR threshold about 2149). Confirm the 128-dim to 153-dim mapping. | Host numbers cannot be quoted until thresholds are right. | Owns the held-out protocol. |
| 8 | Run the D1 comparison: the 128-dim block and the SyscallRecord token stream, on the same split and seeds. Publish the split manifest. | Makes the two host options comparable. | Feeds B's week 8 gate. |
| 9 | Confirm ptrace and process\_vm\_readv are both captured. Check replay conformance for D's variants. | C's T1055.008 mapping needs both. A missing hook silently removes the kill-chain signal. | SyscallRecord is frozen at v2.0. |
| 10 | Live capture only if approved. Otherwise replay is the only source. | Live capture needs institutional approval. | Approval first. |
| 11 | Freeze data and splits. No new collectors. | Protects the evaluation. | Freeze. |
| 12 | Data and methodology appendix. State what was not tested. | Protects the claims. | None. |

Optional, only if time: NF-UNSW-NB15-v2 and ToN-IoT schema mapping. Not on the critical path.

## Person B (Deep): Detection Modeling

| Week | Task | Why it matters | Dependency or boundary |
| --- | --- | --- | --- |
| 7 | Close drift as a saturation gauge. Start both D1 host inputs: the 128-dim block and a sequence AE on SyscallRecord. | Drift is not a headline claim (E03, E09). D1 needs a model in week 8. | D1 needs a team vote. |
| 8 | Train and evaluate the chosen host model on A's held-out protocol. Gate: beat unigram at 0.787 macro AUROC. 4-seed band. Ship checkpoint and scaler matching the frozen contract. | This is the gate for all host-side work. | Any change to the host block needs all four members. |
| 9 | Decision point. Pass: host score goes to C and D. Fail: record host as a measured negative. Run hardening as a measured test, keeping the pre-hardening checkpoint. | E04 was negative, so expect a small effect. | Depends on the week 8 gate. |
| 10 | Support C's rank fusion. Redo network tables with the n\_flows control and a 4-seed band. Decide the v2 default flip (open item in README). | Every botnet table needs the volume control (E95). | Record device and torch build on every number (gotcha 24). |
| 11 | Freeze models. No new architectures. | Stops late changes. | Freeze. |
| 12 | Model chapter: baselines, ablation, drift scope, viva answers. | Viva defence. | None. |

## Person C (Aditya): Trust and Risk

| Week | Task | Why it matters | Dependency or boundary |
| --- | --- | --- | --- |
| 7 | Write down the fusion limitation: no joint labels, so no calibrated cross-pillar weights. Note that Pillar 2 runs on synthetic data. Confirm the mapper evidence rules. | Stops unsupported claims before they reach the report. | None. |
| 8 | Host SHAP on the new host model. Rerun network SHAP if anything upstream changed. | SHAP must be regenerated after any retraining. | Needs B's week 8 checkpoint. |
| 9 | If the gate passed, wire the host score into the alert payload. If not, carry the host field as a measured negative. | Keeps the alert honest either way. | Needs B's week 9 decision. |
| 10 | Rank-rule fusion via fused\_rank\_max, stated as uncalibrated. Host ATT&CK mapping only where paired ptrace and process\_vm\_readv evidence exists. Privacy pass on host identity fields. | Rank rule is the defensible fusion. The kill chain maps only with evidence. | Needs A's week 9 confirmation. |
| 11 | Freeze the alert payload. Host fields are additive. | Keeps D's dashboard stable. | Freeze. |
| 12 | Trust and risk chapter and privacy writeup. | Privacy is a design choice to defend. | None. |

## Person D (Avinash): Adversarial Eval and Delivery

| Week | Task | Why it matters | Dependency or boundary |
| --- | --- | --- | --- |
| 7 | Label every number as MEASURED or STAGED on the dashboard and in the harness. Prepare the Case B scoring script. | Staged values must not be quoted as results. | None. |
| 8 | Unblock Case B. Run the padding and timing host variants against the host model. | This is the host evasion measurement. | Needs B's week 8 checkpoint. |
| 9 | Measure the evasion gap per pillar. Run the four network graph attacks against current M5b. Run hardening as a measured test via the export scaffold. | Shows where each pillar breaks. E44's x10 pacing drop to 0.098 is the motivating gap. | Needs B's week 9 decision. |
| 10 | Replace the static dashboard with the live API. Keep the labels. | The live demo needs a working API. | Needs C's week 9 payload. |
| 11 | Code freeze. Record the demo as replay unless capture is approved. | Honest demo label. | Live capture needs approval. |
| 12 | Red-team chapter, demo video, viva rehearsal. | Demo and viva are both graded. | None. |

## Decisions the team must make

| ID | Decision | Options | Recommendation | Deadline |
| --- | --- | --- | --- | --- |
| D1 | Host model input | (A) Retrain on the frozen 128-dim block. (B) Sequence AE reading SyscallRecord token streams directly. | Run both on A's held-out protocol. Pick by macro AUROC. E01 used a different protocol, so its numbers are not yet comparable. | Week 7 |
| D2 | Scope of the drift claim | Keep as saturation gauge, or drop from the headline. | Drop from the headline. | Week 7 |
| D3 | Cross-pillar fusion | Learned calibration (unsupported) or rank rule. | Rank rule, stated as uncalibrated. | Week 9 |
| D4 | Attacker scope | RL agent or existing graph and host variants. | Existing variants. | Week 8 |

Schema note: D1 option B changes the host producer contract. Option A keeps the frozen contract. Either way, all four members must agree.

## Joint milestones

| Week | Milestone |
| --- | --- |
| 7 | Close-out: D1 and D2 decided. Fusion limitation and staged labels written down. |
| 8 | Host gate: the model beats unigram at 0.787 or it does not. Case B unblocked if it passes. |
| 9 | Decision point: host in the alert path, or host recorded as a negative. Hardening measured. |
| 10 | Integration: live API, alert payload, rank-rule fusion. |
| 11 | Code freeze. |
| 12 | Report, demo, viva. |

## Live capture needs institutional approval

Two items need approval: the eBPF live testbed and the 'network capture with friends' devices' item in the handover. Neither can run without it. Use recorded replay until approval is granted, and say so in the report.

## Council pressure test (short)

- Contrarian: the host pillar is the main risk, and it measured below baseline. D1 must be decided in week 7.
- First principles: the defensible claims are network generalisation across held-out families, the red-team evasion result, and explainability. Host and fusion must be measured before they are claimed.
- Expansionist: the evasion gap (E44) motivates Pillar 3. If the host model works, that is the demo. If not, the gap is still a real finding.
- Outsider: the one-sentence version is: it catches attacks the detector has not seen, explains why, and we tested whether a smart attacker can slip past it.
- Executor: week 8 starts only with a decided host input and a working checkpoint.

## Blind spot and fallback

Blind spot: the changelog shows B drifted into A's data-parsing work, and the team flagged it for review. Enforce the CLAUDE.md ownership rules at each standup.

Fallback: if the host model cannot beat unigram by week 9, remove host from the headline and keep it as a disclosed limitation. Do not tune until it passes.
