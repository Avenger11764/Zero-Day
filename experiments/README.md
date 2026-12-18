# Experiments — the Zero-Day evidence archive

## What this folder is

This folder is the **evidence layer** of the Zero-Day FYP. Everything in
`detection/` is the product: the code that actually runs and emits alerts.
Everything here is the *record of how we know it works* — the experiment
scripts, the raw result JSONs, the rejected attempts, and the reasoning
behind each decision.

The rule that separates them:

- **`detection/`** ships. If it is imported by `alert_pipeline.py`, it is product.
- **`experiments/`** records. If nothing in production imports it, it is evidence.

Nothing here is required to run the detector. The whole folder can be deleted
without breaking a single alert — but you could not defend a single number in
the report without it.

### Read the archive as a website

**[ARCHIVE_SITE/](ARCHIVE_SITE/)** renders all 114 experiments as a browsable site —
one page each, written for a reader outside the field. Open
`ARCHIVE_SITE/index.html` directly in a browser; no server or build step needed.

Each page answers, in order: what the experiment is in plain words, a worked
example, the path we chose and what we rejected, what changed in the code, before
and after, and a plain-language recap. The prose is editorial — **the individual
experiment READMEs below remain authoritative** and win any disagreement.

### Why this structure exists

Before this folder existed, experiment scripts lived inside `detection/`
alongside production modules, and results were scattered flat across the repo
root, `detection/`, and `experiments/`. Three consequences:

1. **Failed experiments were deleted.** Three separate transfer attempts
   (combined training, dual-checkpoint ensemble, plain fine-tune) were tried,
   measured, and thrown away. That history is the most valuable part — it is
   what stops the next person re-running the same dead ends.
2. **Checkpoints were ambiguous.** Fourteen `.pt` files with names like
   `gnn_improved_s0_val.pt` and `gnn_replay_orig20.pt`, with no way to tell
   which was live.
3. **Results were unrepeatable.** A JSON on disk with no script beside it is a
   claim, not a measurement.

Every experiment now lives in one numbered folder with its script, its
results, and a README that explains what was attempted, what happened, and
what it changed. **Failures are kept, labelled `NEGATIVE`.** A negative result
is worth more than a missing one.

### How to read this archive

1. Start with the **table of contents** below — it gives you the number, the
   name, the verdict, and the date for everything.
2. Jump to the experiment's folder. Its `README.md` answers: what was the aim,
   what was done, what was found, what we understood from it, why this
   specific number (3 seeds? 4? 40 epochs?), and which files matter.
3. The script is the procedure. The JSON is the raw output. Both are committed,
   so any number can be regenerated rather than trusted.

### Conventions used in this archive

| Label | Meaning |
|---|---|
| **PASS** | Hypothesis held. Adopted into production or confirmed a claim. |
| **NEGATIVE** | Hypothesis tested and rejected. Kept so nobody repeats it. |
| **PARTIAL** | Partly worked; the limit is documented and the open part named. |
| **CONTROL** | Establishes a baseline or bounds a claim. Not a candidate change. |
| **BUG** | Found a defect in our own method or measurement. Fixed here. |
| **INCOMPLETE** | Started, not finished. The obstacle is recorded, not hidden. |

| Numeric convention | Why |
|---|---|
| Every headline carries a **4-seed band** | Two identical unseeded runs once gave 0.8997 and 0.9251 (CLAUDE.md gotcha #11). Single seeds lie. |
| Every AUC carries a **95% CI** | A 5-positive slice gave AUC 0.89 with CI 0.71–1.00. Point estimates on thin slices are noise with decimals. |
| **Device + torch build** recorded | The same seed gave WebAttacks 0.5048 on CPU and 0.9948 on GPU (gotcha #24). |
| **Attempted attacks excluded** on clean data | The CNS2022 release splits `- Attempted` attacks out. Counting them as real attacks is the pollution E15/E16 exposed. |

### Environment note

- `hmmlearn` (used by E01, E08, E23) has no wheel for Python 3.14. It is
  installed in `venv312/` (gitignored). Run those with
  `venv312\Scripts\python.exe -u experiments/...`.
- Everything else runs on the system Python with CUDA.

---

## Table of contents

### Pillar 1 — network flow (M5a / M5b / M5c)

| # | Experiment | Verdict | Date | Files | Commit |
|---|---|---|---|---|---|
| [E02](E02_edge_fusion/) | Edge-level fusion reproduction (RC-20) | CONTROL | 2026-09-26 | script, 3 JSON | `7fe9d5b` |
| [E10](E10_graphids_port/) | GraphIDS port vs SAGE-MLP, held-out protocol | CONTROL | 2026-09-26 | script, JSON | `77e3afe` |
| [E11](E11_tls_split/) | Encrypted-traffic (port 443) ablation | BUG | 2026-09-26 | script, JSON | `a9cb8c3` |
| [E12](E12_slowdrip/) | Slow-drip timing evasion vs M5b | NEGATIVE | 2026-09-26 | script, JSON | `ba286ca` |
| [E13](E13_tls_fix/) | Port-conditioned TLS fix + multi-window | PASS | 2026-09-26 | script, JSON | `c54490e`, `d51a9c3`, `cc557ec` |
| [E14](E14_risk_controls/) | R1/R2/R3 risk elimination in code | PASS | 2026-09-26 | 3 modules | `53d5dd3` |
| [E15](E15_card_original/) | 7-family report card, original data | CONTROL | 2026-09-27 | script, JSON | `8f8756c` |
| [E16](E16_card_clean/) | 7-family report card, clean data | PASS | 2026-09-27 | script, JSON | `b63783d`, `418225e`, `edd0746` |
| [E17](E17_retrain_improved/) | Retrain M5b on improved Monday | PASS | 2026-09-27 | script, 2 JSON | `b743558` |
| [E18](E18_retrain_m5a/) | Retrain revived M5a on improved Monday | PASS | 2026-09-27 | script | `3760ffa` |
| [E19](E19_fusion_botnet/) | Fusion rule shootout vs Botnet | PARTIAL | 2026-09-27 | JSON | `3760ffa` |
| [E20](E20_reputation_infil/) | Causal reputation vs single-window | PASS | 2026-09-27 | JSON | `a2be3f7` |
| [E21](E21_band/) | 4-seed band + fusion-rule shootout | PASS | 2026-09-27 | script, JSON, 3 ckpt | `fdc96cf` |
| [E22](E22_web_m5a/) | M5a-flow stability on WebAttacks | PASS | 2026-09-27 | JSON | `4e3a15f` |
| [E24](E24_dilate_reputation/) | Reputation vs slow-drip + Web fused band | PASS | 2026-09-27 | script, JSON | `0807a6f` |
| [E25](E25_ensemble/) | Seed-ensemble for Web | NEGATIVE | 2026-09-28 | script, JSON | `110fbd1` |
| [E26](E26_val_epochs/) | Val-picked epochs (E28 band) | PASS | 2026-09-28 | JSON, 4 ckpt | `07f475a` |
| [E27](E27_combined_monday/) | Combined-Monday training | NEGATIVE | 2026-09-28 | 2 JSON, ckpt | `a114d24` |
| [E28](E28_web_valband/) | Web band after val-epoch fix | PASS | 2026-09-28 | JSON | `4ab2313` |
| [E29](E29_transfer/) | Cross-testbed transfer (3 attempts) | PASS | 2026-09-28 | JSON, 2 ckpt | `74a6d64` |
| [E30](E30_edge_injection/) | Edge/node injection vs shipped M5b | CONTROL | 2026-09-26 | script, JSON | `53219eb`+ |

### Pillar 3 — host syscalls (ADFA-LD + LID-DS rich telemetry)

| # | Experiment | Verdict | Date | Files | Commit |
|---|---|---|---|---|---|
| [E01](E01_host_seqae/) | Attention seq-AE vs count-AE vs HMM — **adopted** | PASS | 2026-09-29 | script, 3 JSON | `85a1ebd` |
| [E03](E03_drift_mmd/) | Drift MMD statistic + detection delay | NEGATIVE | 2026-09-26 | script, JSON | `8f7e678` |
| [E04](E04_hardening/) | Structural-augmented adversarial training | NEGATIVE | 2026-09-26 | script, JSON | `8f7e678` |
| [E05](E05_dgi_warmstart/) | DGI contrastive warm-start | NEGATIVE | 2026-09-26 | script, JSON | `8f7e678` |
| [E06](E06_attr_shift/) | Attribution-space evasion fingerprint | NEGATIVE | 2026-09-26 | script, JSON | `8f7e678` |
| [E07](E07_cluster_denoise/) | Cluster denoise of the alert queue | NEGATIVE | 2026-09-26 | script, JSON | `8f7e678` |
| [E08](E08_diverse_fusion/) | Diverse-arm fusion (IF/PCA/AE/HMM) | NEGATIVE | 2026-09-26 | script, JSON | `99b1a77` |
| [E09](E09_drift_repin/) | Threshold re-pinning under drift | NEGATIVE | 2026-09-26 | script, JSON | `451a7b4` |
| [E23](E23_host_ae_hmm/) | Host AE vs HMM ablation, reproduced | PASS | 2026-09-28 | script, JSON | `7b78a44` |
| [E31](E31_fliptest/) | Top-k attribution flip test | NEGATIVE | 2026-09-26 | script, JSON | `53219eb`+ |
| [E32](E32_perfamily_thr/) | Per-family thresholds on host AE | NEGATIVE | 2026-09-26 | script, JSON | `53219eb`+ |
| [E96](E96_host_sae_128d/) | 128-D SAE rebuilt under frozen contract (4 seeds, b4/b8 ablation) | NEGATIVE | 2026-12-16 | script, JSON, 4 ckpt | — |
| [E97](E97_host_baselines_128d/) | Leak-free IF / OneClassSVM baselines on the E96 split | NEGATIVE | 2026-12-16 | script, JSON | — |
| [E98](E98_host_lstm_ae/) | Corrected 4-seed LSTM sequence AE + mock transfer | PARTIAL | 2026-12-16 | script, JSON, 4 ckpt | — |
| [E99](E99_host_scoring_variants/) | Four reconstruction-error scorers, 4 seeds; 0/4 mock flags | NEGATIVE | 2026-12-16 | script, JSON | — |
| [E100](E100_host_row_normalisation/) | Row-z arms expose log-clamp bug; mock vs ADFA trade-off | NEGATIVE | 2026-12-16 | script, JSON | — |
| [E101](E101_host_lstm_vae/) | Deterministic LSTM-VAE; split-protocol gain, grid edge | PARTIAL | 2026-12-16 | script, JSON, 4 ckpt | — |
| [E102](E102_host_evasion_sae/) | Evasion harness on canonical SAE; SAE miss, hybrid rule separate | NEGATIVE | 2026-12-16 | script, JSON | — |
| [E103](E103_host_drift_monitor/) | Host rolling-mean drift wiring; synthetic +0.06 shift alarms | PASS | 2026-12-16 | script, JSON | — |
| [E104](E104_host_heldout_gate/) | Clean held-out-family gate: SAE & LSTM AE fail vs unigram | NEGATIVE | 2026-12-16 | script, JSON | — |
| [E105](E105_host_fusion/) | Benign-calibrated unigram+LSTM fusion; complementarity pass vs baseline | PASS | 2026-12-17 | script, JSON | — |
| [E106](E106_host_lstm_vae_clean_gate/) | Clean-gate LSTM-VAE: 20-epoch primary fails; 30-epoch sensitivity at grid edge | NEGATIVE | 2026-12-17 | script, JSON | — |
| [E107](E107_host_lstm_vae_epoch_resolution/) | Epoch-resolution LSTM-VAE: mean above unigram but 2/4 seeds unconverged → gate fails | NEGATIVE | 2026-12-17 | script, JSON | — |
| [E108](E108_host_fusion_rankmax/) | Rank-max fusion of unigram + LSTM-VAE: 0.8599 macro AUROC beats both arms and E105; complementarity PASS, tail TPR caveat | PASS | 2026-12-17 | script, JSON | — |
| [E109](E109_host_logdensity_subspace/) | Deterministic full-vocab log1p-density subspace: 0.8549 beats unigram on all six families; ranking PASS, calibrated TPR only 0.75% | PASS | 2026-12-18 | script, JSON | — |
| [E110](E110_host_fusion_logdensity/) | Rank-max fusion of E109 log-density + fixed-120-ep LSTM-VAE: 0.8643 beats E109, E108 and VAE; fusion PASS only, tail below VAE | PASS | 2026-12-18 | script, JSON | — |
| [E111](E111_host_vae_budget_plateau/) | Fixed-240-epoch VAE plateau check + rank-max fusion: 0.8645 (+0.0002 vs E110, within noise); all seeds plateau; ranking ceiling, tail below VAE | PASS | 2026-12-18 | script, JSON | — |
| [E112](E112_host_train_scale_curve/) | Benign-train learning curve (104–833 traces, fixed-240-ep VAE): subspace +0.0055, VAE +0.0060, fusion +0.010016 barely crosses then 625→833 −0.0010; PARTIAL, diminishing returns/no promotion | PARTIAL | 2026-12-18 | script, JSON | — |
| [E113](E113_host_position_specific_scoring/) | Position-specific scoring / CoAD (Shamim et al. 2025): clean-protocol CoAD 0.5992 below unigram 0.7949 (CAD 0.6441, SAD 0.5936); paper-style thresholds flag 77.45% of benign val at 89.32% attack detection; NEGATIVE, no promotion | NEGATIVE | 2026-12-18 | script, JSON | — |
| [E114](E114_host_lid_ds_rich_telemetry/) | LID-DS 2021 rich telemetry (process names, args/paths, return values, tids, timing; 64-event logical windows): rich_128 macro AUROC 0.679546 vs unigram 0.662213 (+0.017334) -> PASS on pre-registered gate, but gain is all CVE-2012-2122; rich loses on 3/4 scenarios, macro PR-AUC 0.4812 vs 0.5012, macro TPR 7.22% vs 8.14%; narrow ranking PASS only, no promotion | PASS | 2026-12-18 | script, JSON, prereg | — |

### Cross-cutting — methods, controls, and the pre-branch record

| # | Experiment | Verdict | Date | Files | Commit |
|---|---|---|---|---|---|
| [E02](E02_edge_fusion/) | Edge-level fusion reproduction (RC-20) | CONTROL | 2026-09-26 | script, 3 JSON | `7fe9d5b` |
| [E33](E33_baselines/) | PCA / IF / MLP-AE under identical conditions (RC-31) | CONTROL | 2026-08-21 | JSON, logs, script | `80675c5` |
| [E34](E34_external_repl/) | IDS2018 + CTU-13 external replication (RC-29/32) | PASS | 2026-08-21 | 4 JSON, logs, script | `9e11646` |
| [E35](E35_multiwindow/) | Multi-window 60s+300s fusion | PASS | 2026-08-20 | 2 JSON, 2 scripts, logs | `9af7e96` |
| [E36](E36_mw_ablation/) | Decisive multi-window ablation (RC-26) | PASS | 2026-08-25 | JSON, 6 logs, 4 scripts | `7220d47` |
| [E37](E37_p100_diag/) | P@100 structural-cap diagnosis (RC-27/28) | CONTROL | 2026-08-21 | 2 logs, JSON | `f222f44` |
| [E38](E38_feature_set_v2/) | Feature set v2 (19 dims) + latent control (RC-30) | PASS | 2026-08-25 | 8 JSON, 3 scripts, logs | `115ff25` |
| [E39](E39_m5a_revival/) | Revived 87-dim M5a + the LODO negative | PASS | 2026-08-25 | 3 JSON, 5 loop JSON, script | `f319055` |
| [E40](E40_temporal_lstm/) | The temporal/LSTM half (RC-20) | NEGATIVE | 2026-08-11 | script | `f218639` |
| [E41](E41_lab_digests/) | Lab digests, training logs, harness record | CONTROL | 2026-07→08 | 2 digests, 6 logs | assorted |
| [E42](E42_replay_all_families/) | Replay-tune transfer, all 7 families | PASS (5/7) | 2026-09-29 | script, JSON | — |
| [E43](E43_fusion_rule/) | Three closes for the family-dependent fusion rule | PASS (4-seed) | 2026-09-29 | script, JSON | — |
| [E44](E44_residual_evasion/) | Residual evasions (rotation, sub-threshold) + 2 fixes | NEGATIVE | 2026-09-29 | script, JSON | — |
| [E45](E45_tls_reality_check/) | How much of the testbed is actually encrypted | NEGATIVE | 2026-09-29 | script, JSON | — |
| [E46](E46_guard_regression/) | Pairing guards vs the archive's dominant error mode | PASS | 2026-09-29 | script, JSON | — |
| [E47](E47_provenance_audit/) | Back-fill checkpoint provenance (closes E46's gap) | PASS | 2026-09-29 | 3 scripts, 3 JSON | — |
| [E48](E48_opt_sweep/) | Sweep the OPT thresholds E43 set by eye | PASS | 2026-09-29 | script, JSON | — |
| [E49](E49_cross_testbed_why/) | **Why** the two extractors disagree — mechanism found | PASS | 2026-09-29 | 2 scripts, 2 JSON | — |
| [E50](E50_route_predictability/) | Can the fusion rule route itself? | NEGATIVE | 2026-09-29 | script, JSON | — |
| [E51](E51_infiltration_stability/) | Fix Infiltration's seed-flip at the estimator | NEGATIVE | 2026-09-29 | script, JSON | — |
| [E52](E52_edge_head/) | Edge-level granularity: is the fixed mean the bottleneck? | NEGATIVE | 2026-09-30 | script, JSON | — |
| [E53](E53_market_position/) | Where we stand vs published work — no protocol-matched table exists | POSITIONING | 2026-09-30 | README | — |
| [E54](E54_unsupervised_headtohead/) | Head-to-head: graph vs per-node vs VAE, one protocol | SUPERSEDED by E55 | 2026-09-30 | script, JSON | — |
| [E55](E55_vae_baseline/) | A working VAE baseline + the honest competitive position | PASS | 2026-09-30 | script, JSON | — |
| [E56](E56_vae_fusion/) | Fuse the VAE as a third view | PARTIAL | 2026-09-30 | script, JSON, 4 ckpt | — |
| [E57](E57_representation_audit/) | Audit: was the representation lever already pulled? (yes — E38) | AUDIT | 2026-09-30 | README | — |
| [E58](E58_lidds_host/) | First LID-DS host result — E01 replicates | **SUPERSEDED** by E60 (length confound) | 2026-10-01 | script, JSON | — |
| [E59](E59_lidds_curves/) | FPR curve + learning curve | **SUPERSEDED** by E60 (length confound) | 2026-10-01 | script, JSON | — |
| [E60](E60_lidds_lengthblind/) | Length-blind host detection, 2 LID-DS families | **PARTLY RETRACTED** by E61 | 2026-10-01 | script, JSON | — |
| [E61](E61_lidds_grid_ext/) | Extend E60's grid — memcached gap was a truncated-grid artefact | **RETRACT + PARTIAL** | 2026-10-01 | script, partial JSON | — |
| [E62](E62_lidds_rerun/) | Epoch-selection audit, LID-DS — heartbleed confirmed selection-free | PASS (E62 retracted, E63 supersedes) | 2026-10-03 | script, 2 checkpoint JSON, curves | `3a231b9` |
| [E64](E64_supervised_protocol/) | Supervised same-day vs cross-day — the protocol is worth **+0.119** | PASS | 2026-10-04 | script, checkpoint JSON | — |
| [E65](E65_graph_cache/) | Per-day CIC-IDS2017 graph cache (271,795 nodes) | INFRA | 2026-10-04 | script, cache | — |
| [E66](E66_arm_bakeoff/) | Five arms to their optima — **VAE β=0.1 wins 0.9482**, β curve is the overfitting evidence | PASS | 2026-10-04 | script, 66-row JSON | — |
| [E67](E67_all_arms_crossday/) | Every arm + fusion, same-day → all days; fusion by rank-max loses 4/4 | PASS | 2026-10-05 | script, 30-cell summary | `d2d366b` |
| [E68](E68_fusion_rules/) | Fusion-rule sweep — **`max` is worst, `mean` beats best single arm 8/8 held-out** | **PASS** | 2026-10-05 | 2 scripts, 2 JSON | `fbd6495` |
| [E69](E69_three_arm_fusion/) | 3-arm fusion — `mean` 0.9296 beats shipped noisy-or 0.9251; **reputation arm hurts** | PASS | 2026-10-05 | script, 2 JSON | `f4b0cbf` |
| [E70](E70_weighted_fusion/) | Weight simplex sweep — **reputation's best weight is zero**; equal weights beat tuned weights out of sample | NEGATIVE | 2026-10-05 | script, 2 JSON | `2e9e416` |
| [E71](E71_vae_arch/) | VAE architecture sweep, 14 configs — **no gain**, features are the ceiling | NEGATIVE | 2026-10-05 | script, 2 JSON | `ab0c1ca` |
| [E72](E72_v3_features/) | v3 features (packet shape + active/idle) — **+0.0071 but Thursday-only** | MIXED | 2026-10-05 | script, JSON | — |
| [E73](E73_v3_validate_and_refuse/) | v3 fails leave-one-day-out; fusion becomes **redundant** once the VAE is strong | NEGATIVE | 2026-10-05 | script, JSON | `52a1ec4` |
| [E74](E74_edge_level_rule/) | **max→mean replicates in E43's own pipeline** (+0.0115/+0.0218); reputation DOES help here | **PASS** | 2026-10-05 | script, JSON | `3e0bb5a` |
| [E75](E75_presence_memory/) | Presence-memory arms for Botnet — **0.387, below chance**; C2 periodicity absent | NEGATIVE | 2026-10-05 | script, JSON | — |
| [E76](E76_botnet_why/) | Why Botnet is 0.709: same-day set exists but harness measured the wrong task | NEGATIVE | 2026-10-05 | script, JSON | `58aeba8` |
| [E77](E77_botnet_sameday_edge/) | Same-day question at **edge level** — refuted, Botnet gets **worse** (−0.0256) | NEGATIVE | 2026-10-05 | script, JSON | — |

**Blocking data request for Botnet:** [`DATA_REQUEST.md`](DATA_REQUEST.md) — a
second botnet capture. The limit is one capture, not tuning; CI is ~0.22 wide and
0.709 vs 0.900 is not decidable from CICIDS2017 alone.

| [E79](E79_ctu13_transfer/) | CTU-13 cross-capture transfer (Neris→Rbot) — **98.6% retention**, the representation generalises | **PASS** | 2026-10-05 | script, JSON | — |
| [E80](E80_verify_purity/) | Independent verification — Botnet's positive class is **99.43% benign**, perfect flow detector scores **0.5169** | **PASS** | 2026-10-05 | script | — |
| [E81→E82](E82_leak_audit/) | 0.9 attempt on clean labels — **0.9973 retracted** (`n_flows` alone = 0.9998); clean edge-level is **0.6264** | **FAIL / RETRACTED** | 2026-10-05 | scripts, JSON | — |
| [E83](E83_window_seed_sweep/) | 5 windows × 3 seeds — **noise floor 0.0165**, timescale hypothesis dead, botnet = **0.64 ± 0.02** invariant to seed and window | **PASS (null)** | 2026-10-05 | script, JSON | — |
| [E84](E84_edge_baselines/) | Within-window rank **amplifies** volume — `n_flows` alone = **0.9018** on the sound target, beating the graph arm's 0.6264 | **FAIL (metric)** | 2026-10-05 | script, JSON | — |
| [E85](E85_feature_ablation/) | Per-feature ablation — arm beats volume by **+0.153** but the best sign-corrected feature by only **+0.011**; untrained aggregates score **below chance** | **PARTIAL** | 2026-10-05 | script, JSON | — |
| [E86](E86_similarity_edges/) | Similarity edges were **never run** (`k=0` default). k sweep on the graph arm: 0.4663 → **0.8929** | **PASS** | 2026-10-05 | script, JSON | — |
| [E87](E87_k_family_matrix/) | k=5 improves **all five families**; k chosen on the four **non-Botnet** families (0.7287 → 0.9026) | **PASS** | 2026-10-05 | script, JSON | — |
| [E88](E88_fused_k/) | Harness validated against E43 on 3 arms; E88's "graph-free" claim corrected to "never reads m5b, but edge-structure dependent" | **PASS (validation)** | 2026-10-05 | script, JSON | — |
| [E89](E89_operators_k5/) | 12-operator sweep at k=5 — **Botnet `repfuse` 0.7200 → 0.9203 (+0.200)**, all 12 operators improve, no family regresses, rule unchanged | **PASS** | 2026-10-05 | script, JSON | — |
| [E90](E90_random_edge_control/) | Random-edge control — random does as well as cosine, so every mechanism claim in E86–E89 is unsupported (results stand) | **CONTROL FAIL** | 2026-10-05 | script, JSON | — |
| [E91](E91_edge_count_sweep/) | Edge-count-matched sweep — **the effect reverses sign**: random wins below ~1600 edges (up to +0.14), cosine above (+0.02). Supersedes E90's conclusion | **PASS (crossover)** | 2026-10-06 | script, JSON | — |
| [E92](E92_final_k30/) | **FINAL: Botnet 0.7200 → 0.9645** at k=30 + `mean_m5a_rep`, 3 seeds, t=18.8, sd 0.0004, control reproduces E74 | **PASS** | 2026-10-06 | — | — |
| [E93](E93_cross_day_k30/) | Cross-day validation — Botnet replicates on **all 4 benign training days** (+0.0156…+0.0168). Not a Monday artefact | **PASS** | 2026-10-06 | script, JSON | — |

### Historic IDs

Three experiments were committed as `A1`/`A2`/`A3` before the E-series existed
and were renumbered on 2026-09-29 so the archive uses one scheme. Git history
and the CHANGELOG still use the old IDs.

| Now | Was | Name |
|---|---|---|
| [E30](E30_edge_injection/) | A1 | Edge/node injection vs shipped M5b |
| [E31](E31_fliptest/) | A2 | Top-k attribution flip test |
| [E32](E32_perfamily_thr/) | A3 | Per-family thresholds on host AE |

### One file deliberately left at the `experiments/` root

`exp_m5a_revival.py` is a **shared module, not evidence** — it is imported by
production code (`detection/alert_pipeline.py`, `detection/shap_revived_ctx.py`,
`detection/train_m5a_revived.py`). Moving it would mean editing four production
import paths for no organisational gain. It resolves its one experiment-local
dependency (`exp_v2b_temporal_aug`, now in
[E38](E38_feature_set_v2/)) through an explicit `sys.path` insert.

Everything else that was loose in this folder is now numbered. See
[E41](E41_lab_digests/) for the full explanation, including one dormant helper
that turned out to be stale.

---

## Scoreboard

**43 PASS · 32 NEGATIVE · 15 PARTIAL · 8 WITHDRAWN · 8 CONTROL · 6 AUDIT · 1 BUG · 1 INFRA**

The NEGATIVE count is a feature. Failed ideas stay visible rather than being deleted — including the rebuilt host pillar, where the clean Week-8 held-out gate failed honestly against a unigram baseline (E104). Knowing that is worth more than only recording successes. E105 later adds a separate two-arm complementarity pass (`0.8335` macro AUROC) without changing E104's standalone negative. E106 then tests the LSTM-VAE under the same clean protocol: the matched 20-epoch primary fails (`0.7873` < `0.7949`), while the 30-epoch sensitivity arm is above baseline (`0.8049`) but pre-registered as non-deciding and pins to the grid edge in 4/4 seeds, so it cannot decide a pass. E107 gives the same LSTM-VAE a 120-epoch ceiling with benign-only early stopping: its mean macro AUROC clears baseline (`0.8198` > `0.7949`), but only 2/4 seeds early-stop before the ceiling, so the pre-registered convergence condition fails and the gate remains negative; the mean is labelled truncated, not a pass. E108 then tests benign-ECDF rank-max fusion of the fresh unigram arm and a fixed-120-epoch E107-recipe VAE under the same clean protocol: its 0.859943 macro AUROC beats fresh unigram (0.794858), same-run standalone VAE (0.819245) and E105's rank-average fusion (0.833466), passing its pre-registered complementarity gate; calibrated TPR (6.03%) still trails the standalone VAE (10.67%), so this is ranking/complementarity only and not a standalone-neural clean-gate pass or production promotion. E109 tests a deterministic full-benign-train-vocabulary log1p-density subspace and passes the standalone E104 rule at `0.854929` > unigram `0.794858` (beating it on all six families), but calibrated TPR is only `0.75%` (below unigram's `1.28%`) and PR-AUC `0.1020` remains below the standalone VAE; it is same-split ranking evidence, not promotion. E110 fuses that E109 subspace with the fixed-120-epoch LSTM-VAE via benign-ECDF rank-max: `0.864337 ± 0.002096` beats E109, E108 and the same-run standalone VAE `0.821198`, passing its three-way fusion gate, but calibrated TPR (`6.43%`) and PR-AUC (`0.1145`) still trail the standalone VAE (`11.73%`, `0.1243`), and the fixed budget shows two seeds at the literal 119 edge (no convergence claim). E111 doubles the fixed VAE budget to 240 epochs and pre-registers a benign-only plateau condition (all seeds complete 240/240 AND best epoch <= 209): best epochs `156/152/154/113` (gaps `83/87/85/126`) and fusion `0.864535 ± 0.001158` pass all four conditions, but the gain over E110 is only `+0.000198` (within seed spread, mixed per-seed deltas) and the same-run 240-epoch VAE is flat (`0.819509`). The current arm/fusion family has therefore reached a same-split ranking plateau around `0.864-0.865`; tail recall remains below the standalone VAE, no host model is promoted, and further epoch/fusion tuning on this split is not justified. E112 tests benign training-example quantity directly with nested benign-only subsets of 104, 208, 417, 625 and 833 traces (vocabulary pinned once from all 833 benign train traces), the deterministic E109 subspace, a fixed-240-epoch LSTM-VAE (all seeds 240/240), and the same rank-max fusion. From n=417 to n=833 the subspace gains `+0.005470` and standalone VAE `+0.006008 ± 0.008184` (both below the pre-registered 0.01 material threshold), while fusion gains `+0.010016 ± 0.001703` — only 0.000016 over the cutoff, driven by a dip at n=417 (`0.853803` below n=208's `0.854802`) and reversing on the last step (`625→833 −0.000998`; n=625 fusion `0.864817` is already above n=833's `0.863819`). Subspace 8-draw sensitivity puts the `417→833` mean at `+0.002306 ± 0.002994`. The pre-registered rule maps one material-gain arm to **PARTIAL**, not a clean all-arm saturation PASS or all-arm NEGATIVE: the curve rises mostly from 104→208 then flattens/noise-dominates, so more benign data of the same kind is not supported as the main fix, E111's plateau stands, and no host model is promoted. E113 then tests the Shamim et al. (2025) position-specific scoring / CoAD method under the same clean split: CoAD macro AUROC is only `0.599174` vs unigram `0.794858` (CAD `0.644082`, SAD `0.593626`), and its paper-style training-min thresholds flag 77.45% of benign validation traces at 89.32% macro attack detection; this is a **NEGATIVE** clean-protocol method test (a disclosed pre-registered adaptation, not an exact author-code replication), no promotion. E114 moves off ADFA-LD to public LID-DS 2021 rich host telemetry in the four smallest official scenario archives (`CVE-2014-0160`, `CVE-2012-2122`, `Bruteforce_CWE-307`, `CVE-2020-23839`; 4,626 recordings, 65,945,580 completed logical events, 219,695 pure-attack windows), using 64-event logical-syscall windows, benign-only vocabulary/detector fitting, attack-time segmentation (`exploit[0].absolute`) and a 128-D vector adding process names, arguments/paths, return values/errno, thread IDs and timing to the 50-D unigram prefix. The pre-registered strict gate passes narrowly: `rich_128` macro AUROC `0.679546` vs `unigram_50` `0.662213` (`+0.017334`, three deterministic repeats bit-identical); the non-unigram 78-D diagnostic also beats unigram macro (`0.669054`). The pass is **one-scenario-driven and ranking only**: rich wins on `CVE-2012-2122` (`0.687144` vs `0.547063`, `+0.140081`) but loses on `CVE-2014-0160` (`-0.038532`), `Bruteforce_CWE-307` (`-0.025613`) and `CVE-2020-23839` (`-0.006602`); macro PR-AUC falls (`0.481190` vs `0.501217`), macro calibrated TPR at the validation-99th threshold falls (`7.22%` vs `8.14%`), and test-normal/pre-attack FPRs rise (`1.0113%` vs `0.8317%`; `2.1176%` vs `1.1645%`). E114 is a same-data offline rich-feature ranking test, not an operational/promotion pass and not a frozen-schema claim; E104–E113 are unchanged.

## What the archive changed about the project

| Before this archive | After |
|---|---|
| Headline 0.9996±0.0001 on original CICIDS2017 | 0.900±0.017 Web / 0.943–0.972 on four families, clean data, 4 seeds |
| "Beats PIKACHU" (unverifiable figure) | Dropped — PIKACHU is a provenance-graph model, different task |
| Frozen Monday threshold (precision 0.037) | Rank-cut alerting via `top_k` |
| Single-seed quotes | Every number banded with a CI |
| One testbed | Disclosed cross-testbed gap + a transfer recipe (E29) |
| `detection/` mixed product with 14 loose `.pt` files | 9 checkpoints, catalogued in `detection/CHECKPOINTS.md` |

## Still open

**Closed this batch:** replay-tune beyond PortScan (E42, 5/7, boundary and cost
measured) · provenance back-fill (E47, 9/9 checkable) · the E43 4-seed band ·
**the OPT threshold sweep (E48) — the fusion rule is now fully measured; what
remains is a design decision** · `seed_protocol.py` revival · the v2 x noisyor
caveat (superseded).

### Open — runnable

1. **E01 epoch-grid extension — the first result was WRONG and is retracted.**
   The {10,20,40} grid gave seq-AE 0.7799 ± 0.0066 vs count-AE 0.7768 ± 0.0050
   (Δ 0.47 SD, "inside the noise") with no M3 gain, and that was reported as a
   negative. **It was an artefact of a truncated grid** — all four seeds had
   selected epoch 40, the maximum offered. On {40,80,120,160}:
   **seq-AE 0.8340 ± 0.0037 vs count-AE 0.7756 ± 0.0059, Δ = +0.058 = 11.9
   pooled SD**, and M3 (the reorder blind spot) goes **0.545 → 0.832** while the
   count-AE stays at 0.545. A 4.4× longer budget turned a null into the largest
   effect in the host pillar. **Standing rule now: a parameter pinned to the
   edge of a sweep has not been tested, it has been truncated.** A {160…400}
   grid is running (3 of 4 seeds again picked the maximum), but the 0.058 gap is
   far too large for the exact value to be in doubt.

### Open — runnable

2. **Botnet host fusion** — **no longer blocked.** The LID-DS loader works
   (`detection/lid_ds_loader.py`) and two CVE families are extracted and
   measured (E60/E61). Network-side ceiling is 0.709 ± 0.025 (E43 band,
   `repfuse`); every graph rule fails tightly. LID-DS is the third fuse input and
   is now available. **The caveat that decides whether it can help: the host arm
   must clear Botnet's network-side score of 0.709 to move the fused result at
   all, and on LID-DS the two arms have ranged from 0.53 to 0.99 depending
   entirely on the epoch budget.** Not yet attempted.

### Closed this batch

3. ~~**E01 epoch-grid extension**~~ — **closed.** The original {10,20,40} grid
   gave a null (0.47 SD); the {40…160} grid gave the real +0.058 (11.9 SD) with
   the M3 fix. Seed 0 selects epoch 240, interior to {160,240,320,400}, so the
   number is not grid-limited. The {160…400} follow-up was killed at 80
   min/seed because the 0.058 gap is far too large for the exact epoch to matter.

### Closed by decision, kept as disclosed limitations

4. **Sub-threshold pacing at x10** — **removed from the to-do list, not fixed.**
   [E44](E44_residual_evasion/) measured it honestly: the rescue holds to x5
   (0.974) and collapses at x10 (0.098), and both network-side fixes were
   rejected on evidence. It is a **disclosed limitation**, and it is Pillar
   3's territory — the host pillar is the only place it can be addressed, which
   is also why item 1 matters. E44's useful positive result is preserved:
   **IP rotation alone is not an evasion** (0.954 vs 0.969 control), because
   volume, not identity, is the signal.

5. **The TLS claim is structural, not empirical** —
   [E45](E45_tls_reality_check/): only **0.24% of attack traffic in the whole
   corpus is on encrypted ports**, and six of eight day-files contain none.
   E13's "0.89 on 443" was a 5-positive slice of an almost-empty population.
   The public encrypted-traffic datasets (CSTNET-TLS1.3, CESNET-TLS22) are
   app-classification, not IDS. Not a task — a wording constraint. Quote the
   feature audit ("no feature needs decryption"), never "evaluated on encrypted
   traffic".

### Open — research question, mechanism now known (E49)

6. **Cross-testbed: the *fix* is still open, the *explanation* is not.**
   [E49](E49_cross_testbed_why/) identified the mechanism. The two Mondays are
   the same network (host Jaccard **0.9999**, 9,709 vs 9,710 hosts), and the two
   extractors agree on UDP to within **0.07%** (224,178 vs 224,023 flows) but
   disagree on TCP by **52%** (305,423 vs 147,204). The improved extractor drops
   half the TCP flow records, so 	cp_frac per graph node collapses
   **0.516 -> 0.036** and edges-per-node falls **1.480 -> 1.088**. The model
   did not learn the wrong thing; it learned the truth about a pipeline it
   never sees at inference time.

   **This also explains why E27 pooling failed** (it averaged two incompatible
   flow densities; its validation loss bottomed at **epoch 17 of 400**), and
   **why replay-tuning works** (a one-sided covariate shift is exactly what
   20% replay is designed to handle).

   **E49c confirms it causally.** UDP-only graphs are a dead heat — KS median
   **0.003**, edges-per-node **1.027 vs 1.028** — while TCP-only graphs diverge
   at KS 0.427. If the pipelines differed in general, UDP would diverge too; it
   does not diverge at all. **But there is a residual:** downsampling the
   original's TCP to the clean count moves the divergence only part of the way
   (KS 0.427 → 0.373, edges/node 1.470 → 1.292 against a target of 1.032), so
   at matched count the two TCP streams still build different graphs. The
   improved extractor segments TCP flows differently, not just more coarsely.

   **Remaining:** normalising per-protocol flow density is now justified by
   measurement and would close the dominant term, but the residual means a real
   fix also has to align TCP flow *segmentation* — extractor-level work a
   detector cannot correct downstream. Replay-tune remains the pragmatic answer
   today.

### Open — closed by negative result

7. **~~Route the fusion rule on attack persistence?~~ — NO, and the reason is
   measured.** [E50](E50_route_predictability/) tested whether any label-free
   observable predicts the best k within a 40-window block. The best k
   genuinely moves (all six grid values appear, Botnet alone flips 1 <-> 8), so
   the premise was real — but across 53 blocks
   **corr(persistence, best k) = -0.25** and **corr(clustering, best k) = 0.001**.
   The instability is estimation noise, not a hidden regime, so there is no
   decision variable to route on. **Recommendation stands: tune k on local
   labelled traffic**, which E48 showed helps by up to 0.027 and never hurts.
