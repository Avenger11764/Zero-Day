# Changelog

Append-only log of what changed and why. **Pull, then read the top of this file.**

## 2026-12-23d — Week 12: red-team chapter and viva answers (Person D)
**Author:** Avinash (Person D — Adversarial Eval & Delivery)

* **Chapter (`docs/report/Chapter_Red_Team_Evaluation.md`):** evasion rules, network and host results, gap per pillar, hardening test, demo system, limitations, 13 viva answers and a demo running order. No new experiments; every number comes from the frozen Week 7-11 results.
* **Two sets of network limits explained:** 5 minutes / 4 machines is the Week 7 model trained for that test; 50 minutes / 16 machines is the shipped checkpoint. Quote the second for the system.
* **For Person B:** `ZeroDay_FYP_Report.tex` line 254 and `Chapter_Model_Evaluation.md` line 53 still quote only the Week 7 limits. The model chapter's "mock 4/4" for the LSTM models needs the attack-removed control beside it. Neither file was edited.
* **Not done:** the chapter is not yet merged into the `.tex` report or PDF.

## 2026-12-23c — Week 11: code freeze and replay demo (Person D)
**Author:** Avinash (Person D — Adversarial Eval & Delivery)

* **Code freeze (`harness/freeze_code.py`, `harness/CODE_FREEZE_MANIFEST.json`):** SHA-256 for every harness script, dashboard file and the results the report quotes. Run `python harness/freeze_code.py` to verify. Line endings are normalised, so it gives the same answer on Windows and Linux.
* **Demo:** recorded from the real dashboard replaying the CICIDS2017 PortScan afternoon, labelled as recorded replay throughout because live capture is not approved. The video is kept out of git.
* **Dashboard:** header now reads "RECORDED REPLAY"; the "Live" tab is renamed "Replay".
* **Caveat:** Person C's identity, host and risk fields were not in the payload at freeze time. The page already accepts them, so adding them should need changes only in `alert_api.py`, followed by a re-freeze.

## 2026-12-23b — Weeks 8-10: host evasion control, network evasion gap, live alert API (Person D)
**Author:** Avinash (Person D — Adversarial Eval & Delivery)

Full write-up: `docs/WEEK8_10_RED_TEAM_AND_ALERT_API.md`. All numbers CPU, 4 seeds.

### What changed
* **Week 8 (`harness/run_host_evasion_lstm.py`):** padding/timing on the LSTM AE and LSTM-VAE, with a new control. Both flag the mock trace 4/4 **even with the attack records removed**, so the alarm is not evidence of detection. Host evasion is not measurable with any current host model. This qualifies the earlier "LSTM catches the mock attack 4/4".
* **Week 9 (`harness/run_week9_network.py`):** four techniques on the shipped v2 M5b. Only spreading works: slow scan at 50 windows (3/4 caught), distributed scan at 16 machines (2/4) and 32 (1/4). Hardening a copy catches 100% of those settings vs 58% shipped and 25% control, but shows no gain over the control on the real PortScan (0.9308 vs 0.9380). Not promoted; no checkpoint changed.
* **Week 10 (`dashboard/alert_api.py`):** FastAPI replay API in the frozen `ScoredAlert` shape; dashboard reads from it and no longer shows any invented value. Adds `fastapi` and `uvicorn` to `requirements.txt`.
* **Fix (`harness/export_evaded_for_retraining.py`):** host variants no longer count as evaded when the original attack was missed.

### Caveats
* Hardening was trained and tested on the same attack generator. M5b alone, not the fused score.
* Alerts are the top 5 ranks per window, so quiet windows raise alerts too.
* Identity, host and risk probability show N/A until Person C's payload lands.

## 2026-12-23 — Week 12: Data & Methodology Appendix (Person A Final)
**Author:** Saharsh (Person A — Data & Capture / Host Telemetry)

### What changed
* **Data & Methodology Appendix (`docs/report/Appendix_Data_and_Methodology.md`):**
  - Documented all dataset provenance (CICIDS2017, CSE-CIC-IDS2018, CTU-13, synthetic UEBA, ADFA-LD, and replay), frozen schemas (`v2.0-frozen`, `v1.0-frozen`, `v3.0-multimodal`), and team decisions (D1–D4).
  - Explicitly disclosed **What Was NOT Tested**: live eBPF testbed capture (unapproved), friends' devices network capture (unapproved), paired `process_vm_readv` in static Week 6 replay, cross-pillar learned calibration, RL attacker, and optional `NF-UNSW-NB15-v2` / `ToN-IoT` schema mappings.
* **Tests & Packaging:**
  - Added `tests/test_week12_person_a.py` (2/2 passing; verifies Week 11 freeze remains intact) and `roleA_week12/`.

## 2026-12-20 — Week 11: Data, Splits & Collector Freeze
**Author:** Saharsh (Person A — Data & Capture / Host Telemetry)

### What changed
* **Freeze Verifier & Manifest (`data/freeze_data_and_splits.py`, `data/splits/FREEZE_MANIFEST.json`):**
  - Pinned SHA-256 checksums for 18 frozen artifacts across `schemas/`, `data/splits/`, `data/replay/`, and `capture/`.
  - Enforced `No new collectors` via `check_no_new_collectors()` against the exact 7-script `capture/` allowlist.
* **Tests & Docs:**
  - Added `docs/WEEK11_DATA_AND_SPLITS_FREEZE.md`, `tests/test_week11_person_a.py` (3/3 passing), and `roleA_week11/`.

## 2026-12-17 — Week 10: Institutional Approval Gate & Replay-Only Source Enforcement
**Author:** Saharsh (Person A — Data & Capture / Host Telemetry)

### What changed
* **Institutional Approval Status & Gate (`capture/institutional_approval_status.json`, `capture/live_capture_gate.py`):**
  - Explicitly gated `ebpf_live_testbed` and `friends_devices_network_capture` (`approved: false` by default).
  - Enforced `recorded_replay_only` (`data/replay/host_attack_replay.jsonl`) as the sole permitted source until institutional approval is recorded; `resolve_capture_source("live")` raises `PermissionError`.
* **Tests & Docs:**
  - Added `docs/WEEK10_INSTITUTIONAL_APPROVAL_AND_REPLAY_GATE.md`, `tests/test_week10_person_a.py` (3/3 passing), and `roleA_week10/`.

## 2026-12-10 — Week 9: `ptrace` + `process_vm_readv` Hook Confirmation & Replay Conformance
**Author:** Saharsh (Person A — Data & Capture / Host Telemetry)

### What changed
* **eBPF Collector (`capture/ebpf_syscall_watcher.py`):**
  - Confirmed `sys_enter_ptrace` (ID 9) and added `TRACEPOINT_PROBE(syscalls, sys_enter_process_vm_readv)` (ID 13) so Person C's `T1055.008` mapping receives both required remote-memory signals.
  - Preserved `schemas/syscall_record.json` at `v2.0-frozen` (no schema contract changes).
* **Replay Conformance Validator (`capture/validate_replay_conformance.py`):**
  - Verified `SyscallRecord` `v2.0-frozen` conformance across `data/replay/host_attack_replay.jsonl` (167 records), `harness/results/host_attack_story_trace.jsonl` (167 records), and Person D's `variant_padding.jsonl` (337 records) & `variant_timing.jsonl` (167 records).
* **Tests & Docs:**
  - Added `docs/WEEK9_HOOK_AND_REPLAY_CONFORMANCE.md`, `tests/test_week9_person_a.py` (2/2 passing), and `roleA_week9/`.

## 2026-12-03 — Week 8: Decision D1 Comparison Harness & Published Split Manifest
**Author:** Saharsh (Person A — Data & Capture / Host Telemetry)

### What changed
* **Controlled D1 Comparison Harness (`detection/d1_comparison_protocol.py`):**
  - Enforces identical held-out ADFA-LD split (`833` train benign, `2,186` val benign, `2,932` test = `2,186` benign + `746` attack across 6 held-out families) and 4-seed band `[0, 1, 2, 3]` for Option A (frozen 128-D `HostFeatureVector`) and Option B (`SyscallRecord` token stream Sequence AE).
  - Feeds Person B's Week 8 gate (`evaluate_week8_gate`, threshold `0.787` unigram macro AUROC) and marks `experiments/E01_host_seqae` (`0.8340`) as non-comparable until re-run on A's held-out protocol.
* **Published Split Manifest (`data/splits/d1_comparison_manifest.json`):**
  - Verifies SHA-256 hashes of `host_splits_manifest.json` and `host_test_labels.json`, family counts, and checkout status of gitignored `.npy` matrices (`manifest_verified_awaiting_gitignored_npy_and_torch_runtime`).
* **Tests & Docs:**
  - Added `docs/WEEK8_D1_COMPARISON_AND_SPLIT_MANIFEST.md`, `tests/test_week8_person_a.py` (4/4 passing), and `roleA_week8/` deliverables.

## 2026-12-19 — Folder label files + host pillar improvement review (docs only)

**Author:** Avinash (Person D), at Deep's request.

### What changed
* **Label files:** a short `README.md` was added to the 26 tracked folders that had none (UEBA/*, capture, data/replay, data/splits, detection, docs/guides, docs/paper, docs/presentations, docs/report/*, docs/templates, harness/results/*, legacy, plan, roleA_week6, roleA_week7, schemas, tests, week4_deep). Each says what the folder holds, its owner, its status and its main files. No existing file was edited.
* **`docs/HOST_PILLAR_IMPROVEMENT_REVIEW.md`:** a read-only review of host-pillar ideas not yet tried. It ranks them (STIDE/n-gram baselines, windowed max/top-k scoring, benign-only calibration split, per-scenario LID-DS scoring, an evasion-test rebuild, per-block ablation) and gives a suggested E118–E121 plan with a stop rule. It produces no new results. The ideas are for B to accept or reject.

### Caveats
* The README "Status" values are judgement calls based on file dates and contents. The UEBA chart descriptions come from file names only.
* The review notes that the LSTM AE/VAE already flag the mock kill-chain in 4/4 seeds (E98/E101). Only the SAE misses it.
* The tests were not run: `pytest` is not installed in this machine's venv. No test lists these folders.

## 2026-12-18 — E114 LID-DS 2021 rich host telemetry: pre-registered macro-gate PASS (0.6795 vs unigram 0.6622) but one-scenario-driven, no promotion

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (main-agent implementation/verification run; no MiMo coding-subagent authorship claimed)

### What changed
* **E114 `E114_host_lid_ds_rich_telemetry`** (PASS — narrow pre-registered macro-AUROC gate; same-data offline ranking only; no production/frozen-schema promotion): added `experiments/E114_host_lid_ds_rich_telemetry/PREREGISTRATION.md`, `exp_e114_host_lid_ds_rich_telemetry.py`, raw `exp_e114_host_lid_ds_rich_telemetry.json`, and `README.md`. Separate pre-registered data/feature test on public LID-DS 2021 rich host telemetry, moving off ADFA-LD (whose frozen 128-D vector has constant process/argument/return/thread/timing fields). Provenance is explicit: prior repo LID-DS E58/E60/E62/E63 used `CVE-2014-0160`/`CVE-2012-2122` via `detection/lid_ds_extract.py` + `detection/lid_ds_loader.py` treating every `.sc` line as a syscall-name token and labeling whole `exploit:true` recordings; E114 instead parses rich `.sc` fields, pairs entry/exit logical syscalls, segments by attack metadata, includes raw recording directories, and adds two archives. E114 supersedes none of E58–E63 and is not the first LID-DS use in the repo.
* **Data and fixed protocol:** official public LID-DS 2021 Proton Drive share (`https://drive.proton.me/urls/BWKRGQK994#fCK9JKL93Sjm`); the four smallest of 15 listed official scenario zips fixed before scoring: `CVE-2014-0160` (391.91 MB reported; `410,943,665` bytes), `CVE-2012-2122` (`710,616,463` bytes), `Bruteforce_CWE-307` (`1,351,790,868` bytes), `CVE-2020-23839` (`1,495,561,854` bytes); next smallest `CWE-89-SQL-injection` 3.68 GB. Official `training`/`validation`/`test/normal`/`test/normal_and_attack` splits; inner-zip and raw recording directories parsed. Totals: **4,626 recordings, 65,945,580 completed logical events**, 199,503 unmatched exits retained with zero duration, 341,764 entry-only events dropped, zero malformed lines; pooled 64-event windows 155,268 train / 37,393 validation / 588,339 test-normal / 26,964 pre-attack / **219,695 pure attack** / 491 mixed discarded. FIFO `(thread_id, syscall_name)` entry/exit pairing; exit timestamp, clamped duration, entry params overridden by exit params; labels pure benign iff window last event `< exploit[0].absolute` ns, pure attack iff first event `>=` it, mixed discarded; benign training fits vocabularies/detectors only, validation supplies the 99th-percentile threshold and primary negative pool; attack labels evaluation-only. Benign-training vocab: 841 recordings scanned, 59 distinct syscalls, 2,057 distinct bigrams, 3 process names (`apache2`, `mysqld`, `<NA>`).
* **Features, detector and gate:** experimental 128-D vector clipped to `[0,1]` = 50-D unigram prefix (top 49 + OOV; baseline) + 15-D bigram + 12-D process-name + 10-D process/thread context + 15-D arguments/paths/security + 12-D return/error + 14-D timing. `unigram_50` uses `BenignSubspaceAnomalyDetector(n_components=8, metric="mse")`; PRIMARY `rich_128` uses same detector `n_components=16`; threshold is pooled benign-validation scores' 99th percentile (`>=`). Gate PASS iff `rich_128` macro AUROC (unweighted four-scenario mean; pure attack windows vs pooled validation negatives) strictly > `unigram_50`. Three deterministic repeats; all repeat score/metric discrepancies `=0.0` (bit-identical). Non-gating diagnostic `rich_nonunigram_78` = columns 50–127, k=16, one repeat.
* **Results (committed main-agent formal run, CPU/NumPy 2.4.4/Python 3.13.14, wall 900.0 s: vocab 32.2 s, build 833.0 s, eval 34.8 s):** **PRIMARY `rich_128` macro AUROC 0.679546 vs `unigram_50` 0.662213** (**+0.017334**) → `gate_passed=true`, verdict **PASS** under the exact pre-registered strict gate. Non-gating `rich_nonunigram_78` macro AUROC 0.669054 (+0.006841 vs unigram). **But the result is narrow and one-scenario-driven:** rich wins on `CVE-2012-2122` (`0.687144` vs `0.547063`, `+0.140081`) and loses on `CVE-2014-0160` (`0.579422` vs `0.617953`, `-0.038532`; 121 attack recordings, only 97/121 have a pure-attack window, 650 windows), `Bruteforce_CWE-307` (`0.825057` vs `0.850670`, `-0.025613`; 15,991 windows) and `CVE-2020-23839` (`0.626562` vs `0.633164`, `-0.006602`; 12,514 windows); `CVE-2012-2122` has 120/120 attack recordings and 190,540 windows. Rich also has lower macro PR-AUC `0.481190` vs `0.501217`, lower macro calibrated TPR@val99 `7.2208%` vs `8.1429%` (overall attack-window TPR `20.4415%` vs `21.0328%`), higher test-normal FPR `1.0113%` vs `0.8317%` and higher pre-attack FPR `2.1176%` vs `1.1645%`; validation benign FPR `1.0002%` for all arms. Rich threshold `0.000817047`, unigram `0.000798287`, diagnostic `0.000706760`. Non-unigram diagnostic also wins macro only via `CVE-2012-2122` (`0.709978`, `+0.162915`) and loses the other three.
* **Scope/caveats:** four of 15 LID-DS scenarios chosen by archive download size (not attack type/results); only three victim-container process names; summary/path indicators rather than raw argument tokens; correlated windows within long recordings (no naive window-independent CI); absolute AUROC `0.680` is far below the ADFA-LD clean plateau `0.854–0.865`. The PASS is same-data offline window-level ranking evidence only, not operational recall dominance, a new independent protocol, a frozen `schemas/host_feature_vector.json` claim, or an ADFA-LD gate; no model/checkpoint/production artifact promoted; E104/E106/E107 failed gates, E109/E111 scopes, E112 `PARTIAL` and E113 `NEGATIVE` unchanged. LID-DS archives remain local/untracked under `data/host_telemetry/lid_ds/`; no `detection/` or `capture/` code changed; no checkpoints written.
* **Docs/archive integration:** updated `experiments/README.md` archive count to 114 and scoreboard to 114 experiments / **43 PASS / 32 NEGATIVE / 15 PARTIAL / 8 WITHDRAWN / 8 CONTROL / 6 AUDIT / 1 BUG / 1 INFRA**, added E114 row (Pillar 3 now ADFA-LD + LID-DS rich telemetry), appended E114 to `experiments/ARCHIVE_SITE/data/part4.json`, updated phase 7 lane in `build.py` to E96–E114, regenerated archive (**114 pages + index**, including `E114.html`; all backlinks updated to "all 114"); updated `docs/HOST_PILLAR_RESEARCH.md` (E96–E114, section 3e note, new section 4n, constraints) and `docs/report/Chapter_Model_Evaluation.md` (now **36 viva Q&A**, new section 2.13, decisions/tables/limitations/evidence index/reproduce command) with E114 results and caveats.

### Results and verification
* E114 formal run on DEEP-PC (CPU/NumPy, Windows): wall 900.0 s; raw JSON parsed, gate fields and counts validated (`verdict=PASS`, `gate_passed=true`), all primary repeats bit-identical. Full test suite after E114 integration on 2026-12-18: `.\venv\Scripts\python.exe -m pytest tests -q` → **48 passed** (no `data/`, `venv/` or `Knowledge/` committed; unrelated untracked `data/CSE-CIC-IDS2018/`, `data/CTU-13/`, `data/NetFlow/` and `detection/README.md` preserved).
* Host headline remains honest: network pillar positive (`0.9996 ± 0.0001`); E104 standalone-neural clean gate still failed; E105/E108 complementarity-only; E106/E107 NEGATIVE; E109 standalone ranking PASS with weak tail; E110/E111 fusion/plateau PASS around 0.864–0.865; E112 mixed PARTIAL; E113 published-method clean-protocol test NEGATIVE; E114 separate LID-DS 2021 rich-telemetry strict macro gate PASS is narrow/one-scenario-driven and promotes no model.

## 2026-12-18 — E113 position-specific scoring / CoAD: NEGATIVE on clean host protocol (0.599 vs unigram 0.795; paper-style thresholds 77.45% benign FPR), no promotion

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (main-agent implementation/verification run; no MiMo coding-subagent authorship claimed)

### What changed
* **E113 `E113_host_position_specific_scoring`** (NEGATIVE — pre-registered clean-protocol method test; no production promotion): added `experiments/E113_host_position_specific_scoring/exp_e113_host_position_specific_scoring.py`, raw `exp_e113_host_position_specific_scoring.json`, and `README.md`. Separate pre-registered test of Shamim et al. (2025), *Integrating system calls and position-specific scoring for enhanced anomaly detection in Internet of Things environments* (Computers & Security 158, 104613; https://doi.org/10.1016/j.cose.2025.104613), under the exact E104–E112 clean held-out-family protocol: 833 benign train only; all 4,372 `val_benign` for benign-only floors/calibration/threshold/evaluation; all 746 attacks across six families evaluation-only; **no attack labels** in PSS matrix fitting, row backgrounds, length thresholds, floors, interpolation or selection; deterministic seeds 0–3 repeat bit-identically.
* **Method and pre-registered gate:** fixed 350-symbol host syscall ID space `0..349`; content vectors are sorted distinct syscall IDs; PFM/PPM/PWM `= log10(PPM / row_count)` with training row-count background as in the paper's Fig. 2 example; structure PWM uses start-aligned positions up to max benign-train width `2948` (the unambiguous single-pass path); length thresholds `T(l)` are the minimum training PSS in each exact length group, linearly interpolated and endpoint-clamped; continuous margins `CAD = T_v(l_v) - PSS_v` (content), `SAD = T_s(l_s) - PSS_s` (structure), `CoAD = max(CAD, SAD)`; clean threshold = 99th percentile of benign validation margins (`>=`); paper-style rule flags `PSS < T(l)` (margin `> 0`, ties normal). The paper's `-inf` for zero-count cells is replaced by a benign-train-only finite floor (zero cells = minimum finite PWM; unseen symbol rows = minimum finite PWM − 1.0 log10 unit), the one disclosed numerical deviation. Primary gate is the same standalone rule as E104/E109: PASS iff CoAD macro AUROC > fresh unigram `0.7948576439762051`.
* **Results (committed main-agent run, CPU/NumPy, wall 8.0 s, deterministic):** fresh unigram matched E104 exactly (`0.7948576439762051`, `|diff|=0`, `matched=true`); seed repeats 0–3 are bit-identical. PRIMARY **CoAD macro AUROC 0.599174 ± 0.000000** (CAD **0.644082**, SAD **0.593626**), below fresh unigram `0.794858` by **−0.195684** (CAD −0.150776, SAD −0.201232) → `gate_passed=false`, **NEGATIVE**. CoAD macro PR-AUC 0.035445, calibrated TPR **0.00%** (0/746 attacks flagged at the 99th-percentile benign threshold), benign val FPR 1.0064%; CAD PR 0.042428 / cal-TPR 0.00% / benign FPR 1.6240% (ties), SAD PR 0.035290 / cal-TPR 0.00% / benign FPR 1.0064%. CoAD threshold `1377.000595`; CAD threshold `17.929223`. Per-family CoAD AUROC: Adduser 0.652343, Hydra_FTP 0.552999, Hydra_SSH 0.516896, Java_Meterpreter 0.649640, Meterpreter 0.590384, Web_Shell 0.632781.
* **Diagnostics and caveats:** paper-style training-min thresholds give CoAD 89.32% macro attack detection at **77.45% benign validation FPR** (3386/4372 benign val flagged; CAD 45.50%/17.29%, SAD 87.21%/75.87%), so they are not usable 1%-FPR evidence; this reflects the paper's different ten-fold-CV scenario, not a refutation of the published result. Finite-floor sensitivity shifts CoAD AUROC to 0.594646 (`-1`) / 0.612213 (`+1`), still far below unigram; raw `-PSS` macro AUROC CAD 0.188316, SAD/OR-max 0.501918. Model facts: content PWM 350×350 (150 seen symbols, 1,567 positive cells, min finite PWM −5.710226); structure PWM 350×2948 (150 seen symbols, 45,674 positive cells, min finite PWM −7.666219); 46 content length groups and 431 raw-trace length groups. Scope caveat: disclosed clean-protocol adaptation of the equations, not exact author-code replication (paper's optional average-length segmented structure path was underspecified and not used; ten-fold-CV split and 4,372-trace benign val pool differ). Same-split method test only; changes no earlier gate, promotes no model, leaves E104/E106/E107 failed gates and E109/E111 scopes unchanged, E112 remains PARTIAL; no shipped `detection/` or `capture/` code changed and no checkpoints written.
* **Docs/archive integration:** updated `experiments/README.md` archive count and scoreboard to 113 experiments / **42 PASS / 32 NEGATIVE / 15 PARTIAL / 8 WITHDRAWN / 8 CONTROL / 6 AUDIT / 1 BUG / 1 INFRA**, added E113 row; appended E113 to `experiments/ARCHIVE_SITE/data/part4.json` preserving prior entries, updated phase 7 lane in `build.py` to E96–E113, regenerated archive (**113 pages + index**, including `E113.html`; all page backlinks updated to "all 113"); updated `docs/HOST_PILLAR_RESEARCH.md` (E96–E113, literature table, key insights, section 3a, section 4m, recommendations) and `docs/report/Chapter_Model_Evaluation.md` (now **35 viva Q&A**, section 2.12, decisions/tables/limitations/evidence index/reproduce command) with E113 results and NEGATIVE verdict.

### Results and verification
* E113 formal run on DEEP-PC (CPU/NumPy): wall 8.0 s; JSON parse, gate fields (`verdict=NEGATIVE`, `gate_passed=false`), deterministic repeats and fresh-unigram E104 match validated. Full test suite after E113 integration on 2026-12-18: `.\venv\Scripts\python.exe -m pytest tests -q` → **48 passed** (no `data/`, `venv/` or `Knowledge/` committed; unrelated untracked `data/CSE-CIC-IDS2018/`, `data/CTU-13/`, `data/NetFlow/` and `detection/README.md` preserved).
* Host headline remains honest: network pillar positive (0.9996 ± 0.0001); E104 standalone-neural clean gate still failed; E105/E108 complementarity-only; E106/E107 NEGATIVE; E109 standalone ranking PASS with weak tail; E110/E111 fusion/plateau PASS around 0.864–0.865; E112 mixed PARTIAL; E113 published-method clean-protocol test NEGATIVE with no promotion.

## 2026-12-18 — E112 benign-training-size learning curve: mixed PARTIAL (subspace/VAE below material cutoff; fusion barely crosses then reverses), no promotion

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (main-agent implementation/verification run; no MiMo coding-subagent authorship claimed)

### What changed
* **E112 `E112_host_train_scale_curve`** (PARTIAL — pre-registered benign-training-size diagnostic only; mixed arm evidence; no production promotion): added `experiments/E112_host_train_scale_curve/exp_e112_host_train_scale_curve.py`, raw `exp_e112_host_train_scale_curve.json`, and `README.md`. Separate pre-registered diagnostic under the exact E104–E111 clean held-out-family protocol: nested benign-only prefixes of `np.random.default_rng(0).permutation(833)` at `n=104/208/417/625/833` (12.5%/25%/50.1%/75%/100% of 833 benign train); vocabulary pinned once from all 833 benign train traces (`V=150` + UNK = 151 columns) and held fixed across sizes so only example count varies; all 4,372 `val_benign` for benign-only state selection (first 2,186), calibration/thresholds/evaluation; all 746 attacks across six families evaluation only; **no attack labels** for training, subset selection, state selection, fusion fitting, or thresholds; seeds 0–3; population std `ddof=0`.
* **Arms and pre-registered gate:** Arm 1 deterministic E109 full-vocab `log1p`-density subspace fit on each subset; Arm 2 E111-recipe `LSTMVAE` at fixed `MAX_EPOCHS=240` with no early stopping (every seed 240/240 at every size); PRIMARY benign-ECDF rank-max `max(u_log, u_vae)` of same-size subspace and same-seed VAE, threshold = 99th percentile of fused benign val scores (`>=`). Material threshold: `417 -> 833` macro-AUROC delta `>= 0.01` marks an arm data-limited; PASS iff all three arms `< 0.01`, PARTIAL iff 1–2 arms `>= 0.01`, NEGATIVE iff all three arms `>= 0.01`. All doubling steps, last step, log2 slopes and 8-draw subspace sensitivity are secondary/non-deciding.
* **Results (committed main-agent run, CUDA torch `2.11.0+cu128`, wall 1196.8 s):** fresh unigram matched E104 exactly (`0.7948576439762051`, `|diff|=0`); full-size deterministic subspace matched E109 exactly (`0.8549288012655353`, `|diff|=0`). Curve (subspace / standalone 240-ep VAE / rank-max fusion macro AUROC): n=104 `0.841087 / 0.788288 ± 0.010658 / 0.844227 ± 0.002490`; n=208 `0.849640 / 0.815543 ± 0.008718 / 0.854802 ± 0.002517`; n=417 `0.849459 / 0.815521 ± 0.005833 / 0.853803 ± 0.001302`; n=625 `0.852528 / 0.820555 ± 0.001705 / 0.864817 ± 0.002895`; n=833 `0.854929 / 0.821528 ± 0.003213 / 0.863819 ± 0.001157`. Primary `417 -> 833` deltas: subspace **+0.005470** (`<0.01`), standalone VAE **+0.006008 ± 0.008184** (`<0.01`; per-seed +0.011182 / +0.003600 / −0.006135 / +0.015383), rank-max fusion **+0.010016 ± 0.001703** (per-seed +0.007386 / +0.010411 / +0.010124 / +0.012142), only **0.000016** over the `0.01` cutoff. One material-gain arm maps to **PARTIAL** (`gate_passed=false`); not a clean all-arm saturation PASS and not an all-arm data-limited NEGATIVE. Fusion full-size PR-AUC 0.121277 and calibrated TPR 7.62%; standalone VAE PR 0.136341/TPR 13.18%; subspace PR 0.102038/TPR 0.75%.
* **Honest non-monotonicity and caveats:** fusion's `417 -> 833` crossing is driven by a dip at `n=417` (`0.853803` below `n=208`'s `0.854802`); `n=625` fusion (`0.864817`) is already above `n=833` (`0.863819`), so last step `625 -> 833` is **−0.000998 ± 0.003628** (2/4 seeds negative). Other steps: `104 -> 208` subspace +0.008553, VAE +0.027255 ± 0.016362, fusion +0.010575 ± 0.002116; `208 -> 417` subspace −0.000181, VAE −0.000022 ± 0.013715, fusion −0.000998 ± 0.002123. Subspace 8-draw sensitivity means `0.848880 / 0.852762 / 0.852620 / 0.853705 / 0.854926`; mean `417 -> 833` delta **+0.002306 ± 0.002994** (6/8 draws positive). VAE/fusion used one pre-registered subset draw (subset-sampling variance unestimated); vocabulary pinning isolates example count by design; fixed 240 epochs avoids budget confounding but claims no per-size convergence. VAE best epochs: n=104 `207/233/198/214`, n=208 `177/171/191/206`, n=417 `145/221/180/138`, n=625 `126/102/185/110`, n=833 `200/153/93/206` (all 240/240). Curve rises mainly `104 -> 208`, then flattens/noise-dominates: more same-kind benign ADFA-LD traces are not supported as the main lever. Full-size VAE `0.821528` vs E111 committed `0.819509` (+0.002020) and fusion `0.863819` vs E111 `0.864535` (−0.000716, inside seed spread) reflect CUDA run-to-run non-determinism; E111's plateau/ceiling stands. Same-split diagnostic, not independent validation; E104/E105/E106/E107/E108/E109/E110/E111 remain their own prior results; no host model promoted; no shipped `detection/` or `capture/` code changed; no checkpoints written.
* **Docs/archive integration:** updated `experiments/README.md` archive count and scoreboard to 112 experiments / **42 PASS / 31 NEGATIVE / 15 PARTIAL / 8 WITHDRAWN / 8 CONTROL / 6 AUDIT / 1 BUG / 1 INFRA**, added E112 row; appended E112 to `experiments/ARCHIVE_SITE/data/part4.json` preserving prior entries, updated phase 7 lane in `build.py` to E96–E112, regenerated archive (**112 pages + index**, including `E112.html`; all page backlinks updated to "all 112"); updated `docs/HOST_PILLAR_RESEARCH.md` (E96–E112, section 4l, recommendations/caveats) and `docs/report/Chapter_Model_Evaluation.md` (now **34 viva Q&A**, section 2.11, decisions/tables/limitations/evidence index/reproduce command) with E112 results and `PARTIAL` verdict.

### Results and verification
* E112 run on DEEP-PC (CUDA, torch `2.11.0+cu128`): wall 1196.8 s; JSON parse, summary mean/std, reproducibility matches (unigram/E104 and full-size subspace/E109 exact) and pre-registered gate fields validated (`verdict=PARTIAL`, `gate_passed=false`, material gain only `fusion_primary_rank_max=true` for primary contrast). Full test suite after E112 integration on 2026-12-18: `.\venv\Scripts\python.exe -m pytest tests -q` → **48 passed** (no `data/`, `venv/` or `Knowledge/` committed; unrelated untracked data and `detection/README.md` preserved).
* Host headline remains honest: network pillar positive (0.9996 ± 0.0001); E104 standalone-neural clean gate still failed; E105/E108 complementarity-only; E106/E107 NEGATIVE; E109 standalone ranking PASS with weak tail; E110 fusion PASS with tail below VAE; E111 fusion/plateau PASS plateau around 0.864–0.865; E112 benign-training-size curve is mixed PARTIAL with diminishing returns and no promotion.

## 2026-12-18 — E111 fixed-240-epoch VAE plateau check: fusion/plateau PASS, ranking ceiling around 0.864–0.865, marginal gain within noise

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (main-agent implementation/verification run; no MiMo coding-subagent authorship claimed)

### What changed
* **E111 `E111_host_vae_budget_plateau`** (PASS — fusion/plateau check only; marginal gain over E110 within seed noise; no production promotion): added `experiments/E111_host_vae_budget_plateau/exp_e111_host_vae_budget_plateau.py`, raw `exp_e111_host_vae_budget_plateau.json`, and `README.md`. Separate pre-registered clean-protocol follow-up under the exact E104–E110 held-out-family protocol (833 benign train; all 4,372 `val_benign` for benign-only selection/calibration/evaluation; all 746 attacks across six families; no attack labels for training, state selection, fusion fitting, plateau checks or thresholds; seeds 0–3; population std `ddof=0`).
* **Arms and pre-registered gate:** Arm 1 is the deterministic E109 full-vocabulary `log1p`-density subspace (`V=150` + UNK = 151, counts → `log1p` → row-sum normalisation, `BenignSubspaceAnomalyDetector(n_components=8)`, matched `|diff|=0`); Arm 2 is the same E108/E110-recipe `LSTMVAE` with fixed `MAX_EPOCHS=240` and no early stopping (all seeds `240/240`; deterministic benign-val CE on first 2,186 benign val traces, strict best restore, deterministic μ evaluation). PRIMARY remains benign-ECDF rank-max `max(u_log, u_vae)` fitted on all 4,372 benign val scores only, threshold = 99th percentile of fused benign scores (`>=`). Gate required ALL FOUR: (a) fusion mean > E110 committed rank-max `0.864336867360532`; (b) > E109 `0.8549288012655353`; (c) > same-run standalone 240-epoch VAE mean; (d) `plateau_verified`: all seeds complete 240/240 AND every seed's best benign-val CE epoch <=209 (no new benign-val CE minimum in final 30 epochs, 210–239). Secondary fusions exploratory and non-deciding.
* **Results (committed main-agent run, CUDA torch `2.11.0+cu128`, wall 497.0 s):** fresh unigram and E109 matched their committed references (`|diff|=0`, `matched=true`). Same-run standalone 240-epoch VAE macro AUROC **0.819509 ± 0.002491**, macro PR-AUC 0.127123 ± 0.007098, TPR@1% FPR 10.79% ± 3.01%, calibrated TPR 10.84% ± 2.93%, benign FPR 1.0121% ± 0.0099%, threshold 3.757107 ± 0.038359, best benign-val CE 1.203895 ± 0.009394; best epochs **156/152/154/113**, gaps to 239 ceiling **83/87/85/126**, every seed ran **240/240**, final-30-epoch minimum CE above each seed's best CE → `plateau_verified=true`. PRIMARY rank-max fusion macro AUROC **0.864535 ± 0.001158** (per-seed 0.865879 / 0.864775 / 0.864801 / 0.862683; deltas vs E110 constant +0.001543 / +0.000438 / +0.000464 / −0.001653), macro PR-AUC 0.115247 ± 0.005479, TPR@1% FPR 6.14% ± 2.16%, calibrated TPR 6.40% ± 2.08%, benign FPR 1.0236% ± 0.0297%, threshold 0.995091 ± 0.000083. Gate: beats E110 by **+0.000198**, E109 by **+0.009606**, same-run VAE by **+0.045026**, plateau verified → `fusion_passed_abc=true`, `gate_passed=true`. Per-family fusion mean AUROC: Adduser 0.873664, Hydra_FTP 0.877770, Hydra_SSH 0.866761, Java_Meterpreter 0.848808, Meterpreter 0.832450, Web_Shell 0.887757. Exploratory secondaries: rank-average 0.858841 (PR 0.137130, TPR 9.62%), noisy-or 0.863481 (PR 0.131542, TPR 8.85%), weighted-tail 80/20 0.814660 (TPR 9.96%), weighted-tail 95/05 0.817189 (PR 0.124497, TPR 10.84%), raw z-sum 0.834974 (TPR 1.83%).
* **Honest ceiling/scope:** the +0.000198 gain over E110 is well inside the E111 fusion seed spread (`0.001158`) and mixed per seed; standalone 240-epoch VAE (0.819509) is flat vs E108 (0.819245) and below E110 (0.821198). All seeds plateaued at least 83 epochs before the ceiling, identifying a same-split **ranking plateau/ceiling** around 0.864–0.865 macro AUROC for this arm/fusion family — not a robust new tier. Fusion PR-AUC 0.115247 and calibrated TPR 6.40% still trail the standalone VAE (0.127123, 10.84%). Plateau uses benign-val CE on the same split only, not independent generalization. E107 remains NEGATIVE; E104/E105/E106/E108/E109/E110 remain their own prior results; no host model is promoted, and further epoch/fusion-rule/threshold tuning on this same split is not justified. No shipped `detection/` or `capture/` code changed; no checkpoints written.
* **Docs/archive integration (grouped E109–E111 integration):** updated `experiments/README.md` count/scoreboard to 111 experiments / 42 PASS / 31 NEGATIVE / 14 PARTIAL / 8 WITHDRAWN / 8 CONTROL / 6 AUDIT / 1 BUG / 1 INFRA; added E109, E110 and E111 to `experiments/ARCHIVE_SITE/data/part4.json`, updated phase 7 lane in `build.py` to E96–E111, regenerated archive (`111 pages + index`, including `E109.html`, `E110.html`, `E111.html`); updated `docs/HOST_PILLAR_RESEARCH.md` and `docs/report/Chapter_Model_Evaluation.md` (now 33 viva Q&A, sections 2.8–2.10, decisions/tables/limitations/evidence index) with E109–E111 results and caveats.

### Results and verification
* E111 run on DEEP-PC (CUDA, torch `2.11.0+cu128`): wall 497.0 s; JSON parse, summary mean/std and all gate fields validated (`plateau_verified=true`, `gate_passed=true`). Full test suite on 2026-12-18: `.\venv\Scripts\python.exe -m pytest tests -q` → **48 passed** (no `data/`, `venv/` or `Knowledge/` committed).
* Host headline remains honest: network pillar positive (0.9996 ± 0.0001); E104 standalone-neural clean gate still failed; E105/E108 complementarity-only; E106/E107 NEGATIVE; E109 standalone ranking PASS with weak tail; E110 fusion PASS with tail below VAE; E111 fusion/plateau PASS shows ranking ceiling plateau; no host model promoted.

## 2026-12-18 — E110 log-density + fixed-120-epoch VAE rank-max fusion: fusion PASS, tail below standalone VAE

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (main-agent implementation/verification run; no MiMo coding-subagent authorship claimed)

### What changed
* **E110 `E110_host_fusion_logdensity`** (PASS — fusion/complementarity only; not a standalone-neural pass, no convergence claim, no promotion): added `experiments/E110_host_fusion_logdensity/exp_e110_host_fusion_logdensity.py`, raw `exp_e110_host_fusion_logdensity.json`, and `README.md`. Separate pre-registered clean-protocol follow-up under the exact E104–E109 held-out-family protocol (833 benign train; all 4,372 `val_benign` for benign-only selection/calibration/evaluation; all 746 attacks across six families; no attack labels for training, state selection, fusion fitting or thresholds; seeds 0–3; population std `ddof=0`).
* **Arms and pre-registered gate:** Arm 1 is the deterministic E109 full-vocabulary `log1p`-density subspace (matched `|diff|=0`); Arm 2 is a same-run E107/E108-recipe `LSTMVAE` (pinned vocab, `max_len=200`, batch 32, Adam `lr=1e-3`, fixed 30-epoch beta ramp) at a fixed `MAX_EPOCHS=120` with no early stopping and deterministic μ evaluation. Per-arm benign-ECDF midranks fitted on all 4,372 benign val scores only; PRIMARY = rank-max `max(u_log, u_vae)`, threshold = 99th percentile of fused benign scores (`>=`). Gate PASS iff fusion mean macro AUROC > E109 committed `0.8549288012655353`, > same-run standalone VAE mean, and > E108 committed rank-max `0.8599427758`. Five secondary fusion rules were exploratory and could not decide the verdict.
* **Results (committed main-agent run, CUDA torch `2.11.0+cu128`, wall 259.3 s):** fresh unigram matched E104 (`|diff|=0`, `matched=true`). Standalone fixed-120-epoch VAE macro AUROC **0.821198 ± 0.001696**, PR-AUC 0.124339 ± 0.006567, TPR@1% FPR 11.70% ± 1.75%, calibrated TPR 11.73% ± 1.78%, benign FPR 1.0121% ± 0.0099%, threshold 3.666417 ± 0.016311; all seeds 120/120, best epochs **116/119/119/116** (two at the literal 119 edge — fixed-budget diagnostic only, no convergence claim). PRIMARY rank-max fusion macro AUROC **0.864337 ± 0.002096** (per-seed 0.864853 / 0.865457 / 0.866231 / 0.860807), PR-AUC 0.114537 ± 0.004100, TPR@1% FPR 6.29% ± 1.39%, calibrated TPR 6.43% ± 1.42%, benign FPR 1.0236% ± 0.0297%, threshold 0.995091 ± 0.000083. Gate: beats E109 by **+0.009408**, same-run VAE by **+0.043138**, E108 by **+0.004394** → `gate_passed=true`. Per-family fusion mean AUROC: Adduser 0.874929, Hydra_FTP 0.876945, Hydra_SSH 0.865882, Java_Meterpreter 0.848585, Meterpreter 0.833328, Web_Shell 0.886353 (beats standalone VAE all six; beats E109 only Hydra_FTP/Hydra_SSH/Web_Shell). Exploratory secondaries: rank-average 0.861243 (PR 0.127356, TPR 5.11%), noisy-or 0.863495 (PR 0.125817, TPR 8.82%), weighted-tail 80/20 0.815644 (TPR 10.99%), weighted-tail 95/05 0.819099 (PR 0.122061, TPR 11.76%), raw standardized sum 0.837112 (TPR 1.19%).
* **Honest scope/caveats:** rank-max fusion beats all gate references on macro ranking, but fusion PR-AUC 0.114537 and calibrated TPR 6.43% still trail the same-run standalone VAE (0.124339, 11.73%). It is a fusion-only PASS, not a standalone-neural pass, VAE convergence, or production promotion; fixed-120 budget has two seeds at the literal 119 edge and makes no convergence claim. E104/E105/E106/E107/E108/E109 remain unchanged; E110 is a same-split follow-up. No shipped `detection/` or `capture/` code changed; no checkpoints written.

### Results and verification
* E110 run on DEEP-PC (CUDA, torch `2.11.0+cu128`): wall 259.3 s; JSON parse, summary mean/std and all gate fields validated. Full test suite on 2026-12-18: `.\venv\Scripts\python.exe -m pytest tests -q` → **48 passed**.
* Integration verified with E109–E111 archive regeneration (`111 pages + index`) and documentation updates recorded under the E111 entry above.

## 2026-12-18 — E109 deterministic full-vocabulary log1p-density subspace: standalone ranking PASS, calibrated TPR only 0.75%

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (main-agent implementation/verification run; no MiMo coding-subagent authorship claimed)

### What changed
* **E109 `E109_host_logdensity_subspace`** (PASS — standalone ranking only; weak tail recall; same-split exploratory-origin follow-up; no promotion): added `experiments/E109_host_logdensity_subspace/exp_e109_host_logdensity_subspace.py`, raw `exp_e109_host_logdensity_subspace.json`, and `README.md`. Separate deterministic test under the exact E104–E108 clean held-out-family protocol (833 benign train; all 4,372 `val_benign` for benign-only calibration/evaluation; all 746 attacks across six families; no attack labels for feature fitting, detector fitting or thresholds; seeds 0–3 repeat bit-identically).
* **Feature/detector recipe:** benign-train pinned full syscall-name vocabulary (`V=150` + UNK = 151 columns), per-trace counts → `log1p` → row-sum normalisation, `BenignSubspaceAnomalyDetector(n_components=8, metric='mse')` fitted on benign train only; threshold = 99th percentile of all 4,372 benign val scores, detection `>=`. Pre-registered standalone rule: mean macro AUROC > fresh unigram `0.7948576439762051`.
* **Results (committed main-agent run, CPU deterministic, wall 7.0 s):** fresh unigram matched committed E104 (`|diff|=0`, `matched=true`). E109 macro AUROC **0.854929 ± 0.000000** (zero spread is deterministic repetition, not four stochastic draws), macro PR-AUC 0.102038, calibrated TPR **0.75%** (0.7517%, below unigram 1.28%), benign FPR 1.0064%, threshold 0.003506. Gate: `0.854929 > 0.794858` (`+0.060071`) → `gate_passed=true`. Per-family AUROC beats unigram on all six families: Adduser 0.899779 vs 0.888363, Hydra_FTP 0.816251 vs 0.697203, Hydra_SSH 0.796098 vs 0.646849, Java_Meterpreter 0.878007 vs 0.864148, Meterpreter 0.862232 vs 0.843846, Web_Shell 0.877206 vs 0.828737.
* **Provenance/caveats:** feature family identified in exploratory same-split diagnostics after E108; transform, `k=8` and gate fixed before formal deterministic run. Exploratory k sweep `4/6/8/10/12/14/16` gave 0.851821 / 0.850080 / 0.854929 / 0.856282 / 0.859720 / 0.853529 / 0.841587; `k=12` had TPR 4.12% but post-hoc switching is rejected. Controls top-50-frequency vocab 0.860792, sqrt density 0.847730, raw unnormalised log1p 0.710389 were exploratory only. E109 PR-AUC 0.102038 remains below standalone E108 VAE 0.121996; calibrated TPR 0.75% trails unigram 1.28%, so this is ranking evidence only, same-split follow-up not independent validation, and no model is promoted. E104/E106/E107 remain NEGATIVE; no production code/checkpoints changed.

### Results and verification
* E109 run on DEEP-PC (CPU deterministic): wall 7.0 s; JSON parse and gate fields validated. Full test suite on 2026-12-18: `.\venv\Scripts\python.exe -m pytest tests -q` → **48 passed**.
* Integration verified with E110/E111 docs/archive updates recorded above; no `data/`, `venv/` or `Knowledge/` committed.

## 2026-12-17 — E108 rank-max host fusion beats unigram, standalone VAE and E105, complementarity PASS

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (E108 script implemented with MiMo V2.6 `opencode/mimo-v2.6-flash-free` coding sub-agent; reviewed, run and documented by main agent)

### What changed
* **E108 `E108_host_fusion_rankmax`** (PASS — rank-max fusion complementarity only, with operating-point caveat): added `experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.py`, raw `exp_e108_host_fusion_rankmax.json`, and `README.md`. Separate pre-registered clean-protocol follow-up to E105 under the identical E104/E105/E106/E107 held-out-family protocol (833 benign train; all 4,372 `val_benign` for benign-only selection/calibration/evaluation; all 746 attacks across six families; no attack labels for training, state selection, fusion fitting or thresholds; seeds 0–3; mean ± ddof=0 std).
* **Arms and fusion:** fresh unigram 50-D subspace baseline (bit-identical to E104, `|diff|=0.0`, `matched=true`); E107-recipe `LSTMVAE` (syscall-name tokens, `max_len=200`, batch 32, Adam `lr=1e-3`, fixed 30-epoch beta ramp) run to a **fixed** `MAX_EPOCHS=120` with **no early stopping** (every seed 120/120; best state by lowest benign-val reconstruction CE on first 2,186 benign val traces, restored; deterministic μ evaluation). Per arm, benign-empirical-CDF midranks fitted on all 4,372 benign val scores only; **PRIMARY fusion = rank-max** `max(u_uni, u_vae)`, threshold = 99th percentile of fused benign val scores, `>=`. Pre-registered gate required fused 4-seed mean macro AUROC > fresh unigram 0.794858, > same-run standalone VAE mean, and > E105's committed rank-average fusion 0.833466 (loaded from E105 JSON). Secondary exploratory rank-average, noisy-or and Fisher fusions could not decide the verdict.
* **Results (committed main-agent run, CUDA torch 2.11.0+cu128, wall 901.9 s):** standalone VAE macro AUROC **0.819245 ± 0.006719** (per-seed 0.810716/0.814735/0.824655/0.826874), PR-AUC 0.121996 ± 0.006201, calibrated TPR 10.67% ± 2.09%; best epochs **108/112/118/101**, all runs 120/120; budget status diagnostic only, not a convergence claim. **PRIMARY rank-max fusion macro AUROC 0.859943 ± 0.001724** (per-seed 0.861437/0.858857/0.861788/0.857689), beating fresh unigram 0.794858 (+0.065085), standalone VAE 0.819245 (+0.040698), and E105 0.833466 (+0.026477) → all three conditions true, **`gate_passed=true`**. Fusion PR-AUC 0.106996 ± 0.003322, calibrated TPR 6.03% ± 1.99%, benign val FPR 1.0064%, threshold 0.995157 ± 0.000014. Secondary: rank-average 0.842711 ± 0.005768, noisy-or 0.849893 ± 0.002121, Fisher 0.849893 ± 0.002121 (monotone-equivalent to noisy-or here). Per-family rank-max mean AUROC: Adduser 0.8673, Hydra_FTP 0.8698, Hydra_SSH 0.8570, Java_Meterpreter 0.8666, Meterpreter 0.8228, Web_Shell 0.8763.
* **Honest scope/caveats:** rank-max fusion clears all three ranking gate conditions and beats unigram/E105 on PR-AUC and calibrated TPR, but its PR-AUC 0.1070 and calibrated TPR 6.03% remain below the standalone VAE (0.1220, 10.67%). It is a ranking/complementarity PASS only, not a standalone-neural clean-gate pass and not production promotion; E104/E105/E106/E107 remain unchanged (E107 stays NEGATIVE, and E108's fixed-120-budget arm does not claim convergence). Same-split follow-up to E105 (rank-max motivated by E105's documented tail-dilution caveat and pre-run exploratory rule diagnostics), not independent validation on unseen data. No shipped `detection/` or `capture/` code changed; no checkpoints written.
* **Docs/archive integration:** updated `experiments/README.md` count/scoreboard to 108 experiments / 39 PASS / 31 NEGATIVE; added E108 to `experiments/ARCHIVE_SITE/data/part4.json`, updated phase 7 lane in `build.py` to E96–E108, regenerated archive `index.html` and E108 page; updated `docs/HOST_PILLAR_RESEARCH.md` and `docs/report/Chapter_Model_Evaluation.md` (now 30 viva Q&A) with E108 results, gate and caveats.

### Results and verification
* E108 run on DEEP-PC (CUDA, torch 2.11.0+cu128): wall 901.9 s; fresh unigram bit-identical to E104 (`|diff|=0.0`, `matched=true`); JSON parse, summary mean/std and `gate_passed=true` validated. Full test suite on 2026-12-17: `python -m pytest tests -q` → **48 passed** (no `data/`, `venv/` or `Knowledge/` committed).
* Host headline remains honest: network positive (0.9996 ± 0.0001); standalone-neural clean gate E104 still failed; E105 complementarity PASS; E106/E107 NEGATIVE; E108 rank-max fusion complementarity PASS at 0.8599 with fixed-FPR TPR caveat; no host model promoted.

## 2026-12-17 — E107 epoch-resolution LSTM-VAE: numeric mean beats unigram but budget does not converge, NEGATIVE

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (E107 implemented with MiMo V2.6 `opencode/mimo-v2.6-flash-free` coding sub-agent; reviewed, re-run and documented by main agent)

### What changed
* **E107 `E107_host_lstm_vae_epoch_resolution`** (NEGATIVE — pre-registered convergence gate NOT met): added `experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.py`, raw `exp_e107_host_lstm_vae_epoch_resolution.json`, and `README.md`. Separate pre-registered follow-up to E106 under the identical E104/E106 clean held-out-family protocol (833 benign train; all 4,372 `val_benign` for benign-only selection/calibration/evaluation; all 746 attacks across 6 families; deterministic reconstruction CE over first 2,186 benign val traces; deterministic μ evaluation; threshold = 99th percentile of all 4,372 benign val scores, `>=`; seeds 0–3; mean ± ddof=0 std).
* **Pre-registered arm and gate:** same `LSTMVAE` recipe with the E106 30-epoch beta ramp fixed for every epoch (`β = 0.5·min(1,(ep+1)/15)`), up to `MAX_EPOCHS=120` with bounded early stopping (`PATIENCE=15`, `MIN_DELTA=0.001`); best state restored before scoring. Gate required **both** all 4 seeds early-stopping before 120 (`converged_budget`) **and** 4-seed mean macro AUROC > fresh unigram 0.7948576439762051. E104/E105/E106 untouched; no model promoted.
* **Results (committed main-agent verification run, CUDA torch 2.11.0+cu128, wall 242.4 s):** LSTM-VAE mean macro AUROC **0.819835 ± 0.004947** (per-seed 0.812444 / 0.818695 / 0.822430 / 0.825771), above fresh unigram 0.794858 (+0.024977); macro PR-AUC 0.125773 ± 0.002683; macro calibrated TPR 10.96% ± 1.18%; benign val FPR 1.0121% ± 0.0099%; threshold 3.667159 ± 0.049365; best benign-val CE 1.218945 ± 0.012162. Best epochs **108 / 79 / 85 / 118**; epochs run **120 / 95 / 101 / 120**; only seeds 1 and 2 early-stopped (at runs 95 and 101). Seeds 0 and 3 ran 120/120 with patience still below 15, so `converged_budget=false`, `grid_edge_truncated=true`, `mean_exceeds_unigram=true`, `primary_passed=true`, **`gate_passed=false`**. Best epochs are interior (no literal 119 edge), but the pre-registered truncation definition is any seed not early-stopping before the ceiling. Per-family mean AUROC: Adduser 0.7828, Hydra_FTP 0.8705, Hydra_SSH 0.8605, Java_Meterpreter 0.7984, Meterpreter 0.7569, Web_Shell 0.8501.
* **Run-to-run note:** MiMo first run gave mean 0.818013 ± 0.003181 with 2/4 early-stopped (seeds 2 and 3; best epochs 116/118/96/103; runs 120/120/112/119); the committed JSON is the main-agent verification rerun above. Verdict unchanged across both runs (mean > unigram, budget not converged → gate failed).
* **Scope/caveat:** E107's numeric mean is a truncated-budget estimate and must not be quoted as a clean gate pass; E104 remains the authoritative historical clean gate (`gate_passed=false`), E106 remains NEGATIVE, and no host model is promoted. E101's split-protocol 0.8258 remains a different protocol. No shipped `detection/` or `capture/` code changed.
* **Docs/archive integration:** updated `experiments/README.md` TOC/scoreboard to 107 experiments / 38 PASS / 31 NEGATIVE; added E107 to `experiments/ARCHIVE_SITE/data/part4.json`, updated phase 7 lane in `build.py` to E96–E107, regenerated archive `index.html` and E107 page; updated `docs/HOST_PILLAR_RESEARCH.md` and `docs/report/Chapter_Model_Evaluation.md` (now 29 viva Q&A) with E107 results, gate failure and evidence index.

### Results and verification
* E107 run on DEEP-PC (CUDA, torch 2.11.0+cu128): wall 242.4 s; fresh unigram bit-identical to E104 (`|diff|=0.0`, `matched=true`); JSON parse and summary mean/std validated. Full test suite on 2026-12-17: `python -m pytest tests -q` → **48 passed** (no `data/`, `venv/` or `Knowledge/` committed).
* Host headline unchanged: network pillar positive (0.9996 ± 0.0001); host standalone neural gate remains failed; E105 complementarity-only (0.8335); E106 negative; E107 NEGATIVE (mean > baseline, budget truncated).

## 2026-12-17 — Unblock Person D: callable 128-D host scoring seam + measured dashboard snapshot

**Author:** Deep (Person B — Detection Modeling), integrated on `main`

### What changed
* **`detection/host_scoring.py`** adds the callable scoring contract requested in `docs/REQUEST_TO_PERSON_B.md` §4:
  `score_host_vector(vector_128d, checkpoint_path=None) -> {"anomaly_score": float, "threshold": float, "flagged": bool}`. Validates a finite `(128,)` vector, loads model + scaler + calibrated threshold from `detection/host_autoencoder_128d.pt`, refuses checkpoints missing 128-D/threshold/model/scaler metadata, and flags with strict `score > threshold` (matches `detection/train_host_128d.py` and `harness/run_host_evasion.py`).
* **Documented resolution for Person D:** updated `docs/REQUEST_TO_PERSON_B.md` status from BLOCKED to RESOLVED/UNBLOCKED with §5 delivery detail and the explicit caveat that E104 clean gate remains failed (reference/evaluation use only, not production promotion). Added a 2026-12-17 resolution note to `docs/WEEK6_HARNESS_EVASION.md`.
* **Dashboard snapshot refreshed from measured outputs:** fixed `harness/build_dashboard_snapshot.py`'s stale header comment (no longer claims host model pending) and regenerated `dashboard/sampleData.js`. Kill-chain alerts now carry the measured whole-trace host score `0.192862` vs threshold `0.241245` → NOT flagged (per-stage scores remain explicitly staged) and the two network evasion entries reflect the current `m5b_evasion.csv` measurements.
* **Tests:** added `tests/test_host_scoring.py` (canonical seam score matches harness CSV; shape/finite validation; threshold metadata refusal and strict-greater-than boundary).

### Results and verification
* Standalone probe on `harness/results/host_attack_story_trace.jsonl` with checkpoint vocab: `anomaly_score=0.19286182522773743`, `threshold=0.2412448674440384`, `flagged=False` — bit-identical to `harness/results/host_evasion_results.csv`.
* Full suite on 2026-12-17: `python -m pytest tests -q` → **48 passed** (3 new). No host model promotion; E104 gate remains failed and earlier E104/E105/E106 results are unchanged.

## 2026-12-17 — Clean-gate LSTM-VAE (E106): 20-epoch primary fails; 30-epoch sensitivity passes numerically but is non-deciding and edge-truncated

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (E106 implemented with MiMo V2.6 `opencode/mimo-v2.6-flash-free` coding sub-agent; reviewed, re-run and documented by main agent)

### What changed
* **E106 `E106_host_lstm_vae_clean_gate`** (NEGATIVE, primary gate NOT met): added `experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.py`, raw `exp_e106_host_lstm_vae_clean_gate.json`, and `README.md`. Separate pre-registered clean-protocol test under the exact E104 held-out-family protocol (833 benign train; all 4,372 `val_benign`; all 746 attacks across 6 families; benign-only epoch selection on first 2,186 benign val traces by lowest mean reconstruction CE; threshold 99th percentile of all 4,372 benign val scores, `>=`; deterministic μ evaluation; seeds 0-3; mean ± ddof=0 std). Does not modify E104 or E105.
* **Pre-registered arms:** PRIMARY = 20-epoch LSTM-VAE budget-matched to E104 Option B and decides the gate (`mean macro AUROC > fresh unigram 0.7948576439762051`); SECONDARY = 30-epoch sensitivity (E101 budget), cannot decide the verdict. Fresh unigram reproduced bit-identically to E104 (`|diff|=0`, `matched=true`).
* **Results (committed run, CUDA torch 2.11.0+cu128, wall 110.6 s):** PRIMARY 20-epoch macro AUROC **0.787286 ± 0.008286** (per-seed 0.798580 / 0.787776 / 0.787616 / 0.775172), below unigram 0.794858 (deficit −0.007572) and below E104 plain LSTM AE 0.791779 ± 0.009721; macro PR-AUC 0.100730 ± 0.009015; macro calibrated TPR 5.95% ± 2.86%; benign FPR 1.0064%; best epochs 19/20 in 4/4 seeds (grid edge). `primary_passed=false`, `gate_passed=false`.
* **Secondary sensitivity:** 30-epoch macro AUROC **0.804889 ± 0.006526** (per-seed 0.812201 / 0.808504 / 0.804121 / 0.794730), above unigram (+0.010031), macro PR-AUC 0.119890 ± 0.005823, calibrated TPR 11.66% ± 2.09%; but pre-registered sensitivity-only and best epochs 29/30 in 4/4 seeds (grid edge, truncated budget) → cannot decide and is not a gate pass.
* **Run-to-run note:** first run gave PRIMARY 0.786262 ± 0.006092 and SECONDARY 0.806090 ± 0.009092; committed JSON is the main-agent verification run above. Verdict unchanged; README documents both.
* **Scope/caveat:** E104 remains authoritative and `gate_passed=false`; E106 is a new clean-protocol test of a new candidate arm, does not retroactively change E104, and promotes no host model. E101's split-protocol 0.8258 is pooled test AUROC with attack-labelled epoch selection and must not be quoted as a clean held-out gate result. No shipped `detection/` or `capture/` code changed.
* **Docs/archive integration:** updated `experiments/README.md` TOC/scoreboard to 106 experiments / 38 PASS / 30 NEGATIVE; added E106 to `experiments/ARCHIVE_SITE/data/part4.json`, updated phase 7 lane in `build.py` to E96–E106, regenerated `index.html` and E01-E106 pages (106 pages + index); updated `docs/HOST_PILLAR_RESEARCH.md` and `docs/report/Chapter_Model_Evaluation.md` (now 28 viva Q&A) with the E106 result, caveat and evidence index.

### Results and verification
* E106 run on DEEP-PC (CUDA, torch 2.11.0+cu128): wall 110.6 s; JSON parse and summary mean/std validated; fresh unigram bit-identical to E104. Full test suite on 2026-12-17: `python -m pytest tests -q` → **45 passed** (no `data/`, `venv/` or `Knowledge/` committed).
* Host headline unchanged: network pillar remains positive (0.9996 ± 0.0001); host standalone neural gate remains failed (E104; E106 primary also fails); E105 remains complementarity-only (0.8335 macro AUROC) and E106 is negative at primary.

## 2026-12-17 — Host complementarity fusion (E105): unigram + LSTM rank-average beats baseline; standalone E104 gate remains failed

**Author:** Deep (Person B — Detection Modeling), integrated on `main` (E105 implemented with MiMo V2.6 `opencode/mimo-v2.6-flash-free` coding sub-agent; reviewed, re-run and documented by main agent)

### What changed
* **E105 `E105_host_fusion`** (PASS, complementarity only): added `experiments/E105_host_fusion/exp_e105_host_fusion.py`, raw `exp_e105_host_fusion.json`, and `README.md`. Same E104 clean held-out-family protocol (833 benign train; all 4,372 `val_benign` for benign-only selection/calibration/eval; all 746 attacks across 6 families; thresholds = 99th percentile benign val, `>=`; seeds 0-3; mean ± ddof=0 std).
* **Primary pre-registered rule:** equal-weight benign-empirical-CDF midrank average fitted per seed on all 4,372 benign validation scores only; no attack labels for epoch selection, fusion fitting, or threshold. Secondary Fisher combination exploratory only (cannot decide verdict). Benign-only trace-length control diagnostic only.
* **Results (committed run, CUDA torch 2.11.0+cu128, wall 69.0 s):** fresh unigram macro AUROC **0.7948576439762051** (bit-identical to E104); standalone LSTM AE **0.795357 ± 0.007068** (E104 0.791779 ± 0.009721; |diff| 0.003578 within 0.01 pre-registered tolerance). Primary rank-average fusion **0.833466 ± 0.003891** vs unigram 0.794858; per-seed 0.837445 / 0.836596 / 0.832110 / 0.827713 (all above baseline); delta **+0.038608 ± 0.003891**, 95% t-CI **[+0.032417, +0.044800]** (n=4); macro PR-AUC 0.102188 ± 0.003708; calibrated TPR 4.61% ± 0.11%; benign FPR 1.0178% ± 0.0198%. Secondary Fisher 0.843523 ± 0.003509 (exploratory). Trace-length control 0.568153. `gate_passed=true` for the complementarity rule only.
* **Scope/caveat:** E105 does **not** change E104's failed standalone-neural gate (`gate_passed=false`; E104 LSTM 0.791779 < unigram 0.794858) and promotes no host model. Ranking improves, but calibrated TPR (4.61%) is below standalone LSTM (7.47%) and PR-AUC (0.1022) is slightly below LSTM (0.1046); rank averaging dilutes single-arm tail detections. Per-family fusion beats unigram on Hydra_FTP/Hydra_SSH/Web_Shell but remains below on Adduser/Java_Meterpreter/Meterpreter.
* **Run-to-run note:** CUDA LSTM training is not bit-reproducible; an earlier run of the same script gave LSTM 0.791875 ± 0.006866 and primary fusion 0.830393 ± 0.003691; committed JSON is the later run. Conclusion unchanged; README records both.
* **Docs/archive integration:** updated `experiments/README.md` TOC/scoreboard to 105 experiments / 38 PASS; added E105 to `experiments/ARCHIVE_SITE/data/part4.json`, updated phase 7 lane in `build.py`, regenerated `index.html` and E01-E105 pages (105 pages + index); updated `docs/HOST_PILLAR_RESEARCH.md` and `docs/report/Chapter_Model_Evaluation.md` (now 27 viva Q&A) with the E105 complementarity result, caveat and evidence index. No shipped `detection/` or `capture/` code changed.

### Results and verification
* E105 run on DEEP-PC (CUDA, torch 2.11.0+cu128): wall 69.0 s; JSON parse validated. Full test suite on 2026-12-17: `python -m pytest tests -q` → **45 passed** (split `.npy` artifacts regenerated locally in gitignored `data/splits/`; no `data/`, `venv/` or `Knowledge/` committed).
* Host headline unchanged: network pillar remains positive (0.9996 ± 0.0001); host standalone neural gate remains failed; E105 adds evidence of two-arm complementarity (0.8335 macro AUROC) only.

## 2026-12-16 — Host pillar rebuilt from scratch (E96-E104), clean held-out gate honest negative; Week 12 model chapter

**Author:** Deep (Person B — Detection Modeling), integrated on `main`

### What changed
* **Feature/integrity corrections before retraining.** Reverted the branch-added ADFA-LD derived-context heuristic in `capture/host_feature_extractor.py` back to the frozen constant defaults (ADFA-LD has no process/arg/return/timing context). Rebuilding splits reproduced every tracked `data/splits/host_splits_manifest.json` SHA-256 hash exactly. Fixed `HostScaler.transform` device handling for CUDA. Restored `HostAutoencoder` default `bottleneck=8` to match its docstring/legacy checkpoints; E96/E104 pass bottleneck 4 explicitly. `harness/run_host_evasion.py` now generates its markdown interpretation dynamically from `evaluate()` instead of hardcoding the verdict.
* **E96 `E96_host_sae_128d`** (NEGATIVE / reference): 4 seeds x bottleneck 4/8 under the frozen 128-D contract, benign-train-pinned vocabulary, best-state restore, threshold = 99th percentile of benign validation scores. Bottleneck 4: val AUROC 0.7262 ± 0.0061, test 0.7448 ± 0.0062, threshold 0.2423 ± 0.0017, test benign FPR 1.21% ± 0.07%, attack recall 0.27% (1/374). Bottleneck 8: test 0.7490 ± 0.0020, no meaningful gain. Regenerated per-seed checkpoints and canonical `detection/host_autoencoder_128d.pt` (seed 0, threshold 0.241245).
* **E97 `E97_host_baselines_128d`** (NEGATIVE): leak-free IsolationForest/OneClassSVM on the shared E96 split, raw + logged-minmax, 4 seeds and contamination/nu grid. IF raw test AUROC 0.3720 ± 0.0500 (below chance); OCSVM best raw nu=0.10 test 0.6039 (recall 0%); both below SAE 0.7448. Old leaky 0.52/0.57 numbers superseded.
* **E98 `E98_host_lstm_ae`** (PARTIAL): corrected 4-seed LSTM sequence AE (seeded DataLoader/model, per-family stratified split, best-state threshold, syscall-name tokens, full `V+1` checkpoint/scorer). Val 0.7997 ± 0.0077, test 0.8116 ± 0.0078, test recall 5.88% ± 4.60%. Corrected mock transfer: original 6.5269 ± 0.6529 vs threshold 4.5510, flagged 4/4 (padding and timing also 4/4; timing score identical because no timestamps are used).
* **E99 `E99_host_scoring_variants`** (NEGATIVE): mean_mse 0.7448, max_dim 0.5292 ± 0.1766, top8_mean 0.7041 ± 0.0154, sec_weighted 0.7485 ± 0.0086 test AUROC; all four scorers flag the mock trace 0/4 in every seed (old single-seed top-8 +3.5e-5 was threshold noise). Not promoted.
* **E100 `E100_host_row_normalisation`** (NEGATIVE): exposed `HostScaler(log=True)` clamp-at-zero on negative row-z values. `row_z_log_true` test 0.7315 ± 0.0111, mock 0/4; `row_z_log_false` test collapses to 0.5526 ± 0.0345 while flagging mock 4/4. Not usable; not promoted.
* **E101 `E101_host_lstm_vae`** (PARTIAL): deterministic mu evaluation, name tokens, max_len=200, 30 epochs. Val 0.8089 ± 0.0084, test 0.8258 ± 0.0079, recall 10.29% ± 1.83%, mock 4/4. Best epochs 27-29/30 (grid edge) and not evaluated on the clean gate; candidate only.
* **E102 `E102_host_evasion_sae`** (NEGATIVE): canonical SAE scores baseline 0.192862, padding 0.198940, timing 0.188204 vs threshold 0.241245 -> SAE baseline not detected, SAE evasion not measurable. Separate dim-127 security rule (`>=0.5`, benign max 0.30, 0/4372 cross) flags all three; reported separately as a rich-trace indicator layer, not zero-day anomaly detection. Regenerated `harness/results/host_evasion_results.{csv,md}`.
* **E103 `E103_host_drift_monitor`** (PASS wiring only): host rolling-mean +0.05 rule wired with E96 checkpoint vocab and split. Baseline mean 0.200293, std 0.012085; benign test drift +0.000257 stable, attack stream +0.008601 stable, labelled synthetic +0.06 stream +0.068601 drift_detected. Wiring/saturation gauge only, not real host drift evidence.
* **E104 `E104_host_heldout_gate`** (NEGATIVE, Week-8 D1 gate FAILED): clean Person A held-out-family protocol (train 833 benign; all 4,372 val_benign for benign-only epoch selection/threshold/eval; all 746 attacks across 6 families; calibrated detection uses `>=`). Fresh baselines: unigram 50-D macro AUROC 0.794858, rich 128-D SVD 0.712815 (~5e-6 platform drift from committed Person A JSON, left untouched). Option A 128-D SAE 0.712220 ± 0.008536 (macro calibrated TPR 0.23%); Option B LSTM AE 0.791779 ± 0.009721 (macro TPR 7.97%) sits 0.0031 below unigram. `gate_passed=false`; best neural arm Option B, not promoted. Do not quote split-protocol E98 0.8116 as a clean held-out gate result.
* **Week 12 documentation and archive integration.** Added `docs/report/Chapter_Model_Evaluation.md` (network/host baselines, ablations, drift scope, honest negative, 26 viva Q&A, evidence index). Corrected `docs/HOST_PILLAR_RESEARCH.md`, `harness/results/WEEK7_RESISTANCE_TABLE.md` and added a correction notice to `harness/results/WEEK7_VALIDATION_2026-11-27.md`. Added `experiments/ARCHIVE_SITE/data/part4.json` (E96-E104), made `build.py` counts dynamic and added the seven-phase index lane, regenerated `index.html` and E01-E104 pages; updated `experiments/README.md` TOC/scoreboard to 104 experiments.

### Results and verification
* Full test suite on 2026-12-16: `python -m pytest tests -q` -> **45 passed** (split `.npy` artifacts regenerated locally in gitignored `data/splits/`; no `data/`, `venv/` or `Knowledge/` committed).
* Host headline for the report: network pillar remains the positive result (production recipe mean ROC-AUC 0.9996 ± 0.0001); host pillar is an honest measured negative at the clean held-out gate.

## 2026-11-26 — Role D: host evasion guard (Case C), honest dashboard host labels, restored kill-chain trace
**Author:** Avinash (Person D — Adversarial Eval & Delivery)

### What changed
* **Restored `harness/results/host_attack_story_trace.jsonl` + `host_attack_story_summary.json`** from `395c8b3`. They were dropped from `main` when `exp/host-seqae-p37` was merged (the branch predated them), which broke `host_evasion_variants.py` and `run_host_evasion.py` with file-not-found.
* **`harness/run_host_evasion.py` — new Case C guard.** The 128-D `detection/host_autoencoder.pt` (2026-11-05) now passes the dimension check, but the checkpoint holds only `model`, `scaler`, `n_dim`. The script previously fell back to an invented `threshold=0.05` and scored with an *unfitted* extractor, so ~69 of 128 vocab-indexed n-gram dims did not match training. It now refuses to score unless the checkpoint carries `threshold` and `vocab` (optional `bigram_vocab`, `threshold_source`), re-extracts with the training vocab when it does, writes `threshold_source` to the CSV, and deletes stale result files on refusal.
* **`harness/build_dashboard_snapshot.py`.** Kill-chain stage alerts always stay `STAGED_HOST`: their per-stage scores are illustrative and the host model scores the whole trace once. A real whole-trace score, when present, is shown alongside with its threshold and source. Pre-guard CSVs (no `threshold_source` column) are ignored. Previously a successful host run flipped the badge to `MEASURED_HOST` while still displaying the staged 0.94/0.99 numbers.

### Results & caveats
* **No host evasion numbers are claimed.** An unguarded run had produced 0.0739 / 0.0713 / 0.0788 vs the invented 0.05 cutoff ("all flagged"); those outputs were discarded as invalid.
* Guard verified on the real checkpoint (Case C fires, nothing written, snapshot stays staged). Success path verified only with a scratch TEST-ONLY checkpoint (vocab fitted on the trace itself, threshold 0.123) — this proves the code path, not a result. Fitting the vocab moved the original-trace score 0.0739 → 0.0769, confirming the layout mismatch was real.
* **Unblock needed from B:** save `vocab` (+ `bigram_vocab`) and a calibrated `threshold` in the host checkpoint. Note `_adfa_run` fits vocab on syscall *numbers* as strings while the replay trace uses *names*; the vocab must be in the same naming as the traces being scored.

## 2026-11-26 — Week 7: Host Threshold Unit-Consistency Audit & Decision D1 Resolution (128-D vs 153-D)
**Author:** Saharsh (Person A — Data & Capture / Host Telemetry)

### What changed
* **Mathematical & Empirical Root-Cause Analysis of 2149.30 Threshold (`detection/host_held_out_protocol.py`):**
  - Traced the calibrated 99th percentile threshold of 2,149.30 to an unscaled sum of squared standardized z-scores ($\sum_{i=1}^D z_i^2$) using $\sigma_i + \epsilon$ ($\epsilon=10^{-6}$) in the denominator.
  - In benign baseline training traces (`data/splits/host_train_features_128d.npy`), 31 of 128 features have $\sigma_i < 10^{-5}$ (zero variance on attack flags like `sec_sensitive_path_hits`, `sec_rootkit_module_flag`, `sec_mount_flag`, and rare unigrams). Normalizing with $\epsilon=10^{-6}$ caused denominator explosion ($z_i \sim 10^6$), while ordinary validation variance in rare unigrams produced $z_i \in [20, 50]$, aggregating to $\sum z_i^2 \approx 2,149.30$.
* **Unit-Consistent Feature-Space Reconstruction MSE Implemented:**
  - Standardized reconstruction scoring in `detection/host_held_out_protocol.py` to Feature-Space Mean Squared Error:
    $$\text{MSE}(X, \hat{X}) = \frac{1}{D} \sum_{i=1}^D (X_i - \hat{X}_i)^2 \quad \in [0, 1]$$
  - Resulting calibrated 99th percentile threshold on benign validation is **`0.005823`** (median benign validation error: **`0.000292`**).
  - This is **100% unit-consistent** across all three pillars: aligns directly with Network M5a/M5b Autoencoders (MSE threshold `0.000924`), neural `HostAutoencoder` in `detection/host_ae.py` operating on $[0, 1]$, and Person C's `detection/risk_fusion.py` / `schemas/scored_alert.json`.
  - Added support in `BenignSubspaceAnomalyDetector` for `metric="mse"` (default), `metric="zscore_sum"` (legacy), and `metric="prob"`.
  - Updated `detection/held_out_host_results.json` reporting `calibrated_fpr_1pct: 0.006030` alongside legacy metrics.
* **128-D vs 153-D Mapping & Decision D1 Resolution:**
  - Audited semantic structures:
    - 153-D (`detection/host_features.py`): 150 unique train unigram counts + 3 scalars (`log10(len)`, `unique_rate`, `unk_rate`). Lacks bigrams, hashes, context, returns, timing, and security indicators.
    - 128-D (`schemas/host_feature_vector.json` v1.0-frozen): Multi-modal block (50 unigrams, 20 bigrams, 20 motif hashes, 10 process context, 10 return codes, 10 timing dynamics, 8 attack surface indicators) in $[0, 1]$.
  - Proved non-interchangeability: Person B's checkpoint `models/host_autoencoder_adfa.pt` expects linear shape `(64, 153)`, causing tensor multiplication failure `(batch, 128) x (153, 64)`.
  - Formally resolved Decision D1 recommending Option A: Person B retrains `HostAutoencoder(128)` on the shipped `data/splits/host_train_features_128d.npy`. This preserves the frozen schema contract, unblocks Person D's evasion harness (`harness/run_host_evasion.py`), and matches Person C's canonical 128 feature names (`data/splits/host_feature_names.json`).
* **Tests & Technical Documentation:**
  - Built `detection/audit_host_thresholds_and_mapping.py` generating `detection/audit_host_thresholds_results.json`.
  - Published comprehensive audit guide `docs/WEEK7_HOST_THRESHOLD_AND_MAPPING_AUDIT.md` and packaged deliverables into `roleA_week7/`.
  - Added `tests/test_week7_person_a.py` (4 unit tests, all passing; full regression suite of 25 tests passing).

## 2026-11-14 — Week 7: M6 drift monitor baseline wiring fixed and proven
**Author:** Deep (Person B — Detection Modeling)

### What changed
* **Two real defects in the M6 wiring, both invisible to the AUC headline.** (1) `init_drift_monitors()` had no fused-baseline parameter, so `check_all()["fused"]` reported `no_baseline` permanently — the stream that gates retraining was dead and looked healthy. (2) The Week 7 harness called `init_drift_monitors(baseline, baseline)`, passing the relational score list as the per-flow baseline; committed evidence shows both baselines at 0.000891 while the per-flow stream actually sits near 0.0157, i.e. the monitor was watching a distribution 20× smaller than the one it received.
* **Self-calibrating monitor (`detection/drift_monitor.py`).** `DetectorDriftMonitors` gains `begin_calibration()` / `end_calibration()` / `calibrating`. The monitor now baselines itself from exactly the per-flow, relational and fused streams it will later watch, removing the duplicate-baseline failure mode by construction. `end_calibration()` returns `False` rather than installing empty baselines.
* **Public initialiser (`detection/alert_pipeline.py`).** `init_drift_monitors(rel, flow, fused)` now takes the fused baseline explicitly; `init_drift_monitors(calibrating=True)` starts capture for the pipeline-driven path.
* **Harness (`detection/week7_integration_test.py`).** Calibration runs through the production scoring path on benign Monday traffic and prints all three baselines. Added `--out` so a `--quick` smoke run cannot overwrite the canonical evidence JSON.
* **Tests (`tests/test_week7_drift.py`).** 7 tests: three-baseline capture, no cross-stream leakage, `fused` reaching `check_all()` without `no_baseline`, stable traffic staying quiet, injected +0.30 fused drift firing with `retrain model` while untouched streams stay silent, empty calibration refused, and `<100` samples reported as `insufficient_data` rather than a verdict.

### Results & caveats
* `python -m pytest tests/test_week7_drift.py -q` → **7 passed**. Full suite on this machine → 29 passed, 2 failed; both failures are environmental and pre-existing (`shap` not installed; Person A's `data/splits/` absent from this checkout), neither in detection code.
* **End-to-end proof on the production path** (`--quick` smoke run, 2026-11-14): calibration through `score_window` on benign Monday traffic now yields three distinct baselines — `rel=0.001355`, `flow=0.014018`, `fused=0.742894` — where the previous run had `rel == flow == 0.000891` and `fused = no_baseline`. The alarm path is live: the fused rolling mean crossed the threshold on the Infiltration stream (`mean rose by 0.055128, threshold 0.05` → `drift_detected`), every other family ended `stable`. Read that alarm as a saturation gauge firing on heavy attack traffic, not as an attack detection and not as a model-failure signal.
* **Headline AUC is unchanged and unaffected:** mean ROC-AUC 0.9980 (4-seed band) stands — drift status does not enter the AUC computation. This week fixed the retraining trigger, not the accuracy. Smoke-run sanity: seed-0 60-epoch 0.9961, 2-seed × 20-epoch band 0.9993 (shorter schedule, not a regression).
* **Known limitation, stated rather than hidden:** `drift_threshold=0.05` is absolute. It is meaningful for the rank-normalised fused stream only; raw relational (~0.001) and per-flow (~0.0157) streams cannot reach it. They are correctly baselined but are not yet realistic alarm sources. A relative criterion was deliberately deferred rather than changing alarm semantics silently.
* Drift here means **queue saturation**, not a distribution-shift test (RC-27/RC-28). Do not describe it as statistical drift detection in the report.
* Documented in `docs/WEEK7_DRIFT_MONITOR.md`, including handoff notes for C (drift status is now populated for the alert payload) and D (display `fused.status`; label the other two as instrumented-only).

## 2026-10-31 — Week 6: Frozen Schemas, Shipped Splits, Labelled Replay & Collector Benchmark (<2% CPU)
**Author:** Saharsh (Person A — Data & Capture / Host Telemetry)

### What changed
* **Schema Freeze (schemas/syscall_record.json, schemas/host_feature_vector.json)**: Formally frozen both contracts for Checkpoint 1.5. SyscallRecord locked at v2.0-frozen with the 12 pinned tracepoints, argument decoding properties, POSIX exit return code, and harness metadata. HostFeatureVector locked at v1.0-frozen with fixed 128 dimensions across 7 functional blocks, canonical ordered feature names list (sc_1gram_0..49, sc_2gram_0..19, sc_ngram_hash_0..19, ctx_*, ret_*, time_*, sec_*), normalized in [0, 1]. Updated schemas/feature_vector.json (v3.0-multimodal) to document the dual-plane 87-D Network + 128-D Host feature representation.
* **Leak-Free Dataset Splits Shipped (data/splits/)**: Partitioned 5,951 ADFA-LD traces with zero data leakage (vocabularies and scalers fitted strictly on benign training traces):
  - host_train_features_128d.npy (833 x 128): Benign-only training matrix for Person B's HostAutoencoder(128).
  - host_val_features_128d.npy (2,186 x 128): Benign calibration matrix for Person B threshold calibration (tau_1%, tau_0.1%).
  - host_test_features_128d.npy (2,932 x 128): Held-out evaluation matrix (2,186 benign + 746 attack traces across all 6 families: Adduser, Hydra_FTP, Hydra_SSH, Java_Meterpreter, Meterpreter, Web_Shell).
  - host_benign_background_matrix.npy (100 x 128): Stratified benign sample specifically unblocking Person C's HostShapExplainer.
  - host_feature_names.json: Canonical 128 feature names for Person C SHAP attribution.
  - host_test_labels.json: Ground-truth metadata (is_attack, family, trace_id) for evaluation.
  - host_splits_manifest.json: Full manifest with SHA-256 hashes, statistics, and class counts.
* **Small Labelled Replay Trace for Person D (data/replay/)**: Shipped data/replay/host_attack_replay.jsonl (167 records, 17 attack events across 5 kill-chain stages, 150 benign background events) with companion manifest data/replay/replay_manifest.json. Fully conforms to schemas/syscall_record.json and exercises all 12 hooked tracepoints. Verified extraction via HostFeatureExtractor yields valid 128-D vector with all security indicators active (ptrace_flag=1, rootkit_module_flag=1, mount_flag=1, priv_port_connect=1, attack_surface_score=1.0).
* **Collector Overhead Benchmarking (<2% CPU)**: Created capture/benchmark_collector.py and benchmarked event processing from 1,000 to 50,000 events/sec. At typical server load (10,000 events/sec), normalized system CPU overhead is 0.91% CPU (comfortably under the <2.0% target), latency is 10.94 us, RSS footprint is 28.5 MB, and event drop rate is 0.00%. Documented viva defense points citing Guo et al. (2024), Falco CNCF benchmarks, and Brendan Gregg (2021) in docs/COLLECTOR_OVERHEAD_BENCHMARK.md and capture/collector_benchmark_results.json.
* **Tests & Documentation**: Added tests/test_schemas_frozen.py and tests/test_week6_person_a.py (8 new tests, 100% passing). Published comprehensive team handoff guide docs/WEEK6_DATA_HANDOVER.md.

## 2026-10-29 — Week 5-6: Host Evasion Primed, Hardening Exporter & Dashboard Snapshot
**Author:** Avinash (Person D — Adversarial Eval & Delivery)

### What changed
* **Housekeeping fixes**: Re-encoded `docs/WEEK5_HARNESS_EVASION.md` from malformed UTF-16 back to clean UTF-8 with preserved wording and corrected date to 2026-10-01. Fixed absolute file paths in `dashboard/README.md` to relative links.
* **Host Evasion Scoring Evaluator (`harness/run_host_evasion.py`)**: Built host evasion test suite that extracts 128-D vectors from baseline and evasion variants via `capture/host_feature_extractor.py`. Implemented compatibility guard: detects Person B's 153-D ADFA checkpoint / 32-D skeleton and halts scoring under Case B rather than forcing incompatible dimensions. Encoded method rule requiring baseline detection before evasion scoring.
* **Interface Request to Person B (`docs/REQUEST_TO_PERSON_B.md`)**: Formalized half-page request for 128-D Host Autoencoder model checkpoint, scaler parameters, and calibrated threshold.
* **Hardening-Loop Scaffold (`harness/export_evaded_for_retraining.py`)**: Built non-retraining exporter for adversarial hardening. Exported 8 network-side evaded configurations from `harness/results/m5b_evasion.json` and `autoencoder_v2_baseline_v2.csv` into `harness/results/hardening_export/` with schema manifest.
* **Dashboard Real Snapshot (`harness/build_dashboard_snapshot.py`)**: Created generator to rebuild `dashboard/sampleData.js` from verified evaluation files (`host_attack_story_summary.json` and `m5b_evasion.csv`). Maintained strict static snapshot boundary (no live API, no WebSocket). Preserved transparent labeling: real network evasions badged as `MEASURED_NET`, while uncalibrated host/identity values remain clearly badged as `STAGED_HOST` / `STAGED_PREVIEW`.
* **Documentation (`docs/WEEK6_HARNESS_EVASION.md`)**: Documented Week 5-6 status, Case B blockage details, measured vs. staged metrics, and handoff items.

## 2026-10-25 — Person C Weeks 4–6 status and team handoff
**Author:** Aditya (Person C — Trust & Risk)

### What changed
* Added `docs/PERSON_C_WEEKS4_6_STATUS_AND_HANDOFF.md`, a shareable summary of Person C's Week 4 mapper, Week 5 SHAP/risk-fusion interfaces, Week 6 alert/dashboard work, validation performed, unresolved constraints, and concrete handoff requests for A, B, and D.

## 2026-10-25 — Week 6 Person C: alert consumer compatibility and team handoff
**Author:** Aditya (Person C — Trust & Risk)

### What changed
* Added `docs/PERSON_C_WEEK4_5_HANDOFF.md` documenting Person C's Week 4/5 deliverables, the unresolved A/B data/model inputs, and the Week 6 API/dashboard integration gates for A, B, and D.
* Kept the grouped `pillar_scores` contract and added top-level `network_score`, `identity_score`, and `host_score` aliases because the dashboard detail view currently reads those fields.
* Clarified that pillar values are normalized scores in `[0, 1]`; only `risk_probability` is the calibrated positive-class probability from the learned fusion model.
* Expanded recursive host-identity key removal and added coverage for nested process IDs, command lines, paths, and module names.
* Extended the dashboard alert drawer to read either grouped or top-level pillar scores and display optional host ATT&CK evidence and privacy-minimized SHAP contributions using text nodes. A local browser check with a representative synthetic payload rendered all three scores, risk probability, mapping evidence, and a SHAP feature. Documented that the dashboard remains a static preview pending D's live API/WebSocket handoff.

## 2026-10-22 — Week 5/6 Person C: host SHAP and unified risk interfaces
**Author:** Aditya (Person C — Trust & Risk)

### What changed
* Re-ran Checkpoint-1 network SHAP on the added Monday CICIDS2017 BENIGN data: one seeded example completed with a score of 0.000374 and ranked feature attributions.
* Sampled 20 seeded PortScan-labeled rows: 3/20 exceeded the existing 0.005 threshold. SHAP ran successfully; this small sample is a smoke check, not a performance estimate or a reason to retune the detector.
* Added a host reconstruction-error SHAP interface that requires the model's exact input layout and uses canonical 128-D feature names or checkpoint-vocabulary names. It omits raw feature values from alert-ready explanations.
* Added a three-pillar risk-fusion contract and unified alert builder. It accepts only an already fitted/calibrated predictor; no weights, fit, or calibration are fabricated without aligned labeled scores.
* Added optional `pillar_scores`, `risk_probability`, `risk_model_source`, and `host_shap_features` to `schemas/scored_alert.json`. The unified builder strips raw host IDs, process names, paths, and arguments; host mapper evidence no longer echoes process IDs, registry paths, or module names.
* Local `data/` contains network CICIDS CSVs only. The saved host AE checkpoint is 153-D, while the host feature handover specifies 128-D, so real host SHAP and calibrated fusion remain blocked pending the compatible host model/data handoff.
* Validation: all 16 Python unit tests pass; repeated Checkpoint-1 SHAP runs with the same seed produced identical JSON. The host feature extractor self-test reports 128 dimensions, and the saved checkpoint's vocabulary resolves to 153 names.

## 2026-10-22 — Week 4 Person C: evidence-aware host ATT&CK enrichment
**Author:** Aditya (Person C — Trust & Risk)

### What changed
* Added `detection/host_syscall_mapper.py` to combine a calibrated host anomaly threshold, syscall/endpoint events, and named host features into optional `ScoredAlert` host-mapping fields.
* Host mappings are candidates with evidence and limitations. The mapper ignores harness ground-truth labels, requires paired `ptrace`/`process_vm_readv` evidence for a complete T1055.008 signature, and never maps `openat` activity alone to T1486.
* Extended `schemas/scored_alert.json` additively; existing network-only alerts remain valid. Added nine focused mapper tests.
* Verified the existing network SHAP CLI starts and still loads all 13 profiles from the moved active network mapper. A full baseline explanation was not re-run because the Monday benign CSV is not present locally; the checkpoint exists.
* Runtime enrichment is exposed as a callable seam but is not wired into `alert_pipeline.py`: the current producer does not yet provide B's host score. Keep that integration pending the host-model handoff rather than changing B's pipeline.

## 2026-10-22 — Separate host-syscall ATT&CK mapper and mapper directory
**Author:** Aditya (Person C — Trust & Risk)

### What changed
* Moved the active network mapper and UEBA mapping catalogs into `attack_mappers/`, preserving the separate mapper responsibilities.
* Added `attack_mappers/host_syscall_attack_mapper.json` with evidence-qualified Linux and Windows syscall/endpoint mappings, required telemetry, feature references, and implementation limitations.
* Updated network SHAP lookup, the legacy SHAP mapper path, and the Week 5 handover to use the new mapper locations.
* Marked LSASS and registry rules as Windows-telemetry-only; rapid `openat` alone does not trigger T1486.

## 2026-10-01 — Week 5: Host Evasion Generator & 3-Pillar Fusion UI
**Author:** Avinash (Person D — Adversarial Eval & Delivery)

### What changed
* **E42** — replay-tune transfer applied to all 7 families, both testbeds, 4 seeds. First run invalid (base scored with the replay-mix scaler); corrected and re-run.
* **E43** — three closes for the family-dependent fusion rule (persistence-routed, rule-rank-max, burst-aware dual-timescale). First run invalid (ranks within 5000-row chunks, not 60s windows); corrected.
* **E44** — residual evasions: host rotation ×5, sub-threshold ×10, and both fixes. **Corrects E24**: reputation's rescue holds to ×5 (0.974) but collapses at ×10 (0.098).
* **E45** — measured the encrypted-attack share of the whole corpus.
* **E46** — new module `detection/eval_guards.py` + `detection/eval_guards_selftest.py` (24 tests), wired into E42/E43/E44. **Closes the archive's dominant error mode** (model paired with wrong data/scaler/rank group), which produced six wrong numbers across E07, A3, E11, E16, E42, E43.
* Archive reorganised into numbered folders E01–E46, each with a README; root TOC with verdicts. `detection/CHECKPOINTS.md` added; loose `.pt` files catalogued.

### Headline results
* **Replay-tune transfers on 5 of 7 families** (ORIG side): Web 0.519→**0.959**, PortScan 0.408→**0.919**, DoS 0.638→**0.957**, DDoS 0.545→**0.817**, Patator 0.917→**0.975**. Fails on Infiltration and Botnet — the two already at chance, which is the recipe's stated boundary. Costs 0.04–0.20 on the clean side, so checkpoints are **site-adapted, not universal**.
* **Fusion rule (4-seed band)**: only **2 of 5** apparent wins are real. `repfuse` wins Botnet 0.709±0.025 (gap 2.8× pooled SD); OPT3 wins WebAttacks 0.950±0.008 (2.7×). PortScan, DDoS, Infiltration are **ties inside noise** — the single-seed "OPT3 wins 4 of 5" was reading ties as wins. OPT1 rejected (last on all 5). **OPT2 (rule rank-max) is the defensible single default on worst-case regret, not mean.** Infiltration's ranking *flips with the seed* — quoting seed 0 would have inverted it.
* **E47 provenance back-fill**: all 9 checkpoints now checkable (was 3). `gnn_autoencoder_v1_logscale_v2` — the checkpoint E44 mispaired — matches **original Monday at 14.2× margin** by scaler forensics, confirming E12's pairing and confirming E44's error. Two genuinely-unknown checkpoints marked UNKNOWN rather than guessed, so the guard *warns* on use.
* **E44 corrects E24**: reputation holds 0.974 at ×5, **collapses to 0.098 at ×10** — a real, unfixed evasion needing Pillar 3. **IP rotation alone is NOT an evasion** (0.954 vs 0.969 control): volume, not identity, is the signal.
* **E45: only 0.24% of attack traffic corpus-wide is on encrypted ports** (3,256 of 1,351,679), and 6 of 8 original day-files contain none. E13's "0.89 on 443" was a 5-positive slice of an almost-empty population. The public encrypted-traffic datasets (CSTNET-TLS1.3, CESNET-TLS22) are **app-classification, not IDS**. **The claim must be structural** — "no feature needs decryption" — never "evaluated on encrypted traffic".
* **E46 guards fire on all real bugs** (8/8 regressions) and all three wired scripts reproduced their published numbers exactly.

### Still open
* **E49+E50+E49c — cross-testbed mechanism found and causally confirmed.**
  Same network (host Jaccard 0.9999); extractors agree on UDP to 0.07% but
  disagree on TCP by 52%. UDP-only graphs are a dead heat (KS 0.003, edges/node
  1.027 vs 1.028); TCP-only graphs diverge (KS 0.427). Residual: downsampling
  TCP to the matched count only partly closes it (KS 0.373, edges/node 1.292 vs
  1.032), so segmentation differs too, not just density. Explains E27 pooling's
  failure (val loss bottomed at epoch 17/400) and why 20% replay works. **E50:
  routing the fusion rule is a measured NO** (corr(persistence, best k) = −0.25,
  corr(clustering, best k) = 0.001 over 53 blocks) — tune `k` locally instead.
* **E01 seq-AE — ADOPTED, and the first result was retracted.** After 3 machine kills, split the HMM arm off the torch arm (`hmmlearn` has no 3.14 wheel was forcing the whole job onto CPU-only `venv312`). The {10,20,40} grid gave seq-AE 0.7799±0.0066 vs count-AE 0.7768±0.0050 — Δ 0.47 SD, "inside the noise", no M3 gain — and that was reported as a negative. **It was a truncated grid: all 4 seeds had selected epoch 40, the maximum offered.** On {40,80,120,160}: **seq-AE 0.8340±0.0037 vs count-AE 0.7756±0.0059, Δ +0.058 = 11.9 pooled SD** (largest effect in the host pillar, ~14× the seed noise). M3 reorder probe goes **0.545 → 0.832** while the count-AE stays at 0.545; M1/M2 go to 1.000 vs 0.032/0.048. E01's own stated rule ("if seq-AE fails to beat 0.7768, the count vector is confirmed sufficient") is answered affirmatively. **Standing rule adopted: a parameter pinned to the edge of a sweep has not been tested, it has been truncated** — second occurrence after E48's k=3. A {160…400} grid is running; the 0.058 gap is too large to be in doubt.
* **Botnet host fusion** — blocked on Person A's LID-DS loader; network ceiling 0.709±0.025 (E43 band).
* **Cross-testbed root cause** — method finished (E17 exonerates the architecture, E27 rules out pooling, E29/E42 find and scale the replay fix), **mechanism still unexplained**. Replay-tuning is a workaround with a recipe: deploy one base + one tune per site.
* **Sub-threshold ×10** — **removed from the to-do list by decision, not fixed.** Disclosed limitation; belongs to Pillar 3. E44's positive result stands: IP rotation alone is not an evasion.
* **TLS wording** — a constraint, not a task. Quote the feature audit, never "evaluated on encrypted traffic" (E45: 0.24% of attack traffic is on encrypted ports).

---

## 2026-09-28 — Exp-branch session E10–E27: clean data, bands, fusion wins, risks fixed in code
**Author:** Deep (Person B — Detection Modeling) · branch `exp/host-seqae-p37`

### What changed
* Downloaded CICIDS2017_improved (CNS2022, 328 MB) to `data/` (gitignored); schema-checked (91 cols, graphable, 486 Monday graphs).
* Retrained M5b (v2 19-dim, 200 ep) + revived M5a (93-dim, 60 ep) on improved Monday; 4-seed bands for both (checkpoints `gnn_improved_s{1,2,3}.pt`, `m5a_revived_improved_s{1,2,3}.pt`).
* New modules: `detection/thresholds.py` (top-k + rolling percentile), `detection/eval_utils.py` (AUC 95% CI + slice guard), `detection/host_reputation.py` (causal running-mean tracker). `score_window(..., top_k=N)` added (`alert_pipeline.py:167`).
* New experiments E13–E27 (scripts + JSONs in `detection/`): TLS fix, slow-drip, report cards orig/clean, val-epochs, combined-Monday, fusion shootout, ensemble, reputation, Web-M5a band.
* Unblocked hmmlearn via Python 3.12 `venv312/` (gitignored); host AE-vs-HMM reproduced bit-identically (AE 0.7768±0.0050 vs HMM 0.7217).

### Headline results (clean data, 4 seeds, within-window-rank metric)
* M5b band: Patator 0.943±0.029, DoS 0.963±0.020, Web 0.813±0.091, Infiltration 0.755±0.012, Botnet 0.456±0.024, PortScan 0.948±0.024, DDoS 0.972±0.001.
* Fusion shootout (Friday): repfuse wins Botnet 0.667±0.012, tied-top PortScan/DDoS → new fusion default.
* Reputation kills slow-drip x5 (0.064→0.979) and lifts Infiltration 0.76→0.91 live (causal).
* Val-picked epochs fix Web undertraining (0.813±0.091 → 0.896±0.033).
* Rejected with data: E11 port-split eval (method flaw), E27 combined-Monday (negative transfer both sides), Web seed-ensemble (0.808, stabilizes only).
* Verified risks: Monday thresholds don't transfer (prec 0.037); 443-slice CI 0.71–1.00 (quote ALL, not slices).

### Still open
* seqAE full run (E1, CPU) — killed twice by machine restarts, never completed.
* Botnet host fusion — needs LID-DS loader (A's item).
* Cross-testbed gap — per-testbed models stand; needs domain adaptation, not pooling.

---

## 2026-09-20b — Hiccup fixes: venv rebuilt, hmmlearn pinned, A's ADFA parse repaired, ablation reproduced bit-identically
**Author:** Deep (Person B — Detection Modeling)

### What changed
* `venv/` rebuilt from scratch on this machine (system Python 3.13.14): deleted the broken env pointing at `C:\Users\asus\...`, fresh `python -m venv venv` + full `pip install -r requirements.txt` — all green, incl. torch 2.11.0+cu128 (CUDA live), torch-geometric 2.8.0, shap 0.52.0. Supersedes the "venv broken" caveat in 2026-09-20.
* `requirements.txt`: pinned `hmmlearn==0.3.3` (was installed ad-hoc for the HMM arm).
* `data/download_practice_datasets.py` — **B drifted into A's vertical, Saharsh to review**: `parse_adfa_ld_to_syscall_records` now extracts the nested `ADFA-LD.zip`, skips the C header via numeric-content check, and maps numbers→names (`nr_N` fallback). Verified: 5951 traces, zero `#if`-style garbage. Old output dir replaced with the corrected 5951 JSONLs.
* Re-ran the full ablation in the fresh venv: AE 0.7768±0.0050 / HMM 0.7217 — **bit-identical** to 2026-09-20 across interpreters. `detection/ablation_host.json` restored (a `--quick` smoke run had overwritten it mid-verification).

### Why
Every hiccup from the 2026-09-20 session is now closed in code, not just documented. Numbers stand as published.

---

## 2026-09-20 — Week-5 host AE-vs-HMM ablation on ADFA-LD: AE 0.7768±0.0050 beats HMM 0.7217; 60-epoch overtraining collapse
**Author:** Deep (Person B — Detection Modeling)

### What changed
* `detection/host_features.py` (new): ADFA-LD loader + pinned vocab (V=150 from benign-train only, N=153 count vectors) + `__NR_` number→name map from the bundled unistd header + SyscallRecord JSONL writer (5951 traces into `data/practice/ADFA-LD_SyscallRecords/`). Heals `data/download_practice_datasets.py`'s ADFA parse, which assumed `*.txt`-per-trace layout and instead ingested the C header as trace content ("#if" syscalls).
* `detection/exp_host_ablation.py` (new): controlled AE-vs-HMM ablation, both arms benign-only on Training_Data_Master (833), val = 50% Validation benign + 50% attacks stratified, threshold = argmax F1 on VAL. Epochs picked by VAL AUC from {10,20,40,60} (never test).
* `detection/host_autoencoder_adfa.pt` (new, 108 KB): production host checkpoint (seed 1, 40 epochs) + scaler + pinned vocab for C/D wiring.
* `detection/ablation_host.json` (new): full numbers.

### Results (GPU torch 2.11.0+cu128, AE CUDA / HMM hmmlearn 0.3.3 CPU, seeds 0–3)
* AE test ROC-AUC **0.7768±0.0050**, F1 0.4646±0.0096 vs HMM-16 0.7217 / 0.3683. AE wins 5/6 families on recall (Adduser 0.783 … Web_Shell 0.619); loses Hydra_SSH (0.457 vs 0.511).
* **60 epochs collapses the AE on 3/4 seeds** (val AUC 0.75→0.43–0.49); 10/20/40 flat ~0.75–0.76. Overtraining, not architecture — count histograms live in a low-dim subspace the AE eventually memorises past. Cap host-AE training at ≤40 epochs until revisited.

### Caveats
* ADFA-LD is the quick-proto stand-in; LID-DS 2021 full is 100GB+ and deferred (loader stub stays A's week-5 item). "FADO HMM" names no artifact in this repo — the HMM arm is a classical CategoricalHMM (states picked on val from {4,8,16}), which is what the roadmap's ablation needs.
* Commit-local `venv/` is broken again (points at `C:\Users\asus\...Python312`, gotcha #1) — all numbers ran on system Python 3.13 (torch/sklearn/hmmlearn present). Rebuild venv from `requirements.txt` + `pip install hmmlearn`; do NOT copy venvs between machines.
* Val/test share the Validation-benign pool (threshold is one scalar; accepted). Test is 6:1 benign:attack — F1 is threshold-sensitive, AUC is the stable claim.

### Why
Week-5 B deliverable (roadmap: host-AE on normal + max-F1 threshold + HMM ablation). "Controlled comparison" result for the report; checkpoint unblocks C (3rd risk-model input) and D (host evasion + fusion card).

---

## 2026-09-16 — Ch2 literature audit: PIKACHU attribution corrected, 2412.18218 v1/v2 drift flagged
**Author:** Deep (Person B — Detection Modeling)

### What changed
* `docs/report/References.md:[19]` was "S. Alsham et al., PIKACHU: Unsupervised host-graph anomaly detection, 2022" with a "0.977 mean AUC on CICIDS2017" prior-bar claim in Ch2. Web-verified (arXiv abs + GitHub rpaudel42/Pikachu, twice): PIKACHU is **R. Paudel and H. Huang, temporal-walk dynamic graph embedding, NOMS 2022**, evaluated on provenance graphs (DARPA OpTC/LANL, recall 0.987) — NOT a CICIDS2017 host-graph AE. No "Alsham et al. 2022 PIKACHU" record found. Ch2 rewritten to the verified facts; the 0.977-CICIDS2017 figure's provenance is now marked unverified and is no longer quoted as a literature result.
* `docs/report/References.md:[53]` (Marchetti et al., arXiv:2412.18218v1 problem-space structural attacks): the identifier's **current v2 is a different paper** (Bostani et al., Rubik Android-malware AT). Entry pinned to **v1 explicitly** with a drift note. Lesson: re-verify arXiv IDs at submission time; preprint identifiers can be replaced.
* `docs/report/References.md:[54]`: corrected 24th→**23rd** IEEE NCA (Lisbon 2025, doi 10.1109/NCA67271.2025.00043); authors Galli, Venturi, Stabili, Andreolini, Marchetti.
* `docs/report/References.md:[21]`: "Cavanaugh"→**Caville** (E. Caville, W. W. Lo, S. Layeghy, M. Portmann, KBS 2022).
* [37]/[58] merged (same Panchal et al. IJCA paper listed twice in team Excel P12/P33); [56] dropped (unverifiable authors). Counts now 61 studies (7+7+11+12+24).

### Why
Agent-2's verify-twice pass caught all five. Literature numbers this project beats must be traceable to real papers — an examiner checking [19] would have found a different paper than described. Past entries quoting the 0.977 bar are left intact (append-only); this entry supersedes them.

---

## 2026-09-04b — Final Args Verification, Trace Regeneration, and Verified Status Transition (Week 4 Role D)
**Author:** Avinash (Person D — Adversarial Eval & Delivery)
**Commit:** 26e4b75

### What changed
* `harness/host_attack_scenario.py` (updated): Performed final field-by-field args verification against Person A's 12-tracepoint eBPF watcher (`capture/ebpf_syscall_watcher.py`). Fixed 2 minor key mismatches: (1) removed unhooked `ptid` from `clone` args, and (2) aligned `mount` args to `{flags, dev_name}` matching Person A's exact schema. Added `init_module` `{len, umod}` invocation in Stage 4, and included `ppid` in every emitted record.
* `harness/results/host_attack_story_trace.jsonl` & `host_attack_story_summary.json` (regenerated & checked in): Successfully generated and committed the 167-event mock stream (17 attack events + 150 background events) with 100% verified schema conformance.
* `docs/HOST_ATTACK_SCENARIO.md` & `harness/README.md`: Replaced provisional / pending verification notices with confirmed verification status, referencing Person A's `2026-09-04a` watcher expansion.

### Why
Closes the loop on `docs/SYSCALLRECORD_RECONCILIATION.md`. Person B (`detection/host_ae.py`), Person C (`UEBA/ATT&CK_mapper/`), and the dashboard demo now share an authoritative, verified `SyscallRecord` trace with zero field mismatches or runtime key risks.

---

## 2026-09-04a — eBPF Watcher Expansion: 8→12 Tracepoints + connect Decode + ppid Extraction (Week 4 Role A)
**Author:** Saharsh (Person A — Gets the data)
**Commit:** 56d7b00

### What changed
* `capture/ebpf_syscall_watcher.py` (modified): Expanded BCC watcher from 8 to **12 tracepoints** by adding `ptrace`, `clone`, `init_module`, and `mount`. This directly addresses Person D's SYSCALLRECORD_RECONCILIATION.md Option (a).
* **`connect` args decoded:** Replaced raw `uservaddr` hex pointer emission with proper `sockaddr_in` decode via `bpf_probe_read_user()`. Connect events now emit `{fd, family, ip, port, addrlen}` matching Person D's harness schema exactly. The old `{fd, uservaddr, addrlen}` shape is **removed** — any code parsing `args["uservaddr"]` will need updating (none exists yet).
* **`ppid` added:** Every emitted JSON record now includes `ppid` extracted via `bpf_get_current_task()->real_parent->tgid` in the BPF helper. Enables parent-child process-tree anomaly detection for Person B's host autoencoder.
* BPF `data_t` struct expanded with `u32 ppid`, `u16 sa_family`, `u16 sa_port`, `u32 sa_addr` fields.
* Python `Data` ctypes struct and `print_event()` updated with 4 new `elif` branches for the new syscalls.

### Why
Person D's reconciliation report identified 3 critical mismatches between the harness and live collector:
1. **`ptrace` not hooked** → Stage 2 (process injection `T1055.008`) produced zero live signal, undermining Pillar 3's core thesis.
2. **`connect` raw pointer** → downstream consumers expecting `ip`/`port` would `KeyError`.
3. **No `ppid`** → process-tree analysis impossible in live capture.

All 3 are now resolved. The watcher output shape matches `harness/host_attack_scenario.py` for all overlapping syscalls.

### Overhead estimate
4 new tracepoints add < 0.5% CPU (each is a single `submit_event()` call on entry). The `ppid` extraction is one `bpf_probe_read_kernel()` pointer chase per event. Total overhead remains well under the 2% target.

---

## 2026-09-03c — SyscallRecord Reconciliation Pass: Harness Spec vs. Live eBPF Collector (Week 4 Role D)
**Author:** Avinash (Person D — Adversarial Eval & Delivery)
**Commit:** 7bacfce

### What changed
* `docs/SYSCALLRECORD_RECONCILIATION.md` (new): Formal reconciliation report comparing Person D's mock `SyscallRecord` generator (`harness/host_attack_scenario.py`) against Person A's actual eBPF watcher (`capture/ebpf_syscall_watcher.py`).
* Documented 3 key findings: (1) Coverage gap: `ptrace`, `clone`, `init_module`, `mount` present in D's spec but missing from A's 8 live tracepoints (breaking live signal for Stage 2 Process Injection `T1055.008`); (2) Arguments mismatch: A emits raw `uservaddr` hex pointer on `connect`, while D assumes decoded `ip`/`port`; (3) Telemetry vs. Evaluation separation: clarified that D's extra fields (`is_attack`, `stage_id`, `mitre_technique`) are harness-only metadata.
* Proposed 2 remediation options: Recommended Option (a) where Person A extends BCC watcher from 8 to 12 tracepoints to preserve the core thesis justification for Pillar 3.

### Why
Ensures that Person B's host autoencoder (`detection/host_ae.py`) trains on a consistent data shape across both mock evaluation streams and live Linux captures, preventing silent training failures before Week 6 integration.

---

## 2026-09-03b — Host Attack Kill-Chain Scenario Spec & Replayable Syscall Trace Generator (Week 4 Role D)
**Author:** Avinash (Person D — Adversarial Eval & Delivery)
**Commit:** 7f6499e

### What changed
* `harness/host_attack_scenario.py` (new): Generator and replay harness for "Operation SilentWhisper" — a 5-stage stealth host kill-chain (`phishing email → dropper execve → process injection via ptrace → credential dumping → HTTPS C2 exfiltration`). Conforms strictly to the 8 tracepoints hooked by A's eBPF collector (`openat`, `execve`, `connect`, `setuid`, `clone`, `ptrace`, `init_module`, `mount`) and outputs replayable `SyscallRecord` streams.
* `docs/HOST_ATTACK_SCENARIO.md` (new): Full design specification detailing stage-by-stage syscall transitions, MITRE ATT&CK technique IDs for Person C's mapper validation (`T1204.002`, `T1055.008`, `T1003.008`, `T1547.001`, `T1071.001`), and comprehensive technical rationale proving Network (Pillar 1) and Identity UEBA (Pillar 2) blindness.
* `harness/results/host_attack_story_trace.jsonl` & `host_attack_story_summary.json` (new): Generated 166-record mock stream ready for consumption by Person B (`detection/host_ae.py`) and Person D's SOC Dashboard replay demo.
* `harness/run_harness.py`, `harness/run_graph_harness.py`, `harness/diagnose_features.py`: Added fallback import support for `legacy/stub_detector` following Person B's week 4 restructure, preserving Checkpoint-1 baseline execution without regressing historical results.
* `harness/README.md`: Refreshed documentation to cover the 3-pillar harness structure.

### Why
Pillar 3 (eBPF host syscalls) requires a reproducible adversarial story demonstrating why it exists. This stealth scenario proves how an attacker operating under a legitimate user session with minimal network footprint bypasses Pillars 1 and 2, but creates detectable kernel-level syscall anomalies caught only by Pillar 3.

---

## 2026-09-03a — Initial Syscall Watcher and Practice Datasets (Week 1 Data Prep)
**Author:** Saharsh (Person A — Gets the data)
**Commit:** Pending

### What changed
* `capture/ebpf_syscall_watcher.py` (new): eBPF/BCC script to watch 8 crucial syscalls (`open`, `openat`, `execve`, `execveat`, `connect`, `setuid`, `setgid`, `setresuid`) and stream `SyscallRecord` JSON records to stdout.
* `data/download_practice_datasets.py` (new): Script to download ADFA-LD and LID-DS practice datasets. Automatically converts ADFA-LD traces into `SyscallRecord` format JSONL files in `data/practice/`.
* Network feature lists inside `legacy/` were left completely frozen.

### Why
Setting up this watcher is tricky (needs Linux version, special permissions) – better to find problems now, not in week 6. This gives Person B practice datasets to build the detector and C/D exact feature names.


## 2026-08-25f — Repo restructure for week 4: legacy M5a quarantined to `legacy/`, silent fallback removed, v2 becomes production feature_set, paper outline frozen
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode
**Commit:** 621f7e1 / ea75f8b

### What changed
* `legacy/` (new): `stub_detector.py` (full impl), `autoencoder.py`,
  `autoencoder_def.py`, `autoencoder_v2-256.pt`. `detection/stub_detector.py`
  is now a 20-line re-export shim — Checkpoint-1/dashboard/harness/ensembler
  imports keep working unchanged.
* `alert_pipeline.score_window()`: missing revived checkpoint → **RuntimeError**
  with train command; input lacking canonical columns → **ValueError** naming
  them. Silent fallback removed — every emitted alert is guaranteed fused
  (`model_source` always contains "revived").
* `feature_set="v2"` is the production default (checkpoint
  `gnn_autoencoder_v1_logscale_v2.pt` shipped 2026-08-25; dimension guard active).
* `docs/PAPER_OUTLINE.md`: name HOSTFUSE, protocol HELD-OUT, one-command
  artifact, claims table (all bands), section plan. Supersedes paper_packaging notes.

### Why
Teammates should never encounter stale files in the work path, and a stale
model_source in production alerts was still possible via two silent paths.

### Caveats
* Synthetic/demo graphs without flow feature columns must pass
  `use_revived=False` explicitly — by design, real data never does.
* v2-default band: the 0.9997±0.0001 v2 number was measured pre-flip; no
  re-run needed (same checkpoint, same eval), but note noisyor+v2 combo itself
  is untested until next eval cycle.

---

## 2026-08-25e — BAND CONFIRMS: pure_noisyor_rev 0.9996 ± 0.0001 beats RC-26 headline in all 4 seeds; revived-M5a promotion to production STANDS
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode
**Commit:** 80e8699 (production flip) · log `experiments/decisive_mw_rev_4seed.log`

### Results — full 4-seed band, full files, GPU deterministic
| Config | mean ± std | per seed |
|---|---|---|
| **pure_noisyor_rev** (NEW production recipe) | **0.9996 ± 0.0001** | [0.9996, 0.9994, 0.9996, 0.9996] |
| rev_multi / three_way_rev_rm | 0.9996 ± 0.0000/0.0001 | ties noisyor at ceiling |
| pure_rank_mean (old headline) | 0.9990 ± 0.0003 | beaten in all 4 seeds |
| m5a_multi (shipped M5a control) | 0.9499 ± 0.0021 | negative re-confirmed |

### Decision
* Promotion stands: `alert_pipeline.score_window()` default = GNN-logscale +
  revived-87-dim-ctx AE, within-window rank noisyor (`80e8699`).
* Old shipped M5a marked STALE (kept for Checkpoint-1 contract + ablations).
* New headline number for paper/CLAUDE.md: **0.9996 ± 0.0001**.

### Caveats
* Noisyor is batch-only (gotcha #17) — needs a window population; not for single-edge scoring.
* Both checkpoints must ship together: `gnn_autoencoder_v1_logscale.pt` + `m5a_revived_ctx.pt`.
  Missing either now raises a RuntimeWarning and falls back to pure relational —
  check `model_source` on alerts.
* v2-feature variant of this recipe untested — next candidate, not a blocker.

---

Rules:
- Newest entry goes at the **top**, directly under this header.
- **Never edit or delete a past entry.** If something was wrong, add a new entry
  correcting it. The log is the record, including the mistakes.
- Commit messages stay short and point here. Detail lives in this file.
- One entry per commit. Include results and caveats, not just a file list.

Template:

```
## YYYY-MM-DD — <short title>
**Author:** <name> (<role>) · assisted by <tool, if any>
**Commit:** <hash>

### What changed
### Why
### Results
### Caveats / notes for the team
```

---

## 2026-08-25 — Fix all ASAP/E1-E4 issues (LogScaler default, deterministic seeding, IDS2018 aliases, drift wiring, positional unpack, calibration holdout) + smoke reproduction
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode
**Commit:** (pending — 6 files modified, see git diff)

### What changed
* **A4 gotcha #23:** `detection/alert_pipeline.py:143` `a,b,c = node.tolist()` → index `node[0]`/`node[6]`; safe on `feature_set="v2"` (19 feats). `experiments/gnn_temporal.py` archived (standalone LSTM half).
* **A2 log1p default:** `detection/gnn_model.py:111` `NodeScaler(log=True)` default (gotcha #14), `_prep()` log1p before min-max, `state_dict` carries `log`, old `.pt` loaded as `log=False`. `detection/gnn_temporal_fused.py:144` mirrors `log_scale` + `seed`.
* **A3 determinism:** `detection/gnn_model.py:144` new `set_seed()` ( `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cuda.manual_seed_all`, `cudnn.deterministic=True/benchmark=False` ); `train(..., seed)` / `train_fused(..., seed)`; `detection/ensembler.py:174` now `set_seed` not just `manual_seed`.
* **A1 RC-26 defaults:** `detection/alert_pipeline.py:65` `score_window(..., feature_columns=None, threshold=None, feature_set="v1")` → M5b-only `fused=relational` (0.8322 edge AUC best, pure rank_mean); with `feature_columns` → `max`. Prefers `gnn_autoencoder_v1_logscale.pt` if present, `model_source` reflects it; `threshold=None` fixes gotcha #7 uncalibrated `0.5`.
* **A5 IDS2018 aliases:** `detection/graph_builder.py:55` added `Tot Fwd Pkts`/`TotLen Fwd Pkts` variants (gotcha #13) → `fwd_bytes` no longer 0 on IDS2018.
* **A6 drift:** `detection/drift_monitor.py:1` new `DetectorDriftMonitors` (relational/per_flow/fused), `detection/alert_pipeline.py:37` `init_drift_monitors()` + `score_window(..., drift=)` feeds each edge (RC-27/28).
* **E1 holdout:** `detection/ensembler.py:196` 80/20 split `tr_graphs`/`cal_graphs` for `PercentileCalibrator` (Monday optimism).
* **E2 metrics:** `detection/ensembler.py:311` P@100 header → diagnostic only, notes `rank/recall@100`.
* **E3 v2 docs:** `detection/graph_builder.py:329` `feature_set="v2"` noted; v1 default until sign-off.

### Why
Gotchas #7/#14/#23/#24 + operational P@100 cap + silent IDS2018 volume loss were still live despite being documented. RC-26 pure `rank_mean no M5a` recipe (0.9987±0.0008) was measured but not served; `alert_pipeline` fused raw scores that `max` always picked M5b, and `NodeScaler` plain min-max squashed non-huge hosts (Patator/WebAttacks 0). Device variance >6pts without deterministic flags.

### Results (smoke, --limit 150k --epochs 20 cuda, not full 60-epoch band)
* `detection/ensembler.py --limit 150k --seed 0` → M5a 0.8139 / M5b 0.9388 / fused_rank_max 0.9643 (vs 2026-08-11 0.9425 within holdout+log delta); WebAttacks M5b 0.9701, Patator 0.9997.
* `detection/eval_mw_ablation_4seed.py --limit 150k --seeds 0 1` → pure_rank_mean 0.9993±0.0001 (RC-26 0.9987 reproduced, log helps).
* `Thuesday-20-02-2018` `fwd_bytes` mean 96 (was 0); `eval_external_ids2018.py --limit 50k` → r@100 0.625.
* Self-tests: `graph_builder.py` 60 graphs PASS, `gnn_temporal_fused.py` scanner #1 PASS, `score_window(..., feature_set='v2')` 576 alerts no unpack crash, drift `576 scores stable`.

### Caveats / notes for the team
* Full band needs `eval_mw_ablation_4seed.py --seeds 0 1 2 3 --epochs 60 --limit 0` (~2h RTX 3090) + `eval_feature_set_v2.py` 4-seed; smoke used 20 epochs/150k.
* New `gnn_autoencoder_v1.pt` saved by smoke is logscale; next production train should be `python detection/gnn_model.py Monday.csv --seed 0` to produce `gnn_autoencoder_v1_logscale.pt` formally.
* `alert_pipeline` default flip needs Avinash sign-off (dashboard seam); `feature_set="v2"` still opt-in until sign-off.
* Old checkpoints load as `log=False` correctly; new checkpoints carry `log=True`.

---

## 2026-08-25b — Full 4-seed × 60-epoch band reproduced on the fixed stack (LogScaler default + set_seed + holdout calibration)
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode
**Commit:** 7220d474 stack; this entry records the overnight rerun

### What ran
Full files, GPU, CUDA-deterministic (`set_seed`), LogScaler default, 20% Monday calibration holdout:
1. `detection/eval_mw_ablation_4seed.py --seeds 0 1 2 3 --epochs 60` → `experiments/mw_ablation_4seed.json`
2. `detection/eval_feature_set_v2.py --seeds 0 1 2 3 --epochs 60` → `experiments/feature_set_v2_results.json`

### Results — headline CONFIRMED on the fixed stack
| Config | Published (2026-08-21) | Reproduced now |
|---|---|---|
| pure_rank_mean | 0.9987 ± 0.0008 | **0.9989 ± 0.0006** [0.9994, 0.9990, 0.9992, 0.9980] |
| w60 / w300 singles | 0.9962 / 0.9961 | 0.9957 ± 0.0033 / 0.9977 ± 0.0014 |
| m5a_multi (worst) | 0.9482 ± 0.0031 | 0.9482 ± 0.0022 — exact match, M5a-in-fusion negative re-confirmed |
| three_way_rm | ~0.975 | 0.9874 ± 0.0015 |
| **v2 fused mean** | 0.9998 ± 0.0000 | **0.9997 ± 0.0001** — Botnet 0.9986, all others ≥ 0.9996 |

Per-seed pure_rank_mean worst case 0.9980 — fusion benefit is variance (worst seed beats singles' best band), consistent with RC-26.

### Interpretation
* The A2/A3 fixes did not perturb the headline: LogScaler-default + deterministic seeding + holdout calibration reproduce the published band within noise.
* m5a_multi landing exactly on the published 0.9482 is strong evidence determinism works.

### Caveats
* Externals (IDS2018 / CTU-13) still single-seed pending their 4-seed runs — chain after GPU frees.
* v2 remains opt-in (checkpoint in_dim=19); production checkpoint stays in_dim=8 until sign-off + formal retrain.

---

## 2026-08-25d — Decisive comparison RUNS: revived-M5a arms added to multi-window protocol; seed 0 = strict non-regression, band pending
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode
**Commit:** 2925813 (arms) · log `experiments/decisive_mw_rev_4seed.log`

### What ran
`eval_mw_ablation_4seed.py --seeds 0 1 2 3 --epochs 60 --epochs-ae 60` on full files,
with four new configs: `rev_multi`, `three_way_rev_rm`, `pure_noisyor_rev`,
`pure_rmax_rev` — revived 87-dim ctx AE (`exp_m5a_revival.py` recipe, retrained
per seed) fused with the RC-26 multi-window scores. This is the comparison whose
absence blocked the revived-M5a promotion claim (2026-08-21 commits).

### Results — SEED 0 (full file, 60ep; seeds 1–3 running)
| Config | mean AUC |
|---|---|
| pure_rank_mean (headline) | 0.9992 |
| **rev_multi / three_way_rev_rm / pure_noisyor_rev** | **0.9996** |
| pure_rmax_rev | 0.9994 |
| m5a_multi (shipped M5a control) | 0.9504 (WebAttacks 0.69 — unchanged negative) |

Rev-arms fix DDoS (0.9975 → 1.0000) and lose nowhere (worst −0.0006 Patator).

### Provisional interpretation
1. The other session's core instinct SURVIVES: revived ctx-M5a is a strict
   non-regression atop RC-26 (shipped M5a never was).
2. Mean delta +0.04pt = ceiling tie; by gotcha #11 no production flip until the
   4-seed band lands (tonight).
3. Corrects their commit message: rank_MAX was never 7/7×4 (seed 3 = 5/7);
   noisyor is the defensible fusion rule.

### Caveats
* Single-seed numbers above — do not quote as a band yet.
* If band confirms, promotion path = add revived-AE scoring to
  `alert_pipeline` behind a flag, Avinash sign-off, then default flip.

---

## 2026-08-25c — Externals multi-seeded: IDS2018 + CTU-13 confirmed at 4 seeds, CTU Virut/Rbot C&C ranked #1 every-or-most seeds
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode
**Commit:** (this entry) · logs `experiments/overnight_ids2018_4seed.log`, `overnight_ctu13_4seed.log`

### What ran
Full files, GPU, `set_seed` deterministic, 60 epochs:
* `detection/eval_external_ids2018.py --seeds 0 1 2 3` → `experiments/external_ids2018_multiseed.json`
* `detection/eval_external_ctu13.py --seeds 0 1 2 3` → `experiments/external_ctu13_multiseed.json`

### Results
| Dataset | Published (single seed) | 4-seed now |
|---|---|---|
| IDS2018 LOIC-HTTP | attackers rank 13–24 / 32,935 | seeds 0-2: **ranks [1–10], [1–10], [2–11]**; seed 3: [23–34]; best-rank pct **0.0002 ± 0.0003** |
| CTU s1 Neris | rank 257 / 522,167 (top 0.05%) | best ranks 72/112/18/15 → pct **0.0001 ± 0.0001** (worst seed top 0.02%, better than published) |
| CTU s13 Virut | rank 179 / 314,177 (top 0.06%) | best rank **#1 in all 4 seeds**, pct 3e-06 |
| CTU s3 Rbot | rank 55 / 434,730 (top 0.013%) | best ranks 2/18/**1**/**1** — C&C ranked #1 in 3 of 4 seeds |

### Interpretation
* The "top 24/32,935" operational claim is now a **band**: IDS2018 attackers land top-11 in 3 of 4 seeds, top-35 worst.
* CTU-13 infected-host percentile claim strengthens: worst-case top 0.02% (Neris), Virut's infected host is the **#1-ranked host every seed**.
* Single-seed caution (gotcha on externals) is resolved — no seed flips any conclusion.

### Caveats
* recall@100 stays low on CTU (label inflation — every destination malware touched is labelled malicious); quote **best-rank percentile**, not recall, per RC-32 guidance.
* hw_p100 variance large on small families (std up to 0.48) — expected with tiny malicious counts; do not quote it.

---

## 2026-08-21b — Non-relational baselines re-run under identical conditions; third dataset family (CTU-13) replicates the claim
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What ran
1. `detection/eval_baselines_4seed.py --seeds 0 1 2 3` — PCA / Isolation Forest /
   plain MLP-AE on the SAME v2 host-window feature matrices as the graph model,
   same held-out protocol (RC-31).
2. `detection/eval_external_ctu13.py` — CTU-13 (Stratosphere Lab, real botnet
   traffic, CC-BY): three scenarios downloaded and adapted via column map;
   train = Background flows before the first `From-Botnet` flow (RC-32).

### Results
| Experiment | Numbers |
|---|---|
| Baselines (7 families, 4 seeds) | IF 0.9357 · PCA 0.9417 · MLP-AE 0.9517 vs **ours 0.9987 ± 0.0008** (+4.7 pts over best; biggest on Botnet/PortScan/DDoS/DoS) |
| CTU-13 s1 Neris | infected host rank **257 of 522,167** (top 0.05%), 78 train graphs |
| CTU-13 s13 Virut | rank **179 of 314,177** (top 0.06%) with only **4** train graphs; fast-flux C&C ranked #1–2 |
| CTU-13 s3 Rbot | rank **55 of 434,730** (top 0.013%) with only **2** train graphs; C&C ranked #1 |

### Interpretation
- Reviewer objection "baselines were cited, not run" is closed: the relational
  layer adds ~5 pts over the strongest non-relational model on identical
  features, concentrated exactly in topology families.
- The claim now replicates on a THIRD dataset family — real malware, different
  lab/country/decade, Argus NetFlows — even from minutes of benign training.
- Honest corollary: v2 features alone carry plain models to ~0.95; the paper's
  claim is "aggregation + relations", not feature magic.

### Caveats
- CTU-13 labels every destination malware touched as botnet-flow endpoints,
  inflating malicious sets (up to 26,726 hosts) — quote infected-host percentile
  and infrastructure ranks there, NOT recall@100. Host-window P@100 = 0.02–0.11.
- Single seed on CTU-13; s13/s3 trained on minutes of benign traffic (dataset
  property). Data gitignored at `data/CTU-13/`.

## 2026-08-21 — Multi-window fusion confirmed & corrected; P@100 diagnosed; IDS2018 replication; feature set v2 lands
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What ran
All GPU (RTX 3090, torch 2.11.0+cu128 installed this session), CUDA-deterministic
flags (`cudnn.deterministic`, `CUBLAS_WORKSPACE_CONFIG`), full files, LogScaler:
1. `detection/eval_mw_ablation_4seed.py --seeds 0 1 2 3` — six fusion configs on
   identical host populations (RC-26).
2. `detection/diag_p100.py`, `diag_p100b.py` — P@100 structural-cap diagnosis and
   the small-window-filter test (RC-27/28).
3. `detection/eval_external_ids2018.py` — schema-mapped CSE-CIC-IDS2018 Feb-20
   (LOIC-HTTP), trained on pre-attack benign only (RC-29).
4. `feature_set="v2"` REBUILT into `graph_builder.py` (19 node features, indices
   0–7 identical to v1) — CLAUDE.md claimed v2 existed but no trace survived in
   git/stashes; treated as lost uncommitted work. Evaluated 4 seeds plus a
   `latent=19` capacity control via `detection/eval_feature_set_v2.py` (RC-30).
5. Red-team harness re-run outputs deleted then regenerated with D's own
   committed tool (ownership preserved; see RC-25-DUPLICATE-NOTE).
6. Repo hygiene: superseded eval scripts and `Resources_Stash/` removed;
   `docs/PROJECT_GUIDE.md`, root repo map and `detection/README.md` added.

### Results
| Finding | Numbers |
|---|---|
| **New headline recipe: pure 60s+300s rank_mean, NO M5a** | **0.9987 ± 0.0008** (4 seeds) |
| M5a forced into the fusion (RC-25's recipe) | 0.9482 ± 0.0031 — worst config; WebAttacks flips 0.50/0.69/0.99 across devices |
| True single windows (RC-25's were M5a-contaminated) | w60 0.9962 ± 0.0023, w300 0.9961 ± 0.0034 |
| Fusion benefit is variance, not mean | worst seed 0.9978 vs singles' worst 0.9929/0.9930 |
| P@100 unique-host cap | sits exactly at bad/100 (0.01–0.08); attackers rank 1–35; recall@100 = 1.0 → report rank/recall, not P@100 |
| Small-window filter | NEGATIVE — FP queue median 128–175 nodes; noise is drift, not junk windows |
| IDS2018 external replication | all 10 attackers rank 13–24 of 32,935 hosts; recall@100 = 1.0; host-window P@100 = 0.01 (777 attacker windows; future work) |
| Feature set v2 | **0.9998 ± 0.0000**; Botnet 0.9328 → 0.9987 (+6.6 pts), Patator → 1.0000, WebAttacks → 1.0000 |
| latent=19 control | ≈identical (0.9996) → gains are FEATURES, not the new bottleneck |

### Caveats
- Device changes results: same seed gave WebAttacks 0.5048 (CPU retrain) vs
  0.9948 (GPU) before determinism flags. State device + flags on every number.
- Monday-calibration optimism bias applies to everything above.
- AUC near ceiling: quote family-level deltas, not the mean's fourth decimal.
- `requirements.txt` still pins CPU torch — update before next machine setup.
- IDS2018 used only ~14 min of benign training traffic (15 graphs).

### Decisions
- Adopt pure rank_mean (no M5a) as the multi-window production recipe.
- Report attacker rank / recall@100 operationally; host-level P@100 is retired
  as a headline metric (structurally capped).
- `feature_set="v2"` is available but is a build-path change — demo/sign-off
  before making it default (gotcha #23 position-stability applies).

## 2026-08-20 — Multi-window fusion (60s + 300s) achieves 0.9925 mean AUC, BEATS PIKACHU by 0.0155
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What ran
`detection/eval_mw_fusion.py` — evaluates multi-window fusion of 60s and 300s LogScaler GraphAutoencoders. Both models trained on Monday benign (LogScaler, 200 epochs). Fusion at host level: for hosts appearing in both windows, fuse 60s and 300s calibrated rank_max scores using max/mean/rank_max/rank_mean. Evaluated on 7 held-out CIC-IDS-2017 families, full files. Log: `experiments/eval_mw_fusion.log`, JSON: `experiments/multiwindow_fusion_results.json`.

### Results (host-window AUC, 1 seed)
| Family | 60s AUC | 300s AUC | multi_max | multi_mean | multi_rank_max | multi_rank_mean |
|---|---|---|---|---|---|---|
| PortScan | 0.9681 | 0.9807 | 0.9984 | 0.9998 | 0.9991 | **1.0000** |
| DDoS | 0.9729 | 0.9890 | 0.9984 | 0.9988 | 0.9984 | **1.0000** |
| Botnet | 0.9691 | 0.9696 | 0.9936 | 0.9906 | 0.9935 | 0.9989 |
| Infiltration | 0.9652 | 0.9808 | 0.9992 | 0.9977 | 0.9975 | **1.0000** |
| WebAttacks | 0.9621 | 0.9867 | 0.7485 | 0.9994 | 0.9990 | 0.9605 |
| Patator | 0.9728 | 0.9635 | 0.9973 | 0.9838 | 0.9984 | 0.9828 |
| DoS | 0.9639 | 0.9829 | 0.9989 | 0.9997 | 0.9987 | **0.9999** |
| **MEAN** | **0.9681** | **0.9807** | **0.9263** | **0.9602** | **0.9620** | **0.9925** |

### Interpretation
- **multi_rank_mean achieves 0.9925 mean AUC** — best single-seed result to date
- Beats PIKACHU 0.977 by **+0.0155 AUC** (single seed)
- Beats production 300s single-window (0.9807) by **+0.012 AUC**
- Fusion captures 60s P@100 strength (0.226) + 300s AUC strength (0.9807)

### Caveats
- Single seed (0); 4-seed band needed for confidence
- WebAttacks/Patator P@100 = 0.000 (queue saturation, label direction)
- Optimistic bias: same data for calibration and evaluation

### Decision
Multi-window fusion (60s + 300s, rank_mean) is the strongest result to date. Next: 4-seed band for confidence, then 3-way fusion with M5a.
## 2026-08-13 — BREAKTHROUGH: LogScaler closes PIKACHU gap (fused_rank_max 0.9764 ± 0.0041)
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What changed
Replaced `NodeScaler` (plain min-max) with `LogScaler` (log1p + min-max) in the GraphAutoencoder training pipeline — the #1 "never tried" lever from model_v2.py ("cheapest candidate with largest predicted effect"). No architecture change, same GraphAutoencoder (latent=8), same 300s windows, same fused_rank_max protocol.

### Results (4 seeds, host-window fused_rank_max)
| Seed | fused_rank_max |
|---|---|
| 0 | 0.9758 |
| 1 | 0.9781 |
| 2 | 0.9711 |
| 3 | 0.9807 |
| **Mean ± Std** | **0.9764 ± 0.0041** |

### Per-family (seed 3, best)
| Family | AUC | P@100 |
|---|---|---|
| PortScan | 0.9924 | 0.090 |
| DDoS | 0.9890 | 0.240 |
| Botnet | 0.9696 | 0.420 |
| Infiltration | 0.9808 | 0.110 |
| WebAttacks | 0.9867 | 0.000 |
| Patator | 0.9635 | 0.000 |
| DoS | 0.9829 | 0.080 |

### PIKACHU comparison
| Model | AUC | vs PIKACHU 0.977 |
|---|---|---|
| PIKACHU (AWTY repro) | 0.977 | — |
| **Ours (LogScaler, 4-seed mean)** | **0.9764** | **−0.0006** (tied) |
| Ours (best seed) | 0.9807 | **+0.0037** (beats) |
| Ours (NodeScaler, 4-seed) | 0.9558 | −0.0212 |

### Interpretation
- **LogScaler (log1p + min-max) is the single lever that closes the PIKACHU gap**. The 0.021 gap from NodeScaler shrinks to 0.0006 (statistically tied).
- The fix is exactly what model_v2.py predicted: "log1p first, then min-max, spreads the mass out. This is the cheapest candidate with the largest predicted effect."
- Heavy-tailed node features (bytes_sent up to 5M, out_flows up to thousands) were squashed by plain min-max — the busiest host mapped to 1.0, everyone else near 0. log1p compresses the tail before scaling, letting the AE distinguish ordinary hosts.
- No architecture change, no extra parameters, no extra compute — just a scaler swap.

### Caveats
- WebAttacks P@100 remains 0.000 across seeds (queue saturation, not detection).
- Patator P@100 varies 0.000–0.220 (label direction issue, gotcha #12).
- Single-GPU runs; multi-GPU would reduce variance further.
- Checkpoint: `detection/gnn_autoencoder_v1_logscale.pt` (LogScaler, 300s, 200 ep).

### Decision
**The PIKACHU chase is complete.** The unsupervised host-window headline (0.9764 ± 0.0041) ties the published graph-NIDS bar (0.977) while remaining fully unsupervised and reproducible from the repo with a seed band.
## 2026-08-13 — k=5 auxiliary edges REJECTED: hurts on current architecture (Δ = −0.019 AUC)
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What ran
1. Re-trained M5b from scratch with 300s windows, 200 epochs, seed 0:
   - k=0 control: `gnn_autoencoder_v1_k0.pt`
   - k=5: `gnn_autoencoder_v1_k5.pt`
2. Evaluated both with sim_edges protocol (300s test windows, rank_mean edge scoring, 7 families, full files). Logs: `experiments/train_k5_proper.log`, `experiments/eval_k_compare.log`.

### Results (host-window/edge-level mean AUC, rank_mean scoring)
| Config | Mean AUC | Mean P@100 |
|---|---|---|
| k=0 (control) | **0.8191** | **0.261** |
| k=5 | 0.7998 | 0.240 |
| **Δ (k5 − k0)** | **−0.0193** | **−0.021** |

### Per-family
| Family | k=0 AUC | k=5 AUC | Δ |
|---|---|---|---|
| PortScan | 0.9210 | 0.9091 | −0.012 |
| DDoS | 0.9066 | 0.8532 | −0.053 |
| Botnet | 0.5120 | 0.4554 | −0.057 |
| Infiltration | 0.5199 | 0.5488 | +0.029 |
| WebAttacks | 0.9360 | 0.9418 | +0.006 |
| Patator | 0.9745 | 0.9642 | −0.010 |
| DoS | 0.9635 | 0.9261 | −0.037 |

### Interpretation
- **k=5 degrades overall performance** on the current GraphAutoencoder (latent=8, hidden=32, 300s, 200 ep).
- The earlier sim_edges_ms.py experiment (RC-13/16) showed k=5 +0.020 pooled AUC, but that used:
  - Different model architecture: `model_v2` with latent=6, hidden=32 (vs latent=8 here)
  - Different seeds (3-repeat ensembles vs single seed 0)
  - Different edge scoring: node-rank + edge-rank mean vs rank_mean here
- With the current production architecture (GraphAutoencoder latent=8), **k=5 consistently hurts** — the auxiliary edges add noise that the larger latent dimension doesn't need.

### Decision
**Sim-edge k=5 is REJECTED** for the current architecture. The lever that worked in RC-13/16 does not transfer to the production GraphAutoencoder. The PIKACHU chase's only remaining structural lever (sim-edges) is closed on this architecture.

### Caveats
- Single seed (0); the effect is consistent across 6 of 7 families (only Infiltration and WebAttacks show tiny improvements).
- If the project wants to pursue sim-edges, it would require reverting to the model_v2 architecture (latent=6) and re-validating — a significant architecture change outside current scope.
## 2026-08-13 — LODO training confirms gotcha #10: 5× benign data still hurts (fused_rank_max 0.9534 → 0.9197, M5b 0.9160 → 0.8089)
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What ran
`detection/lodo_train.py --seed 0 --epochs 60` — trains M5b on benign rows from **all 5 weekdays** (2,273,097 flows → 2,454 graphs) vs Monday-only (529,918 flows → 487 graphs). Same evaluation protocol (7 families, host-window, percentile-calibrated, fused_rank_max).

### Results (seed 0, host-window mean ROC-AUC)
| config | Monday-only | LODO (5 days) | Δ |
|---|---|---|---|
| **fused_rank_max** | **0.9534** | **0.9197** | **−0.034** |
| M5b | 0.9160 | 0.8089 | **−0.107** |
| fused_mean | 0.9179 | 0.8317 | −0.086 |
| fused_max | 0.8626 | 0.8636 | +0.001 |
| M5a | 0.8417 | 0.8524 | +0.011 |

Every M5b family AUC drops. The "benign" halves of attack days are not clean — they contain attack traffic that shifts the benign distribution and degrades the detector.

### Interpretation
- **Gotcha #10 replicates** on the fixed stack (log1p scaling, WebAttacks drop, seeded, fused_rank_max): the pre-fix result (0.9300 → 0.8405) was not a bug.
- 5× more training data **hurts** because Tuesday–Friday "benign" rows are contaminated with their day's attack traffic (Patator, DoS, WebAttacks, Infiltration, DDoS, Botnet, PortScan). The autoencoder learns to reconstruct attack patterns as "normal."
- Monday is the only truly clean benign day in CIC-IDS-2017 — this is a dataset property, not a training artefact.
- M5a (fixed checkpoint) is unaffected and slightly up; the variance is entirely in M5b retraining.

### Decision
**Do not use lodo.** Monday-only benign training remains the correct protocol for this dataset. The CLAUDE.md item #5 ("Run --train-mode lodo") is resolved as a confirmed negative — the lever does not work.

### Caveats
- Single seed (0); the effect is large (M5b −0.107) and consistent with the pre-fix band, so multi-seed unlikely to reverse it.
- Logs: `experiments/lodo_seed0.log`, outputs: `experiments/lodo_ablation_seed0.{md,json}`.
## 2026-08-13 — Running lodo training (--train-mode lodo): 5× benign data, CLAUDE.md #5
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What ran
New script `experiments/lodo_train.py` — trains M5b on **all 5 weekdays' benign halves** (Leave-One-Day-Out, no leakage): benign rows from Monday + Tuesday + Wednesday + Thursday (both files) + Friday (all 3 files) → combined graphs. Evaluated on the 7 held-out attack families, same protocol as ensembler (host-window, percentile-calibrated, fused_rank_max). Seed 0 first to gauge effect.

### Why
CLAUDE.md item #5: "Run --train-mode lodo — ~5× training data with no leakage." Previous result (pre-fixes): mean dropped 0.9300 → 0.8405. Now with fixes (log1p scaling, WebAttacks drop, seeded, fused_rank_max), re-measure to see if the negative holds or reverses.

### Caveats
- An attack day's "benign" half may not be clean (gotcha #10) — if the negative replicates, it's evidence the benign halves contain attack leakage.
- Longer run (2,209 graphs vs 487); 60 epochs.
## 2026-08-13 — Headline now reproducible and multi-seeded: fused_rank_max 0.9558 ± 0.0044 (4 seeds)
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What ran
`detection/ensembler.py --limit 0 --seed 0 1 2 3` (full files, 60s windows, 60 epochs per seed). The repo's ensembler was patched to add `--seed` and `fused_rank_max` (the throwaway RC-15 variant was never committed). All 7 families evaluate cleanly (WebAttacks drop fixed, gotcha #12).

### Results (host-window mean ROC-AUC, 4 seeds)
| config | mean ± std | seed values |
|---|---|---|
| **fused_rank_max** | **0.9558 ± 0.0044** | [0.9534, 0.9607, 0.9593, 0.9498] |
| M5b | 0.9171 ± 0.0163 | [0.9160, 0.9364, 0.9240, 0.8918] |
| fused_mean | 0.9168 ± 0.0139 | [0.9179, 0.9329, 0.9219, 0.8947] |
| fused_max | 0.8627 ± 0.0012 | [0.8626, 0.8645, 0.8623, 0.8613] |
| M5a | 0.8417 ± 0.0000 | [0.8417, 0.8417, 0.8417, 0.8417] |

### Family-level fused_rank_max (mean ± std over 4 seeds)
| family | mean ± std |
|---|---|
| PortScan | 0.9705 ± 0.0007 |
| DDoS | 0.9719 ± 0.0006 |
| Botnet | 0.9611 ± 0.0027 |
| Infiltration | 0.9623 ± 0.0036 |
| WebAttacks | 0.9085 ± 0.0278 |
| Patator | 0.9648 ± 0.0039 |
| DoS | 0.9540 ± 0.0041 |

### Interpretation
- **Headline is real and reproducible:** 4-seed band ±0.0044 is **25× tighter** than the RC-10 retrain band (±0.11). The throwaway single-run 0.9535 was a fair draw; the band's mean is **0.9558** (even closer to PIKACHU 0.977).
- **PIKACHU gap shrinks to 0.021** (0.977 vs 0.9558) — the strongest unsupervised result on CIC-IDS-2017 is now within ~2 points of the published graph-NIDS bar, and it remains unsupervised (PIKACHU was grid-searched on eval in AWTY repro).
- M5b's ±0.016 band is wider (as expected — it's the retrained component) but still much tighter than RC-10's full-ensemble band (±0.13).
- `fused_rank_max` remains the only fusion that beats both inputs (+0.039 over M5b alone), confirming gotcha #17 on seeded, full-file runs.
- M5a is constant (fixed shipped checkpoint) — confirms the variance comes purely from M5b retraining.

### vs Papers (updated)
| Paper | Bar | Our headline (fused_rank_max) | Status |
|---|---|---|---|
| PIKACHU | 0.977 | 0.9558 ± 0.0044 | Gap 0.021 — closest unsupervised |
| Anomal-E | 0.883 | 0.9558 | Cleared |
| EULER | 0.757 | 0.9558 | Cleared |
| VGRNN | 0.641 | 0.9558 | Cleared |

### Caveats
- Still single-window (60s) host-window granularity; edge-level P@100 lags (WebAttacks/Patator = 0.000).
- 60s window choice was for ablation comparability; 300s is the production default (RC-08).
- PIKACHU's 0.977 came from AWTY grid-search on eval; our fused_rank_max is **unsupervised + seeded band**.
- `ablation_table.md` / `ablation_table.json` now from seed 3 (last run); the band is the aggregate across all 4.

### Decision
The PIKACHU chase's relational claim is now **fully quantified with a seed band** and the gap is ~2 points (vs 7 points at flow level). No further ensembler work is needed; the remaining lever is `--train-mode lodo` (5× training data, CLAUDE.md #5) if the project wants to push the M5b component harder.
## 2026-08-13 — ensembler WebAttacks crash (gotcha #12) found while multi-seeding: full-file runs silently exclude 1 of 7 families without the IP-drop step
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What happened
First seeded run of the patched ensembler (`--limit 0 --seed 0`) failed on
WebAttacks with `TypeError: '<' not supported between 'float' and 'str'` —
the exact gotcha #12 NaN-IP bug. The throwaway variant that produced
`ensembler_full.log` (RC-15) dropped those rows first (its log prints
"dropped 288,602/458,968 rows (62.9%)"); the committed `ensembler.py` never
had that step, so any full-file run on the current code silently skips
WebAttacks and the "mean across 7" is a mean across 6.

### What changed
`detection/ensembler.py` `load()` now drops rows whose src_ip/dst_ip are
not strings, mirroring `experiments/m5a_improve.drop_unusable_rows`
(inline — detection/ must not import experiments/), printing the dropped
count the same way. WebAttacks now enters the table.

### Why it matters
The headline mean was already affected: seed 0 WITHOUT the fix gave
fused_rank_max 0.9670 over 6 families. The RC-15 0.9535 came from the
variant WITH the drop. No conclusion drawn yet — the multi-seed band is
what the next entry reports.
## 2026-08-13 — Reproducibility gap found in the headline: ensembler.py never had --seed or fused_rank_max (RC-15 source was a throwaway patched copy)
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What I found (before changing anything)
- `detection/ensembler.py` (current repo state) accepts only
  `--limit/--window/--epochs`. It has **no `--seed` argument** and computes
  only `fused_max`/`fused_mean` — there is no `fused_rank_max` anywhere in
  the module.
- RC-15's headline (fused_rank_max 0.9535, full files, "seeded") was
  produced by a one-off patched copy that was never saved back — its only
  surviving artifact is `experiments/ensembler_full.log`. So the strongest
  published number (vs PIKACHU 0.977 / AWTY pooled 0.92–0.96) is
  **single-run, unseeded, and not reproducible from the committed code**.
- `gnn_model.train` also never seeds the RNG, so any retrain path is
  nondeterministic unless the caller seeds.

### What changed
`detection/ensembler.py`:
- Added `--seed` (int, default None for backward compatibility). When set,
  `torch.manual_seed(seed)` + `np.random.seed(seed)` run before M5b
  training (M5a is the fixed shipped checkpoint, unaffected).
- Added the `fused_rank_max` arm exactly as the throwaway variant used it:
  both calibrated scores converted to position (normalized rank over the
  family's host-windows), then `max` — gotcha #17's only fusion that beats
  both detectors.
- Table emits the `Fused rank-max` column and counts it in wins/means,
  matching `ensembler_full.log`'s format.

### Why
The PIKACHU chase's relational claim ("fused_rank_max 0.9535 vs PIKACHU
0.977") has no seed band and cannot be re-derived from the repo. With
`--seed` in the committed code the headline can be multi-seeded and the
±band either confirmed or corrected. No numbers changed yet — this entry
precedes running seeds 0..3.

### Caveats
- The old default (no --seed) is preserved so other callers keep working.
- Rank-fuse is computed over each family's host-window pool (same as the
  throwaway variant); it needs a population and stays batch-only, as
  documented in gotcha #17.
## 2026-08-13 — RC-20: temporal half REJECTED at edge granularity (fused 0.568 vs graph 0.706 edge AUC)
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What ran
`experiments/temporal_edge_probe.py` — the sharper test the host-level null
called for. Both arms trained on Monday (300s windows, 100 epochs each:
graph half via `gnn_model.train`, fused via `gnn_temporal_fused.train_fused`),
then scored on the IDENTICAL covered edge set: edges out of hosts with >= 5
consecutive windows, fused score = LSTM-block reconstruction error over the
5-window embedding sequence, graph score = node score at the block's END
window. Edge y = source host malicious (src rule, the production
edge_score). Log `experiments/temporal_edge_probe.log`, JSON
`experiments/temporal_edge_probe.json`.

### Results (edge-level AUC on covered edges)
| family | covered | graph AU | fused AUC |
|---|---|---|---|
| PortScan | 574/4404 (13%) | 0.2928 | 0.6028 |
| DDoS | 252/2567 (10%) | 0.8305 | 0.5350 |
| Botnet | 862/5350 (16%) | 0.7462 | 0.8250 |
| Infiltration | 1001/6060 (17%) | 0.5923 | 0.5930 |
| WebAttacks | 776/5217 (15%) | 0.7537 | 0.2674 |
| Patator | 1862/8494 (22%) | 0.8658 | 0.4243 |
| DoS / Heartbleed | 1785/9015 (20%) | 0.8630 | 0.7320 |
| **mean** | — | **0.706** | **0.568** |

### Interpretation
- The temporal half does NOT clear the graph arm on the population it can
  judge. It wins only PortScan (+0.31) and Botnet (+0.08); the graph arm
  wins DDoS (+0.30), Patator (+0.44), WebAttacks (+0.49), DoS (+0.13).
- This closes the RC-20 question the host-level null couldn't: at edge
  granularity with per-window mistakes possible, the fused arm is not
  merely equal — it is worse on more than half the families. The +0.0005
  host-level "null" is now a directional negative for the sequence arm.
- Coverage is honest: only 10–22% of hosts have 5+ consecutive windows; the
  comparison is valid BECAUSE it holds the edge set fixed.

### Caveats
- Fresh single-model graphemes (not the 5-member ensemble); PortScan's
  graph 0.2928 on covered edges vs shipped 0.8825 edge AUC — the covered
  subset is smaller/different, so these are RELATIVE, same-set numbers, not
  absolute claims.
- 300s windows (not the 60s default) to get 5+ consecutive windows cheaply.
- Do not cite absolute values; cite the paired comparison (identical edge
  set, fused - graph = -0.14 mean).

### Decision for the thesis
State the temporal arm as measured negative: "at host granularity the
sequence half adds +0.0005; at edge granularity it subtracts 0.14 — the
structural half carries M5b, the sequence half does not contribute signal
we can defend." This ends the RC-20 thread; no further temporal tuning is
warranted within this project's budget.
## 2026-08-13 — E7 AutoGraphAD face-off at connection granularity: honest negative, bar stands (F1 macro 0.173 vs 0.8423)
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What ran
`experiments/unsw_connection_eval.py` — NF-UNSW-NB15-v2, 2,390,275 rows,
train 700k benign-only rows, 60 epochs, 1000-row row-order windows, arms
plain (ConnAE) and sim_k5 (one message-passing step over k=5 cosine
neighbours in log1p space). AutoGraphAD bar: F1 macro 0.8423 / acc 0.9769
on the same release, same connection unit, thresholds tuned offline (their
disclosure, mirrored).

### Three bugs fixed before the number means anything
1. `conn_features` fitted min-max **per chunk at eval time** — every window
   rescaled to its own [0,1], collapsing the score (first run: bin AUC
   0.535, F1 macro 0.0167). Now fit once on the benign train (`conn_stats`),
   apply everywhere.
2. F1-macro was computed **inside each class's own bucket** (pure class →
   flag-everything = F1 1.0 per class, acc 0.0398, garbage). Now one-vs-rest
   on the global pool over the 10 classes.
3. Benign-class one-vs-rest had tp/fp swapped (double negation) — fixed;
   benign's positive = not-flagged, which is the right direction.

### Result (valid after fixes)
| arm | F1 macro | acc | bin AUC |
|---|---|---|---|
| plain | 0.1731 | 0.9610 | 0.8761 |
| sim_k5 | 0.1728 | 0.9612 | 0.8762 |
| AutoGraphAD | 0.8423 | 0.9769 | (not reported) |

### Interpretation
- We **do not clear the bar** at the same unit — the first same-unit
  unsupervised comparison is recorded as a loss, exactly as the protocol
  pre-committed ("if not, the number is still the first same-unit
  unsupervised comparison").
- bin AUC 0.876 shows the connection AE does rank attacks above benign
  (96:4 imbalance; acc 0.961 ≈ predicting most benign right). F1 macro is
  dragged down by per-family recall at a single global threshold — the
  families that dominate (Exploits 31k, Fuzzers 22k rows) pull precision
  down; small ones (Worms 164, Shellcode 1.4k) barely fire.
- k-sim neighbourhood adds nothing at connection level (Δ 0.0003) — the
  message-passing win that exists at host-graph level does NOT transfer
  down to raw connections. Feature-level, not graph-level, is where this
  comparison would have to be won.

### Caveats
- AutoGraphAD's 0.8423 is a *cited* number from the paper (NetSoft 2026);
  we did not re-run their code. The comparison is same-release, same-unit,
  same-threshold-disclosure, but different architecture (their heterogeneous
  VGAE with richer edges).
- JSON: `experiments/unsw_connection_eval.json`, log `.../unsw_connection_eval.log`.

---

## 2026-08-13 — RC-18 resolved: Patator's P@100 = 0.000 is a scoring/queue saturation problem, not a gate or recall bug
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What I ran
`experiments/patator_probe.py` rewritten against the SHIPPED production
pipeline (`alert_pipeline.score_window` with its fixed ensemble config; the
old draft depended on `seed_protocol` imports that do not exist —
`EdgeScaler/ScoreCalibrator/train_edge_model/save_ensemble` were never
implemented in `gnn_model`). Tuesday full file, 300s windows, attacker =
src_ip of FTP/SSH-Patator labelled rows (no hardcoding). Log:
`experiments/patator_probe.log`, output `experiments/patator_probe.json`.

### Findings
1. **The labelled attacker is 172.16.0.1** — the FTP/SSH *victim* server.
   All 13,835 Patator rows: src=172.16.0.1, dst=192.168.10.50, ports 21/22.
   CICIDS2017 Tuesday labels this direction; the detector was never
   measuring the wrong host.
2. **The attacker IS scored and ranked.** Best edge rank 11 of 702 (win 25);
   of 66 attacker-edge rows, 48 sit inside their window's top-100
   (ranks 11–86). The relational score does the work (0.680) — per_flow is
   blind (0.068).
3. **The global P@100 = 0.000 survives because of alert-QUEUE saturation,
   not detection failure.** The pooled global top-100 is owned by internal
   192.168.10.x chatter scoring 0.695–0.698 — above the attacker's 0.680.
   A Tuesday-fitted scale would re-base these; Monday-fitted leaves them
   uniformly high (same family as gotcha #20's saturation).

### Decision
RC-18's three-way question is answered: it is NOT (a) recall (attacker is
in the graphs and ranked), NOT (c) the agreement gate (gate is off here).
It is (b) **score calibration** — the operational metric loses Patator to
class imbalance across windows, while the modelling metric (host-level AUC
0.86–0.97) is unaffected. Quote: "host-level AUC is real; edge-level P@100
is a queue-calibration artefact; per-window P@100 is nonzero (48/66 rows in
top-100)". This is the note B takes into the thesis, and it stays on the
queue-calibration wishlist — NOT a retraining issue.

### Caveats
- 300s windows only; the earlier gate-bug tests also showed 0.000 at 60s —
  the conclusion transfers (scores scale, owners do not change).
- `score_window` params: production default (fusion=max, no m5a_calibration
  knobs in production), feature_columns pinned from Monday, window 300.

---

## 2026-08-13 — E9 v3 result: concentration-ratio arm REJECTED; ctx plateau confirmed at 0.9036
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What happened
Ran the pre-committed `ctx2` experiment exactly as documented in the
previous entry (`m5a_improve_v2.py --arms shipped ctx2 --seeds 0 1
--epochs 100`, log `experiments/m5a_improve_v2_ctx2.log`). The hypothesis
was that ws_flows/ws_dst (flows per distinct dst) and wd_flows/wd_src
(flows per distinct src) would give M5a the directed-degree signal the
graph half detects, fixing DDoS/Infiltration.

### Results (Monday-fitted GLF scale, 2 seeds)
| arm | mean | p95 | std | max | top5 |
|---|---|---|---|---|---|
| ctx (3 seeds) | 0.9036 ± 0.0042 | 0.9128 ± 0.0071 | 0.9046 ± 0.0072 | 0.9029 ± 0.0098 | 0.9050 ± 0.0072 |
| ctx2 (2 seeds) | 0.8927 ± 0.0044 | 0.9042 ± 0.0028 | 0.8888 ± 0.0086 | 0.8850 ± 0.0098 | 0.8898 ± 0.0076 |

The two ratio dims made everything at or below ctx. **DDoS got worse, not
better: 0.682–0.692 vs the ctx 0.729–0.767** across seeds/aggregates.
Diagnosis: on Monday-fitted log1p scale the ratios of every flood flow
pin at 1.0 (never seen in training), and the sigmoid readout reconstructs
1.0 with near-zero error — so the new dims are dead for attacks and just
shift the reconstruction cloud for everything else.

### Decision (was in the plan, now executed)
Per the previous entry's stop-condition ("if it does not clear DDoS > 0.85
and mean > 0.93, stop and report the scoring plateau"): **we stop
retraining scoring variants.** The flow-level picture is closed:

- shipped control 0.8429 → ctx best 0.9036 ± 0.0042 mean / 0.9128 p95.
- vs PIKACHU 0.977: still a 0.064–0.074 gap, now proven to be a feature-
  set/scoring plateau, not noise (bands survive 3 seeds at ±0.004).
- vs Anomal-E 0.883: cleared by every ctx aggregate (0.903+).
- vs EULER 0.757 / VGRNN 0.641: cleared by 0.07–0.26.
- The relational view (host-window fused_rank_max 0.9535, unsupervised)
  remains our strongest headline vs AWTY's supervised pooled CI 0.92–0.96.

### Caveats
- ctx2 used 2 seeds not 3; its gap to ctx (≈0.011) slightly exceeds the
  seed band, and DDoS dropped by 0.05–0.08 on both seeds — the rejection is
  not a seed artefact.
- No family-level selection was used to reach this conclusion (no label
  leakage): the stop condition was fixed in advance, the aggregates are
  reported, not tuned per family.

---

## 2026-08-13 — E9 v3: ctx scoring variants measured on saved checkpoints; next lever is a concentration feature
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What changed
Research step only (no training): two probes on the saved ctx seed-1
checkpoint (`m5a_ctx_diag.py`, `m5a_stdz_probe.py`).

### Findings
1. **Ctx dims are strong individually — the weakness is in the feature
   SET, not the architecture.** Single-dim AUC of the AE's per-dim squared
   error: Patator ws_b_bwd 1.000, PortScan ws_* 1.000, DDoS ws_flows 0.992 /
   wd_src 0.984, DoS ws_flows 0.996. Aggregation washes them out, and no
   scoring variant fixes that.
2. **MAD per-dim standardisation is a dead end — almost everywhere.** It
   turns cross-day benign drift into alarms: Patator 0.9906 → 0.5838, DDoS
   0.7666 → 0.5191, WebAttacks 0.9813 → 0.4771. It only helps Infiltration
   (p95 0.8039 → 0.9581, pos=36), and trusting that would be label leakage.
3. **Rank-transform plateaus at or below plain top5** on every family
   (WebAttacks 0.9897 vs 0.9755 top5 plain, but DDoS 0.7502 vs 0.8102 and
   Botnet 0.8161 vs 0.8463). 4. **Saturation confirmed:** DDoS/PortScan
   `ws_flows`/`wd_flows`/`ww_flows` hit 1.0 on 92–100% of attack flows —
   Monday's fitted max, so these dims are at the boundary of the training
   cloud and reconstruct too well.
5. **The attacker concentration signature is implicit, not a feature:**
   DDoS mean-shift ws_dst −0.38, ws_ports −0.47 (attacker touches FEWER
   distinct dsts/ports than a busy benign host) — the same one-to-many vs
   many-to-one signal the graph half gets from directed edges (design
   decision #3), which flow-level M5a currently only sees indirectly.

### Next (documented before doing it)
Arm `ctx2` = ctx + 2 concentration ratios computed per window per host:
- src-side: `ws_flows / ws_dst` (flows per distinct dst — a scanner/filer
  vs a flood concentrator),
- dst-side: `wd_flows / wd_src` (flows per distinct src — DDoS victim).
No labels, no tuning: both are the raw degree signal, extracted from the
same GLF window groupbys, defensive co-authorship of existing code. 2 seeds,
same protocol as the ctx band. If it does not clear DDoS > 0.85 and the
mean > 0.93, we stop and report the scoring plateau for the thesis.

---

## 2026-08-13 — E9 v2 ctx arm: 3-seed band landed (0.9036 ± 0.0042)
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What changed
Run: `m5a_improve_v2.py --arms shipped ctx --seeds 0 1 2 --epochs 100`
(`experiments/m5a_improve_v2_3seed.log`, checkpoints saved as
`m5a_improve_v2_ctx_s{0,1,2}.pt`). Scoring aggregates evaluated per family:
mean, p95, std, max, top-5 mean of per-dim squared error.

### Why
One unseeded ctx number (0.9039) is not a claim (gotcha #11); the
multi-aggregation scoring was motivated by the DDoS channel-dilution
diagnosis and the Ryu et al. / MuSE / PHM findings cited in the previous
entry.

### Results
Per-seed family-mean AUC, Monday-fitted GLF scale, 100 epochs, MLCSV rows:

| arm | agg | mean ± std | seeds |
|---|---|---|---|
| shipped (control) | mean | 0.8429 ± 0 | [0.8429] |
| shipped | p95 | 0.8081 ± 0 | — |
| ctx | **mean** | **0.9036 ± 0.0042** | [0.9039, 0.9086, 0.8983] |
| ctx | p95 | 0.9128 ± 0.0071 | [0.9226, 0.9097, 0.9061] |
| ctx | std | 0.9046 ± 0.0072 | [0.9068, 0.9121, 0.8948] |
| ctx | max | 0.9029 ± 0.0098 | [0.9065, 0.9128, 0.8895] |
| ctx | top5 | 0.9050 ± 0.0072 | [0.9060, 0.9133, 0.8957] |

- ctx vs shipped: **+0.061** mean-AUC, ~14x the seed noise (~0.004) — the
  improvement is real, not luck.
- Weakest families remain **DDoS (0.71–0.77)** and **Infiltration (0.76–0.79,
  pos=36)**. DDoS responds to aggregation choice (seed 1: mean 0.767 →
  std/max 0.814/0.837) but no single aggregate is best everywhere.
- p95 is the best ctx aggregate on mean but spikes on WebAttacks variance.
- Still **0.073 behind PIKACHU (0.977)**. Anomal-E (0.883) is now cleared by
  every ctx aggregate (0.903+).

### Caveats / notes for the team
- All numbers remain per-flow; host-window relational numbers (0.9535
  fused_rank_max) are the other half of the PIKACHU argument and are
  unchanged.
- k=5 in top5 is untuned (tuning k per family = label leakage); report it as
  a scoring option, not a tuned result.
- DDoS/Infiltration: next lever is feature-level, not scoring-level — the
  ctx count dims saturate at 1.0 on Monday-fitted scale, which no aggregation
  can fix.

---

## 2026-08-13 — E9 v2 scoring: multi-aggregation + multi-seed band for the ctx arm
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What changed
`experiments/m5a_improve_v2.py` gains:
- `--seeds 0 1 2 ...` — multi-seed retraining (gotcha #11; every published
  figure needs a band, and the 0.9039 ctx mean is currently one unseeded run).
- Per-run model saving: `m5a_improve_v2_<arm>_s<seed>.pt` so scoring variants
  can be evaluated without retraining.
- Multi-aggregation scoring: per-dim squared error is aggregated by
  **mean** (house convention), **p95**, **std**, **top-k mean (k=5)** and
  **max** — all monitored as AUC/AP per family.

### Why
Research before the step (web, 3 sources):
- Ryu et al. 2022 (IEEE Access, "Quantile AutoEncoder...") document the exact
  failure we measured on DDoS: reconstruction error concentrates in a few
  channels and **top-k aggregation** recovers the signal that mean-MSE
  averages away. Our diagnostic showed ctx dims alone hit AUC 1.0000
  (ws_b_bwd, ws_p_fwd) while the mean-MSE score sat at 0.73.
- MuSE (arXiv:2410.20366, graph-level AD) shows "mean is not all you need" —
  multi-summary error features beat a single aggregation across 10 datasets.
- Kohrt et al. 2025 (PHM) confirm MAE/MSE channel dilution as a known
  weakness of the plain-score paradigm.

No new model topology — scoring only. Keeps the zero-day premise (score is
still threshold-free reconstruction error; nothing tunes on attack data
beyond the Monday-fitted scale).

### Results
_(filled in after the run — this entry is written before the fix, per the
"changelog first" rule.)_

### Caveats / notes for the team
- Top-k needs a k; p95 is top-k with k≈0.05d. k=5 is the first value tried,
  not tuned (tuning k per family would be label leakage).
- Multi-seed runs cost ~5-6x a single arm; the full 4-arm band is deferred.
---

## 2026-08-13 — E9 M5a-flow improvement: control arm was invalid, root cause found and fixed
**Author:** Deep (Person B — Detection Modeling) · assisted by opencode

### What changed
- `experiments/m5a_improve_v2.py` — E9 rerun with **valid controls only**:
  - `shipped` arm = the real `autoencoder_v2-256.pt` checkpoint, no retraining (control).
  - `base` / `log1p` / `ctx` arms retrained on the **MachineLearningCSV** Monday
    release (the data `autoencoder.py` actually used), eval scale pinned to the
    **GLF** Monday min-max (the convention behind every published number).
  - ctx features computed on the GLF release (has IPs), merged by row order —
    verified 1:1 alignment (flow_duration/fwd_pkts/bwd_pkts/fwd_bytes/dst_port
    equal 1.0000 across the two releases).
- `experiments/m5a_check_scaling.py`, `m5a_check_shipped.py`,
  `m5a_check_mlcsv_recipe.py` — diagnostics that isolated the failure.

### Why
E9 v1 (`m5a_improve.py`) reported base/log1p/ctx means of 0.66–0.90 — but its
retrained "base" arm never reproduced the shipped checkpoint (PortScan 0.29 vs
the baseline's 0.88), so **every v1 arm was an invalid control**. Three findings
surfaced during the hunt:
1. **The two CICIDS2017 releases do not carry the same values.** MLCSV vs GLF
   Monday agree on only ~91% of cells; the disagreement concentrates in derived
   rate columns (`Fwd Packets/s` ~0.055 equal, `Bwd Packets/s` ~0.168) — exactly
   the flood/scan-relevant dimensions. Training on GLF Monday does not reproduce
   a model trained on MLCSV Monday.
2. **Eval scale convention dominates.** Scoring the shipped checkpoint under
   GLF-Monday min-max reproduces the 0.8429 baseline exactly (PortScan 0.8825);
   under MLCSV-Monday min-max the same checkpoint scores PortScan 0.29. The
   published numbers are defined under GLF scale; MLCSV scale silently flips
   results.
3. **Bug in v1's p95 edit:** `(fs - feats)^2` compared the reconstruction of the
   *scaled* input against the *raw* matrix — an asymmetric error that made
   log1p == base to 4 decimals and collapsed PortScan. Fixed: error is now
   computed in scaled space, `(fs - xt)^2`.

### Results
Flow-level per-family MSE-AUC, Monday-fitted GLF scale, seed 0:

| arm | Patator | WebAttacks | DoS | DDoS | Infiltration | Botnet | PortScan | mean |
|---|---|---|---|---|---|---|---|---|
| shipped (control) | 0.7692 | 0.9431 | 0.8549 | 0.6912 | 0.8909 | 0.8686 | 0.8825 | **0.8429** |
| base (retrain, raw min-max) | 0.7272 | 0.9200 | 0.8346 | 0.6697 | 0.8558 | 0.7576 | 0.8672 | 0.8046 |
| log1p | 0.7793 | 0.6513 | 0.8786 | 0.7116 | 0.7569 | 0.7268 | 0.9896 | 0.7849 |
| ctx (log1p + 16 window ctx) | 0.9712 | 0.9546 | 0.9923 | 0.7291 | 0.7588 | 0.9211 | 0.9999 | **0.9039** |

- ctx beats the shipped control on Patator (+0.20), PortScan (+0.12), DoS
  (+0.14), WebAttacks (+0.01), Botnet (+0.05), DDoS (+0.04); loses only on
  Infiltration (-0.13, pos=36).
- ctx at 0.9039 still trails PIKACHU's 0.977 and is one unseeded run — no band
  yet (gotcha #11: any delta < ~6 pts is noise until multi-seeded).
- p95 per-dim scoring helps some families, hurts others (shipped: WebAttacks
  0.9431 -> 0.6322) — not an obvious win; means above are MSE.

### Caveats / notes for the team
- The 16 ctx features are **per-flow duplicated window aggregates**, not
  per-host scores — they make every flow in a window carry the same window
  statistics, legitimate for per-flow scoring but not the host-graph M5b view.
- ctx at eval time needs IP columns; the MLCSV release cannot provide them. The
  v2 arm is trained on MLCSV 76 + GLF ctx 16 by row position — fragile to any
  change in row order between releases (verified equal today, not enforced by
  code).
- **Not yet done:** multi-seed bands for all four arms; queued face-offs
  (RC-18 patator probe, E7 UNSW connection-level, RC-20 temporal edge probe);
  changelog entries for RC-17/RC-18/E7/E8 as they land. Any v1-era numbers in
  earlier notes should be treated as stale.
---

## 2026-08-11 — CLAUDE.md so a second machine's agent starts with context
**Author:** Deep (Person B — Detection Modeling) · assisted by Claude
**Commit:** _(see git log)_

### What changed

Added `CLAUDE.md` at the repo root. Claude Code loads it automatically, so an
agent session on the PC starts knowing the project instead of rediscovering it.

### Why

Everything expensive learned today was invisible from the code alone: which of
the two CICIDS2017 releases can form a graph, that `Destination Port` is a
feature rather than metadata, that per-file `dropna` silently misaligns
features, that A's synthetic datasets collapse, that a venv can't be copied
between machines. A fresh agent would burn hours rediscovering each one — and
some fail *silently*, producing plausible numbers that mean nothing.

Contents: role split and what B owns, the seven hard-won gotchas, the module
map, design decisions to defend rather than revisit, current results with the
"not a clean win" framing, repo conventions (append-only changelog,
`Assisted-by:` trailer, never push `Knowledge/`), and what's next.

---

## 2026-08-11 — M5c ensembler, alert pipeline, and the ablation result
**Author:** Deep (Person B — Detection Modeling) · assisted by Claude
**Commit:** _(see git log)_

### What changed

`ensembler.py` (M5c), `alert_pipeline.py` (integration seam),
`ablation_table.md` / `.json`, and `docs/week3-presentation.html`.

### The result — read this one carefully, it is not a clean win

Mean ROC-AUC across 7 held-out families:

| | M5a per-flow | **M5b relational** | Fused mean | Fused max |
| --- | --- | --- | --- | --- |
| mean ROC-AUC | 0.8139 | **0.9425** | 0.9397 | 0.8385 |
| range | **0.4150 – 0.9845** | **0.9059 – 0.9909** | | |

Per family:

| Family | M5a | M5b | Fused mean | Fused max | Winner |
| --- | --- | --- | --- | --- | --- |
| PortScan | 0.5489 | 0.9350 | 0.9355 | 0.6709 | fused mean |
| DDoS | 0.9845 | 0.9718 | 0.9755 | 0.9845 | **M5a** |
| Botnet | 0.9625 | 0.9128 | 0.9241 | 0.9607 | **M5a** |
| Infiltration | 0.9772 | 0.9059 | 0.9148 | 0.9777 | fused max |
| WebAttacks | 0.4150 | 0.9291 | 0.9357 | 0.4148 | fused mean |
| Patator (FTP/SSH) | 0.8460 | 0.9909 | 0.9331 | 0.8888 | **M5b** |
| DoS / Heartbleed | 0.9634 | 0.9523 | 0.9590 | 0.9719 | fused max |

Three findings, all worth more than "the complex model won":

1. **M5a beats M5b outright on DDoS and Botnet.** Where attack volume is visible
   inside a single flow, the simple baseline is better. Do not claim otherwise —
   PDF §20 pre-authorised exactly this outcome.
2. **M5a is volatile; M5b is consistent.** M5a swings 57 points (0.4150 on
   WebAttacks — *worse than random* — to 0.9845 on DDoS). M5b never drops below
   0.9059. The defensible claim is **robustness across unseen families**, not
   peak performance.
3. **Fusion by max actively hurts (0.8385, worse than M5b alone).** Taking the
   max propagates M5a's false positives wholesale. Fusion by mean (0.9397) is
   fine but does not beat M5b alone either. A negative result, reported.

### Caveats / notes for the team

- **P@100 is 0.000 for every model on WebAttacks and Patator.** Nothing we have
  works operationally on those two families. AUC hides this completely.
- Two real bugs fixed in `ensembler.py` while building it:
  - `dst_port` was being dropped as metadata, but in the CICIDS2017 releases
    "Destination Port" **is** one of the 76 model features. Verified the 76
    columns are identical and in the same order across both releases.
  - Feature columns are now **pinned once from the training file** and reused.
    Deriving them per-file with `dropna(axis=1)` would silently drop different
    columns on different attack days and feed the model misaligned features —
    the scores would have looked plausible and meant nothing.
- `alert_pipeline.py` is a **new** module rather than an edit to
  `stub_detector.py`, which Checkpoint-1 depends on. `score_flow()` also has the
  wrong shape for a graph detector: a graph score is undefined for one flow in
  isolation. `score_window()` is the correct seam. Sub-scores are additive, so
  nothing downstream breaks.
- All numbers still use `--limit 150000` rows per file. Full-file runs pending.

---

## 2026-08-11 — M5b complete: graph+temporal fusion, and the full family sweep
**Author:** Deep (Person B — Detection Modeling) · assisted by Claude
**Commit:** _(see git log)_

### What changed

| File | Purpose |
| --- | --- |
| `gnn_temporal_fused.py` | **the fused graph-temporal model — this is M5b proper** |
| `run_evaluation_suite.py` | trains once, sweeps every attack family |
| `evaluation_results.md` / `.json` | the results table |

### Why

The PDF defines M5b as *"graph structure **+ sequence**"*. The project had both
halves and they did not talk: `gnn_temporal.py` was the LSTM sequence half,
`gnn_model.py` the graph half. Two disconnected models is not a graph-temporal
model. This fuses them, trained jointly end-to-end:

1. Window traffic → one host-communication graph per window
2. GNN encodes each window → structure-aware embedding per host
3. Per host, the embeddings across T=5 windows form a sequence
4. An LSTM autoencoder reconstructs that host's original **feature** sequence

Reconstructing features rather than embeddings is deliberate: it keeps error in
the same interpretable units as M5a and the graph-only model (so the ablation
stays controlled), and stops the model trivially learning an identity map on its
own embeddings.

**What fusion buys:** a single window cannot tell "a backup server that always
fans out to 200 machines at 02:00" from "a laptop that never has and just
started". Both are the same graph. Only the sequence separates a stable pattern
from a change — the slow, gradual attacker the red-team harness simulates, and
precisely where the graph-only model is weakest.

### Results

Held-out family sweep, trained once on Monday (benign only), 182 graphs:

| Attack family | ROC-AUC | P@100 | R@100 | Best rank | Top feature | Sep |
| --- | --- | --- | --- | --- | --- | --- |
| Patator (FTP/SSH) | 0.9913 | 0.000 | 0.000 | 185 of 34,066 | `out_flows` | 30x |
| DoS / Heartbleed | 0.9536 | 0.280 | 0.431 | 2 of 17,022 | `out_flows` | 321x |
| WebAttacks | 0.9515 | 0.000 | 0.000 | 433 of 26,443 | `bytes_sent` | 18x |
| DDoS | 0.9436 | 0.320 | 0.552 | 1 of 4,741 | `bytes_sent` | 557x |
| Botnet | 0.9287 | 0.440 | 0.041 | 8 of 24,281 | `bytes_sent` | 73x |
| Infiltration | 0.9282 | 0.200 | 0.161 | 4 of 19,718 | `unique_dst_ports` | 72x |
| PortScan | 0.9081 | 0.040 | 0.235 | 1 of 14,595 | `out_flows` | 585x |

**Mean ROC-AUC across 7 unseen families: 0.9436.**

### Caveats / notes for the team

- **High AUC does not mean good alerts. Say this before an examiner does.**
  Patator scores AUC 0.9913 but **P@100 = 0.000** — not one true positive in the
  top 100 alerts, because 184 benign host-windows outrank the first attacker.
  WebAttacks is the same (0.9515 AUC, 0.000 P@100). AUC measures average
  ranking across the whole set; a SOC analyst only ever sees the top of the
  queue. **P@100 is the honest operational metric here, and on two of seven
  families it is zero.** This is a real weakness, not a presentation detail.
- The fused model needs a host to appear in **≥5 consecutive windows**. A
  single-burst attacker produces no sequence and is invisible to it — the
  graph-only model catches those. The two are genuinely complementary, which is
  the strongest available argument for building M5c rather than picking one.
- Synthetic scan traffic in `graph_builder._synthetic_flows()` now spans many
  minutes rather than one timestamp. Previously the whole scan sat in a single
  window, so the fused self-test filtered the attacker out and passed
  vacuously.
- Numbers above use `--limit 150000` rows per file. Full-file runs are pending
  a machine with more headroom (RTX 3090).

---

## 2026-08-11 — Week 3: graph construction + GNN autoencoder (M5b) + ablation
**Author:** Deep (Person B — Detection Modeling) · assisted by Claude
**Commit:** _(see git log)_

### What changed

New files, all in `detection/`:

| File | Purpose |
| --- | --- |
| `graph_builder.py` | flows → per-window host-communication graphs (PyG `Data`) |
| `gnn_model.py` | GraphSAGE encoder + MLP decoder graph autoencoder (M5b) |
| `ablation.py` | controlled M5a vs M5b comparison |
| `evaluate_gnn.py` | held-out attack-family evaluation on real CICIDS2017 |
| `gnn_autoencoder_v1.pt` | trained model weights |

`graph_builder.py` also gained `read_flows()`, because the CICIDS2017
TrafficLabelling CSVs are latin-1, not UTF-8, and pandas fails on them.

### Why

This completes the **graph/relational half of M5b**, which had never been
built. `gnn_temporal.py` only ever implemented the *sequence* half — an LSTM
autoencoder — and the reference PDF §11 says so explicitly.

Worse, its per-host grouping **silently never ran**. The line
`src_ip = df['Source IP'].values if 'Source IP' in df.columns else None`
was always `None`, because the MachineLearningCVE CSVs have **no IP columns at
all** (79 columns; only `Destination Port` and `Label` identify anything). It
fell through to chunking flows in raw file order. The PDF's claim of
"per-host flow histories grouped by source IP" did not describe the code.

Design decisions worth defending in the viva:

- **Nodes are hosts**, edges are directed aggregated `(src, dst)` pairs.
  Direction matters: "one host talks to many" (scan) and "many talk to one"
  (DDoS) are different phenomena and must not collapse into one undirected edge.
- **Windows are time-based**, not fixed-count. "N peers in 60 seconds" is a
  rate; chunking by row count makes the same scan look different depending on
  how busy the network was.
- **Autoencoder, not classifier.** A classifier only recognises attack families
  present in its labels, which defeats the zero-day premise. It would also make
  the ablation meaningless — M5a scores by reconstruction distance, so scoring
  M5b by class probability gives no shared threshold and no comparable ROC.
- **SAGEConv over GCNConv.** GCN's symmetric normalisation washes out exactly
  the degree signal we are trying to detect.
- **Edge-level alerting.** The frozen `ScoredAlert` schema requires `src_ip` and
  `dst_ip`, so an edge maps onto an alert cleanly; a node does not.

### Results

Held-out attack-family protocol (PDF §17): train on Monday (100% benign), test
on a family the model has never seen. Real CICIDS2017 GeneratedLabelledFlows:

| Attack family | ROC-AUC | precision@100 | best malicious rank |
| --- | --- | --- | --- |
| PortScan | 0.8854 | 0.040 | 1 of 14,595 host-windows |
| DDoS | 0.9522 | 0.310 | 1 of 4,741 host-windows |

Controlled ablation (`ablation.py`), where the scan is built from **real benign
flows with feature values untouched** — only `src_ip`/`dst_ip` re-attributed, so
M5a must score them benign:

```
M5a (per-flow)   MISSED     flags scan at 2.5% vs 1.0% benign floor (+1.5pp = noise)
M5b (relational) DETECTED   attacker ranked 1/710, 532x above median
```

The verdict compares against the **false-positive floor, not zero**. At a 99th
percentile threshold ~1% of benign traffic flags by construction, so counting
that as detection would be counting the model's own noise.

### Caveats / notes for the team

- **Do not overclaim "graph topology caught the port scan."** CICIDS2017
  PortScan is *vertical* (one attacker → one victim, 1000 ports), so
  `out_degree` is 1 and **does not fire** (0.72× separation). What separates the
  classes is `unique_dst_ports` (199×) and `out_flows` (585×) — per-host
  *aggregation*, not message passing between hosts. The defensible claim is
  **"per-flow features destroyed the evidence; per-host structure recovered
  it."** DDoS is the family that genuinely exercises topology, and `out_degree`
  does fire there (2.60×).
- **Blocked on A for data.** None of the three datasets we had could form a
  graph. `graph_health()` now detects this before a wasted training run:
  - `MachineLearningCVE` — no IP columns at all.
  - `training_data/dataset_10k_normal.csv` — 508 clients all touching the
    identical 2 services (`8.8.8.8:53`, `10.0.0.5:80`), min = max = 2 peers.
    Every neighbourhood is the same, so all embeddings collapse to the same
    vector and the GNN learns nothing.
  - `training_data/live_capture.csv` — `dst_port` is an incrementing counter,
    giving 12,503 unique services across 12,504 flows.

  This is a **capture dependency, not a modelling bug.** Week 3 results required
  downloading CICIDS2017 **GeneratedLabelledFlows** (85 columns, has IPs).
- **Still outstanding for M5b:** the graph half and the LSTM sequence half are
  not yet fused. `gnn_model.py` scores single windows; wiring per-window
  embeddings into the existing LSTM is what makes it truly *graph-temporal*.
- **M5c (ensembler) does not exist yet.** Per PDF §6 it is B's module and the
  deliverable is a comparison table, not just "we built a GNN".
- **`DEFAULT_THRESHOLD = 0.5` in `stub_detector.py` looks uncalibrated.** Benign
  flows score max 0.278, so the baseline detector may never fire in production.
  Needs checking.

---

## 2026-08-11 — Step 0: make the project runnable on any machine
**Author:** Deep (Person B — Detection Modeling) · assisted by Claude
**Commit:** `6b050d8`

### What changed

- `venv/pyvenv.cfg` repointed at the local Python 3.12.
- Absolute `D:\Test OD\Zero-Day\...` data paths replaced with repo-root-relative
  `Path(__file__)` resolution in `autoencoder.py`, `gnn_temporal.py`,
  `drift_monitor.py`, `pipeline_test.py`.
- `gnn_temporal.py` no longer raises `RuntimeError` when CUDA is absent; it warns
  and falls back to CPU.
- Model/plot outputs no longer use cwd-relative `"detection/..."` paths.
- Added `requirements.txt`, pinned to known-good versions.
- Added README setup instructions (venv rebuild, dataset downloads).
- `.gitignore` now excludes `Knowledge/` (local-only reference material).

### Why

The repo was hardcoded to the machine it was written on and **could not run at
all** on a second machine. `pyvenv.cfg` pointed at
`C:\Users\trex2\...\Python312` — a different user profile — so no script could
even start.

A venv is **never portable**: it embeds absolute paths. Each machine must build
its own from `requirements.txt`. That is why the fix is a pinned requirements
file plus repo-relative paths, not a committed venv.

### Caveats / notes for the team

- `shap` was imported by `shap_explainer.py` but **was not installed**, so
  `stub_detector._try_shap_explanation()` was silently falling back to
  `"unknown"` for every alert. Now in `requirements.txt`.
- `.env.example` in the working tree configures a Flask "Vulnerability Scanner"
  with `app.py` and a SQLite DB. There is no Flask anywhere in this repo — it
  appears to have drifted in from another project. Left untracked pending a
  decision.
- Datasets are gitignored and never travel through git. Both machines must
  download them locally; see README.
