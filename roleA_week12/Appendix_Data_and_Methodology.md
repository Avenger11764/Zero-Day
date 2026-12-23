# Appendix: Data & Methodology (Person A — Data & Capture)

**Author:** Saharsh (Person A — Data & Capture / Host Telemetry)  
**Milestone:** Week 12 — Final Report, Demo & Viva Defense  
**Freeze Reference:** `data/splits/FREEZE_MANIFEST.json` (18 SHA-256 pinned artifacts)

---

## 1. Datasets & Ground-Truth Provenance

| Pillar | Dataset | Role in Evaluation | Notes & Gotchas |
| --- | --- | --- | --- |
| **Pillar 1 (Network)** | CICIDS2017 (`GeneratedLabelledFlows/TrafficLabelling/`, 85 cols, latin-1) | Primary network flow & graph evaluation | `Destination Port` is part of the 76 flow features; Thursday WebAttacks drops unusable NaN-IP rows. |
| **Pillar 1 (Network)** | CSE-CIC-IDS2018 (`Thuesday-20-02-2018`) | Cross-dataset schema mapping | Mapped via `capture/schema_mapper.py`. |
| **Pillar 1 (Network)** | CTU-13 | Botnet evaluation | Requires `n_flows` volume control (E95). |
| **Pillar 2 (Identity UEBA)** | `UEBA/Synthetic_Dataset/` | Identity anomaly pillar | Runs on synthetic data only; no cross-pillar aligned labels. |
| **Pillar 3 (Host Syscalls)** | ADFA-LD (5,951 traces) | Clean held-out attack-family benchmark | `833` train benign, `2,186` val benign, `2,932` test (`2,186` benign + `746` attack across 6 families). |
| **Pillar 3 (Host Replay)** | `data/replay/host_attack_replay.jsonl` | End-to-end replay & Person D evasion variants | 167 `SyscallRecord` `v2.0-frozen` events; 5 `ptrace` events; 0 `process_vm_readv` events. |

## 2. Frozen Schemas & Feature Contracts

1. **`schemas/feature_vector.json` (`v3.0-multimodal`):** 87-D Network (`76` flow + `11` context) + 128-D Host representation.
2. **`schemas/syscall_record.json` (`v2.0-frozen`):** Standardized host syscall record (`timestamp`, `pid`, `ppid`, `uid`, `comm`, `syscall`, `args`, `ret`).
3. **`schemas/host_feature_vector.json` (`v1.0-frozen`):** 128-D `[0, 1]` vector across 7 blocks (`50` unigrams, `20` bigrams, `20` motif hashes, `10` process context, `10` return codes, `10` timing dynamics, `8` security indicators).
4. **Threshold Unit Consistency (Week 7):** Standardized host reconstruction error to Feature-Space MSE in `[0, 1]` (`0.005823`–`0.006030` at 1% FPR), resolving the legacy `2149.30` z-score sum explosion.

## 3. Team Decisions Reflected in Data & Capture (D1–D4)

- **D1 (Host Model Input):** Controlled comparison (`detection/d1_comparison_protocol.py`) evaluates Option A (128-D block) and Option B (`SyscallRecord` token stream) on the exact same held-out split and 4-seed band `[0, 1, 2, 3]`. Under the clean held-out gate (E104), neither neural arm beat the `0.7949` unigram baseline (`0.7122` 128-D SAE; `0.7918` LSTM AE), so host remains a disclosed limitation rather than a headline claim.
- **D2 (Drift Scope):** `M6` drift monitor is scoped as a queue-saturation gauge and dropped from the headline.
- **D3 (Cross-Pillar Fusion):** No dataset has aligned labels across all three pillars; `fused_rank_max` is explicitly stated as uncalibrated.
- **D4 (Attacker Scope):** Evaluation uses existing graph and host evasion variants (`variant_padding.jsonl`, `variant_timing.jsonl`), not an RL attacker.

## 4. Collector Overhead & Hook Coverage

- **Collector Overhead (`capture/benchmark_collector.py`):** At 10,000 events/sec, normalized system CPU overhead is `0.91%` (<2% target), latency `10.94 us`, RSS `28.5 MB`, drop rate `0.00%`.
- **Hooks (`capture/ebpf_syscall_watcher.py`):** All 13 tracepoints including `ptrace` (ID 9) and `process_vm_readv` (ID 13) are present for `T1055.008`, while preserving `SyscallRecord` `v2.0-frozen`.

## 5. What Was NOT Tested (Explicit Disclosure)

1. **Live eBPF Kernel Testbed Capture:** Not run in production/evaluation because institutional approval was not granted (`capture/institutional_approval_status.json`: `approved: false`). Recorded replay was used exclusively.
2. **Live Network Capture with Friends' Devices:** Not run; institutional approval not granted (`approved: false`).
3. **Paired `ptrace` + `process_vm_readv` in Frozen Replay:** `data/replay/host_attack_replay.jsonl` was frozen in Week 6 with `ptrace` only (`process_vm_readv_count = 0`); `process_vm_readv` hook was verified statically in `capture/ebpf_syscall_watcher.py` but not re-captured live.
4. **Cross-Pillar Learned Calibration:** Untested because no public or captured dataset provides aligned ground-truth labels across network, identity, and host simultaneously.
5. **Reinforcement Learning (RL) Attacker:** Out of scope per Decision D4.
6. **Optional Schema Mappings (`NF-UNSW-NB15-v2` and `ToN-IoT`):** Deferred as optional/non-critical-path and not mapped or evaluated.
7. **In-Checkout `.npy` Neural Execution:** `.npy` split matrices are gitignored; full neural training/scoring requires regenerating `data/splits/*.npy` via `data/build_host_splits.py` in a PyTorch/NumPy environment.
