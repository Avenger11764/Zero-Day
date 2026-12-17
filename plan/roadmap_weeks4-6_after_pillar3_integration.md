# Zero-Day Detection FYP — Roles & Roadmap After Pillar-3 Integration (Weeks 4–6)

**Context:** The project adds a **third detection pillar — host-based syscall anomaly detection via eBPF** — on top of the existing Pillar 1 (Network Flow Autoencoder) and Pillar 2 (Identity UEBA). This document is the integrated per-person plan for **weeks 4–6**, after week 3 completes.

**Integration decision (see chat for the council reasoning):** Pillar 3 is **not** a new fifth person or a new module bolted on. It is split across the four existing verticals exactly like the network pillar already is — talking through **one new schema, `SyscallRecord`**, which flows into the shared `FeatureVector` and out through the shared `ScoredAlert`. Nobody's schema boundary changes; each person gains the *host-side counterpart* of the work they already own.

```
                       ONE NEW SEAM, SAME CONTRACTS

  A (Data & Capture)            B (Detection)         C (Trust & Risk)      D (Eval & Delivery)
  ─────────────────             ─────────────         ────────────────      ──────────────────
  FlowRecord  ─────┐            network AE ─┐                                red-team harness
                   ├─► FeatureVector ─► GNN-temporal ├─► ensembler ─► learned risk ─► ScoredAlert ─► dashboard/API
  SyscallRecord ───┘   (host block)     host AE ─────┘   (3 scores)   + ATT&CK + SHAP    (fused)      (3-pillar card)
   [NEW: eBPF]                          [NEW]                          [NEW: host fusion]  [NEW: kill-chain demo]
```

**Assumptions (correct me if wrong):**
- Role mapping: A=Saharsh, B=Deep, C=Aditya, D=Avinash.
- Week 3 is still the *original* network-plan week (B = GNN graph-construction). Pillar-3 work begins week 4.
- The team keeps the council's process rules: a named weekly integration owner + twice-weekly standup.

---

## Person A — Saharsh — Data & Capture (+ Host Telemetry)

**Ownership headline:** *"The dual-plane capture layer — network flows AND host syscalls — plus the held-out-attack-family protocol both pillars are judged on."*

| Week | Task | Why it's important | How it's linked |
|---|---|---|---|
| **4** | Carry-over: freeze `FeatureVector` for Checkpoint-1. **New:** spike the eBPF syscall collector — BCC prototype hooking 8 tracepoints (`execve, openat, connect, setuid, clone, ptrace, init_module, mount`) → ring buffer → JSON. Stand up LID-DS 2021 (primary) + ADFA-LD (quick proto) locally. | Checkpoint-1 must stay green while the host pillar is de-risked *early*. eBPF setup (kernel ≥5.8, BTF/CO-RE, CAP_BPF/perms) has real friction — surface it in wk4, not wk6. | Defines the new `SyscallRecord` **producer** that feeds B's host model through the same `FeatureVector` contract. Extends A's capture role network→host with no new boundary for anyone else. |
| **5** | Host feature extraction: n-grams (1–6), process context (PID/PPID/UID/comm), return-value distribution, inter-syscall timing → emit into the shared `FeatureVector` (host block). Design the held-out **host** attack-family protocol (train normal, test unseen scenarios). | Guo et al. (2024) proved *complete* syscall context — not names alone — is what reaches 97.7% F1. Feature quality is the hard ceiling on B's detector. | Same held-out discipline A already applies to network families, now for host — keeps evaluation honest and comparable across pillars. |
| **6** | Freeze `SyscallRecord` + host-`FeatureVector`. Ship a clean train/test split + a small labelled replay for D's harness. Benchmark collector overhead (target <2% CPU, per the eBPF literature). | A frozen schema is what lets B/C/D work in parallel. The overhead number is a viva-defensible claim ("real-time host monitoring, <2% CPU"). | Hands B a stable training set, D a replayable attack trace, C the feature names for SHAP. |

---

## Person B — Deep (you) — Detection Modeling (+ Host Anomaly Model)

**Ownership headline:** *"Three detectors under one ensembler — network baseline AE, GNN-temporal, and the host syscall autoencoder — plus the controlled ablation between them."*

| Week | Task | Why it's important | How it's linked |
|---|---|---|---|
| **4** | Carry-over: finish GNN graph-construction logic; keep the baseline AE **live** so Checkpoint-1 doesn't regress. **New:** fork your network-AE code into a host-AE skeleton (arch `N→64→32→16→8→16→32→64→N`). | Reusing your own AE plumbing makes the host detector near-zero-marginal-cost. Checkpoint-1 needs a working detector — the baseline must not break. | Consumes A's `SyscallRecord`/`FeatureVector`; emits a host anomaly score into C's fusion layer. |
| **5** | Train host-AE on LID-DS 2021 normal traffic (reconstruction error = anomaly). Pick threshold to maximize F1 on validation. Run the **FADO HMM** as a baseline for an **AE-vs-HMM ablation**. | Mirrors the network AE-vs-GNN ablation the council specifically praised. *"We ran a controlled comparison"* beats *"we built a model."* | The ablation table is a shared headline result with D's eval numbers; the score feeds C. |
| **6** | Extend the **ensembler** to fuse 3 model scores (network AE, GNN-temporal, host AE) into one detector output. Per-scenario F1 across LID-DS scenarios. | The ensembler is the technical seam that makes "3 pillars" real instead of 3 disconnected demos. | Single fused score into C's risk model; D red-teams the fused detector. |

---

## Person C — Aditya — Trust & Risk (+ Host Fusion, ATT&CK, SHAP)

**Ownership headline:** *"The learned risk model that fuses three pillars into one explainable, ATT&CK-mapped alert — replacing hand-picked weights."*

| Week | Task | Why it's important | How it's linked |
|---|---|---|---|
| **4** | Carry-over: SHAP on baseline scores stable for Checkpoint-1. **New:** extend the ATT&CK mapper with the syscall→technique table (`ptrace+process_vm_readv`→T1055.008; `OpenProcess(lsass)+MiniDumpWriteDump`→T1003.001; `RegSetValue/Run`→T1547.001; `init_module`→T1547.006; `setuid`→T1548.001; rapid `openat`→T1486). | Syscall patterns are where host attacks become *explainable techniques*, not just a number. This is the Darktrace-vs-Vectra design choice the team must consciously own. | Consumes B's host score + A's feature names; enriches the shared `ScoredAlert`. |
| **5** | Add the host score as a **3rd input** to the learned risk model (calibrated fusion, not hand-weights). Wire SHAP onto the host-AE (which syscalls/features drove the anomaly). | The entire thesis of Pillar 3 is catching what P1+P2 miss — fusion is where "all three converge → high-confidence alert" actually happens. | Takes B's fused detector score; emits final risk into D's dashboard/API. |
| **6** | Produce the unified alert payload (network + identity + syscall sub-scores → combined confidence + technique + SHAP top-features). Finish privacy/anonymization pass over host identity fields (UID/comm/paths). | One explainable payload is what an evaluator *and* a SOC analyst can read. Privacy on host data is a defensible design point. | The `ScoredAlert` that D renders and demos. |

---

## Person D — Avinash — Adversarial Eval & Delivery (+ Host Red-Team, 3-Pillar Demo)

**Ownership headline:** *"The live phishing→malware kill-chain that slips past network and identity but is caught by syscalls — on video."*

| Week | Task | Why it's important | How it's linked |
|---|---|---|---|
| **4** | Carry-over: harness v1 numbers folded into Checkpoint-1. **New:** design the host attack scenario from the PDF kill-chain (phishing → dropper `execve` → `ptrace` injection → lsass dump → HTTPS C2) as a replayable trace. | This single scenario proves the third pillar's reason to exist — P1 and P2 both miss it. | Attacks B's host model; reads C's fused alert. |
| **5** | Add a **3-pillar fusion card** to the dashboard (network / identity / syscall sub-scores → combined confidence + technique). Extend the harness to run host evasion attempts vs B's host-AE. | The fusion card *is* the demo — three signals converging on one screen. Measuring host evasion resistance is a gradable claim. | Renders C's `ScoredAlert`; feeds resistance numbers back to B/C. |
| **6** | Record the end-to-end demo: run the kill-chain live, show P1+P2 quiet, P3 fires, fusion escalates to HIGH with the correct ATT&CK technique. Extend the alert API to carry the 3-pillar payload. | "Video of it catching a live, evasive attack" is the team's strongest portfolio asset. | Consumes the full pipeline A→B→C; closes the loop. |

---

## Joint Milestones

| Week | Joint milestone |
|---|---|
| **4** | **Checkpoint 1 (Safe MVP) stays green** + host-pillar spike lands (collector prototype + ATT&CK table + host-AE skeleton + scenario design). Integration check: `SyscallRecord` flows end-to-end as a **stub**. |
| **5** | Mid-project sync: host-AE vs HMM ablation numbers + host score wired into the risk model; **first real syscall anomaly rendered on the dashboard.** |
| **6** | **Checkpoint 1.5 — 3-Pillar MVP:** a live host attack detected → fused → explained → demoed end-to-end. All schemas (incl. `SyscallRecord`) frozen. |

**Process rule (carried from the council):** because Pillar 3 is *distributed*, name a rotating **integration owner** each week and keep the twice-weekly 30-min standup. Distributed work is exactly where seams get dropped — this is the anti-drift guard.

---

## Why distribute Pillar 3 instead of giving it to one person?

- **The council's own verdict already answered it:** *"Extra people shouldn't fund extra modules by default… the vertical split is structurally sound… talk only through the same schemas."* A standalone eBPF vertical would violate that and overload one person with kernel-level ramp-up mid-project.
- **Each person keeps a clean, individually-legible headline** (the Outsider's point): A owns capture, B owns the model, C owns fusion/explainability, D owns the demo — now across *two* planes instead of one. That strengthens individual attribution rather than diluting it.
- **Marginal cost is low:** B reuses AE code, C reuses the risk model + ATT&CK mapper + SHAP, A reuses the capture/feature discipline, D reuses the harness/dashboard. The only genuinely new component is the eBPF collector (A) — which is why it's spiked in week 4, early.
