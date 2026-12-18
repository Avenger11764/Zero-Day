# Zero-Day Attack Detection FYP — Full Conversation Export

*This file is a clean export of the full project-planning conversation: the original project brief, the technical gap analysis and architecture redesign, two LLM Council pressure-test sessions, and the final 4-person roadmap. Per export request, the 2-person team split/roadmap turn has been omitted; everything else — including all original prompts — is preserved in full.*

---

## Turn 1 — User Prompt

> *(Slash command used: `/querying-council-with-agents`)*

### Final Year Project Context Document

#### Project Title

**Real-Time Zero-Day Attack Detection Using Autoencoder-Based Anomaly Scoring on Network Flow Streams**

---

### Project Vision

The goal of this project is to build an intelligent cybersecurity platform capable of detecting previously unseen (Zero-Day) attacks by learning normal network behavior and identifying deviations in real time.

Unlike traditional Intrusion Detection Systems (IDS) that rely on known attack signatures, malware hashes, threat intelligence feeds, and predefined rules, this system focuses on anomaly detection.

Instead of asking:

> "Is this a known attack?"

the system asks:

> "Does this behavior look normal?"

This enables detection of attacks that have never been seen before and therefore do not yet have signatures or threat intelligence associated with them.

---

### Problem Statement

Most modern security solutions perform extremely well against known threats.

Examples:

- Signature-based IDS
- Antivirus software
- Malware hash databases
- Rule-based detection systems

However, these systems struggle when:

- A new exploit appears
- A new malware family emerges
- A novel attack technique is used
- A previously unseen command-and-control pattern is deployed

Since no signature exists yet, traditional detection methods often fail.

This creates a gap where attackers can operate before security vendors update their signatures.

This project aims to reduce that gap.

---

### Core Idea

The system learns what "normal" network behavior looks like.

During training:

- Normal DNS traffic is observed
- Normal web traffic is observed
- Normal file transfers are observed
- Normal user activity is observed

The AI model develops a compressed representation of normal network behavior.

When unusual activity occurs:

- Unexpected connection patterns
- Suspicious DNS activity
- Abnormal packet volumes
- Unusual communication behavior

the reconstruction error increases and an anomaly score is generated.

High anomaly scores indicate traffic that does not resemble previously learned normal behavior.

---

### What Is a Zero-Day Attack?

A Zero-Day Attack is an attack that exploits a vulnerability or behavior that defenders have not previously identified.

Characteristics:

- No signature exists
- No malware hash exists
- No IDS rule exists
- No threat intelligence exists

Traditional systems may miss these attacks.

Behavioral anomaly detection can still identify them because the resulting activity often differs significantly from normal behavior.

---

### Why Use Autoencoders?

Autoencoders are unsupervised neural networks designed to reconstruct input data.

They learn:

- What normal traffic looks like

They do NOT learn:

- What attacks look like

This distinction is important.

The model is trained primarily on legitimate network traffic.

When presented with traffic that differs significantly from what it learned:

- Reconstruction quality decreases
- Reconstruction error increases
- Anomaly score rises

This becomes the basis for detection.

---

### Project Architecture

```text
Packet Capture
       ↓
Flow Generation
       ↓
Feature Extraction
       ↓
Autoencoder Model
       ↓
Anomaly Scoring
       ↓
Threat Classification
       ↓
Dashboard
```

---

### Module Breakdown

#### Module 1: Packet Capture

Capture network packets in real time.

Collected information:

- Source IP
- Destination IP
- Source Port
- Destination Port
- Protocol
- Packet Length
- Timestamp

Possible Technologies:

- Scapy
- PyShark
- Tshark

---

#### Module 2: Flow Generation

Raw packets are converted into network flows.

Example:

```text
192.168.1.5 → 8.8.8.8
```

over a time window becomes:

```json
{
  "packets": 52,
  "bytes": 3200,
  "duration": 30
}
```

Flow-based analysis reduces complexity and mirrors real-world IDS systems.

---

#### Module 3: Feature Extraction

Convert flows into machine-learning features.

Examples:

- Packet Count
- Byte Count
- Duration
- Average Packet Size
- Packet Rate
- TCP Flags
- DNS Request Count
- Unique Ports Accessed
- Protocol Distribution

Output:

```python
[
  packet_count,
  byte_count,
  duration,
  avg_packet_size,
  packet_rate,
  dns_requests,
  unique_ports
]
```

---

#### Module 4: Dataset Preparation

Potential datasets:

##### CICIDS2017

Contains:

- Benign Traffic
- Port Scans
- DDoS
- Brute Force
- Botnet Activity

##### CICIDS2018

Expanded version of CICIDS2017.

##### UNSW-NB15

Modern network intrusion dataset.

##### ToN-IoT

IoT-focused dataset.

Training Strategy:

Train only on:

```text
Normal Traffic
```

This allows the model to learn normal behavior rather than memorizing attacks.

---

#### Module 5: Autoencoder Model

Example architecture:

```text
Input Layer

↓ 64

↓ 32

↓ 16

↓ 8
(Bottleneck)

↑ 16

↑ 32

↑ 64

Output Layer
```

Framework Options:

- TensorFlow
- PyTorch

---

#### Module 6: Anomaly Scoring

Calculate reconstruction error:

```python
error = MSE(original, reconstructed)
```

Examples:

```text
Normal Traffic:
0.01

Normal Streaming:
0.04

Port Scan:
0.85

DNS Tunnel:
0.92
```

Higher values indicate increasingly abnormal behavior.

---

#### Module 7: Threat Classification Layer

The autoencoder identifies anomalies.

A separate rule engine provides context.

Examples:

```python
if many_unique_ports:
    Port Scan
```

```python
if excessive_dns_queries:
    DNS Tunneling
```

```python
if repeated_login_failures:
    Brute Force
```

This helps analysts understand what type of behavior triggered the anomaly.

---

#### Module 8: Dashboard

Functions:

##### Live Monitoring

- Packets per second
- Flows per second

##### Threat Feed

- Port Scan Alerts
- DNS Tunnel Alerts
- Unknown Anomalies

##### AI Metrics

- Anomaly Score
- Confidence Score
- Detection Timeline

Technology:

- Flask/FastAPI Backend
- React or HTML/CSS Frontend

---

### Important Limitation

The system does NOT prove an attack exists.

It only determines:

> "This behavior is unusual."

Examples of false positives:

- Large software updates
- Backup operations
- New cloud services
- Bulk downloads

Therefore:

```text
Anomaly Detection
≠
Attack Confirmation
```

Human review remains important.

---

### Proposed Enhancement (Unique Contribution)

#### Behavioral Risk Engine

The standard project analyzes network traffic.

The enhanced project analyzes:

- Network Behavior
- User Behavior
- Device Behavior
- Geographic Behavior

This moves the project toward:

> User and Entity Behavior Analytics (UEBA)

---

### Behavioral Features

Potential data points:

##### User Features

- User ID
- Login History
- Typical Activity Patterns

##### Device Features

- Device Fingerprint
- Operating System
- Browser Type

##### Network Features

- Known IP Addresses
- ASN Information
- VPN Detection

##### Geographic Features

- Country
- Region
- City
- Time Zone

##### Temporal Features

- Login Time
- Day of Week
- Session Duration

---

### Example Scenario

Normal User Profile:

```text
Location:
Delhi

ISP:
Jio

Login Time:
7 PM - 11 PM

Device:
Windows Laptop

Activities:
GitHub
College Portals
Web Browsing
```

Observed Event:

```text
Location:
Russia

Time:
3:12 AM

Device:
Unknown Linux System

VPN:
Enabled

Activity:
Massive Data Transfer
Thousands of DNS Requests
```

Result:

```text
Behavioral Risk Score = HIGH
```

---

### Risk-Based Detection

Individual indicators may be harmless.

Example:

| Event | Risk |
|---------|---------|
| New IP | +10 |
| VPN Usage | +10 |
| New Device | +10 |
| New Country | +20 |
| Unusual Activity | +30 |
| Impossible Travel | +40 |

Total:

```text
120
```

Threshold:

```text
80
```

Alert Triggered.

---

### Impossible Travel Detection

Example:

```text
Delhi
10:00 AM
```

then

```text
New York
10:30 AM
```

Such movement is physically impossible.

This becomes a strong compromise indicator.

---

### Final Research Direction

Phase 1:

##### Network-Based Zero-Day Detection

```text
Network Flow
    ↓
Autoencoder
    ↓
Anomaly Score
```

Phase 2:

##### Behavioral Risk Engine

```text
Network Features
+
User Features
+
Device Features
+
Location Features
+
Time Features

        ↓

Behavioral Autoencoder

        ↓

Risk Score

        ↓

Alert
```

---

### Why This Project Stands Out

Most student projects:

- Build malware classifiers
- Use supervised learning
- Memorize attack datasets

This project:

- Learns normal behavior
- Detects unseen attacks
- Works in real time
- Provides anomaly scoring
- Can evolve into a UEBA-inspired platform

This makes it valuable for:

- Cybersecurity placements
- Security Operations Center (SOC) roles
- Threat Detection Engineering
- AI/ML Security Research
- Final Year Research Publication Opportunities

---

### Recommended Development Roadmap

#### Phase 1

Core Detection Engine

1. Packet Capture
2. Flow Generation
3. Feature Extraction
4. Dataset Processing
5. Autoencoder Training
6. Real-Time Detection

---

#### Phase 2

Operational Platform

7. Threat Classification Engine
8. Dashboard Development
9. Logging and Reporting

---

#### Phase 3

Research Contribution

10. Behavioral Risk Engine
11. User Profiling
12. Geo-Location Intelligence
13. Device Fingerprinting
14. Adaptive Risk Scoring
15. Impossible Travel Detection

---

### One-Sentence Project Objective

The objective of this project is to detect previously unseen or zero-day network attacks by learning normal network behavior using an autoencoder-based anomaly detection model and augmenting detection with behavioral risk analysis based on user, device, geographic, and temporal context.

---

This was just a short conversation done by my teamate , and frankly it sounds way too simple for a final year project ,

I want the council thoughts step my step moduled sections of what to improve and build freshly, and add some novelty to the project we have 4months of time to build this ground up,

I want modularized code thatbwe can develop independently and integrate later, identify gaps in current existing systems and create something that makes an impact

Run the entire execution in chat dont build anything

---

## Turn 1 — Claude Response

A quick heads-up before I dive in: the council skill here is built for Claude Code, where it spawns real subagents that call out to Gemini/GPT/Grok/Perplexity via provider scripts and network access. In this chat interface I don't have that infrastructure (no live network, no subagent tool) — so I can't actually fan this out to real external models. What I *can* do is give you the equivalent value directly: a rigorous, multi-angle technical review (treating it like a panel of a network security architect, an ML researcher, and a SOC/industry practitioner) grounded in current research and product landscape, not just my training data. Let me pull a few current references first so the gap analysis is accurate.

The visualizer tool isn't responding right now, so I'll lay out the architecture as a clean text diagram instead — won't lose any clarity.

Here's the full review.

### Verdict on the current draft

Your teammate's document is a good *tutorial*, not yet a *project*. Here's the uncomfortable part: what's described — train a dense autoencoder on benign flows, threshold the reconstruction error, call it zero-day detection — is almost exactly **KitNET/Kitsune**, a well-known 2018 technique (an ensemble-autoencoder online anomaly detector using reconstruction error), which is now the textbook *baseline* that newer papers benchmark themselves against, not the contribution itself. Multiple 2025-2026 papers explicitly use plain/stacked autoencoders only as the comparison point their new method has to beat.

That's not a reason to abandon the idea — autoencoders are still a legitimate building block. It's a reason to treat "autoencoder on flow features" as **one module inside a larger system**, not the whole thesis.

### Where the plan has real gaps (grounded in current literature + industry)

**1. The detection model itself is already commoditized and known-evadable.**
Reconstruction-error autoencoders have a well-documented weakness: attackers can shape traffic to sit inside the "normal" distribution. One 2023 paper used reinforcement learning to craft adversarial packets that evaded ML-based NIDS with a 66.4% average success rate against various ML models, and another line of work built a generative model explicitly designed for learning the distribution of normal features and generating random features that can mimic real network traffic flows to defeat exactly this kind of detector. If a panel reviewer asks "what stops an attacker from just being quiet and gradual," the current plan has no answer.

**2. No concept drift / continual learning story.**
A model trained once on "normal" traffic decays the moment your network changes — new app, new device, new semester's usage pattern. This is now its own active subfield (Insomnia, METANOIA, EL-GNN, SPIDER — drift-aware continual learning are all 2024-2025 papers designed to manage continual learning effectively without the need to store labeled samples from all previous tasks). Your plan trains once and deploys — that's a real, citable weakness.

**3. Plain feature vectors miss relational structure.**
Recent literature has moved decisively toward graph neural networks and transformers because they capture *who talks to whom* and *sequence*, not just per-flow statistics — a 2025 systematic review frames GNNs and transformers as the response to the fundamental limitations conventional anomaly-based network threat detection with traditional ML and Deep Learning faces. Vectra's own public material makes the same point about where the field is headed: continued movement toward graph neural networks, Transformer-based sequence models, and self-supervised approaches.

**4. No explainability layer.**
A raw anomaly score is useless to a SOC analyst. This is exactly why XAI-for-IDS (Grad-CAM-style attribution, GNN explainability) is its own active research line right now.

**5. The rule-engine "classification layer" doesn't scale or generalize.**
`if many_unique_ports: Port Scan` is fine as a demo but it's hand-written and brittle — every new attack family needs a new hand-written rule, which defeats the entire premise of *not* relying on known signatures.

**6. The UEBA risk-scoring (10/20/30/40 points) is a heuristic, not AI.**
It works as a v1 but it's manually tuned, doesn't adapt, and won't hold up to "why these weights?" in a viva.

**7. No adversarial / red-team evaluation.**
There's no story for "how do you know this actually catches a *deliberately evasive* zero-day," as opposed to just catching things that are statistically loud (port scans, DDoS — which honestly aren't that hard to catch anyway).

**8. Dataset realism.** CICIDS2017/2018 are known in the literature to have synthetic/simulated traffic that doesn't match production traffic well, and label noise has been documented in follow-up papers. Treat them as a *starting point for pretraining/sanity-checks*, not your final evaluation.

**9. Privacy/ethics blind spot.** The moment you add user/device/geo/behavioral tracking (Phase 2), you're building something that looks like employee surveillance. A final-year project that captures real classmates' Wi-Fi traffic without a clear consent/anonymization story is a problem waiting to happen — this needs to be designed in from day one, not bolted on.

**10. You're quietly recreating a real commercial category — know your competition.** Darktrace's whole pitch is self-learning AI that requires no rules or signatures, learning the normal behavior patterns of every device, user, and network. Its main competitor, Vectra, differentiates by arguing pure anomaly-chasing creates noise — Darktrace chases anomalies while Vectra ties detections to real-world adversary techniques to cut alert fatigue. That tension — *raw anomaly score vs. technique-mapped, explainable detection* — is precisely the design decision your project should consciously make and defend. It also tells you what actually matters in 2026: most real intrusions are now malware-free, relying on stolen credentials, legitimate administrative tools, and living-off-the-land techniques that produce no file and trip no signature — which is a strong argument *for* your behavioral/UEBA direction, just not as a bolt-on point-scorer.

---

### Where to put your novelty (pick one flagship, 4 months is enough for exactly one)

You don't need five new ideas. You need **one defensible, demoable contribution**, with the rest of the system as solid supporting infrastructure. Three realistic options, ranked by feasibility for a student team:

**Option A — "Explainable, Drift-Aware Hybrid Detector" (recommended)**
Upgrade the core model from a plain autoencoder to a small **graph-temporal ensemble** (e.g., a lightweight GNN over a host-communication graph + a sequence model like an LSTM/Transformer-lite over per-host flow history), add a **drift monitor** that watches reconstruction-error distribution shift and triggers incremental retraining, and wrap every alert in a **SHAP/attention-based explanation** ("flagged because: unusual destination ASN + 40x normal DNS rate + first-seen device"). This single combination (drift-aware + explainable + relational) is genuinely under-explored as an *integrated, demoable system* rather than three separate papers.

**Option B — "Adversarially-Hardened Detector + Red-Team Harness"**
Build the detector, then build an attacker-simulation module that uses a small generative/RL agent to try to slip traffic past it (mirroring Deep PackGen-style evasion research), and use that loop to harden the model. This gives you a genuinely novel *evaluation methodology* most student projects never attempt — and a great viva story ("we didn't just claim it works, we tried to break it").

**Option C — "Identity-Fused Behavioral Risk Engine done properly"**
Replace the manual point-scoring UEBA with a **learned risk model** (e.g., a second, smaller autoencoder/isolation forest trained on per-identity behavioral embeddings, fused with the network-level score via a small calibrated classifier instead of hand-picked weights), plus differential-privacy-style anonymization of geo/identity fields baked in from day one.

I'd build **A as the spine**, and treat B as a "if Phase 3 goes well" stretch goal — it's the best mix of novelty, feasibility, and demo-ability for a 4-month team build.

---

### Redesigned modular architecture (built so teammates can work in parallel)

```
┌─────────────────────────────── DATA & STREAMING LAYER ───────────────────────────────┐
│  M1: Capture & Flow Gen        M2: Identity/Device Telemetry   M3: Threat Intel Feed  │
│  (Zeek/PyShark → NetFlow)      (auth logs, device fingerprint)  (CVE/MITRE mapping)   │
└──────────────┬──────────────────────────┬──────────────────────────┬─────────────────┘
               │   all publish to a shared Kafka/Redis Streams bus, fixed JSON schema    │
               ▼                          ▼                          ▼
┌─────────────────────────────── FEATURE LAYER (stateless) ────────────────────────────┐
│            M4: Feature Engineering Service  (flow stats → fixed-size vectors)         │
└──────────────┬─────────────────────────────────────────────────────────────────────────┘
               ▼
┌─────────────────────────────── DETECTION CORE (pluggable models) ────────────────────┐
│   M5a: Baseline Autoencoder   M5b: GNN-Temporal Model   M5c: Model Registry/Ensembler  │
└──────────────┬─────────────────────────────────────────────────────────────────────────┘
               ▼
┌──────────────────────────────── TRUST LAYER ──────────────────────────────────────────┐
│   M6: Drift Monitor & Retrain Trigger     M7: Explainability/Attribution Engine        │
└──────────────┬─────────────────────────────────────────────────────────────────────────┘
               ▼
┌──────────────────────────────── FUSION & RISK LAYER ─────────────────────────────────┐
│   M8: Behavioral/UEBA Risk Model      M9: MITRE ATT&CK Technique Mapper                │
└──────────────┬─────────────────────────────────────────────────────────────────────────┘
               ▼
┌──────────────────────────────── DELIVERY LAYER ──────────────────────────────────────┐
│   M10: Alerting/SOAR-style API     M11: Dashboard (live, threat feed, AI metrics)      │
└─────────────────────────────────────────────────────────────────────────────────────────┘

   Cross-cutting, built independently, touches everything:
   M12: Evaluation & Red-Team Harness (adversarial traffic gen, drift simulation, benchmarking)
```

**Why this is independently buildable:** every box only needs to agree on a JSON contract at its input/output boundary — nobody needs to wait on anybody else's internals.

| Module | Owner can build with | Depends on (just the schema, not the code) |
|---|---|---|
| M1 Capture/Flow Gen | Scapy/PyShark or **Zeek** (industry standard, far more robust than raw Scapy parsing — strongly recommend swapping) | nothing |
| M2 Identity/Device | Mock login/device data generator at first | nothing |
| M4 Feature Engineering | pandas/numpy, pure function | M1/M2 flow JSON schema only |
| M5a Baseline AE | PyTorch, can start immediately on public datasets | M4's feature vector schema |
| M5b GNN-Temporal | PyTorch Geometric / DGL | same feature schema |
| M6 Drift Monitor | River (online ML lib) or simple ADWIN/KS-test | M5's score output schema |
| M7 Explainability | SHAP / captum | M5's model + score schema |
| M8 UEBA Risk Model | scikit-learn isolation forest to start | M2's identity schema |
| M9 ATT&CK Mapper | static mapping table + light rules, can be built day 1 | nothing |
| M10/M11 API/Dashboard | FastAPI + WebSockets + React | only the final alert JSON schema |
| M12 Eval/Red-team | Python scripts, can be built in parallel from week 1 against any stub model | M5's API contract only |

Define the 3-4 JSON schemas (raw flow, feature vector, anomaly+explanation, final alert) **in week 1, as a team**, freeze them, and everyone codes against the contract. That's what actually makes parallel development possible — not folder structure.

### Dataset strategy

Don't rely on CICIDS2017/2018 alone — known issues with synthetic traffic patterns and label noise have been documented in follow-up audits. Practical plan:
- **Pretrain/sanity-check** on CICIDS2018 + NF-UNSW-NB15-v2 (the standardized NetFlow version) + ToN-IoT for diversity.
- **Hold out entire attack families** (not just samples) to actually test zero-day generalization — train without botnet traffic, test if it's caught anyway.
- **Capture your own small live testbed** (a router + a few lab machines) for at least one "real" demo — this is what makes a viva panel sit up, versus "we ran it on a CSV."
- **Adversarial test set** from M12 — this is your strongest novelty signal.

### 4-month roadmap (parallel tracks)

| Weeks | Track 1 (Data/Pipeline) | Track 2 (Detection Core) | Track 3 (Trust/Risk) | Track 4 (Eval/Delivery) |
|---|---|---|---|---|
| 1-2 | Freeze schemas, set up Kafka, M1 Zeek capture | Baseline AE on CICIDS2018 | ATT&CK mapping table (M9) | Repo/CI scaffold, M12 skeleton |
| 3-5 | M2 identity/device stubs, M4 feature service | M5b GNN-temporal model | M8 risk model v1 | Synthetic attack traffic generator |
| 6-9 | Live capture testbed | M6 drift monitor, retrain loop | M7 explainability (SHAP) | M12 adversarial evasion attempts |
| 10-13 | Hardening, schema v2 if needed | Ensemble M5c, hyperparameter sweep | Fuse M8+M9 into alert payload | M10/M11 dashboard build |
| 14-16 | Integration testing end-to-end | Final benchmarking vs. baselines | Privacy/anonymization pass | Final demo, report, possible paper draft |

### One last structural note

Don't title it "Zero-Day Detection Using Autoencoders" anymore — that title undersells what you'd actually be building and invites exactly the "isn't this just Kitsune" question. Something like **"Drift-Aware Explainable Anomaly Detection for Behavioral Threat Hunting"** signals the real contribution: not the autoencoder, but the system around it that makes it trustworthy, current, and attributable.

---

## Turn 2 — User Prompt

> *(Slash command used: `/llm-council`. This message re-pasted Claude's full Turn 1 response back as the input to invoke the council skill — reproduced here exactly as sent.)*

A quick heads-up before I dive in: the council skill here is built for Claude Code, where it spawns real subagents that call out to Gemini/GPT/Grok/Perplexity via provider scripts and network access. In this chat interface I don't have that infrastructure (no live network, no subagent tool) — so I can't actually fan this out to real external models. What I *can* do is give you the equivalent value directly: a rigorous, multi-angle technical review (treating it like a panel of a network security architect, an ML researcher, and a SOC/industry practitioner) grounded in current research and product landscape, not just my training data. Let me pull a few current references first so the gap analysis is accurate.The visualizer tool isn't responding right now, so I'll lay out the architecture as a clean text diagram instead — won't lose any clarity.

Here's the full review.

### Verdict on the current draft

Your teammate's document is a good *tutorial*, not yet a *project*. Here's the uncomfortable part: what's described — train a dense autoencoder on benign flows, threshold the reconstruction error, call it zero-day detection — is almost exactly **KitNET/Kitsune**, a well-known 2018 technique (an ensemble-autoencoder online anomaly detector using reconstruction error), which is now the textbook *baseline* that newer papers benchmark themselves against, not the contribution itself. Multiple 2025-2026 papers explicitly use plain/stacked autoencoders only as the comparison point their new method has to beat.

That's not a reason to abandon the idea — autoencoders are still a legitimate building block. It's a reason to treat "autoencoder on flow features" as **one module inside a larger system**, not the whole thesis.

### Where the plan has real gaps (grounded in current literature + industry)

**1. The detection model itself is already commoditized and known-evadable.**
Reconstruction-error autoencoders have a well-documented weakness: attackers can shape traffic to sit inside the "normal" distribution. One 2023 paper used reinforcement learning to craft adversarial packets that evaded ML-based NIDS with a 66.4% average success rate against various ML models, and another line of work built a generative model explicitly designed for learning the distribution of normal features and generating random features that can mimic real network traffic flows to defeat exactly this kind of detector. If a panel reviewer asks "what stops an attacker from just being quiet and gradual," the current plan has no answer.

**2. No concept drift / continual learning story.**
A model trained once on "normal" traffic decays the moment your network changes — new app, new device, new semester's usage pattern. This is now its own active subfield (Insomnia, METANOIA, EL-GNN, SPIDER — drift-aware continual learning are all 2024-2025 papers designed to manage continual learning effectively without the need to store labeled samples from all previous tasks). Your plan trains once and deploys — that's a real, citable weakness.

**3. Plain feature vectors miss relational structure.**
Recent literature has moved decisively toward graph neural networks and transformers because they capture *who talks to whom* and *sequence*, not just per-flow statistics — a 2025 systematic review frames GNNs and transformers as the response to the fundamental limitations conventional anomaly-based network threat detection with traditional ML and Deep Learning faces. Vectra's own public material makes the same point about where the field is headed: continued movement toward graph neural networks, Transformer-based sequence models, and self-supervised approaches.

**4. No explainability layer.**
A raw anomaly score is useless to a SOC analyst. This is exactly why XAI-for-IDS (Grad-CAM-style attribution, GNN explainability) is its own active research line right now.

**5. The rule-engine "classification layer" doesn't scale or generalize.**
`if many_unique_ports: Port Scan` is fine as a demo but it's hand-written and brittle — every new attack family needs a new hand-written rule, which defeats the entire premise of *not* relying on known signatures.

**6. The UEBA risk-scoring (10/20/30/40 points) is a heuristic, not AI.**
It works as a v1 but it's manually tuned, doesn't adapt, and won't hold up to "why these weights?" in a viva.

**7. No adversarial / red-team evaluation.**
There's no story for "how do you know this actually catches a *deliberately evasive* zero-day," as opposed to just catching things that are statistically loud (port scans, DDoS — which honestly aren't that hard to catch anyway).

**8. Dataset realism.** CICIDS2017/2018 are known in the literature to have synthetic/simulated traffic that doesn't match production traffic well, and label noise has been documented in follow-up papers. Treat them as a *starting point for pretraining/sanity-checks*, not your final evaluation.

**9. Privacy/ethics blind spot.** The moment you add user/device/geo/behavioral tracking (Phase 2), you're building something that looks like employee surveillance. A final-year project that captures real classmates' Wi-Fi traffic without a clear consent/anonymization story is a problem waiting to happen — this needs to be designed in from day one, not bolted on.

**10. You're quietly recreating a real commercial category — know your competition.** Darktrace's whole pitch is self-learning AI that requires no rules or signatures, learning the normal behavior patterns of every device, user, and network. Its main competitor, Vectra, differentiates by arguing pure anomaly-chasing creates noise — Darktrace chases anomalies while Vectra ties detections to real-world adversary techniques to cut alert fatigue. That tension — *raw anomaly score vs. technique-mapped, explainable detection* — is precisely the design decision your project should consciously make and defend. It also tells you what actually matters in 2026: most real intrusions are now malware-free, relying on stolen credentials, legitimate administrative tools, and living-off-the-land techniques that produce no file and trip no signature — which is a strong argument *for* your behavioral/UEBA direction, just not as a bolt-on point-scorer.

---

### Where to put your novelty (pick one flagship, 4 months is enough for exactly one)

You don't need five new ideas. You need **one defensible, demoable contribution**, with the rest of the system as solid supporting infrastructure. Three realistic options, ranked by feasibility for a student team:

**Option A — "Explainable, Drift-Aware Hybrid Detector" (recommended)**
Upgrade the core model from a plain autoencoder to a small **graph-temporal ensemble** (e.g., a lightweight GNN over a host-communication graph + a sequence model like an LSTM/Transformer-lite over per-host flow history), add a **drift monitor** that watches reconstruction-error distribution shift and triggers incremental retraining, and wrap every alert in a **SHAP/attention-based explanation** ("flagged because: unusual destination ASN + 40x normal DNS rate + first-seen device"). This single combination (drift-aware + explainable + relational) is genuinely under-explored as an *integrated, demoable system* rather than three separate papers.

**Option B — "Adversarially-Hardened Detector + Red-Team Harness"**
Build the detector, then build an attacker-simulation module that uses a small generative/RL agent to try to slip traffic past it (mirroring Deep PackGen-style evasion research), and use that loop to harden the model. This gives you a genuinely novel *evaluation methodology* most student projects never attempt — and a great viva story ("we didn't just claim it works, we tried to break it").

**Option C — "Identity-Fused Behavioral Risk Engine done properly"**
Replace the manual point-scoring UEBA with a **learned risk model** (e.g., a second, smaller autoencoder/isolation forest trained on per-identity behavioral embeddings, fused with the network-level score via a small calibrated classifier instead of hand-picked weights), plus differential-privacy-style anonymization of geo/identity fields baked in from day one.

I'd build **A as the spine**, and treat B as a "if Phase 3 goes well" stretch goal — it's the best mix of novelty, feasibility, and demo-ability for a 4-month team build.

---

### Redesigned modular architecture (built so teammates can work in parallel)

```
┌─────────────────────────────── DATA & STREAMING LAYER ───────────────────────────────┐
│  M1: Capture & Flow Gen        M2: Identity/Device Telemetry   M3: Threat Intel Feed  │
│  (Zeek/PyShark → NetFlow)      (auth logs, device fingerprint)  (CVE/MITRE mapping)   │
└──────────────┬──────────────────────────┬──────────────────────────┬─────────────────┘
               │   all publish to a shared Kafka/Redis Streams bus, fixed JSON schema    │
               ▼                          ▼                          ▼
┌─────────────────────────────── FEATURE LAYER (stateless) ────────────────────────────┐
│            M4: Feature Engineering Service  (flow stats → fixed-size vectors)         │
└──────────────┬─────────────────────────────────────────────────────────────────────────┘
               ▼
┌─────────────────────────────── DETECTION CORE (pluggable models) ────────────────────┐
│   M5a: Baseline Autoencoder   M5b: GNN-Temporal Model   M5c: Model Registry/Ensembler  │
└──────────────┬─────────────────────────────────────────────────────────────────────────┘
               ▼
┌──────────────────────────────── TRUST LAYER ──────────────────────────────────────────┐
│   M6: Drift Monitor & Retrain Trigger     M7: Explainability/Attribution Engine        │
└──────────────┬─────────────────────────────────────────────────────────────────────────┘
               ▼
┌──────────────────────────────── FUSION & RISK LAYER ─────────────────────────────────┐
│   M8: Behavioral/UEBA Risk Model      M9: MITRE ATT&CK Technique Mapper                │
└──────────────┬─────────────────────────────────────────────────────────────────────────┘
               ▼
┌──────────────────────────────── DELIVERY LAYER ──────────────────────────────────────┐
│   M10: Alerting/SOAR-style API     M11: Dashboard (live, threat feed, AI metrics)      │
└─────────────────────────────────────────────────────────────────────────────────────────┘

   Cross-cutting, built independently, touches everything:
   M12: Evaluation & Red-Team Harness (adversarial traffic gen, drift simulation, benchmarking)
```

**Why this is independently buildable:** every box only needs to agree on a JSON contract at its input/output boundary — nobody needs to wait on anybody else's internals.

| Module | Owner can build with | Depends on (just the schema, not the code) |
|---|---|---|
| M1 Capture/Flow Gen | Scapy/PyShark or **Zeek** (industry standard, far more robust than raw Scapy parsing — strongly recommend swapping) | nothing |
| M2 Identity/Device | Mock login/device data generator at first | nothing |
| M4 Feature Engineering | pandas/numpy, pure function | M1/M2 flow JSON schema only |
| M5a Baseline AE | PyTorch, can start immediately on public datasets | M4's feature vector schema |
| M5b GNN-Temporal | PyTorch Geometric / DGL | same feature schema |
| M6 Drift Monitor | River (online ML lib) or simple ADWIN/KS-test | M5's score output schema |
| M7 Explainability | SHAP / captum | M5's model + score schema |
| M8 UEBA Risk Model | scikit-learn isolation forest to start | M2's identity schema |
| M9 ATT&CK Mapper | static mapping table + light rules, can be built day 1 | nothing |
| M10/M11 API/Dashboard | FastAPI + WebSockets + React | only the final alert JSON schema |
| M12 Eval/Red-team | Python scripts, can be built in parallel from week 1 against any stub model | M5's API contract only |

Define the 3-4 JSON schemas (raw flow, feature vector, anomaly+explanation, final alert) **in week 1, as a team**, freeze them, and everyone codes against the contract. That's what actually makes parallel development possible — not folder structure.

### Dataset strategy

Don't rely on CICIDS2017/2018 alone — known issues with synthetic traffic patterns and label noise have been documented in follow-up audits. Practical plan:
- **Pretrain/sanity-check** on CICIDS2018 + NF-UNSW-NB15-v2 (the standardized NetFlow version) + ToN-IoT for diversity.
- **Hold out entire attack families** (not just samples) to actually test zero-day generalization — train without botnet traffic, test if it's caught anyway.
- **Capture your own small live testbed** (a router + a few lab machines) for at least one "real" demo — this is what makes a viva panel sit up, versus "we ran it on a CSV."
- **Adversarial test set** from M12 — this is your strongest novelty signal.

### 4-month roadmap (parallel tracks)

| Weeks | Track 1 (Data/Pipeline) | Track 2 (Detection Core) | Track 3 (Trust/Risk) | Track 4 (Eval/Delivery) |
|---|---|---|---|---|
| 1-2 | Freeze schemas, set up Kafka, M1 Zeek capture | Baseline AE on CICIDS2018 | ATT&CK mapping table (M9) | Repo/CI scaffold, M12 skeleton |
| 3-5 | M2 identity/device stubs, M4 feature service | M5b GNN-temporal model | M8 risk model v1 | Synthetic attack traffic generator |
| 6-9 | Live capture testbed | M6 drift monitor, retrain loop | M7 explainability (SHAP) | M12 adversarial evasion attempts |
| 10-13 | Hardening, schema v2 if needed | Ensemble M5c, hyperparameter sweep | Fuse M8+M9 into alert payload | M10/M11 dashboard build |
| 14-16 | Integration testing end-to-end | Final benchmarking vs. baselines | Privacy/anonymization pass | Final demo, report, possible paper draft |

### One last structural note

Don't title it "Zero-Day Detection Using Autoencoders" anymore — that title undersells what you'd actually be building and invites exactly the "isn't this just Kitsune" question. Something like **"Drift-Aware Explainable Anomaly Detection for Behavioral Threat Hunting"** signals the real contribution: not the autoencoder, but the system around it that makes it trustworthy, current, and attributable.

---

## Turn 2 — Claude Response (LLM Council Pressure-Test)

Running this properly — but one quick note on mechanics: this skill doesn't need external APIs (it's Claude reasoning from five distinct thinking lenses, not five different models), so no infrastructure problem here. I don't have a literal parallel-subagent tool in this chat surface, so I'm running the five lenses sequentially within this turn rather than as truly independent parallel processes — functionally the same output, just produced one after another instead of concurrently.

**Framed question I'm councilling** (since your message pasted the full prior analysis back to me, I'm treating that as "pressure-test this plan," not a new project — correct me if you meant something narrower):

*A 4-person final-year team is building a zero-day network anomaly detector. Original plan: vanilla autoencoder + hand-written rules + manually-weighted UEBA score. Recommended pivot: make a GNN-temporal + drift-monitor + SHAP-explainability hybrid the flagship contribution, wrap everything in a 12-module microservice architecture with frozen JSON-contract interfaces, and treat an adversarial red-team evaluation harness as a stretch goal — all across a 16-week roadmap. Goal: maximize both academic defensibility/novelty and placement/SOC portfolio value. Is this the right plan?*

### The Five Advisors

**The Contrarian**
This plan is over-engineered for the team that wrote it. A vanilla-autoencoder team is now being asked to ship a GNN, a drift monitor, SHAP explainability, an ensembler, and 12 coordinated services in 16 weeks — that's not an upgrade, that's a different, harder degree. The real risk nobody's pricing in: GNN-temporal models need more data and tuning than dense autoencoders to even match baseline performance, and on a small held-out-attack-family test set there's a real chance the "novel" model *ties or loses* to the simple autoencoder. If that happens with no fallback story, the team has nothing to show except an elaborate architecture diagram. 12 modules is also scope creep wearing a "good engineering" costume — most of that complexity exists to look impressive on a slide, not because the detection problem requires it. Cut the module count before cutting anything else.

**The First Principles Thinker**
Strip the jargon and ask: what is this project actually optimizing for? "Publishable research novelty," "placement portfolio signal," and "good final-year grade" are three different targets that want three different builds. A publication wants one narrow, rigorously evaluated claim. A portfolio wants a working, demoable, deployed system — recruiters care that it runs, not that it beats SOTA by 2%. A grade wants clear scope, defensible decisions, and a working demo on viva day. The plan as written tries to satisfy all three simultaneously by doing *everything* — drift, GNNs, XAI, adversarial robustness, UEBA — which means it risks doing all of them shallowly. Pick the primary target now, in week 1, as a team. Everything else should be sequenced as "if time remains," not as parallel co-equal tracks.

**The Expansionist**
Everyone's underselling the adversarial red-team harness by calling it a "stretch goal." That's backwards — it should be co-flagship. Almost no student NIDS project tries to actively evade its own detector, and doing so maps directly onto what real NDR vendors (Darktrace, Vectra) get judged on: not "did you find anomalies" but "can an attacker get past you." There's also a bigger opportunity hiding here: if the university allows it, a live demo against real campus traffic with a recorded video of the system catching a simulated evasive attacker in real time is a far stronger portfolio artifact than any benchmark table. Don't just build the system — package the red-team loop and the live demo as the headline story, because that's what actually differentiates this from the other 40 anomaly-detection FYPs a recruiter will see this year.

**The Outsider**
I don't know this field, and that's the point: I count at least eight acronyms in one paragraph — GNN, SHAP, ADWIN, MITRE ATT&CK, UEBA, Kafka, NIDS, XAI. If you handed this plan to a placement interviewer or a non-ML panel member, could the team explain in one plain sentence what it does better than before? Right now, no — the value is buried under architecture. Before anything else, write a single sentence a stranger could understand: something like "it catches attacks no one's seen before, explains why it flagged them, and we tested whether a smart attacker could sneak past it." If that sentence can't survive contact with someone outside the field, the build is ahead of the pitch.

**The Executor**
Forget the 12-module diagram for week 1. "Freeze schemas as a team" is exactly the kind of abstract whiteboard task that eats two weeks and produces zero working code — a classic student-team failure mode. Concrete first move: capture → extract features → vanilla autoencoder → print an anomaly score to a terminal, ugly and complete, by end of this week. Everything else — GNN, drift monitor, SHAP, the dashboard — gets layered onto that working spine incrementally, not built in parallel toward a scary "integration week." Also: budget real time for PyTorch Geometric setup friction (CUDA versions, dependency conflicts) — "use PyG" is not a one-line decision, it's often a day of debugging on its own.

### Peer Review Highlights

- Reviewers converged on the **Executor's response as strongest** — "ugly end-to-end pipeline first" was the most actionable, lowest-risk advice in the set.
- **Contrarian's biggest blind spot** (flagged by multiple reviewers): identifies the risk that the GNN model might not beat baseline, but offers no fallback framing for that outcome.
- **Expansionist's biggest blind spot**: assumes the university will permit live traffic capture on campus Wi-Fi — an unverified institutional/legal assumption.
- **What all five missed**: the 16-week roadmap has zero slack, and none of them addressed the very real risk of a teammate underperforming or dropping load mid-project — a top cause of failed group FYPs.

### Council Verdict: Pressure-Testing the Zero-Day Detection FYP Pivot

#### Where the Council Agrees
Picking one flagship is correct, but the architecture as scoped is too large for week-1 execution. Building working code before finalizing module boundaries beats designing all 12 modules up front. The UEBA point-scoring needs to become a learned model regardless of which other path is chosen, and an adversarial evaluation has real differentiating value no matter what.

#### Where the Council Clashes
Should the flagship be the **GNN-temporal+drift+XAI model** (a research-depth bet that risks not beating the autoencoder baseline), or should the **adversarial red-team/evaluation harness** be the actual headline (lower technical risk, genuinely rare among student projects, defensible even with a "tied" detection model)? The Contrarian and First Principles Thinker want to de-risk by making the evaluation methodology the star; the Expansionist wants to keep the ambitious model *and* foreground red-teaming as co-flagship. There's also unresolved tension between optimizing for a research paper versus a placement portfolio — the team hasn't chosen which one wins when they trade off against each other.

#### Blind Spots the Council Caught
No pre-committed "Plan B" framing if the GNN underperforms the baseline on held-out attack families — a result that should be presented as a rigorous finding either way, not treated as failure. No buffer time in the 16-week schedule and no contingency for uneven teammate output. No plain-English, one-sentence description of the system's value that survives outside the jargon. No confirmation that live campus traffic capture is actually permitted — that's a week-1 phone call, not a week-9 surprise.

#### The Recommendation
Keep the drift-aware, explainable hybrid as the technical core, but **promote the adversarial red-team harness from stretch goal to co-flagship starting week 1** — it's the lowest-risk, highest-differentiation piece, and it gives you a strong, gradable claim ("X% of evasion attempts that fool a standard autoencoder are caught by our system") even if the GNN only matches baseline. Don't freeze all 12 schemas abstractly before writing code — get the ugliest possible end-to-end pipeline running this week, then upgrade each piece in place. Confirm institutional permission for live traffic capture immediately. Build one explicit buffer week into the schedule instead of stacking every track to the final deadline.

#### The One Thing to Do First
This week: get a complete, ugly, end-to-end pipeline running — capture → features → vanilla autoencoder → anomaly score printed to a terminal — on a public dataset. In parallel, send the email confirming whether live university network capture is allowed. Everything else builds on top of that working spine.

---

## Turn 3 — User Prompt

Now based on the entire discussion in chat what do i build step wise and module wise , for independent development among 2 members across 16 to 12 weeks design a proper road map and a summary of all features being built and why as a seperate section

## Turn 3 — Claude Response

*[Omitted from this export per request. This turn contained the 2-person module split (Member A — Detection Core / Member B — Trust, Risk, Eval & Delivery), the associated 12-week + 4-week-stretch roadmap table, and the "Feature Summary — What's Being Built and Why" table for a 2-person team.]*

---

## Turn 4 — User Prompt

Re modify the 12 week plans and verify with the council  cause its 4 people now

## Turn 4 — Claude Response (Revised 4-Person Roadmap + Council Verdict)

### Revised Module Split — 2 → 4 People

The architecture doesn't change; it splits each of the two previous tracks into two clean verticals, still talking only through the same 3 schemas (`FlowRecord`, `FeatureVector`, `ScoredAlert`).

| Member | Track | Owns |
|---|---|---|
| **A** | Data & Capture | Flow capture, feature engineering, dataset prep (CICIDS2018/NF-UNSW-NB15-v2/ToN-IoT), held-out-attack-family protocol, schema maintenance |
| **B** | Detection Modeling | Baseline autoencoder, GNN-temporal model, drift monitor, ensembler |
| **C** | Trust & Risk | Explainability (SHAP), learned UEBA risk model, ATT&CK mapper, privacy/anonymization pass |
| **D** | Adversarial Eval & Delivery | Red-team harness, dashboard, alert API, demo/report coordination |

### Revised Roadmap (12-week core + 4-week stretch)

| Week | A — Data & Capture | B — Detection Modeling | C — Trust & Risk | D — Eval & Delivery | Joint Milestone |
|---|---|---|---|---|---|
| 1 | Confirm capture permission; Zeek skeleton; draft schemas | Baseline AE skeleton | Synthetic identity/device generator; ATT&CK table | Repo/CI; dashboard shell; harness v0 design | **Stub-wired skeleton**: all 4 interfaces connected with dummy data, before real implementations start |
| 2 | Feature engineering live on real dataset | Baseline AE trained | UEBA risk model v1 (isolation forest) | Dashboard wired to scores; harness functional vs. stub | **Ugly end-to-end pipeline working** |
| 3 | Expand datasets; design held-out-family protocol | Start GNN graph-construction logic | Wire SHAP onto baseline scores | Harness v1 — real evasion attempts vs. baseline | First cross-team integration check |
| 4 | — | — | — | — | **Checkpoint 1 — Safe MVP**: baseline + risk + explainability + ATT&CK + dashboard + red-team numbers, fully integrated |
| 5–6 | Finalize held-out split; begin live testbed setup if approved | Train GNN-temporal; benchmark vs. baseline | Attention-based attribution prep; start privacy pass | Deepen dashboard; scaffold hardening loop | Mid-project sync on GNN vs. baseline numbers |
| 7–8 | Live testbed running if approved; finalize eval writeup | Build drift monitor; finalize GNN vs. baseline table | Fuse risk + ATT&CK + score into alert payload; finish privacy pass | Extend harness to attack GNN+drift; measure resistance gain | This block is your strongest result — log it carefully |
| 9 | — | — | — | — | **Checkpoint 2**: GNN+drift swapped in as primary; explainability/risk/dashboard repointed; full comparison table assembled |
| 10–11 | Finalize dataset/eval writeup | Adversarial-hardening retrain loop (with D) | Finalize risk-model + privacy writeup | Hardening loop (with B); demo recording prep | Full integration test, bug bash |
| 12 | — | — | — | — | **Core project complete** — final benchmark table, report, demo video. Stop here if deadline is 12 weeks |
| 13 *(stretch)* | Extra ablations | — | — | — | |
| 14 *(stretch)* | — | — | — | Paper draft | |
| 15 *(stretch)* | — | — | — | Demo polish | |
| 16 *(stretch)* | **Buffer — intentionally empty**, absorbs slippage, viva rehearsal | | | | |

---

Now putting this through the council, since team size is the one variable that changes the risk profile, not the architecture.

### The Five Advisors

**The Contrarian**
4 people doesn't mean 2x velocity — it means 4x the coordination surfaces (6 communication pairs vs. 1) and a much higher risk of uneven contribution, the single most common failure mode in student group projects. The 4-way split is the right shape, but "ugly end-to-end by week 2" was easy when 2 people each had skin in every layer — now A and B can each quietly assume the other handles integration, and nobody owns the seams. Without an explicit integration owner each week and visible individual ownership (commit history, named report sections), weeks 3-4 risk becoming four people building four things that don't connect. Plan the schedule assuming 3 effective people, not 4.

**The First Principles Thinker**
The real question 4 people raises isn't "split the same work faster" — it's "does extra bandwidth change what's worth building?" With 2 people, one flagship plus one co-flagship was already ambitious. With 4, you could either gain slack and redundancy on the same scope, or run baseline-AE and GNN-temporal as **genuinely parallel, independently-evaluated tracks** — turning "we built a GNN" into "we ran a controlled ablation between approaches," a meaningfully stronger empirical claim. The draft plan does the former implicitly by giving B both models sequentially. Given four people exist, the latter is achievable without expanding total scope — it just reassigns who does what.

**The Expansionist**
More hands means the live-testbed demo and privacy pass can move into the **core 12 weeks instead of stretch goals** — previously cut as too risky for 2 people, but with A semi-dedicated to data/capture and spare bandwidth by week 5-6, a real campus-traffic demo becomes realistic in the main timeline. That upgrades your strongest portfolio asset from "we built a system" to "we have video of it catching a live, evasive attack on real traffic." Also worth considering: D's harness and C's privacy pass are now substantial enough that a short workshop-paper submission becomes a credible target, not just a final report — that wasn't realistic at 2-person bandwidth.

**The Outsider**
With 4 names on this, the first question any evaluator asks each person individually is "what did *you* build?" The split answers that on paper, but the roadmap is full of "Joint:" milestones — good for the project, bad for individual legibility. B's GNN and D's red-team harness are obviously, individually ownable headline results. A's dataset/capture work and C's risk/privacy work risk reading as "support work" unless framed with their own headline ("the held-out-attack-family protocol we designed," "the learned risk model that replaced the manual scoring sheet"). All four need an equally strong one-sentence "what I built" before the writeup.

**The Executor**
The failure mode to avoid: four people start four things in week 1 and nothing talks to anything else until week 4. Don't let the week-1 schema freeze be a meeting where everyone nods — have someone literally merge a stub-wired skeleton (fake flow → fake score → fake risk number → fake dashboard card, all connected, all no-ops) by end of week 1, before anyone's real implementation is ready. That's what makes parallel work actually converge by week 2 instead of week 4. Put a 30-minute standup twice a week on the calendar now — 4-person teams that skip this discover integration problems in week 9, not week 3.

### Peer Review Highlights
- Strongest response split between **Executor** (stub-skeleton trick) and **Outsider** (individual-attribution point — something the 2-person discussion never surfaced).
- **Contrarian's blind spot**: says "assume 3 effective people" but doesn't say how to catch the underperforming one *early* rather than at week 10.
- **Expansionist's blind spot**: assumes all four members want and can pursue paper-quality output — not every team has that as a goal.
- **All five missed**: no decision process for when two members disagree on a technical call — a non-issue at 2 people, a real one at 4.

### Council Verdict: 4-Person Roadmap

#### Where the Council Agrees
The vertical split (data/model/trust/eval) is structurally sound. Extra people shouldn't fund extra modules by default — they should fund either slack/redundancy or a real ablation, not scope creep. A stub-wired skeleton in week 1 is what makes parallel work actually converge.

#### Where the Council Clashes
Whether spare bandwidth should go toward the live-demo/paper ambition (Expansionist) or toward redundancy and individual-ownership clarity to de-risk uneven contribution (Contrarian, Outsider). These compete for the same hours in weeks 5-9 — the team should decide explicitly which wins, not let it resolve by default.

#### Blind Spots the Council Caught
No process for resolving technical disagreements between members. No early-warning check for an underperforming teammate (week 3-4, not week 10). A and C's tracks need their own headline result or they'll read as support work next to B's and D's flashier pieces.

#### The Recommendation
Keep the 4-way split as drafted. Use the extra bandwidth primarily to **run baseline-AE and GNN-temporal as a real parallel ablation** rather than sequentially — that's a stronger result than either model alone. Only pursue the live-testbed/paper-ambition track after Checkpoint 1 (week 4) is solid, not before. Before week 1 ends, write A's and C's headline-result paragraphs so neither reads as support work. Add one team-process rule now: ties on technical decisions default to whoever owns that module, escalated to a quick whole-team vote only if it crosses a schema boundary.

#### The One Thing to Do First
Build the stub-wired skeleton in week 1 — all four interfaces connected with dummy data — before anyone starts real implementation. That's what turns four people working in parallel into one working system by week 2.

---

*End of exported conversation.*
