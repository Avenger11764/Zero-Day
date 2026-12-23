# Chapter — Red-Team Evaluation: Can an Attacker Slip Past the Detector?

**Week 12 handoff for Person D (Avinash): "Red-team chapter, demo video, viva rehearsal."**

Status: draft for report integration · Date: 2026-12-23 · Device: CPU, torch `2.11.0+cpu`, unless a table says otherwise. Do not mix these numbers with the GPU tables in the model chapter.

> **One-sentence verdict.** Against the shipped network model, hiding a scan among normal traffic or using fewer ports never works, while spreading it over 16 or more machines or about 50 minutes starts to escape; host evasion cannot be measured, because no current host model has been shown to react to the attack itself.

---

## 1. Aim and rules

A detector that has never seen an attack may still be easy to fool on purpose. This chapter asks two questions: what does an attacker have to change to escape, and what does that change cost them?

Four rules were applied throughout.

1. **The undisguised attack must be caught first.** If the detector misses the original, a missed variant is not an evasion.
2. **The alarm must be about the attack.** The same data with the attack removed must not raise the alarm. This rule was added in Week 8, and it changed a conclusion (Section 4).
3. **No attack data sets the threshold.** It is the 99th percentile of scores on benign traffic.
4. **Only practical changes count.** The attacker can change who they contact, how fast, from how many machines and on which ports. They cannot edit the detector or its inputs. This follows the argument that real attackers do not compute gradients [30]. A learning (RL) attacker was out of scope by team decision D4.

## 2. Attacks tested

The network attacks are scans of 200 hosts. Their flows are real benign CICIDS2017 flows in which only the addresses, port and time are rewritten. Each flow therefore looks normal on its own, and only the pattern of connections gives the scan away. Structural attacks of this kind are the known weak point of graph-based detectors [25].

**Table R.1. Evasion techniques.**

| Pillar | Technique | What the attacker does | Cost to the attacker |
|---|---|---|---|
| Network | Slow scan | Spreads the scan over 1 to 50 minutes | Time |
| Network | Distributed scan | Splits it across 1 to 32 machines | Machines |
| Network | Cover traffic | Adds 0 to 2,000 normal-looking flows | Almost nothing |
| Network | Port narrowing | Uses 8 down to 1 port | Less coverage |
| Host | Padding | Adds harmless system calls (167 records become 337) | Almost nothing |
| Host | Timing | Changes the gaps between system calls | Time |

The host attack is a scripted five-stage intrusion ("Operation SilentWhisper", `docs/HOST_ATTACK_SCENARIO.md`). It is a mock trace, not a recording of a real intrusion.

## 3. Network results

### 3.1 The shipped model

The model is `gnn_autoencoder_v1_logscale_v2.pt`, the graph model used in production. It is tested alone, not as part of the fused production score. Each setting was run with four attack samples.

**Table R.2. Attacks caught by the shipped network model.**

| Technique | Caught in 4 of 4 up to | Starts to escape at |
|---|---|---|
| Slow scan | 20 minutes | 50 minutes (3 of 4 caught) |
| Distributed scan | 8 machines | 16 machines (2 of 4), 32 machines (1 of 4) |
| Cover traffic | 2,000 flows, the most tried | Never |
| Port narrowing | 1 port, the fewest tried | Never |

- **Cover traffic backfires.** With no cover the attacker ranks 18th to 28th of about 46,300 host-windows. With 2,000 extra flows it ranks 5th to 6th, because the extra connections make it more unusual.
- **Spreading out works** because each machine, or each minute, then looks nearly normal.
- **Some catches at the extremes may be luck.** Every extra machine or minute is another chance of a false alarm. At a 1% false-alarm rate, a 50-minute scan would be flagged by chance about 39% of the time and 32 machines about 28%. Catching 1 of 4 at 32 machines is therefore no better than luck.

### 3.2 Why an earlier table shows lower limits

The Week 7 table, quoted elsewhere in this report, says a scan escapes at **5 minutes** or **4 machines**. Both results are measured, but on different models.

**Table R.3. The two network evasion tables.**

| | Week 7 table | This chapter |
|---|---|---|
| Model | Trained fresh for the test, 8 features per host | Shipped checkpoint, 19 features per host |
| Attack samples | 1 | 4 |
| Slow scan first escapes | 5 minutes | 50 minutes |
| Distributed scan first escapes | 4 machines | 16 machines |
| Source | `harness/results/m5b_evasion.json` | `harness/results/week9_network.json` |

The figures for the shipped model are the ones to quote for the system. The gap also shows that these limits depend on the model and should not be read as exact.

### 3.3 A stricter test on a real scan

Experiment E44 slowed down the real CICIDS2017 port scan. At 10 times slower, its ranking score fell to 0.098, where 0.5 is a coin toss, so the attacker ranked below ordinary hosts. This does not contradict Table R.2. E44 asks how the attacker ranks over the whole day, while Table R.2 asks whether any single minute crosses the alarm line. Both point to the same weakness: **attacks that are slow or spread out.**

## 4. Host results

**Table R.4. Host models on the mock attack.** LSTM rows are means over four seeds.

| Model | Threshold | Original | Attack removed | Padding | Timing |
|---|---|---|---|---|---|
| 128-D autoencoder | 0.2412 | 0.1929, missed | not run | 0.1989, missed | 0.1882, missed |
| LSTM autoencoder (E98) | 4.5510 | 6.5269, flagged 4/4 | **6.3618, flagged 4/4** | 7.3728, flagged 4/4 | 6.5269, flagged 4/4 |
| LSTM-VAE (E101) | 3.6287 | 6.7026, flagged 4/4 | **6.5274, flagged 4/4** | 8.2146, flagged 4/4 | 6.7026, flagged 4/4 |

**Host evasion is not measurable.** The autoencoder misses the original attack, which breaks rule 1. The LSTM models seem to catch it, but they raise the same alarm once the 17 attack records are removed, which breaks rule 2. About half of the calls in the trace are not in their vocabulary, so the whole recording looks foreign to them.

The model chapter reports the LSTM models flagging the mock attack in 4 of 4 seeds. Those scores are correct, but **they should not be read as detection of the attack.**

Two further limits apply. The LSTM models ignore time, so the timing attack cannot change their score. They also read only the first 200 records, so 5 of the 17 attack records in the padded trace are never seen.

A separate fixed rule (`sec_attack_surface_score >= 0.5`) flags all three traces. It is a hand-written signature, not anomaly detection, and is not counted here.

## 5. Evasion gap per pillar

**Table R.5. Evasion gap per pillar.**

| Pillar | Gap |
|---|---|
| Network | A scan spread over 16 or more machines, or about 50 minutes |
| Host | Not measurable with the current models |
| Identity | Not measured: no evasion technique or live data source exists for it |

## 6. Can the gap be closed by training?

A copy of the shipped model was fine-tuned on the three settings that escape, then tested on later traffic with new attack samples. A **control** copy had the same extra training without the attacks, which separates the effect of hardening from the effect of simply training more. Four training seeds were used.

**Table R.6. Hardening test.**

| Model | Escaping settings caught | Benign flagged | Plain scan rank | Real PortScan AUC | Real DDoS AUC |
|---|---|---|---|---|---|
| Shipped | 58% | 0.93% | 3 | 0.8633 | 1.0000 |
| Control | 25% | 1.23% | 38 to 64 | 0.9380 | 1.0000 |
| Hardened | 100% in all 4 seeds | 1.19% | 4 to 46 | 0.9308 | 1.0000 |

Hardening closes the gap it was trained on, but nothing shows that it generalises:

- The training and test attacks come from the same generator, so the model may have learned that generator's pattern.
- On the real port scan it is no better than the control. The gain over the shipped model comes from the extra training.
- Both fine-tuned copies rank the plain scan lower than the shipped model does.

An earlier attempt (E04), based on the published defence in [27], was also negative. **The hardened model was not adopted, and the shipped model is unchanged.**

## 7. Demonstration system

`dashboard/alert_api.py` replays recorded traffic through the production detector and serves the alerts to the dashboard. The demo is labelled as a recorded replay because live capture has not been approved.

On the PortScan afternoon (100 one-minute windows), the real scan was among the five alerts in **20 of its 25 minutes**. Four of the five misses had only one or two scan flows; the fifth had 29. The system always raises five alerts per minute, so the other 480 of 500 alerts were normal traffic. An analyst would have to check them.

## 8. Limitations

- The network attacks are built from real flows but are not real intrusions.
- Only scans were disguised. Evasion by the other attack families was not tested on the shipped model.
- Four samples per setting give a rough limit, not an exact one.
- The fused production score was not attacked, only the graph model inside it.
- The host attack is a mock trace, and no live capture was run.
- In the live alerts, identity, host and risk values are not connected and show N/A.

## 9. Viva questions and answers

**Q1. In one sentence, what did the red team find?**
Hiding among normal traffic does not fool the network model, but spreading a scan over many machines or a long time can.

**Q2. Why must the original attack be caught first?**
If the detector already misses it, the disguise achieved nothing. Without this rule, a detector that never works would look easy to evade.

**Q3. Your host model flagged the attack in 4 of 4 seeds. Why not claim it?**
Because it also flagged the same trace in 4 of 4 seeds with the attack removed. It reacts to the recording, not to the attack.

**Q4. So does the host pillar work?**
Not well enough to claim. It failed its Week 8 gate, and we report it as a limitation. We did not tune it until it passed.

**Q5. The report has two sets of evasion limits. Which is right?**
Both are measured. The 5-minute and 4-machine figures are from a model trained for that test. The 50-minute and 16-machine figures are from the shipped model, so those describe our system.

**Q6. Why does adding normal traffic make the attacker easier to see?**
The model looks at each machine's connections. More traffic from the attacker makes it busier and more unusual.

**Q7. Hardening caught 100%. Why not use it?**
It was tested on the same kind of attack it was trained on. On the real port scan it was no better than ordinary extra training, and it ranked the plain scan lower.

**Q8. How would an attacker beat your system today?**
By scanning slowly or from many machines. The cost is time, or control of 16 or more machines.

**Q9. How would you close that gap?**
By linking alerts across machines and over longer periods, instead of judging each machine one minute at a time. We have not built or tested this.

**Q10. Why no AI attacker?**
The team chose practical disguises whose cost is easy to explain. An attacker that learns could find weaknesses we did not test.

**Q11. Is the demo live?**
No. It is recorded public traffic going through the real detector. Live capture needs institutional approval, which we do not have.

**Q12. Most of your alerts are normal traffic. Isn't that a problem?**
It is a real cost. The system always shows the five most unusual connections each minute, so quiet minutes raise alerts too. We chose that because a fixed threshold did not carry over from one day to another.

**Q13. Are any numbers on the dashboard made up?**
No. Every score comes from the detector. Anything not connected shows N/A.

### Demo running order (66 seconds)

| Time | On screen | What to say |
|---|---|---|
| 0:00 | Dashboard | "This is recorded traffic going through our real detector. It is not live." |
| 0:08 | Alerts filling in | "Every minute, the five most unusual connections become alerts." |
| 0:25 | Blue bars appear | "A port scan starts. Blue means the recording confirms a real attack." |
| 0:34 | Alert list | "The detector never sees this 'Recording says' column. We use it to check ourselves." |
| 0:40 | Alert details | "It explains why: one machine tried hundreds of ports. N/A means not connected." |
| 0:48 | Red-team table | "We attacked our own system. Spreading the scan out is what can get past it." |
| 0:58 | Dashboard | "Most alerts are normal traffic, and we say so." |

## 10. Evidence and reproduction

| Result | Script | Data |
|---|---|---|
| Tables R.2, R.6 | `harness/run_week9_network.py --cache <folder>` | `harness/results/week9_network.json` |
| Table R.3, Week 7 column | `harness/run_graph_harness.py` | `harness/results/m5b_evasion.json` |
| Table R.4, autoencoder | `harness/run_host_evasion.py` | `harness/results/host_evasion_results.csv` |
| Table R.4, LSTM models | `harness/run_host_evasion_lstm.py --ae-dir <dir> --vae-dir <dir>` | `harness/results/host_evasion_lstm.json` |
| Demo | `dashboard/alert_api.py` | CICIDS2017 PortScan afternoon |
| E04, E44 | `experiments` branch | `experiments/E04_hardening/`, `experiments/E44_residual_evasion/` |

The code and results are frozen; `python harness/freeze_code.py` checks them. Reference numbers follow `docs/report/References.md`.
