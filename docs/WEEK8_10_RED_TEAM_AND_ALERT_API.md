# Weeks 8-10 (Role D): host evasion, network evasion gap, live alert API

**Owner:** Avinash (D) · 2026-12-23 · CPU, torch 2.11.0+cpu. Do not mix these
numbers with the GPU tables.

## Week 8: padding and timing against the host models

**Result: host evasion is not measurable with any current host model.**

A variant only "evades" if the model catches the undisguised attack, and catches
it *because of the attack*. The second half was never checked, so this run adds a
control: the same trace with its 17 labelled attack records removed.

| Model | Threshold | Original | Attack removed | Padding | Timing | Verdict |
|---|---|---|---|---|---|---|
| SAE, 128-D | 0.2412 | 0.1929, missed | not run | 0.1989 | 0.1882 | original missed |
| LSTM AE (E98), 4 seeds | 4.5510 | 6.5269, flagged 4/4 | **6.3618, flagged 4/4** | 7.3728 | 6.5269 | alarm is not about the attack |
| LSTM-VAE (E101), 4 seeds | 3.6287 | 6.7026, flagged 4/4 | **6.5274, flagged 4/4** | 8.2146 | 6.7026 | alarm is not about the attack |

- The LSTM models flag the trace even with no attack in it. About half of its
  system calls are not in their vocabulary, so the whole trace looks foreign.
  **"The LSTM catches the mock attack 4/4" should not be quoted as detection.**
- Timing cannot change an LSTM score: these models read only call names.
- They read the first 200 records, so 5 of the 17 attack records in the padded
  trace are never seen.
- This agrees with the host gate staying negative: the host pillar is a disclosed
  limitation, not a headline.

Script: `harness/run_host_evasion_lstm.py` · Data: `harness/results/host_evasion_lstm.json`

## Week 9: evasion gap on the production network model

Four techniques against the shipped `gnn_autoencoder_v1_logscale_v2.pt`. 200
targets, four attack samples per setting. Threshold is the 99th percentile of
benign host-windows. This is M5b alone, not the fused production score.

| Technique | Caught 4/4 up to | Starts to escape |
|---|---|---|
| Slow scan (spread over N minutes) | 20 | 50 (3/4) |
| Distributed scan (N machines) | 8 | 16 (2/4), 32 (1/4) |
| Cover traffic (N benign flows) | 2000, the most tried | never, and it makes the attacker stand out more |
| Port narrowing (down to N ports) | 1, the fewest tried | never |

More windows or machines also mean more chances of a lucky alarm. At a 1%
false-alarm rate a 50-window scan is flagged by chance about 39% of the time and
32 machines about 28%, so 1/4 at 32 machines is no better than luck.

E44 found that a real scan diluted 10 times is ranked below normal hosts. That is
a ranking over the whole day; the table asks whether any window crosses the
threshold. The two do not contradict each other.

**Gap per pillar**

| Pillar | Evasion gap |
|---|---|
| Network | Spreading a scan over 16 or more machines, or about 50 minutes |
| Host | Not measurable (Week 8) |
| Identity | Not measured: no evasion technique or live source exists for it |

### Hardening, as a measured test

The three escaping settings were used to fine-tune a copy of the model, then
tested on later traffic and new attack samples. `control` gets the same
fine-tuning without the attacks. 4 training seeds.

| Model | Escaping settings caught | Benign flagged | Plain scan rank | Real PortScan AUC | Real DDoS AUC |
|---|---|---|---|---|---|
| Shipped | 58% | 0.93% | 3 | 0.8633 | 1.0000 |
| Control | 25% | 1.23% | 38 to 64 | 0.9380 | 1.0000 |
| Hardened | **100%** (all 4 seeds) | 1.19% | 4 to 46 | 0.9308 | 1.0000 |

**It closes the gap it was trained on, and nothing shows that it generalises.**

- The training and test attacks come from the same generator, so the model may
  have learned that generator's pattern.
- On the real PortScan the hardened model is no better than the control. The rise
  over the shipped model comes from the extra training, not the hardening.
- Both fine-tuned models rank the plain, undisguised scan lower than the shipped
  model does, so further training on this data has a cost.
- E04 tried a different hardening method and was also negative.

**Not recommended for production.** No checkpoint was saved or changed.

Script: `harness/run_week9_network.py` · Data: `harness/results/week9_network.json`

**Fix:** `export_evaded_for_retraining.py` exported host variants as "evaded" even
though the original attack was missed. It now requires the original to be caught.

## Week 10: live alert API

`dashboard/alert_api.py` replays a recorded day through the production detector
and serves the frozen `ScoredAlert` shape. The dashboard reads from it. The static
snapshot, random counters, made-up rates, simulated scans, fake reports and pretend
buttons are gone. See `dashboard/README.md`.

**Checked on the PortScan afternoon** (minutes 50 onward, 100 windows, 500 alerts):
the real scan was in the top 5 in 20 of its 25 minutes. Four of the five misses had
1 or 2 scan flows; the fifth had 29. The other 480 alerts are benign traffic, which
is the cost of raising a fixed 5 per window. All required schema fields are present.

**Waiting on others**

- **Aditya (C):** risk probability, identity score and host mapping in the payload.
  The page shows N/A until they arrive.
- **Avradeep (B):** `score_window` sends `feature_vector` as 76 zeros, so
  network SHAP cannot run on these alerts.
