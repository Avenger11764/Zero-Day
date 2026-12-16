# Host Drift (M6-equivalent, E103)

Generated: 2026-12-16T17:35:35.800466+00:00
Score: 128-D HostAutoencoder reconstruction MSE
Checkpoint: detection/host_autoencoder_128d.pt
Checkpoint seed: 0
Checkpoint bottleneck: 4
Checkpoint threshold: 0.2412448674440384 (99th percentile of benign validation scores)
Split seed: 0
Alarm rule: rolling-mean rise > 0.05 (project-wide M6 rule)
Baseline: 2186 benign traces (E96 split_traces val_b benign traces), mean 0.200293, std 0.012085

| Stream | n | baseline mean | current mean | drift | status | synthetic |
|---|---|---|---|---|---|---|
| benign_test_split | 2186 | 0.200293 | 0.20055 | 0.000257 | stable | False |
| attack_traces | 746 | 0.200293 | 0.208894 | 0.008601 | stable | False |
| synthetic_plus_0.06 | 746 | 0.200293 | 0.268894 | 0.068601 | drift_detected | True |

Honest note: The attack stream is not concept drift; it is included to show the host score shift is tiny (weak detector). Only the synthetic +0.06 stream is expected to alarm, and it is labelled synthetic. No real-data drift is claimed.
