# Host Drift Smoke (M6-equivalent)

Generated: 2026-12-11T13:03:35.868834+00:00
Score: 128-D HostAutoencoder reconstruction MSE
Alarm rule: rolling-mean rise > 0.05 (project-wide M6 rule)
Baseline: 2186 benign ADFA-LD traces, mean 0.201934, std 0.013427

| Stream | n | baseline mean | current mean | drift | status | synthetic |
|---|---|---|---|---|---|---|
| benign_test_split | 2186 | 0.201934 | 0.196273 | -0.005661 | stable | False |
| attack_traces | 746 | 0.201934 | 0.207134 | 0.0052 | stable | False |
| synthetic_plus_0.06 | 746 | 0.201934 | 0.267134 | 0.0652 | drift_detected | True |

Honest note: the attack stream is not concept drift; it is included to show the
host score shift is tiny (weak detector). Only the synthetic +0.06 stream is
expected to alarm, and it is labelled synthetic. No real-data drift is claimed.
