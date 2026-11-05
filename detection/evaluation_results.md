# M5b evaluation — held-out attack families

Trained once on `Monday-WorkingHours.pcap_ISCX.csv` (benign only), 182 graphs, 60 epochs. Every family below was unseen during training.

| Attack family | ROC-AUC | P@100 | R@100 | Best rank | Top feature | Sep |
| --- | --- | --- | --- | --- | --- | --- |
| Patator (FTP/SSH) | **0.9858** | 0.240 | 0.381 | 31 of 34066 | `out_flows` | 30x |
| WebAttacks | **0.9651** | 0.360 | 0.507 | 1 of 26443 | `bytes_sent` | 18x |
| DDoS | **0.9567** | 0.220 | 0.379 | 1 of 4741 | `bytes_sent` | 557x |
| Botnet | **0.9265** | 0.110 | 0.010 | 3 of 24281 | `bytes_sent` | 73x |
| PortScan | **0.9240** | 0.040 | 0.235 | 5 of 14595 | `out_flows` | 585x |
| DoS / Heartbleed | **0.9147** | 0.150 | 0.231 | 16 of 17022 | `out_flows` | 321x |
| Infiltration | **0.9138** | 0.000 | 0.000 | 199 of 19718 | `unique_dst_ports` | 72x |

Mean ROC-AUC across 7 families: **0.9409**