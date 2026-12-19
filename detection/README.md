# detection

Core detection code for all pillars: network models, host models, fusion, alerts, drift, and evaluation scripts. Checkpoints (`*.pt`) are tracked here.

**Owner:** Deep (B); SHAP / risk-fusion / ATT&CK-mapper files by Aditya (C)  ·  **Status:** active

| Files | What they are |
|---|---|
| `graph_builder.py`, `gnn_model.py`, `gnn_temporal_fused*.py`, `train_m5a_revived.py` | Network: M5b graph autoencoder (+GNN+LSTM arm), revived 87-dim M5a |
| `host_*.py`, `train_host_128d.py`, `lid_ds_*.py` | Host pillar: features, autoencoders, scoring, drift, loaders |
| `ensembler.py`, `alert_pipeline.py`, `risk_fusion.py`, `drift_monitor.py` | Fusion, alert emission, network drift monitor |
| `eval_*.py`, `evaluate_gnn.py`, `run_evaluation_suite.py`, `diag_*.py`, `exp_*.py` | Evaluation and experiment scripts |
| `shap_revived_ctx.py`, `host_shap_explainer.py`, `SHAP_COMMANDS.md` | SHAP explanations (C's seam) |

**See also:** `detection/CHECKPOINTS.md` (which `.pt` ships), `detection/training_features/README.md`
