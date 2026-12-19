# legacy

Superseded per-flow autoencoder (M5a-L) code and checkpoint. Kept because older consumers still import it; do not wire it into new paths.

**Owner:** Aditya (C), Deep (B)  ·  **Status:** superseded

| File | What it is |
|---|---|
| `stub_detector.py` | Old M5a scoring (`score_flow`); stale, not production |
| `autoencoder.py` | Trained the old baseline autoencoder |
| `autoencoder_def.py` | Old 76→…→32→…→76 autoencoder definition |
| `autoencoder_v2-256.pt` | Old M5a checkpoint |
| `shap_explainer.py` | SHAP for the old 76-feature autoencoder |

**See also:** `detection/m5a_revived_ctx.pt` (replacement), `detection/shap_revived_ctx.py`
