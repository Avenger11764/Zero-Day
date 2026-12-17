# Interface Request to Person B: 128-D Host Autoencoder & Scoring Interface

**From:** Avinash (Person D — Adversarial Eval & Delivery)  
**To:** Deep (Person B — Detection Modeling)  
**Date:** 2026-10-29  
**Status:** RESOLVED / UNBLOCKED (2026-12-17) — checkpoint + callable scoring seam delivered for evaluation/delivery; not promoted to production (E104 clean gate failed)

> **Resolution (Person B, 2026-12-17):** See §5 below. Host scoring is unblocked on the canonical 128-D reference checkpoint; `harness/run_host_evasion.py` already runs and `detection/host_scoring.py:score_host_vector()` provides the requested callable seam. The clean held-out gate in E104 remains failed, so this is evaluation/delivery support, not a production model promotion.

---

## 1. Problem Statement & Context

In Week 5, Person A delivered the multi-modal 128-dimensional host feature extractor (`capture/host_feature_extractor.py`) according to the project roadmap and `schemas/host_feature_vector.json`.

However, host adversarial evaluation in Person D's harness (`harness/run_host_evasion.py`) is currently blocked:
- `detection/host_autoencoder_adfa.pt` expects a 153-D count vector ($V+3$ format via `detection/host_features.py`).
- `detection/host_ae.py` remains an un-updated 32-D synthetic skeleton.
- Neither model ingests Person A's standardized 128-D `HostFeatureVector`.

Per our evaluation methodology (and the lesson from the Week 3 bug), I will **not** force our 12-syscall kill-chain trace into the ADFA $V+3$ format, as that would generate fabricated scores that do not reflect real detection or evasion.

---

## 2. Exact Input Specification Needed

- **Vector Dimension:** Exactly 128 continuous float features (`shape: (128,)` or batch `(N, 128)`).
- **Feature Schema:** Defined in `schemas/host_feature_vector.json` (Blocks 0..49: unigrams, 50..69: bigrams, 70..89: n-gram hash motifs, 90..99: process context, 100..109: return distribution, 110..119: timing dynamics, 120..127: security indicators).
- **Feature Extractor:** `capture/host_feature_extractor.HostFeatureExtractor(dimension=128)` extracts this vector directly from `SyscallRecord` streams.
- **Normalization / Scaling:** Model must provide an associated `HostScaler` (or scaler parameters `lo`, `hi`, `log`) fitted on benign 128-D baseline data.

---

## 3. Test Trace Files

To test and calibrate the model, use the verified Week 4-5 kill-chain traces:
1. **Baseline Kill-Chain Trace (Unmodified):**  
   `harness/results/host_attack_story_trace.jsonl` (167 records, 17 attack events across 5 kill-chain stages).
2. **Adversarial Variant 1 (Feature Padding):**  
   `harness/results/evasion_variants/variant_padding.jsonl` (padding benign `openat`/`close` calls to evade unigram frequency).
3. **Adversarial Variant 2 (Timing Morph):**  
   `harness/results/evasion_variants/variant_timing.jsonl` (stretched inter-arrival timestamps to evade timing dynamics).

---

## 4. Required Output Contract

To unblock automated scoring in `harness/run_host_evasion.py`, Person D needs:
1. **Checkpoint:** A saved PyTorch model checkpoint (e.g. `detection/host_autoencoder_128d.pt` or updated `detection/host_autoencoder.pt`) with `input_dim=128`.
2. **Scaler:** Saved scaler state dict or parameters compatible with 128 dimensions.
3. **Calibrated Threshold:** A concrete decision threshold $\tau \in \mathbb{R}^+$ calibrated on benign validation data (e.g., at 99th percentile or target $1\%$ FPR).
4. **Scoring Seam:** A callable function or model method:
   ```python
   def score_host_vector(vector_128d: np.ndarray) -> dict:
       # returns {"anomaly_score": float, "threshold": float, "flagged": bool}
   ```

Once delivered, `harness/run_host_evasion.py` will immediately execute and produce verified evasion resistance metrics (`host_evasion_results.csv` and `.md`).

---

## 5. Resolution — Delivered (Person B, 2026-12-17)

All four requested outputs are available:

1. **Checkpoint:** `detection/host_autoencoder_128d.pt` — seed 0, bottleneck 4, `n_dim=128`, calibrated threshold `0.2412448674440384` (`99th percentile of benign validation scores`), 49-name `vocab` + 20 bigram `vocab`, scaler state.
2. **Scaler:** `scaler` state dict (`lo`, `hi`, `log=True`) in the same checkpoint, fitted on benign training data only.
3. **Calibrated Threshold:** stored in the checkpoint as `threshold` with `threshold_source`; scoring flags if `anomaly_score > threshold` (strict, matching `detection/train_host_128d.py` and the harness).
4. **Scoring Seam:** `detection/host_scoring.py`:

   ```python
   from detection.host_scoring import score_host_vector

   result = score_host_vector(vector_128d)  # shape (128,), finite
   # {"anomaly_score": float, "threshold": float, "flagged": bool}
   ```

   The seam validates the 128-D shape, loads the checkpoint's model/scaler/threshold, and refuses checkpoints with missing/uncalibrated metadata instead of inventing a cutoff. Use the checkpoint's `vocab` / `bigram_vocab` when extracting vectors with `capture.host_feature_extractor.HostFeatureExtractor` for your traces.

**Verified unblock state:** `python harness/run_host_evasion.py` completes with the guarded Case C checks passing: canonical SAE baseline `0.192862` vs threshold `0.241245` → NOT flagged, so SAE evasion is not measurable under the method rule; the separate dim-127 security-indicator rule flags all 3 rich traces (a rule layer, not zero-day detection). Results are in `harness/results/host_evasion_results.{csv,md}`. `dashboard/sampleData.js` was regenerated from real results and now labels the measured whole-trace host score alongside staged per-stage scores.

**Caveat:** the E104 clean held-out gate remains **failed** (128-D SAE macro AUROC `0.7122 ± 0.0085` vs unigram `0.7949`; E96 is an honest negative). This delivery unblocks Person D's adversarial evaluation and dashboard/demo work on the canonical reference checkpoint; it is **not** a production promotion of the host model.
