# E105 - Benign-calibrated fusion of the unigram 50-D subspace baseline and the E104 LSTM sequence AE

**Verdict:** **PASS (complementarity)** -- under the exact E104 clean held-out-family protocol, the pre-registered primary fusion (equal-weight average of benign-ECDF midranks) reaches macro AUROC **0.833466 +/- 0.003891**, above the fresh unigram baseline **0.794858** (per-seed deltas +0.0426 / +0.0417 / +0.0373 / +0.0329; mean **+0.038608**, std 0.003891, 95% t-CI **[+0.032417, +0.044800]**, n=4). The secondary Fisher fusion (exploratory) scores 0.843523 +/- 0.003509 and does not decide the verdict. **E104's standalone-neural gate remains FAILED** (E104 LSTM standalone 0.791779 < unigram 0.794858): this is a separate complementarity experiment, not a clean zero-day gate pass for a standalone neural arm.

## Aim

E104 showed that neither benign-only neural arm beats Person A's unigram 50-D subspace baseline on its own (LSTM sequence AE 0.7918 vs unigram 0.7949). E105 tests the pre-registered follow-up question: **are the two arms complementary**, so that a benign-only fusion of them beats the baseline? The two arms read different signals -- the unigram arm sees syscall *counts* in a 50-D subspace; the LSTM arm sees syscall *order* as reconstruction error -- and E104's per-family table already suggested they fail on different families (LSTM weakest on Java_Meterpreter/Meterpreter where the unigram arm is strong; unigram weakest on Hydra_SSH/Hydra_FTP where the LSTM arm is strong).

This is deliberately a *separate* experiment: E104 is untouched, and nothing here is allowed to retroactively satisfy E104's standalone-neural gate.

## Protocol (identical to E104)

- Train: 833 benign ADFA-LD traces only.
- Benign validation/calibration/eval: all 4,372 `val_benign` traces.
- Attacks: all 746 held-out attack traces across six families -- Adduser (91), Hydra_FTP (162), Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell (118).
- **No attack labels for epoch selection, fusion fitting, or threshold.**
- Macro AUROC: mean over the six families of AUROC of family attack scores vs all 4,372 benign val scores (`compute_roc_metrics` from `detection/host_held_out_protocol.py`).
- Thresholds: 99th percentile of the relevant benign val scores; detection flag uses `>=`; benign val FPR recorded.
- Seeds 0, 1, 2, 3; mean +/- population std (ddof=0). Device: CUDA, torch `2.11.0+cu128`; committed run wall time 69.0 s.

**Unigram arm (fresh, deterministic):** 128-D `HostFeatureVector` (vocab fitted on benign-train syscall names), first 50 dims, `BenignSubspaceAnomalyDetector(n_components=8)` fitted on benign train, scored on benign val + all attacks.

**LSTM arm (same recipe as E104 Option B):** syscall-name tokens, vocab pinned from benign train (`V=150`, `unk_idx=50`, `vocab_size=151` incl. PAD), `max_len=200`, batch 32, Adam `lr=1e-3`, masked cross-entropy (`ignore_index=0`), 20 epochs, best state by lowest mean benign reconstruction CE on the **first 2,186** benign val traces only, best state restored, then all 4,372 benign val and all 746 attacks scored.

**Reproduction check (pre-registered tolerances):** fresh unigram macro AUROC = **0.7948576439762051**, bit-identical to E104 (|diff| = 0.0 <= 1e-5). Standalone LSTM macro AUROC = **0.795357 +/- 0.007068** vs E104's 0.791779 +/- 0.009721, |diff| = 0.003578 <= 0.01 (per-seed |diff|: 0.004671, 0.001855, 0.008139, 0.003357 -- all < 0.01). The script stops without a verdict if the LSTM arm drifts by more than 0.01.

**Run-to-run note:** CUDA LSTM training is not bit-reproducible even with the fixed seed recipe. A first run of this script gave standalone LSTM 0.791875 +/- 0.006866 and primary fusion 0.830393 +/- 0.003691; the committed run gives 0.795357 +/- 0.007068 and 0.833466 +/- 0.003891. The conclusion is unchanged across the two runs. The committed JSON is the second run; exact per-seed values vary at the ~0.001-0.008 macro-AUROC level.

## Fusion rule

**PRIMARY (pre-registered, decides the verdict):** benign-empirical-CDF midrank average.

- For each arm and each seed, fit its ECDF on all 4,372 benign val scores.
- Transform benign val and attack scores with
  `left = searchsorted(sorted_benign, x, side="left")`,
  `right = searchsorted(sorted_benign, x, side="right")`,
  `u = (left + right) / (2 * n)`.
- `fused = 0.5 * u_unigram + 0.5 * u_lstm`.
- Threshold = 99th percentile of fused benign val scores; detection flag uses `>=`.

**SECONDARY (exploratory only, cannot decide the verdict):** Fisher combination of the same benign-calibrated p-values `p = 1 - u`, clipped to `[0.5/n, 1 - 0.5/n]`; statistic = `-2 * (log p_unigram + log p_lstm)`; threshold = 99th percentile of benign fused scores; `>=`.

**Diagnostic (not a gate):** benign-only trace-length control, `score = abs(log1p(trace_len) - mean(log1p(benign-train lengths)))`, threshold on the benign val 99th percentile.

## Results

### Main table (macro over six families, 4 seeds mean +/- ddof=0 std)

| Arm | Macro AUROC | Macro PR-AUC | Threshold | Benign val FPR | Macro calibrated TPR | Macro TPR@1%FPR |
|---|---|---|---|---|---|---|
| Unigram 50-D subspace (fresh, deterministic) | **0.794858** | 0.081137 | 0.014286 | 1.0064% | 1.2839% | 1.2839% |
| LSTM standalone (E104 Option B recipe) | 0.795357 +/- 0.007068 | 0.104574 +/- 0.009839 | 3.946479 +/- 0.070323 | 1.0064% +/- 0.0000% | 7.4682% +/- 2.6005% | 7.1723% +/- 2.7913% |
| **Rank-average fusion (PRIMARY)** | **0.833466 +/- 0.003891** | 0.102188 +/- 0.003708 | 0.979105 +/- 0.002549 | 1.0178% +/- 0.0198% | 4.6096% +/- 0.1087% | 4.5390% +/- 0.1932% |
| Fisher fusion (SECONDARY, exploratory) | 0.843523 +/- 0.003509 | 0.099538 +/- 0.005323 | 16.535039 +/- 0.731827 | 1.0064% +/- 0.0000% | 4.6727% +/- 0.2507% | 4.6727% +/- 0.2507% |

Per-seed macro AUROC:

| Seed | LSTM standalone | Rank-average (primary) | Fisher (secondary) | Primary - unigram |
|---|---|---|---|---|
| 0 | 0.800357 | 0.837445 | 0.847510 | +0.042587 |
| 1 | 0.804042 | 0.836596 | 0.846441 | +0.041738 |
| 2 | 0.790210 | 0.832110 | 0.840778 | +0.037252 |
| 3 | 0.786819 | 0.827713 | 0.839362 | +0.032855 |
| **mean +/- std** | 0.795357 +/- 0.007068 | **0.833466 +/- 0.003891** | 0.843523 +/- 0.003509 | **+0.038608 +/- 0.003891** |

Delta statistics (primary - fresh unigram, n=4): mean **+0.038608**, std (ddof=0) **0.003891**, 95% t-CI with t = 3.182446305284263: **[+0.032417, +0.044800]**. No significance is claimed beyond that interval.

### Per-family AUROC (unigram deterministic; neural/fusion = 4-seed mean +/- std)

| Family | n | Unigram 50-D | LSTM standalone | Rank-average (primary) | Fisher (secondary) |
|---|---|---|---|---|---|
| Adduser | 91 | 0.888363 | 0.777217 +/- 0.007293 | 0.864994 +/- 0.003486 | 0.869760 +/- 0.002383 |
| Hydra_FTP | 162 | 0.697203 | 0.848957 +/- 0.005173 | 0.818112 +/- 0.002412 | 0.836833 +/- 0.004059 |
| Hydra_SSH | 176 | 0.646849 | 0.842761 +/- 0.006489 | 0.787517 +/- 0.003164 | 0.817901 +/- 0.006068 |
| Java_Meterpreter | 124 | 0.864148 | 0.747549 +/- 0.012179 | 0.843052 +/- 0.008600 | 0.852499 +/- 0.003757 |
| Meterpreter | 75 | 0.843846 | 0.732524 +/- 0.007666 | 0.828709 +/- 0.004313 | 0.823577 +/- 0.003268 |
| Web_Shell | 118 | 0.828737 | 0.823133 +/- 0.006042 | 0.858412 +/- 0.003176 | 0.860567 +/- 0.003080 |

### Diagnostic: benign-only trace-length control (not a gate)

Macro AUROC **0.568153** (threshold 2.465238, benign val FPR 1.0064%): Adduser 0.563679, Hydra_FTP 0.523147, Hydra_SSH 0.604492, Java_Meterpreter 0.540837, Meterpreter 0.559009, Web_Shell 0.617752. Trace length alone is far below every modeled arm, so the fusion gain is not a trace-length artifact.

## Gate decision

| Gate rule (pre-registered) | Result |
|---|---|
| Primary rank-average fusion mean macro AUROC > fresh unigram 0.794858 | **0.833466 > 0.794858 -> PASS** |
| Primary passed? | **Yes** (+0.038608; 95% t-CI [+0.032417, +0.044800]) |
| Secondary Fisher mean > unigram (exploratory only) | 0.843523 > 0.794858 (reported, does not decide) |
| `gate_passed` (= primary only) | **True** |
| Fresh unigram matches E104 within 1e-5 | **Yes** (|diff| = 0.0) |
| Standalone LSTM matches E104 within 0.01 | **Yes** (|diff| = 0.003578) |

## Honest reading

- **PASS, but only for complementarity.** Fusing two individually-sub-baseline arms with a benign-only rank average lifts macro AUROC from 0.7949 (unigram) and 0.7954 (LSTM standalone) to **0.8335**, with all four seeds above the baseline and a delta interval that excludes zero. The gain comes from combining *different* error modes: the LSTM arm carries Hydra_SSH/Hydra_FTP (unigram 0.6468/0.6972 -> fusion 0.7875/0.8181) while the unigram arm carries Java_Meterpreter/Meterpreter (LSTM 0.7475/0.7325 -> fusion 0.8431/0.8287).
- **This does not rescue E104's gate.** E104's rule was *standalone* macro AUROC > unigram, and the LSTM arm still fails it (E104 0.791779 < 0.794858). E104 remains a measured negative; E105 neither modifies E104 nor claims it retroactively passes. Nothing here is a clean zero-day gate pass for a standalone neural arm, and no host model is promoted on a gate-pass claim by E104.
- **Ranking improved, calibrated detection did not uniformly.** Fusion macro calibrated TPR at the ~1% benign-val threshold is 4.61%, below the LSTM arm's standalone 7.47% and above the unigram arm's 1.28%; macro PR-AUC (0.1022) is also slightly below the LSTM arm's 0.1046. Rank averaging smooths the two score scales, which helps AUROC but dilutes single-arm hot spots at the 99th-percentile tail. The fusion is a ranking/complementarity result, not a replacement for the LSTM's threshold operating point.
- **Exploratory Fisher scores higher (0.843523) but is reported for completeness only**; it was not pre-registered as the deciding rule and is not used for the verdict.
- The trace-length control (0.568) confirms the result is not a length shortcut.
- With n=4 seeds the delta's 95% t-CI is [+0.0324, +0.0448]; no claim stronger than that interval is made.
- Do not quote E98's 0.8116 as a held-out result (model-selection leakage; see E104).

## Files

- Script: `experiments/E105_host_fusion/exp_e105_host_fusion.py`
- Raw JSON: `experiments/E105_host_fusion/exp_e105_host_fusion.json`
- This README: `experiments/E105_host_fusion/README.md`
- Reused (untouched) code: `detection/host_held_out_protocol.py` (`compute_roc_metrics`, `BenignSubspaceAnomalyDetector`), `detection/exp_host_lstm_ae.py` (`LSTMAutoencoder`, `name_seq`, `pad_seqs`, `score_seqs`, `tokens_to_ids`), `detection/host_features.py`, `capture/host_feature_extractor.py`
- Reference (untouched): `experiments/E104_host_heldout_gate/exp_e104_heldout_gate.json`

## Reproduce

```bash
.\venv\Scripts\python.exe experiments/E105_host_fusion/exp_e105_host_fusion.py
```

Takes ~70 s on CUDA (torch 2.11.0+cu128). The script prints per-seed LSTM, primary-fusion and Fisher-fusion metrics, the reproducibility deltas against E104, the trace-length control, and the final gate line, then writes `exp_e105_host_fusion.json`.

## Relation to E104

- **Protocol:** identical -- same 833/4,372/746 split, same benign-only epoch selection (first 2,186 benign val traces), same 99th-percentile benign-val thresholds with `>=`, same per-family macro AUROC via `compute_roc_metrics`, same seeds 0-3.
- **Arms:** the unigram arm is Person A's baseline re-scored fresh (bit-identical macro AUROC to E104); the LSTM arm retrains the E104 Option B recipe from scratch and is verified within 0.01 of E104's 0.791779 (actual |diff| 0.003578 in the committed run).
- **Scope:** E104 asked "does a *standalone* benign-only neural arm beat the unigram baseline?" -> **No** (gate failed). E105 asks "does a benign-only *fusion* of the unigram arm and the LSTM arm beat the unigram baseline?" -> **Yes** (0.8335 > 0.7949). The two verdicts coexist: E105's pass is a complementarity result about a two-arm system, and E104's standalone-neural gate stays failed.
