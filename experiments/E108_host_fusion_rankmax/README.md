# E108 — Benign-calibrated rank-max fusion of unigram + LSTM-VAE

**Verdict:** **PASS (rank-max fusion complementarity only).** Under the exact
E104/E105/E106/E107 clean held-out-family protocol, the pre-registered
**PRIMARY** benign-ECDF **rank-max** fusion of the fresh unigram 50-D subspace
baseline and the E107-recipe standalone LSTM-VAE (fixed 120-epoch budget, no
early stopping) reaches 4-seed mean macro AUROC **0.859943 ± 0.001724**. It
beats the fresh unigram baseline **0.794858** (+0.065085), the same-run
standalone LSTM-VAE **0.819245 ± 0.006719** (+0.040698), and E105's committed
rank-average fusion **0.833466** (+0.026477), so all three pre-registered gate
conditions are true (`gate_passed=true`).

**Scope caveat:** this is a **complementarity fusion result only**. It is not a
standalone-neural clean-gate pass, it does not retroactively change E104, E105,
E106 or E107, and it promotes no host model to production. Ranking improves
clearly, but the fusion's calibrated TPR (**6.03% ± 1.99%**) and macro PR-AUC
(**0.106996 ± 0.003322**) remain below the same-run standalone VAE (**10.67%**
and **0.121996**), even though both beat the unigram baseline and E105's fusion.
Rank-max preserves single-arm ranking information; the fused score's 1% benign
tail does not fully preserve the stronger VAE's operating-point recall.

- **Title:** E108 — benign-calibrated rank-max fusion of unigram + LSTM-VAE
  under the clean E104 held-out-family protocol.
- **Date:** 2026-12-17
- **Script:** `experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.py`
- **Raw JSON:** `experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.json`
- **Run:** DEEP-PC NVIDIA RTX 3090, CUDA, torch `2.11.0+cu128`, wall **901.9 s**
  (fixed 120 epochs × 4 seeds; no early stopping).

## Question

Can a benign-calibrated **rank-max** fusion of (1) the fresh unigram 50-D
subspace baseline and (2) the E107-recipe standalone LSTM-VAE beat all three
of: the unigram baseline, the same-run standalone VAE, and E105's committed
historical rank-average fusion — under the exact E104 clean held-out-family
protocol?

E105's rank-average fusion passed complementarity (`0.833466`) but its README
documented that averaging diluted single-arm tail detections: its calibrated TPR
was `4.61%` versus standalone LSTM `7.47%`. E108 is the pre-registered
tail-preservation follow-up using `max(u_uni, u_vae)` on benign-calibrated
midranks and a stronger VAE sequence arm.

## Protocol (pre-registered, exact E104/E105/E106/E107 clean contract)

- Train: 833 benign ADFA-LD traces only (no attacks).
- Benign validation/calibration/evaluation: all 4,372 `val_benign` traces.
- Attacks: all 746 attacks across six families — Adduser (91), Hydra_FTP
  (162), Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell
  (118).
- **No attack labels** for training, state selection, fusion fitting or
  thresholds.
- Per-family macro AUROC = unweighted mean of the six per-family AUROCs, each
  computed against all 4,372 benign val scores with `compute_roc_metrics`;
  threshold = 99th percentile of the relevant benign val scores; detection flag
  uses `>=`; seeds 0,1,2,3; population std (`ddof=0`).

### Arm 1 — fresh unigram baseline (identical to E104/E105)

128-D `HostFeatureVector` (vocab fitted on benign-train syscall names), first
50 dims, `BenignSubspaceAnomalyDetector(n_components=8)` fitted on the 833
benign train traces; score all 4,372 benign val + all 746 attacks; threshold =
99th percentile of the 4,372 benign val scores, `>=`. Fresh macro AUROC
**0.7948576439762051**, bit-identical to E104 (`|diff| = 0.0`, `matched=true`).

### Arm 2 — standalone LSTM-VAE (E107 PRIMARY recipe, fixed budget)

Syscall-name tokens with vocab pinned from benign train (`V=150`,
`vocab_size=151`, PAD=0, `unk_idx=50`), `max_len=200`, batch 32, Adam
`lr=1e-3`, beta ramp fixed for every epoch
`beta = 0.5 * min(1.0, (ep + 1) / 15.0)`, deterministic reconstruction CE on the
first 2,186 benign val traces for best-state selection (strict `<`; a tie keeps
the earlier epoch), deterministic μ evaluation (`score_seqs` /
`model.recon_error`), seeds (0,1,2,3), population std `ddof=0`.

**Critical difference from E107:** fixed training budget `MAX_EPOCHS = 120` with
**no early stopping** — every seed ran all 120 epochs; the best state (lowest
mean benign-val CE on the first 2,186 val benign traces) was restored before
final scoring. Best epochs / epochs-run / budget status are **diagnostic only**:
the E108 gate has **no VAE convergence requirement**, and E107 remains NEGATIVE
(`gate_passed=false`). All four E108 seeds completed 120/120 epochs; best epochs
were `[108, 112, 118, 101]` (no literal grid-edge `best_epoch == 119`), best
benign-val CE `1.219763 ± 0.016002`, final train loss `0.967808 ± 0.019836`,
final beta `0.5` in all seeds. Standalone threshold = 99th percentile of all
4,372 benign val scores, `>=`.

### Fusion (per seed, benign-only calibration)

Per arm, benign-empirical-CDF midranks (`u = (left + right) / (2n)` via
`searchsorted`, same convention as E105) fitted on all 4,372 benign val scores;
benign val and attack scores transformed per arm.

- **PRIMARY (decides the verdict): rank-max** — `max(u_uni, u_vae)`
  elementwise; threshold = 99th percentile of the fused benign val scores;
  detection flag uses `>=`.
- **SECONDARY (exploratory only, cannot decide the verdict):**
  - rank-average: `0.5*u_uni + 0.5*u_vae`
  - noisy-or: `a + b - a*b`
  - Fisher combination of benign-empirical p-values (E105 formula):
    `p = 1 - u` clipped to `[0.5/n, 1 - 0.5/n]`,
    statistic `-2*(log p_uni + log p_vae)`; because `-2 log(1 - noisy_or)` is
    a monotone transform of noisy-or under this calibration, Fisher produces
    the same ranking and metrics as noisy-or here.
  - each with threshold = 99th percentile of fused benign val scores, `>=`.

### PRIMARY gate (pre-registered)

**PASS iff ALL three conditions hold:**

- **(a)** fusion PRIMARY 4-seed mean macro AUROC > fresh unigram baseline
  `0.7948576439762051` → **true** (`0.859943`);
- **(b)** fusion PRIMARY 4-seed mean macro AUROC > same-run standalone
  LSTM-VAE 4-seed mean macro AUROC → **true** (`0.859943 > 0.819245`);
- **(c)** fusion PRIMARY 4-seed mean macro AUROC > E105's committed historical
  rank-average fusion mean `0.8334658959857759` (loaded at runtime from
  `experiments/E105_host_fusion/exp_e105_host_fusion.json`, field
  `fusion_rank_average_primary.summary.macro_auroc_mean`) → **true**
  (`+0.026477`).

`gate_passed = true`. The secondary fusions never decided the verdict.

## Results

### Main table (4-seed mean ± ddof=0 std unless deterministic)

| Arm / fusion | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Macro TPR@1%FPR | Benign val FPR | Threshold |
|---|---|---|---|---|---|---|
| Fresh unigram 50-D subspace (deterministic) | **0.794858** | 0.081137 | 1.28% | 1.28% | 1.0064% | 0.014286 |
| *E104 plain LSTM AE (20 ep, reference)* | *0.791779 ± 0.009721* | *0.104641 ± 0.014009* | *7.97% ± 3.71%* | *7.49% ± 3.48%* | *1.006% ± 0.000%* | *3.940882 ± 0.158556* |
| *E105 rank-average fusion (historical reference)* | *0.833466 ± 0.003891* | *0.102188 ± 0.003708* | *4.61% ± 0.11%* | *4.54% ± 0.19%* | *1.0178% ± 0.0198%* | *0.979105 ± 0.002549* |
| *E107 LSTM-VAE ≤120 ep early-stop (historical, truncated NEGATIVE)* | *0.819835 ± 0.004947* | *0.125773 ± 0.002683* | *10.96% ± 1.18%* | *10.91% ± 1.18%* | *1.0121% ± 0.0099%* | *3.667159 ± 0.049365* |
| **E108 standalone LSTM-VAE (fixed 120 ep, no early stop)** | **0.819245 ± 0.006719** | **0.121996 ± 0.006201** | **10.67% ± 2.09%** | **10.64% ± 2.09%** | **1.0064% ± 0.0000%** | **3.692890 ± 0.025790** |
| **E108 PRIMARY rank-max fusion** | **0.859943 ± 0.001724** | 0.106996 ± 0.003322 | 6.03% ± 1.99% | 5.77% ± 1.80% | 1.0064% ± 0.0000% | 0.995157 ± 0.000014 |
| E108 SECONDARY rank-average (exploratory) | 0.842711 ± 0.005768 | 0.120628 ± 0.017979 | 5.27% ± 4.67% | 5.21% ± 4.62% | 1.0350% ± 0.0249% | 0.957394 ± 0.013350 |
| E108 SECONDARY noisy-or (exploratory) | 0.849893 ± 0.002121 | 0.114852 ± 0.009312 | 6.86% ± 3.94% | 6.84% ± 3.96% | 1.0064% ± 0.0000% | 0.999335 ± 0.000253 |
| E108 SECONDARY Fisher (exploratory) | 0.849893 ± 0.002121 | 0.114852 ± 0.009312 | 6.86% ± 3.94% | 6.84% ± 3.96% | 1.0064% ± 0.0000% | 14.789033 ± 0.801808 |

Recomputed per-seed summary statistics can be read directly from the committed
JSON; the deterministic unigram baseline is seed-independent.

### Per-seed detail

| Seed | Standalone VAE AUROC | VAE PR-AUC | VAE cal. TPR | VAE best ep | Rank-max fusion AUROC | Fusion PR-AUC | Fusion cal. TPR | Fusion TPR@1% |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.810716 | 0.113460 | 10.64% | 108 | 0.861437 | 0.106803 | 5.34% | 5.34% |
| 1 | 0.814735 | 0.125801 | 12.75% | 112 | 0.858857 | 0.110134 | 7.69% | 6.72% |
| 2 | 0.824655 | 0.129618 | 11.98% | 118 | 0.861788 | 0.109392 | 8.02% | 7.93% |
| 3 | 0.826874 | 0.119106 | 7.30% | 101 | 0.857689 | 0.101655 | 3.09% | 3.09% |
| **mean ± std** | **0.819245 ± 0.006719** | **0.121996 ± 0.006201** | **10.67% ± 2.09%** | 109.75 ± 6.18 | **0.859943 ± 0.001724** | **0.106996 ± 0.003322** | **6.03% ± 1.99%** | **5.77% ± 1.80%** |

Per-seed rank-max fusion thresholds: `0.995149`, `0.995149`, `0.995149`,
`0.995182`; benign val FPR `1.0064%` in all four seeds. Per-seed summary JSON
also retains the full evaluation metrics and family breakdowns.

### Per-family mean AUROC (4 seeds for arms/fusion; unigram deterministic)

| Family | n | Fresh unigram | E108 standalone VAE | **E108 rank-max fusion** |
|---|---|---|---|---|
| Adduser | 91 | 0.8884 | 0.7812 | 0.8673 |
| Hydra_FTP | 162 | 0.6972 | 0.8680 | 0.8698 |
| Hydra_SSH | 176 | 0.6468 | 0.8569 | 0.8570 |
| Java_Meterpreter | 124 | 0.8641 | 0.8028 | 0.8666 |
| Meterpreter | 75 | 0.8438 | 0.7571 | 0.8228 |
| Web_Shell | 118 | 0.8287 | 0.8495 | 0.8763 |
| **Macro** | 746 | **0.7949** | **0.8192** | **0.8599** |

Rank-max fusion beats the standalone VAE on every family; it beats unigram on
Hydra_FTP, Hydra_SSH, Java_Meterpreter and Web_Shell (with Adduser 0.8673 vs
0.8884 and Meterpreter 0.8228 vs 0.8438 still below). Macro ranking improves
because the largest gains are on Hydra families where unigram is weak.

### Gate decision

| Gate rule (pre-registered) | Result |
|---|---|
| (a) fusion mean macro AUROC > fresh unigram 0.794858 | 0.859943 > 0.794858 → **true** (+0.065085) |
| (b) fusion mean macro AUROC > same-run standalone VAE mean | 0.859943 > 0.819245 → **true** (+0.040698) |
| (c) fusion mean macro AUROC > E105 historical rank-average 0.833466 | 0.859943 > 0.833466 → **true** (+0.026477) |
| `gate_passed` (= a AND b AND c) | **true — PASS (rank-max fusion complementarity only)** |
| VAE budget diagnostics (not part of gate) | all 4 seeds 120/120; best epochs 108/112/118/101; no literal edge 119 |
| Fresh unigram matches E104 within 1e-5 | **yes** (`|diff| = 0.0`, `matched=true`) |

## Honest reading and caveats

- **Ranking improved clearly, but operating-point recall did not dominate the
  stronger arm.** Rank-max fusion macro AUROC is `0.859943 ± 0.001724`, a clear
  `+0.0407` over the same-run VAE and `+0.0651` over unigram; its macro PR-AUC
  (`0.1070`) beats unigram (`0.0811`) and E105's rank-average (`0.1022`), and
  its calibrated TPR (`6.03%`) beats E105's (`4.61%`) and unigram (`1.28%`), but
  both remain below the standalone VAE (`0.1220` PR-AUC, `10.67%` calibrated
  TPR). At the fused 99th-percentile benign threshold, combining two arms shifts
  the decision boundary toward the upper tail of the max, so ranking AUROC gains
  do not automatically raise fixed-FPR recall. This is an honest limitation, not
  hidden; no production promotion follows from E108.
- **Same-split follow-up, not independent validation.** E108 uses the same
  held-out ADFA-LD families and benign split as E104–E107. The rank-max rule was
  motivated by E105's documented tail-dilution caveat and pre-run exploratory
  fusion-rule diagnostics on E105's arms. E108 fixes the rule, arm recipe and
  gate before its 4-seed run, but it is a new same-split test, not an
  independent replication on unseen data.
- **No standalone-neural clean-gate pass.** E104's authoritative clean gate
  remains failed, E106 remains NEGATIVE, E107 remains NEGATIVE (pre-registered
  convergence condition not met: 2/4 seeds early-stopped before 120), and E105
  remains its own PASS for rank-average complementarity only. E108's fixed
  120-epoch VAE arm is a new arm choice for this fusion test, not a re-labeling
  of E107 as converged; E108's gate explicitly contains no VAE convergence
  requirement, as pre-registered.
- **CUDA non-determinism:** LSTM training is not bit-reproducible even with the
  fixed seed recipe (see E105); E108's single committed run is reported, and
  small run-to-run shifts in per-seed values are expected. The fresh unigram
  baseline is deterministic and matched E104 exactly.
- **No checkpoints are written;** no `detection/*.pt` or E101 artifact is
  touched. No shipped `detection/` or `capture/` code changed.

## Files

- Script: `experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.py`
- Raw JSON: `experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.json`
- README: `experiments/E108_host_fusion_rankmax/README.md`
- References (read-only, untouched): `experiments/E104_host_heldout_gate/exp_e104_heldout_gate.json`,
  `experiments/E105_host_fusion/exp_e105_host_fusion.json`,
  `experiments/E106_host_lstm_vae_clean_gate/exp_e106_host_lstm_vae_clean_gate.json`,
  `experiments/E107_host_lstm_vae_epoch_resolution/exp_e107_host_lstm_vae_epoch_resolution.json`

## Reproduce

```powershell
.\venv\Scripts\python.exe experiments\E108_host_fusion_rankmax\exp_e108_host_fusion_rankmax.py
```

(or `python experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.py`)

Takes roughly 240 s on an uncontended CUDA RTX 3090; the committed run took
901.9 s under GPU contention. The script verifies the fresh unigram baseline
against E104 within `1e-5`, runs all four seeds for the fixed 120-epoch VAE
budget, evaluates the primary rank-max gate and secondary exploratory fusions,
and writes `experiments/E108_host_fusion_rankmax/exp_e108_host_fusion_rankmax.json`.

Related: E101 (split-protocol VAE), E104 (clean standalone gate, failed),
E105 (rank-average complementarity fusion), E106 (clean-gate VAE primary
failed), E107 (epoch-resolution VAE, budget truncated NEGATIVE),
`docs/HOST_PILLAR_RESEARCH.md`, `docs/report/Chapter_Model_Evaluation.md`.
