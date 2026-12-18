# E113 - Position-specific scoring / CoAD under the clean held-out-family protocol

**Verdict:** **NEGATIVE (`gate_passed=false`; deterministic standalone method
test, no production promotion).** Under the exact E104-E112 clean
held-out-family host protocol, the Shamim et al. (2025) position-specific
scoring / Combined Anomaly Detection (`CoAD`) method reaches a PRIMARY macro
AUROC of **0.599174** - below the fresh 50-D unigram baseline **0.794858** by
**-0.195684** and far below the existing E109 log1p-density subspace
(**0.854929**) and E111 same-split fusion plateau (**0.864535**). Its
components are also weak: content-only `CAD` **0.644082**, structure-only
`SAD` **0.593626**. At the clean protocol's 99th-percentile benign-validation
threshold, all three arms flag **0/746** attack traces (macro calibrated TPR
**0.00%**); macro PR-AUC is **0.035445** for CoAD vs **0.081137** for
unigram.

This is a clean-protocol method test, **not** a claim that the authors'
published ten-fold-CV numbers are false. Their paper evaluates on ADFA-LD with
ten-fold cross-validation over the 833 normal traces and reports DR 1.0 /
FPR 0.017; E113 instead uses the repository's separate 833-train /
4,372-held-out-benign split and the E104 99th-percentile benign-validation
threshold. Under E113's paper-style training-min length thresholds, CoAD
detects **89.32%** of attacks but also flags **77.45%** of the 4,372 benign
validation traces, so those thresholds do not transfer to this benign split.
The implementation also has one necessary numerical deviation (`-inf` zero
cell replaced by a finite benign-train floor) and an explicit choice of the
paper's max-length single-pass structure PWM path. These limitations are
documented below.

- **Title:** E113 - position-specific scoring / CoAD (Shamim et al. 2025)
  under the clean E104 held-out-family protocol.
- **Date:** 2026-12-18.
- **Script:** `experiments/E113_host_position_specific_scoring/exp_e113_host_position_specific_scoring.py`
- **Raw JSON:** `experiments/E113_host_position_specific_scoring/exp_e113_host_position_specific_scoring.json`
- **Run:** DEEP-PC CPU (NumPy only; deterministic, no CUDA/RNG), wall **8.0 s**.
- **Reference:** Shamim, N., Asim, M., Baker, T., Pervez, Z., Awad, A. I., &
  Zomaya, A. Y. (2025). *Integrating system calls and position-specific
  scoring for enhanced anomaly detection in Internet of Things environments.*
  Computers & Security, 158, 104613.
  https://doi.org/10.1016/j.cose.2025.104613

## Question

Can the strongest published ADFA-LD host method - position-specific scoring
with separate content (`CAD`) and structure (`SAD`) detectors combined by
`CoAD` - pass the repository's clean standalone gate against the fresh unigram
baseline, or approach the same-split subspace/fusion ceiling? E109-E112 left a
same-split plateau around `0.864-0.865` and showed that more same-kind benign
traces are not the main lever; E113 tests a fundamentally different published
scoring method rather than more epoch/fusion-rule/threshold tuning.

## Protocol (exact E104-E112 clean contract)

- Train: 833 benign ADFA-LD traces only (no attack traces).
- Benign validation/calibration/evaluation: all 4,372 `val_benign` traces.
- Attacks: all 746 attacks across six families - Adduser (91), Hydra_FTP (162),
  Hydra_SSH (176), Java_Meterpreter (124), Meterpreter (75), Web_Shell (118);
  evaluation only.
- **No attack labels** are used for PFM/PWM fitting, row backgrounds, length
  thresholds, finite floors, interpolation or any selection.
- Macro AUROC = unweighted mean of six per-family AUROCs, each computed
  against all 4,372 benign validation scores with `compute_roc_metrics`.
- Clean-protocol threshold = 99th percentile of the 4,372 benign validation
  scores for that arm; flag uses `score >= threshold`.
- Seeds 0-3 were repeated for determinism checks; all fits/scores/margins are
  bit-identical, and seed spread is reported as zero.
- Reference check: fresh 50-D unigram subspace (`n_components=8`) reconstructed
  exactly as E104/E109 gives `0.7948576439762051`, matching E104 with
  `|diff|=0.0` (`matched=true`).

## Pre-registered implementation (fixed before the formal run)

The paper's equations are implemented directly with these explicit choices for
its underspecified points:

1. **Host syscall alphabet:** fixed IDs `0..349` (the paper's 350x350 content
   matrix). This is fixed host metadata, not a train-only vocabulary, and uses
   no attack labels; it preserves numeric ordering for content vectors even
   when a syscall was unseen in benign training.
2. **Content vectors:** distinct syscall IDs in a trace, sorted ascending.
   `PFM[c,j]` counts benign-train traces whose sorted content vector has call
   `c` at position `j` (1-based). `PPM = PFM / N` (`N=833`), and
   `PWM = log10(PPM / b_c)` with `b_c` the benign-training row count (matching
   the paper's worked Fig. 2 example). `PSS_v(v) = sum_j PWM[c_j,j]`.
3. **Structure PWM:** start-aligned raw trace positions, width = maximum
   benign-train trace length (**2948**, the paper's max-length single-pass
   path). Same PFM/PPM/PWM formulas and `PSS_s(s) = sum_j PWM[c_j,j]`.
   Query positions past the training width are treated as unseen positions.
4. **Length thresholds:** for each exact benign-train length group `l`,
   `T(l) = min` training PSS in that group. For a query length, `T` is linearly
   interpolated between bracketing training lengths (paper Eq. 6) and clamped
   to the nearest endpoint outside the training range.
5. **Paper binary decision:** normal iff `PSS >= T(l)`; anomaly iff
   `PSS < T(l)`. `CAD` uses `PSS_v`; `SAD` uses `PSS_s`; `CoAD` flags anomaly
   iff either component is anomalous.
6. **Primary ranking scores (higher = more anomalous):**
   `CAD = T_v(l_v) - PSS_v`, `SAD = T_s(l_s) - PSS_s`, and
   `CoAD = max(CAD, SAD)`. These are the signed distances to the paper's
   length-specific thresholds; ranking AUROC is computed on these margins.
7. **Finite-floor deviation (required for ranking):** the paper marks
   zero-PPM cells `-inf`, which makes AUROC ties degenerate. Zero-count cells
   for benign-seen symbols receive the minimum finite PWM in that matrix; rows
   of symbols with zero benign-training background receive that value minus
   `1.0` log10 unit. All floors come from benign training data only, and the
   finite-floor sensitivity is reported as a non-deciding diagnostic.

**Pre-registered primary gate (same standalone rule as E104/E109):**
`PASS iff CoAD primary macro AUROC > fresh unigram baseline 0.7948576439762051`.
The method is deterministic, so seeds are repeatability checks, not four
stochastic draws. `CAD` and `SAD` are reported components, not the primary arm.

## Results

| Arm | Macro AUROC | Macro PR-AUC | Macro calibrated TPR | Benign val FPR | Threshold |
|---|---|---|---|---|---|
| Fresh unigram 50-D baseline (E104 exact) | 0.794858 +/- 0.000000 | 0.081137 | 1.28% | 1.0064% | 0.014286 |
| CAD: content margin | 0.644082 +/- 0.000000 | 0.042428 | 0.00% | 1.6240% | 17.929223 |
| SAD: structure margin | 0.593626 +/- 0.000000 | 0.035290 | 0.00% | 1.0064% | 1377.000595 |
| **CoAD: max(CAD, SAD) (PRIMARY)** | **0.599174 +/- 0.000000** | **0.035445** | **0.00%** | 1.0064% | 1377.000595 |

- **Gate FAILED:** `0.599174 <= 0.7948576439762051` (delta
  **-0.195684**), `condition_a_primary_beats_fresh_unigram=false`,
  `gate_passed=false`, verdict **NEGATIVE**.
- CoAD is also below E109 log1p-density subspace by **-0.255755** and below
  E111 same-split fusion by **-0.265361**; it does not approach the existing
  ceiling. CAD is the best PSS component but still trails unigram by
  **-0.150776**.
- No attack trace is flagged by any arm at the clean 99th-percentile benign
  threshold (0/746; macro calibrated TPR 0.00%). CAD's benign threshold has
  ties, so its measured benign FPR is 1.6240% (71/4372) rather than 1.0064%.

### Per-family AUROC (CAD / SAD / CoAD)

| Family | n | CAD | SAD | CoAD |
|---|---|---|---|---|
| Adduser | 91 | 0.655555 | 0.644174 | 0.652343 |
| Hydra_FTP | 162 | 0.657265 | 0.549883 | 0.552999 |
| Hydra_SSH | 176 | 0.572481 | 0.514390 | 0.516896 |
| Java_Meterpreter | 124 | 0.677486 | 0.642446 | 0.649640 |
| Meterpreter | 75 | 0.607130 | 0.581528 | 0.590384 |
| Web_Shell | 118 | 0.694574 | 0.629336 | 0.632781 |
| **Macro** | **746** | **0.644082** | **0.593626** | **0.599174** |

### Paper-style threshold diagnostic (non-deciding)

Using the paper's training-length-min thresholds directly (`PSS < T(l)`,
ties normal), without recalibration on benign validation:

| Arm | Benign val FPR | Benign val flagged | Macro attack detection | Family detections |
|---|---|---|---|---|
| CAD | 17.29% | 756/4372 | 45.50% | 44/91, 75/162, 54/176, 61/124, 37/75, 58/118 |
| SAD | 75.87% | 3317/4372 | 87.21% | 80/91, 139/162, 150/176, 108/124, 63/75, 110/118 |
| CoAD | 77.45% | 3386/4372 | 89.32% | 84/91, 144/162, 151/176, 111/124, 64/75, 111/118 |

This shows the high attack-detection rate reported by the paper can be
accompanied by a very high false-positive rate on the clean protocol's
separate benign validation pool; it is not evidence of a usable 1%-FPR
operating point. It is reported as a non-deciding diagnostic because the
paper's ten-fold-CV normal split differs from E113's 833-train / 4,372-val
benign split.

## Exploratory diagnostics (never decide the verdict)

- **Raw `-PSS` ranking (no length-threshold adjustment):**
  CAD `0.188316` AUROC / `0.016040` PR-AUC, SAD `0.501918` / `0.028101`,
  OR-style `max(-PSS_v, -PSS_s)` `0.501918` / `0.028101`. Raw PSS magnitudes
  are strongly length/scale sensitive, which is why the pre-registered primary
  arm uses the length-threshold margins.
- **Finite-floor sensitivity (shift zero-cell floor by +/-1.0 log10 unit):**
  - `floor_delta=-1.0`: CAD `0.681871`, SAD `0.588893`, CoAD `0.594646`.
  - `floor_delta=+1.0`: CAD `0.579781`, SAD `0.607081`, CoAD `0.612213`.
  All variants remain far below the distinct unigram `0.794858`; no floor
  choice rescues the method, and the verdict uses the pre-registered primary
  floor.
- **Model facts:** content PWM `350 x 350`, 150 seen symbols, 1,567 positive
  cells, minimum finite PWM `-5.710226`; structure PWM `350 x 2948`, 150 seen
  symbols, 45,674 positive cells, minimum finite PWM `-7.666219`. Length
  thresholds cover 46 content-vector length groups and 431 raw-trace length
  groups.

## Honest interpretation and limitations

1. **Negative clean-protocol result.** Under the repository's held-out-family
   protocol and standalone unigram gate, PSS/CoAD is decisively negative and
   adds no evidence for promotion. E104's standalone gate remains negative;
   E109/E110/E111 keep their own scopes; E112 remains PARTIAL; no checkpoint or
   production artifact changed.
2. **Not an exact author-code replication.** The paper's prose does not fully
   specify (a) how zero-probability PWM cells are handled in scoring, (b) the
   aggregation when its optional average-length segmented structure path is
   used, or (c) its exact train/test split and scenario-level metric details.
   E113 pre-registers a defensible max-length single-pass path, a benign-only
   finite floor, and the repository's clean split/ranking gate. The published
   DR 1.0 / FPR 0.017 therefore cannot be quoted as reproduced or refuted by
   E113 alone; a source-code-faithful replication (including average-length
   segmentation) remains future work.
3. **Ranking scalarization is explicit.** Published CoAD is a binary OR rule,
   not a continuous ranking score. E113 pre-registers signed margins to the
   paper's length thresholds and `max(CAD, SAD)` for AUROC comparability with
   E104-E112. The paper-style threshold diagnostic is reported separately so
   the difference between binary detection and ranking is visible.
4. **No verdict change from E112.** E112 established that adding more
   same-kind benign ADFA-LD traces is not the main lever; E113 shows that this
   published position-specific scoring family also does not close the gap on
   this clean split. Richer host telemetry / a new independent protocol remains
   the justified next direction, not more same-split tuning.

## Reproducibility

- Fresh unigram reference: `0.7948576439762051` vs E104
  `0.7948576439762051`, `|diff|=0.0`, tolerance `1e-5`, `matched=true`.
- Deterministic seed repeats 0-3: bit-identical PSS scores, margins,
  thresholds and per-family metrics.
- Raw JSON: `experiments/E113_host_position_specific_scoring/exp_e113_host_position_specific_scoring.json`.
- Command (from repo root):
  `.\venv\Scripts\python.exe experiments\E113_host_position_specific_scoring\exp_e113_host_position_specific_scoring.py`
