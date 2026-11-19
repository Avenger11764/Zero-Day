# Paper draft — "Saturated Nodes, Fragile Edges"

Built with the PaperOrchestra stage structure
(`outline → literature → section writing → refinement → compile`). The upstream
CLI was not executed: it requires Gemini/OpenAI plus a Semantic Scholar key and
Python 3.11, none available here, so the stages were replicated by hand into the
same artifact paths.

## Build

```
cd latex_writeup
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```

Result: `latex_writeup/paper.pdf`, 9 physical pages — 8 pages of body plus the
bibliography on page 9, which is within the IEEE convention that references do
not count toward the 8-page ceiling. 0 undefined citations, 0 undefined
references, 0 BibTeX warnings.

## Layout

| Path | Contents |
|---|---|
| `outline.json` | Stage 1. Section/subsection plan and table list. |
| `literature_agent_output/references.bib` | Stage 2. 39 entries. |
| `literature_agent_output/citation_map.json` | Stage 2. Key → title/year/venue → what it is cited for. |
| `raw_materials/idea_dense.md` | Methodology notes, corrected against the code. |
| `raw_materials/experimental_log.md` | Verified records with source files named inline. |
| `raw_materials/figures/make_figures.py` | Generates all figures from logged values. |
| `templates/ieee_conference/` | IEEEtran conference template guidance. |
| `latex_writeup/paper.tex` | Stage 3–4. The paper itself. |
| `latex_writeup/_verify.py` | Re-checks ~70 PDF-extracted values against source JSON/records. |

## Verification pass (2026-11-18/19)

An independent agent reviewed the manuscript cold (it was not permitted to read
the repo). Findings were then verified against `experiments/**/*.json`,
`detection/*.py` and the lab record. Disposition:

**Fixed:** edge labels 26,382 positive edges / 129,768 flows / 736 Botnet (0.57%);
0.7571→0.7569 (log-slip, JSON `e11_prior.DoS_rest` authoritative);
±0.109/±0.0044 labelled v1 pipeline (RC-10/RC-21), not the v2 headline; edge
range scoped to Botnet; "4.7 points" → 4.8 v2 (4.7 v1 retained with label);
IDS2018 window metrics split by run (single original 0.01/0.508; 4-seed re-measure
0.685±0.418/0.789±0.334); Table V's 443-slice AUCs labelled calibration failures;
0.05%→0.06% for the CTU-13 bound (Virut 179/314,177 = 0.0570%); 85%→81.3%;
flip-test baselines printed (0.0053/0.0219/0.0333/0.0132); Table IV (P@100)
deleted — its host-window cells are unverifiable; fig 2 shows all ten bars; fig 5
split per unit and relabelled; three never-referenced floats now referenced;
"documented run" defined; arms defined (shipped 76-dim / revived 87-dim); Table
VI caption scoped (IDS2018/CTU-13 no target tuning; UNSW recalibration single run);
fig 3 axis truncation noted; AWTY wording fixed; Anomal-E re-grouped; UNSW cited as
the NetFlow subset of UNSW-NB15; case/5-vs-6 component count reconciled; E30's
bit-identical node/edge baseline flagged in-text as a bookkeeping defect and read
as relative degradation.

**Refuted:** R13 (flip-rate ratios). The random-feature flip rate varies by k
(0.0053/0.0219/0.0333/0.0132), so 12.4×/3.6×/10.5×/24.6× are internally
consistent.

**Removed or replaced (unverifiable):** the `mean_m5a_rep` k-curve 0.7005→0.9660
(no single artifact); `+0.057/3/4-seed Botnet ablation` claims were verified only
against the RC-13 report card and kept with that label; "1,600 auxiliary edges"
→ 2,187 (E91 matched-gap first positive point); per-config worst seeds now
printed in VI-A.

**Honesty gaps that remain:** baselines were fitted under v1-era features and
were not re-fitted on v2, so the 4.8-point gain is an order-of-magnitude check;
the host-window P@100 single-run number survives only because the filtering
diagnostic ran under it; `RC-`-prefixed records are report cards in
`report_cards.md`, not machine-readable JSON; the k=30 choice cannot be
re-justified on v2 data; hardware/compute details are not stated per table.

## Known gaps before submission

- Author block is a placeholder (`TODO(authors)`).
- Acknowledgment placeholder: "To be completed before submission."
- `LID-DS` is cited as `@misc` with a repository URL; no venue claimed.
- Connection-level comparison is a same-unit loss, not a re-implementation.
