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
references, 0 BibTeX warnings. `_verify.py` re-checks ~70 PDF-extracted values
against the source JSON/records and is part of CI.

## How this repository is organised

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
| `latex_writeup/_verify.py` | Re-checks PDF-extracted values against source records. |

## Verification passes

**Round 1** (cold reviewer, no repo access; 40 findings). Fixed, among other
things: edge AUC scoped to Botnet; 0.7571→0.7569; 26,382/129,768/736 (0.57%);
"4.7" → 4.8 (v2) with the v1 gap kept as labelled; CTU-13 bound now "top 0.06%";
P@500 mean 0.788; adopted seeds printed verbatim (0.9996/0.9994/0.9996/0.9996);
IDS2018 two runs both reported; five-vs-six reconciliation; byte-identical node/edge
baseline defect flagged in-text; flip-test baselines printed; "documented run"
defined; Table IV removed; Fig. 2 regenerated with ten bars; three unreferenced
floats referenced; Anomal-E re-grouped as self-supervised; UNSW cited as the
NetFlow subset of UNSW-NB15; AutoGraphAD comparator kept with a provenance warning.

**Round 2** (post-fix cold review; 40 findings). Fixed: the abstract's "0.71–0.96"
edge range — it is only defensible now as 0.877–0.9645 (Table IV); "identical
features" dropped (baselines not re-fitted on v2) and the baselines are disclosed
in the caption and abstract caption-note; "no target-side tuning" reworded — target
benign windows were used for training/early-stopping on IDS2018 and CTU-13
(caption and conclusion now say so explicitly); rank-mean identity named (the
7×10⁻⁴ cross-run gap is E36-vs-E38 for rank-mean, not the adopted noisy-or);
page 2's raw LaTeX markup fixed (broken `\approx`, `\,s`, `Table~\ref{...}`);
Fig. 3 caption axis fixed; caption gloss added to Table VI; Fig. 5 caption no
longer says "anti-correlated"; IC (`Sec VI/F`, `Sec VI/D`) cross-references,
caption refs of Tables V/VI.

**Round 3** (post-round-2 cold review; 24 findings). Fixed: the 0.5169 ceiling now
carries a construction definition (within-window pooling, surrogate-jitter ties,
measured not predicted, and why 0.5029 under global tie pooling); "Aux edges in
this paper appear only in..." rewritten to "...not used by v2 fusion; Section
IV-D evidence and Table IV only"; Table III footnote marker consistent; Table VI
caption gloss defines refused/loss gloss (AutoGraphAD 0.8423 as unverifiable
stored number with no citable source; flagged in-text); Acknowledgment written
("Thanks to the creators of ..."); availability statement names the repo path and
commit; `\path{github.com/...}`; seeds enumerated as 0–3; Fig. 4(b) legend moved
upper-left; Table III caption broke across the `\texttt` (now `\texttt` with
breakpoints); dead packages removed; every `\cite` resolves, no new ones were
added without explicit repo-backing.

**Consistently refuted by re-checking:** R13 from round 1 (flip-rate ratios —
random-feature baseline rate varies by k, so 12.4×/3.6×/10.5×/24.6× are internally
consistent).

## Known gaps before submission

- Author block is a placeholder (`TODO(authors)` in `paper.tex`).
- Connection-level loss uses a comparator whose provenance is not in the repo.
- `LID-DS` is cited as `@misc` with a repository URL; no venue claimed.
- Reproducibility: hardware model and library versions are not centrally logged;
  flagged in-text rather than papered over.
- 9 pages total (8 body + references on page 9), within IEEE convention.
