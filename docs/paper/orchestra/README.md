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

## Verification passes

**Round 1 (cold reviewer, no repo access).** 40 findings; 33 confirmed, 1
refuted (flip-test ratios — random-feature baseline rate varies by k, so the
printed ratios are consistent), 6 partial, plus 6 found only by comparing the
paper to the repo. All fixable findings were corrected and machine-checked with
`_verify.py` (0 failures).

**Round 2 (same protocol, revised manuscript).** Findings acted on:

- FIXED (abstract/intro/conclusion): the edge range prints 0.877–0.9645 (tabulated
  values only; 0.7149 stays an adversarial injection result); "identical features"
  dropped (the baselines were never re-fitted on v2, so the 4.8-point gap is an
  order-of-magnitude check); transfer claims rescoped to target benign-only
  training (IDS2018 15 target-benign graphs; CTU-13 Virut 4 / Rbot 2); Virut
  0.0570% bound replaces the "top 0.05%" claim.
- FIXED (internal): §III/§VII rank-mean identity named (the 7e-4 cross-run gap is
  E36-vs-E38 for rank-mean, not the adopted noisy-or); arms M5a/M5b defined; "v1" vs
  "v2" defined (LogScaler 300 s vs 19-feature log(1+x) pipeline); "documented run"
  and "report cards" defined; Table IV k=5 spreads labelled "not retained"; flip
  test anchored (ADFA-LD host AE, checkpoint host_autoencoder_adfa.pt, threshold
  tuned on the validation overlay, 228 true positives); Table V caption
  rewritten (target benign only; UNSW single original run); Table VI gloss note
  defines gate/refused/not shipped/loss; P@500 mean 0.788; Infiltration 0.9996;
  print-verbatim adopted seeds 0.9996/0.9994/0.9996/0.9996; IDS2018 seed-3 named as
  the binding case; Fig. 3 caption x-axis; Fig. 4/5 captions; Fig. 4 y-axis set to
  "relative AUC (anchored at 0.8714)".
- FIXED (availability and reproducibility): repository URL and artifact locations
  stated; hardware model flagged as not centrally logged, not papered over.
- UNVERIFIED IN THE REPO (accepted, kept flagged): the 0.8423 AutoGraphAD
  comparator — kept with a provenance warning; [18] ISQED 2024, [20] ACSAC 2025,
  [25] NCA 2025 venue years — unverifiable offline, flagged for camera-ready.
- REMAINING STRUCTURE NOTES: placeholder author block; acknowledgment is a TODO;
  9 pages in total (8 body + references page).

## Known gaps before submission

- Author block is a placeholder (`TODO(authors)`).
- Acknowledgment placeholder: "To be completed before submission."
- `LID-DS` is cited as `@misc` with a repository URL; no venue claimed.
- Connection-level loss uses a comparator whose provenance is not in the repo.
- Reproducibility: hardware model and library versions are not centrally logged;
  flagged in-text rather than papered over.
