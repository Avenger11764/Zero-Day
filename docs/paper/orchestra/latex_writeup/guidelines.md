# IEEE Conference Paper Writing Guidelines (IEEEtran, conference mode)

Source: IEEE Manuscript Templates for Conference Proceedings, `IEEEtran.cls`
v1.8b, `conference` option.

## General setup

```latex
\documentclass[conference]{IEEEtran}
```

Required packages:

```latex
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
```

Bibliography style: `\bibliographystyle{IEEEtran}`.

## Structure

1. Title (no more than 15 words preferred).
2. Author block: `\IEEEauthorblockN{}` / `\IEEEauthorblockA{}` per author.
3. Abstract: 150-250 words, one paragraph, no citations, no undefined
   abbreviations, states problem, method, result, and the honest limitation.
4. Index Terms: 4-6 alphabetical terms.
5. Numbered sections: I. INTRODUCTION, II. RELATED WORK, ...
   Subsections: A., B., ... Sub-subsections: 1), 2), ...
6. Acknowledgment (optional, unnumbered `\section*`).
7. References: numbered in order of first citation, IEEE style.

## Length

- Conference: 6-8 pages of main text including figures and tables.
- References do not count towards the limit at most IEEE conferences; keep to
  the 8-page ceiling anyway.

## Figures and tables

- Two-column layout: use `figure` (single column) unless the figure is wider
  than 3.5 in, then `figure*`.
- Every figure and table must be referenced in the text before it appears.
- Captions go **below** figures and **above** tables.
- Tables use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`); no vertical
  rules.
- Figure files live in `figures/` and are included with the exact filename
  and extension.
- Vector formats preferred (`.pdf`); raster at >= 300 dpi.

## Mathematics

- Number only equations that are referenced.
- Define every symbol at first use.
- Use `\mathcal{}` for sets, `\mathbb{}` for spaces, bold for vectors.

## Citations

- Use `\cite{key}`; multiple citations `\cite{a,b,c}`.
- Never cite a work that is not in `references.bib`.
- Never invent a DOI, page range or venue. If a field is unknown, omit it.

## Style

- Third person, past tense for what was done, present tense for what is true.
- No first-person plural marketing language ("our revolutionary").
- Every quantitative claim must be traceable to a table, figure, or appendix.
- Report mean ± standard deviation over seeds; state the seed count.
- State the evaluation granularity (node-level vs edge-level) for every AUC.
