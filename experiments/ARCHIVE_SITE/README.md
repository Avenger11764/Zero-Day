# ARCHIVE_SITE — the 104-experiment archive, as a browsable site

**Open `index.html` in any browser.** No server, no build step, no dependencies —
every page is self-contained HTML with inline CSS and JS.

This is a *reading* view of the archive, not a source of truth. **The experiment
READMEs remain authoritative.** Where this site and a README disagree, the README
wins and this site is the bug.

## What is here

| file | what it is |
|---|---|
| `index.html` | **head page.** Verdict counters, click-to-filter chips, all 104 experiments grouped into seven phases. Hover a chip for its one-line summary, click to open. |
| `E01.html` … `E104.html` | **one page per experiment.** Generated. |
| `story.html` | A standalone explainer for the project's central finding — why the Botnet score went 0.44 → 0.96 — with an interactive switch demonstration. Hand-written, not generated. |
| `data/part1-4.json` | **All page content lives here.** Edit this, not the HTML. |
| `build.py` | Renders `index.html` and the 104 pages from `data/`. |

## Every experiment page has the same six sections

1. **What this experiment is, in plain words**
2. **The situation, with an example** — real numbers from that experiment's own README
3. **The path we chose, and why** — plus what else we could have believed, and the
   test that killed each alternative
4. **What changed in the code, and why** — side-by-side before/after snippets
5. **Before, and now** — the delta
6. **The same thing, in the simplest possible words**

Plus an **"Its place in the chain"** section on the 24 experiments that either
withdrew an earlier result or were themselves withdrawn, cross-linked.

## The seven phases

1. **Building it** (E01–E14) — both halves built, a bug in our own method found and fixed.
2. **The test was rigged** (E15–E18) — same model, different packaging.
3. **Mostly negative** (E19–E42) — around twenty experiments closing doors.
4. **Honest precision** (E43–E52) — four seeds instead of one; error bars overturned claims.
5. **Beating nobody** (E53–E73) — baselines checked honestly: competitive, not leading.
6. **The switch** (E74–E95) — a feature nobody had switched on, then its explanation died twice.
7. **Host pillar, measured honestly** (E96–E104) — early host shortcuts tested and
   corrected, ending with the clean held-out gate failing against the unigram baseline.

## Regenerating

```bash
python experiments/ARCHIVE_SITE/build.py
```

Paths are relative to `build.py` itself, so it works from any checkout location.
Editing `data/part1-4.json` and re-running is the intended way to revise wording —
never hand-edit the generated HTML, it will be overwritten.

## Two things to know before trusting it

**Section 4 says "no shipped code changed" on 79 of the 104 pages.** That is
correct, not a gap. Only 25 experiments in the project's history ever modified
`detection/`. The large majority were measurements.

**The prose is a teaching rewrite, not a quotation.** Numbers are taken from each
experiment's own README, but the plain-language framing is editorial. Before
citing anything here externally, check it against the README it came from.

## Current archive state

104 experiments · 37 pass · 29 negative · 14 partial · 8 withdrawn · 8 control ·
6 audit · 1 bug · 1 infra.

**`experiments/CHECKPOINT.md` is stale.** It describes state at `c43ec9d`, before
E91–E95, and still lists the fusion-operator question as open. Treat this site and
the individual READMEs as newer.
