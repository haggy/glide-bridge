# EC 518 report (LaTeX)

The final report, "Where Can I Sit?" (sittability affordances for the Glide), on the
course's IEEE conference template (class `ieeeconf`). It is the sister of `paper/` (the
ME 570 CBF paper) and works the same way (review draft, then the final version). The template files (`ieeeconf.cls`,
`preamble/`, `biblio/ieee.bst` and the string `.bib` files) are copies of `paper/`'s.

- `main.tex`: the report. Sections follow the course rubric (FinalProjectGuidelines.pdf,
  p. 2-3). Blue `\TODO{...}` notes say what each part needs, which rubric item it answers
  and where its material and numbers are. Missing figures and tables show as labeled
  boxes (`\figorbox`, `\tableor`) until they are generated.
- `biblio/refs.bib`: the proposal's references plus the ones the method uses (OOAL,
  ADE-Affordance, SAM 2, YOLO26, ...). Entries marked `VERIFY` need checking.
- `figures/`: hand-made figures only (Glide photos, architecture diagram). Generated
  figures and tables go to the repo's `figures_afford/`, written by
  `demos/afford/main_results.py` (to be written), and `main.tex` reads them from there.

## Rubric map (40 pts)

| Item | Pts | Where |
|---|---:|---|
| Format: IEEE conf., >= 6 pages, >= 6 references | 2 | whole paper |
| Abstract: problem, contribution, results | 2 | abstract |
| R-a Motivation / R-b Background | 3 / 2 | Sec. I |
| R-c Cited papers described / R-d Work situated | 2 / 2 | Sec. II |
| R-e Method clear, self-contained, contributions / R-f Justified, learning | 4 / 3 | Sec. III |
| R-g Setup: data, collection, train/test, metrics | 6 | Sec. IV-A (Results) |
| R-h Analysis of results | 6 | Sec. IV-B to IV-F |
| R-i Conclusion / R-j Future work | 2 / 3 | Sec. V |
| Writing quality | 3 | whole paper |

Submission (by 12/17 11:59 PM, email): this PDF, a code ZIP, and a Drive link for large
data.

## Build

    cd paper_afford && latexmk -pdf main.tex     # review draft -> main.pdf
    ./paper_afford/build_final.sh                # final version -> main_final.pdf

`main.pdf` is the review version: line numbers, "For Review Only", author hidden
(`preamble/reviewDraft`). Use it while drafting. The submission is `main_final.pdf`:
`build_final.sh` defines `\finalversion`, which skips the review preamble, and uses its own
jobname so its aux files don't clash with the draft's.

Lint with `chktex -q -I0 main.tex` from `paper_afford/` (same `.chktexrc` as `paper/`).

On Overleaf: upload this folder, put the contents of `figures_afford/` into the project's
`figures/` folder, and change `\newcommand{\gen}{../figures_afford/}` to `figures/`.
