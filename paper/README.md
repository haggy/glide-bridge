# ME 570 paper (LaTeX)

The final paper, "Where Can I Sit? Safe Path Planning to Affordance-Defined Goals for a
Human-Propelled Guide Robot", uses the course template (`20xx-confName-shortDescription.zip`,
class `ieeeconf`). Only the parts it needs are copied here: `ieeeconf.cls`, `preamble/`,
`biblio/ieee.bst` and the template's string files. The template's own `.tex` file is a
writing guide; read its compiled PDF (`20xx-confAbbr-shortDescription.pdf` in the zip).

- `main.tex`: the paper. Section headings follow the template's recommended outline plus the
  course requirements: abstract, introduction, related work (from the proposal),
  preliminaries, method, experiments, conclusions, references. Blue `\TODO{...}` notes say
  what each part needs and where its numbers come from (`figures/results.json`).
- `biblio/refs.bib`: the proposal's references, plus Ames et al. 2017 (CBF-QP).
- `figures/`: hand-made figures only, such as the Glide photos. Generated figures and tables
  stay in the repo's `figures/` folder, written by `demos/cbf/main_results.py`, and
  `main.tex` reads them from `../figures/`. Don't copy them in here by hand.

## Build

Locally, with a TeX distribution installed:

    uv run python demos/cbf/main_results.py      # from the repo root: figures + tables
    cd paper && latexmk -pdf main.tex

Lint with `chktex -q -I0 main.tex`, run from `paper/` so it picks up `.chktexrc`. `-I0`
keeps chktex out of `\input` files: without it, it also lints the template's preamble
(dozens of warnings that aren't ours) and complains it can't open the `\gen` tables. `.chktexrc`
only stops chktex from flagging algorithm keywords such as `\State` and the class switches
(warning 1); every other warning is fixed in the source. Keep it at 0 warnings.

On Overleaf: upload this folder, then upload the contents of the repo's `figures/` into
the project's `figures/` folder and change `\newcommand{\gen}{../figures/}` to
`figures/` in `main.tex`.

## Versions

`main.pdf` (what `latexmk -pdf main.tex` and the editor build) is the review version: line
numbers, "For Review Only", author hidden (`preamble/reviewDraft`). The final,
non-anonymous PDF is `main_final.pdf`, built by `./build_final.sh`: it defines
`\finalversion`, which skips the review preamble, and uses its own jobname so its aux files
don't clash with the draft's. The course wants 6–8 pages, two columns.
