#!/usr/bin/env bash
# Build the non-anonymous final PDF (no line numbers, author shown) as main_final.pdf,
# next to the review draft main.pdf. Separate jobname, so its aux files don't clash
# with the draft's. Run from anywhere: ./paper_afford/build_final.sh
set -euo pipefail
cd "$(dirname "$0")"
latexmk -pdf -interaction=nonstopmode -jobname=main_final \
  -pdflatex='pdflatex %O "\def\finalversion{}\input{%S}"' main.tex
