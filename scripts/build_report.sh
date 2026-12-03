#!/usr/bin/env bash
# Compile the report. Needs a LaTeX installation (pdflatex + bibtex), or
# Tectonic, which fetches what it needs on first run.
set -euo pipefail
cd "$(dirname "$0")/../report"

# A local Tectonic (fetched by the user) takes priority if present: this
# machine has no system TeX.
LOCAL_TECTONIC="${GB1RL_GROUP_DIR:-/scratch/project/prj-02-mol-cell-reasoning-fm/yifanz-csce642}/bin/tectonic"
export TECTONIC_CACHE_DIR="${TECTONIC_CACHE_DIR:-${GB1RL_GROUP_DIR:-/scratch/project/prj-02-mol-cell-reasoning-fm/yifanz-csce642}/cache/tectonic}"

if [ -x "$LOCAL_TECTONIC" ]; then
  "$LOCAL_TECTONIC" report.tex
elif command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode report.tex
elif command -v pdflatex >/dev/null 2>&1; then
  pdflatex -interaction=nonstopmode report.tex
  bibtex report || true
  pdflatex -interaction=nonstopmode report.tex
  pdflatex -interaction=nonstopmode report.tex
elif command -v tectonic >/dev/null 2>&1; then
  tectonic report.tex
else
  echo "No LaTeX engine found. Install texlive, or get Tectonic:"
  echo "  https://tectonic-typesetting.github.io/"
  exit 1
fi
echo "wrote report/report.pdf"
