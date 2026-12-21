#!/usr/bin/env bash
set -euo pipefail

# One-click Zero-GPU reproduction script:
# 1. Verify environment & run unit tests
# 2. Recompute all baseline, cross-lingual, and mechanistic summary tables from frozen outputs
# 3. Compile report/main.tex -> report.pdf if latexmk + xelatex are available

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Step 1: Running unit tests & Zero-GPU analysis reproduction ==="
python3 main.py --mode all

if command -v latexmk >/dev/null 2>&1 && command -v xelatex >/dev/null 2>&1; then
  echo "=== Step 2: Compiling report/main.tex ==="
  latexmk -xelatex -interaction=nonstopmode -cd report/main.tex
  cp report/main.pdf report.pdf
  echo "Compiled report.pdf successfully."
elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1 && ! rg -q '[\p{Han}]' report/main.tex report/sections/*.tex; then
  # English-only source can use the supported local pdfLaTeX fallback.
  (
    cd report
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
    bibtex main
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
  )
  cp report/main.pdf report.pdf
  echo "Compiled English report.pdf with pdfLaTeX."
else
  echo "=== Step 2: Analysis passed; PDF was NOT rebuilt (LaTeX unavailable or XeLaTeX required). Use the latest GitHub Actions artifact. ==="
fi

echo "=== Done ==="
