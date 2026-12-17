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
else
  echo "=== Step 2: Skipped LaTeX compilation (latexmk/xelatex not in PATH; see GitHub Actions artifact) ==="
fi

echo "=== Done ==="
