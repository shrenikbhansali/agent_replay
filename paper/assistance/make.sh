#!/usr/bin/env bash
# Run in the research Python environment with NumPy, Matplotlib and a TeX Live installation.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build figures tables
export PATH="$PWD/../../.tex/.TinyTeX/bin/x86_64-linux:$PATH"
export TEXINPUTS=".:$PWD/../../external/cl-code/acl-org--acl-style-files:"
export BIBINPUTS="$PWD:" BSTINPUTS="$PWD/../../external/cl-code/acl-org--acl-style-files:"
export TEXMFVAR="$PWD/build/tex-cache" TEXMFCONFIG="$PWD/build/tex-config"
export MPLCONFIGDIR="$PWD/build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1798070400 FORCE_SOURCE_DATE=1
if [[ "$#" == 0 ]]; then python3 exhibits.py; else python3 exhibits.py --verify; fi
compile_assistance_paper() {
    pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build assistance.tex > build/compile.log || {
        tail -n 25 build/compile.log
        return 1
    }
}
compile_assistance_paper
(cd build && bibtex assistance >bib.log) || { cat build/bib.log; exit 1; }
compile_assistance_paper
compile_assistance_paper
grep -E 'Warning|^Overfull|^Underfull|^Output written' build/compile.log |tail -n 20 || true
grep -E 'Warning|error' build/bib.log |tail -n 10 || true
cp build/assistance.pdf assistance.pdf
pdftotext -layout assistance.pdf build/assistance.txt
pdfinfo assistance.pdf |grep -E 'Pages|File size|Page size'
