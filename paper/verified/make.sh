#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build figures tables
export PATH="$PWD/../../.tex/.TinyTeX/bin/x86_64-linux:$PATH"
export TEXINPUTS=".:$PWD/../../external/cl-code/acl-org--acl-style-files:"
export TEXMFVAR="$PWD/../../.tex/cache" TEXMFCONFIG="$PWD/../../.tex/conf"
export BIBINPUTS="$PWD:" BSTINPUTS="$PWD/../../external/cl-code/acl-org--acl-style-files:"
export MPLCONFIGDIR="$PWD/build/mpl" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1797984000
if [[ "$#" == 0 ]]; then
    python3 -B artifacts.py
elif [[ "$1" == "--check" ]]; then
    python3 -B artifacts.py --check
elif [[ "$1" != "--tex" ]]; then
    echo 'Valid options are --tex and --check.'
    exit 2
fi
typeset_verified_calls() {
    pdflatex -no-shell-escape -halt-on-error -file-line-error -interaction=nonstopmode -output-directory=build verified.tex > build/compile.log || { tail -35 build/compile.log; return 1; }
}
typeset_verified_calls
(cd build && bibtex verified >bib.log) || { cat build/bib.log; exit 1; }
typeset_verified_calls
typeset_verified_calls
typeset_verified_calls
grep -E 'Warning|^Overfull|^Underfull|^Output written' build/compile.log |tail -40 || true
tail -8 build/bib.log
cp build/verified.pdf verified.pdf
pdftotext -layout verified.pdf build/verified.txt
pdfinfo verified.pdf |grep -E 'Pages|File size|Page size'
