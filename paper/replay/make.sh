#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build figures tables
export PATH="$PWD/../../.tex/.TinyTeX/bin/x86_64-linux:$PATH"
export TEXINPUTS=".:$PWD/../../external/cl-code/acl-org--acl-style-files:"
export TEXMFVAR="$PWD/../../.tex/cache" TEXMFCONFIG="$PWD/../../.tex/conf"
export BIBINPUTS="$PWD:" BSTINPUTS="$PWD/../../external/cl-code/acl-org--acl-style-files:"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "$#" == 0 ]]; then python3 plot.py; fi
typeset_replay_paper() {
 pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build replay.tex > build/compile.log || { tail -35 build/compile.log; return 1; }
}
typeset_replay_paper
(cd build && bibtex replay >bib.log) || { cat build/bib.log; exit 1; }
typeset_replay_paper
typeset_replay_paper
grep -E 'Warning|^Overfull|^Underfull|^Output written' build/compile.log |tail -35 || true
cat build/bib.log|tail -10
cp build/replay.pdf replay.pdf
pdftotext -layout replay.pdf build/replay.txt
pdfinfo replay.pdf |grep -E 'Pages|File size|Page size'
