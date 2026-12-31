#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
root="$(cd ../.. && pwd)"
dep="${V3_INPUT_ROOT:-$root/../research}"
if [[ -d "$root/.tex/.TinyTeX" ]]; then dep="$root"; fi
export PATH="$dep/.tex/.TinyTeX/bin/x86_64-linux:$PATH"
styles="${ACL_DIR:-$dep/external/cl-code/acl-org--acl-style-files}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1798714800 FORCE_SOURCE_DATE=1
dest="$here/build"
mkdir -p "$dest"
export TEXINPUTS=".:$styles:" BIBINPUTS=".:$here:$root/rank2:" BSTINPUTS="$here:$styles:"
export TEXMFVAR="$dest/tex-cache" TEXMFCONFIG="$dest/tex-config" MPLCONFIGDIR="$dest/mpl"
python3 display.py
if [[ "${1:-}" == "tables" ]]; then exit 0; fi
compile() {
  pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode \
      -output-directory="$dest" main.tex >"$dest/compile.log" || {
      tail -25 "$dest/compile.log"; exit 1; }
}
compile
(cd "$dest"; bibtex main >bib.log) || { tail -18 "$dest/bib.log"; exit 1; }
compile
compile
for round in 1 2 3; do
    if ! grep -Eq 'may have changed|Rerun to get|Line number reference failed' "$dest/compile.log"; then break; fi
    compile
done
pdftotext -layout "$dest/main.pdf" "$dest/main.txt"
pdftotext -raw "$dest/main.pdf" "$dest/raw.txt"
pdfinfo "$dest/main.pdf" | grep -E 'Pages:|Page size|File size'
if grep -E 'Warning|^Overfull|^! ' "$dest"/{main.log,bib.log}; then exit 1; fi
python3 -B audit.py
cp "$dest/main.pdf" "$here/paper.pdf"
