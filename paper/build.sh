#!/usr/bin/env bash
# Offline, local TeX Live. Refresh the bibliography if the auxiliary file asks for one.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -x ../.tex/.TinyTeX/bin/x86_64-linux/pdflatex ]]; then
   export PATH="$PWD/../.tex/.TinyTeX/bin/x86_64-linux:$PATH"
   export TEXINPUTS=".:$PWD/../.tex:"
   export TEXMFVAR="$PWD/../.tex/cache"
   export TEXMFCONFIG="$PWD/../.tex/conf"
fi
export SOURCE_DATE_EPOCH=1797292800 FORCE_SOURCE_DATE=1 TZ=UTC
target=${1:-main}
if [[ "$target" == continual || "$target" == visitors ]]; then export SOURCE_DATE_EPOCH=1797379200; fi
if [[ "$target" == skills* || "$target" == agents* || "$target" == handoff* || "$target" == revisions* ]]; then export SOURCE_DATE_EPOCH=1797465600; fi
case "$target" in
   main|rare|linear|continual|visitors|skills|skills_review|agents|agents_review|handoff|handoff_review|revisions|revisions_review) ;;
   *) echo "Build main, rare, linear, continual, visitors, skills, skills_review, agents, agents_review, handoff, handoff_review, revisions or revisions_review" >&2; exit 2 ;;
esac
mkdir -p build
compile_paper(){
  pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build "$target.tex" >"build/$target.compile.log" || { tail -28 "build/$target.compile.log"; exit 1; }
}
compile_paper
if [[ -e references.bib || -e skill_refs.bib ]] && grep -q '\\bibdata' "build/$target.aux"; then
  export BIBINPUTS="$PWD:" BSTINPUTS="$PWD:"
  (cd build && bibtex "$target" >"$target.bib.log") || { tail -35 "build/$target.bib.log"; exit 2; }
  compile_paper
fi
compile_paper
if grep -q 'Rerun to get' "build/$target.log"; then compile_paper; fi
grep -E 'Overfull|undefined|multiply defined|Output written|Warning:.*not|AUTHORERR' "build/$target.log" |head -65 || true
cp "build/$target.pdf" "$target.pdf"
pdftotext -layout "$target.pdf" "build/$target.txt"
pdfinfo "$target.pdf"|grep -E '^Pages:|^File size:|^Page size:'
