#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
root=$(cd ../.. && pwd)
dep="${V3_INPUT_ROOT:-$root/../research}"
if [[ -d "$root/.tex/.TinyTeX" ]]; then dep="$root"; fi
if [[ -x "$dep/.tex/.TinyTeX/bin/x86_64-linux/pdflatex" ]]; then
    export PATH="$dep/.tex/.TinyTeX/bin/x86_64-linux:$PATH"
fi
acl="${ACL_DIR:-$dep/external/cl-code/acl-org--acl-style-files}"
export TEXINPUTS=".:$acl:" BSTINPUTS=".:$acl:" BIBINPUTS=".:$here:"
export SOURCE_DATE_EPOCH=1798758000 FORCE_SOURCE_DATE=1
export TEXMFVAR="$here/build/cache" TEXMFCONFIG="$here/build/config"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$here/build/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p build
if [[ "${DATA:-yes}" = yes ]]; then python3 supplement/exhibits.py; fi
case "${1:-both}" in
both) modes=(correct review);;
quick) modes=(correct);;
review) modes=(review);;
*) echo 'Choose quick, review or both'; exit 1;;
esac
for mode in "${modes[@]}"; do
  out="$here/build/$mode"
  mkdir -p "$out"
  if [[ "$mode" = review ]]; then
      sed 's/\\usepackage\[preprint\]{acl}/\\usepackage[review]{acl}/' correct.tex > "$out/review.tex"
  else
      cp correct.tex "$out/correct.tex"
  fi
  compile() {
      pdflatex -no-shell-escape -halt-on-error -file-line-error -interaction=nonstopmode \
        -output-directory="$out" "$out/$mode.tex" > "$out/build.log" || { tail -25 "$out/build.log"; exit 1; }
  }
  compile
  (cd "$out" && bibtex "$mode" > bib.log) || { tail -25 "$out/bib.log"; exit 1; }
  compile
  compile
  for i in 1 2 3; do
    if ! grep -Eq 'Rerun to get|may have changed|Line number reference failed' "$out/build.log"; then break; fi
    compile
  done
  pdftotext -layout "$out/$mode.pdf" "$out/text"
  python3 - "$out/text" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]).read_text().split('\f')[:-1]
print(len(p), 'pages.', [(h,next((i+1 for i,v in enumerate(p) if h in v),0)) for h in ['Discussion and conclusion','Limitations','References','Supplementary']])
PY
  grep -E 'Warning|^Overfull|^Underfull|^! ' "$out/$mode.log" "$out/bib.log" |head -28 || true
  cp "$out/$mode.pdf" "$here/$mode.pdf"
done
