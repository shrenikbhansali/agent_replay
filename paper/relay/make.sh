#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../.. && pwd)"
dep="${V3_INPUT_ROOT:-$root/../research}"
export PATH="$dep/.tex/.TinyTeX/bin/x86_64-linux:$PATH"
ACL_DIR="${ACL_DIR:-$dep/external/cl-code/acl-org--acl-style-files}"
origin="$PWD/../calculation"
export TEXINPUTS=".:$origin:$ACL_DIR:"
export BIBINPUTS=".:$PWD:$origin:$PWD/../v4:" BSTINPUTS="$PWD:$ACL_DIR:"
export TEXMFVAR="$PWD/build/tex-cache" TEXMFCONFIG="$PWD/build/tex-config"
export MPLCONFIGDIR="$PWD/build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1798329600 FORCE_SOURCE_DATE=1
mkdir -p figures tables build
case "${1:-check}" in
check|all) python3 estimates.py >build/verify.log ;;
pdf|review) ;;
*) exit 1 ;;
esac
dest=build
if [[ ${1:-check} == review ]]; then
    mkdir -p build/review
    sed 's/\\usepackage\[preprint\]{acl}/\\usepackage[review]{acl}/' relay.tex >build/review/relay.tex
    dest=build/review
fi
compile_relay_paper() {
    local input=relay.tex
    if [[ "$dest" = build/review ]]; then input=build/review/relay.tex; fi
    pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory="$dest" "$input" >"$dest/compile.log" || { tail -18 "$dest/compile.log";exit 1; }
}
compile_relay_paper
(cd "$dest"; bibtex relay >bib.log) || { tail -18 "$dest/bib.log";exit 1; }
compile_relay_paper
compile_relay_paper
for round in 1 2 3;do
    if ! grep -Eq 'may have changed|Rerun to get|Line number reference failed' "$dest/compile.log"; then break; fi
    compile_relay_paper
done
pdftotext -layout "$dest/relay.pdf" "$dest/relay.txt"
pdfinfo "$dest/relay.pdf"|grep -E 'Pages:|Page size|File size'
if grep -E 'Warning|^Overfull|^Underfull|^! ' "$dest"/{relay.log,bib.log}; then exit 1; fi
python3 - "$dest" <<'PY'
import sys
from pathlib import Path
text=(Path(sys.argv[1])/"relay.txt").read_text()
pages=text.split('\f')
assert '??' not in text and 'undefined' not in text
for term in ['Conclusion','Limitations','Ethical considerations','Figure 1:','Table 1:']:
    assert term in "".join(pages[:8]),term
print('Verified length and references')
PY
if [[ "$dest" = build ]]; then cp build/relay.pdf relay.pdf;fi
