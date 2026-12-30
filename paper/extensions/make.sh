#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
root="$(cd ../.. && pwd)"
dep="${V3_INPUT_ROOT:-$root/../research}"
if [[ -d "$root/.tex/.TinyTeX" ]]; then dep="$root"; fi
export PATH="$dep/.tex/.TinyTeX/bin/x86_64-linux:$PATH"
ACL_DIR="${ACL_DIR:-$dep/external/cl-code/acl-org--acl-style-files}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1798588800 FORCE_SOURCE_DATE=1
mode="${1:-all}"
case "$mode" in
training|ranking) editions=("$1") ;;
all) editions=(training ranking) ;;
review)
    case "${2:-all}" in
        training|ranking) editions=("$2") ;;
        all) editions=(training ranking) ;;
        *) exit 1 ;;
    esac
    ;;
verify) editions=() ;;
*) exit 1 ;;
esac
python3 practice.py
python3 crossfit.py
python3 tables.py
for edition in "${editions[@]}"; do
    cd "$here/$edition"
    origin="$root/paper/branch"
    if [[ "$edition" == ranking ]]; then origin="$root/paper/every-ranking"; fi
    dest="$here/build/$edition"
    if [[ "$mode" == review ]]; then dest="$dest/review"; fi
    mkdir -p "$dest"
    manuscript="$edition.tex"
    if [[ "$mode" == review ]]; then
        sed 's/\\usepackage\[preprint\]{acl}/\\usepackage[review]{acl}/' "$manuscript" >"$dest/$manuscript"
        manuscript="$dest/$manuscript"
    fi
    export TEXINPUTS=".:$origin:$root/paper/calculation:$ACL_DIR:"
    export BIBINPUTS=".:$PWD:$origin:$root/paper/v4:" BSTINPUTS="$PWD:$ACL_DIR:"
    export TEXMFVAR="$dest/tex-cache" TEXMFCONFIG="$dest/tex-config"
    compile_extension() {
        pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode \
            -output-directory="$dest" "$manuscript" >"$dest/compile.log" || {
            tail -18 "$dest/compile.log"; exit 1; }
    }
    compile_extension
    (cd "$dest"; bibtex "$edition" >bib.log) || { tail -18 "$dest/bib.log"; exit 1; }
    compile_extension
    compile_extension
    for round in 1 2 3; do
        if ! grep -Eq 'may have changed|Rerun to get|Line number reference failed' "$dest/compile.log"; then break; fi
        compile_extension
    done
    pdftotext -layout "$dest/$edition.pdf" "$dest/$edition.txt"
    pdfinfo "$dest/$edition.pdf" | grep -E 'Pages:|Page size|File size'
    if grep -E 'Warning|^Overfull|^Underfull|^! ' "$dest"/{"$edition".log,bib.log}; then exit 1; fi
    python3 - "$dest/$edition.txt" <<'PY'
from pathlib import Path
import sys
pages = Path(sys.argv[1]).read_text().split("\f")
for marker in ("Conclusion", "Limitations", "References"):
    assert any(marker in page for page in pages[:8]), marker
assert not any("??" in page for page in pages)
PY
    if [[ "$mode" != review ]]; then cp "$dest/$edition.pdf" "$here/$edition.pdf"; fi
done
