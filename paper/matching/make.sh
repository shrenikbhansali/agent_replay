#!/usr/bin/env bash
# Build from small aggregate records. The main manuscript is anonymous.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build figures tables
root="$PWD/../.."
if [[ -d "$root/.tex/.TinyTeX" ]]; then
    dep="$root"
else
    dep="${V3_INPUT_ROOT:-$root/../research}"
fi
export PATH="$dep/.tex/.TinyTeX/bin/x86_64-linux:$PATH"
ACL_DIR="${ACL_DIR:-$dep/external/cl-code/acl-org--acl-style-files}"
export TEXINPUTS=".:$ACL_DIR:"
export BIBINPUTS="$PWD:$PWD/../v4:" BSTINPUTS="$PWD:$ACL_DIR:"
export TEXMFVAR="$PWD/build/tex-cache" TEXMFCONFIG="$PWD/build/tex-config"
export MPLCONFIGDIR="$PWD/build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1798329600 FORCE_SOURCE_DATE=1
case "${1:-all}" in
    all) python3 exhibits.py ;;
    verify) python3 audit.py; python3 exhibits.py --check; exit 0 ;;
    check) python3 audit.py; python3 exhibits.py --check ;;
    review)
        # Work in a separate tree so a review build cannot replace the tracked PDF.
        python3 audit.py
        python3 exhibits.py --check
        destination="$PWD/build/review"
        mkdir -p "$destination"
        cp -f ./*.tex ./*.bib "$destination/"
        for resource in tables figures; do ln -sfn "$PWD/$resource" "$destination/$resource"; done
        sed -i 's/\\usepackage\[preprint\]{acl}/\\usepackage[review]{acl}/' "$destination/matching.tex"
        grep -Fq '\usepackage[review]{acl}' "$destination/matching.tex"
        export ACL_DIR="$(cd "$ACL_DIR" && pwd)"
        export V3_INPUT_ROOT="$(cd "$dep" && pwd)"
        # Resolve shared bibliography files relative to the paper's real location.
        export V4_REVIEW_BIB="$PWD/../v4"
        bash make.sh _review_pdf "$destination"
        exit 0
        ;;
    _review_pdf)
        [[ "$2" == "$PWD/build/review" ]]
        cd "$2"
        mkdir -p build
        export BIBINPUTS="$PWD:$V4_REVIEW_BIB:"
        export BSTINPUTS="$PWD:$ACL_DIR:"
        ;;
    pdf) ;;
    *) echo "Usage: bash make.sh [all|verify|check|review|pdf]" >&2; exit 2 ;;
esac
compile_matching_paper() {
    pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build matching.tex > build/compile.log || {
        tail -n 24 build/compile.log
        return 1
    }
}
compile_matching_paper
(cd build && bibtex matching >bib.log) || { cat build/bib.log; exit 1; }
compile_matching_paper
compile_matching_paper
# A fresh bibliography can move floats after the first two post-BibTeX passes.
# Wait for label stability, keeping the final warning check strict.
for extra_pass in 1 2 3; do
    if ! grep -Eq 'Label\(s\) may have changed|Rerun to get|Line number reference failed' build/compile.log; then break; fi
    compile_matching_paper
done
grep -E 'Warning|^Overfull|^Underfull|^Output written' build/compile.log |tail -n 12 || true
grep -E 'Warning|error' build/bib.log |tail -n 8 || true
cp build/matching.pdf matching.pdf
pdftotext -layout matching.pdf build/matching.txt
pdfinfo matching.pdf |grep -E 'Pages|File size|Page size'
if [[ "${1:-all}" == "check" || "${1:-all}" == "_review_pdf" ]]; then
    if grep -E 'Warning|^Overfull|^Underfull|^! ' build/{matching.log,bib.log}; then exit 1; fi
    python3 - <<'PY'
from pathlib import Path
pages=Path('build/matching.txt').read_text().split('\f')
main='\n'.join(pages[:8])
assert all(k in main for k in ("Conclusion","Limitations","Ethical considerations","Figure 1:","Table 1:"))
assert '??' not in '\n'.join(pages)
print("Verified references and manuscript length")
PY
fi
