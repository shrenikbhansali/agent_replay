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
export BIBINPUTS="$PWD:" BSTINPUTS="$PWD:$ACL_DIR:"
export TEXMFVAR="$PWD/build/tex-cache" TEXMFCONFIG="$PWD/build/tex-config"
export MPLCONFIGDIR="$PWD/build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1798329600 FORCE_SOURCE_DATE=1
case "${1:-all}" in
    all) python3 exhibits.py ;;
    verify) python3 audit.py; python3 exhibits.py --check; exit 0 ;;
    check) python3 audit.py; python3 exhibits.py --check ;;
    pdf) ;;
    *) echo "Usage: bash make.sh [all|verify|check|pdf]" >&2; exit 2 ;;
esac
compile_allocation_paper() {
    pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build allocation.tex > build/compile.log || {
        tail -n 24 build/compile.log
        return 1
    }
}
compile_allocation_paper
(cd build && bibtex allocation >bib.log) || { cat build/bib.log; exit 1; }
compile_allocation_paper
compile_allocation_paper
grep -E 'Warning|^Overfull|^Underfull|^Output written' build/compile.log |tail -n 12 || true
grep -E 'Warning|error' build/bib.log |tail -n 8 || true
cp build/allocation.pdf allocation.pdf
pdftotext -layout allocation.pdf build/allocation.txt
pdfinfo allocation.pdf |grep -E 'Pages|File size|Page size'
if [[ "${1:-all}" == "check" ]]; then
    if grep -E 'Warning|^Overfull|^Underfull|^! ' build/{allocation.log,bib.log}; then exit 1; fi
    python3 - <<'PY'
from pathlib import Path
pages=Path('build/allocation.txt').read_text().split('\f')
main='\n'.join(pages[:8])
assert all(k in main for k in ("Conclusion","Limitations","Ethical considerations","Figure 1:","Table 1:"))
assert '??' not in '\n'.join(pages)
print("Verified references and manuscript length")
PY
fi
