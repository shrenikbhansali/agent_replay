#!/usr/bin/env bash
# See README.md for dependencies and build modes.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build figures tables
export PATH="$PWD/../../.tex/.TinyTeX/bin/x86_64-linux:$PATH"
ACL_DIR="${ACL_DIR:-$PWD/../../external/cl-code/acl-org--acl-style-files}"
export TEXINPUTS=".:$ACL_DIR:"
export BIBINPUTS="$PWD:" BSTINPUTS="$PWD:$ACL_DIR:"
export TEXMFVAR="$PWD/build/tex-cache" TEXMFCONFIG="$PWD/build/tex-config"
export MPLCONFIGDIR="$PWD/build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1798329600 FORCE_SOURCE_DATE=1
case "${1:-all}" in
    all) python3 exhibits.py ;;
    verify) python3 exhibits.py --check; exit 0 ;;
    check) python3 exhibits.py --check ;;
    audit) python3 audit.py --check; python3 exhibits.py --check ;;
    pdf) true ;;
    *) echo "Usage: bash make.sh [all|verify|check|audit|pdf]" >&2; exit 2 ;;
esac
compile_upgrade_paper() {
    pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build upgrade.tex > build/compile.log || {
        tail -n 25 build/compile.log
        return 1
    }
}
compile_upgrade_paper
(cd build && bibtex upgrade >bib.log) || { cat build/bib.log; exit 1; }
compile_upgrade_paper
compile_upgrade_paper
grep -E 'Warning|^Overfull|^Underfull|^Output written' build/compile.log |tail -n 20 || true
grep -E 'Warning|error' build/bib.log |tail -n 10 || true
cp build/upgrade.pdf upgrade.pdf
pdftotext -layout upgrade.pdf build/upgrade.txt
pdfinfo upgrade.pdf |grep -E 'Pages|File size|Page size'
if [[ "${1:-all}" == "check" || "${1:-all}" == "audit" ]]; then
    if grep -E 'Warning|^Overfull|^Underfull|^! ' build/{upgrade.log,bib.log}; then
        exit 1
    fi
    python3 - <<'PY'
from pathlib import Path
pages = Path('build/upgrade.txt').read_text().split('\f')
body = '\n'.join(pages[:8])
assert all(s in body for s in ("Conclusion", "Limitations", "Ethical considerations", "Figure 3:", "Table 4:"))
assert "private tests." in pages[7] and "Experimental protocols" in pages[10]
assert "??" not in '\n'.join(pages)
print("Clean typesetting, complete main text through p. 8, appendices from p. 11")
PY
fi
