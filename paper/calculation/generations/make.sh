#!/usr/bin/env bash
# Rebuild the dated preview. The live manuscript is in the parent directory.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p build
root="$(cd ../../.. && pwd)"
dep="$root"
if [[ ! -d "$root/.tex/.TinyTeX" ]]; then dep="${V3_INPUT_ROOT:-$root/../research}"; fi
export PATH="$dep/.tex/.TinyTeX/bin/x86_64-linux:$PATH"
style="${ACL_DIR:-$dep/external/cl-code/acl-org--acl-style-files}"
export TEXINPUTS=".:$style:" BSTINPUTS="$PWD:$style:" BIBINPUTS="$PWD:$PWD/..:$PWD/../../v4:"
export TEXMFVAR="$PWD/build/tex-cache" TEXMFCONFIG="$PWD/build/tex-config" MPLCONFIGDIR="$PWD/build/mpl"
export SOURCE_DATE_EPOCH=1798562700 FORCE_SOURCE_DATE=1
case "${1:-verify}" in
    verify|pdf) ;;
    *) echo "Use verify or pdf"; exit 2 ;;
esac
compile_generations_paper() {
    pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build generations.tex >build/compile.log || {
        tail -n 22 build/compile.log
        return 1
    }
}
compile_generations_paper
(cd build && bibtex generations >bib.log) || { cat build/bib.log;exit 1; }
compile_generations_paper
compile_generations_paper
for extra_pass in 1 2; do
    if ! grep -Eq 'Label\(s\) may have changed|Rerun to get' build/compile.log; then break; fi
    compile_generations_paper
done
grep -E '^LaTeX Warning|^Overfull|^Underfull|^Output written' build/generations.log |tail -n 12 || true
grep -E 'Warning|error' build/bib.log |tail -n 8 || true
pdftotext -layout build/generations.pdf build/generations.txt
if [[ "${1:-verify}" = verify ]]; then
    if grep -E 'Warning|^Overfull|^Underfull|^! ' build/{generations.log,bib.log}; then exit 1; fi
    python3 - <<'PY'
from pathlib import Path
s=Path('build/generations.txt').read_text()
a=s.split('\f')
main='\n'.join(a[:8])
assert all(k in main for k in ("Conclusion","Limitations","Ethical considerations","Figure 1:","Table 1:"))
assert not any(k in s for k in ("??","Pending","TODO","FIXME","WARNING"))
assert 'References' in a[7]+a[8]
print("All references resolved. The main text fits in eight pages.")
PY
fi
cp build/generations.pdf generations.pdf
pdfinfo generations.pdf|grep -E 'Pages|File size|Page size'
