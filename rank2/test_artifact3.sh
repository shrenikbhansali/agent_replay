#!/usr/bin/env bash
# Checkout-only builder and test launcher. Use a fresh private output folder.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${RANK_PRIVATE:?set RANK_PRIVATE to an existing private output directory}"
dest="$(cd "$RANK_PRIVATE" && pwd -P)"
zip="$dest/evidence-v3.zip"
python3 -B -m rank2.artifact3 "$zip"
mkdir "$dest/review-v3"
python3 -B -m zipfile -e "$zip" "$dest/review-v3"
V3_WORK="$dest/rebuilt-v3" bash "$dest/review-v3/check.sh" "$@"
exit 0

# BEGIN OFFLINE AUDIT
set -euo pipefail
umask 077
mode="${1:---full}"
if [[ $# -gt 1 || ! "$mode" =~ ^--(quick|full|latex)$ ]]; then
    echo "usage: bash check.sh [--quick|--full|--latex]" >&2
    exit 2
fi
unset PYTHONOPTIMIZE PYTHONPATH RANK_PRIVATE
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg PYTHONUTF8=1
base="$(cd "$(dirname "$0")" && pwd -P)"
if [[ "$mode" == --latex ]]; then
    : "${ACL_DIR:?provide a local ACL style directory}"
    ACL_DIR="$(cd "$ACL_DIR" && pwd -P)"
    export ACL_DIR
    test -s "$ACL_DIR/acl.sty"
    test -s "$ACL_DIR/acl_natbib.bst"
fi
if [[ -z "${V3_WORK:-}" ]]; then
    python3 -I -B - "$base/check.sh" "$mode" <<'PY'
import os
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory(prefix="paper-audit.") as tmp:
    env = dict(os.environ, V3_WORK=str(Path(tmp).resolve()/"run"))
    sys.exit(subprocess.call(["bash", *sys.argv[1:]], env=env))
PY
    exit 0
fi
mkdir -- "$V3_WORK"
work="$(cd "$V3_WORK" && pwd -P)"
cd "$base"

# Copy verified files only. Keep the supplied PDF and the extracted archive intact.
python3 -I -B - "$work" <<'PY'
import hashlib
import json
from pathlib import Path
import re
import sys

assert __debug__ and sys.version_info >= (3, 10)
root = Path.cwd()
out = Path(sys.argv[1])
seen = {}
for row in Path("SHA256SUMS").read_text().splitlines():
    sha, name = row.split("  ")
    rel = Path(name)
    assert re.fullmatch("[0-9a-f]{64}", sha)
    assert not rel.is_absolute() and name not in seen and ".." not in rel.parts
    assert (root/rel).resolve() == root/rel
    data = rel.read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha, name
    target = out/rel
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        f.write(data)
    seen[name] = sha
manifest = json.loads((out/"PROVENANCE.json").read_bytes())
for name, src in manifest["source_sha256"].items():
    if name in manifest["report_edits"]:
        change = manifest["report_edits"][name]
        assert change["released_sha256"] == seen[name]
        report = (out/name).read_bytes()
        for link in change["digest_links"]:
            assert ('"' + seen[link] + '"').encode() in report, (name, link)
    elif name != manifest["adapted_driver"]:
        assert seen[name] == src, name
print("PASS", len(seen), "file hashes and", len(manifest["report_edits"]), "aggregate inputs")
PY
cd "$work"
export MPLCONFIGDIR="$work/mpl-cache"
paper=paper/ranking-systems
python3 -B -m rank2.expansion_check
python3 -B -m rank2.sharp_game
python3 -B -m rank2.game_audit
python3 -B -m rank2.size_game
python3 -B "$paper/display.py"
python3 -B - <<'PY'
import hashlib
import json
from pathlib import Path
refs = json.loads(Path("PROVENANCE.json").read_bytes())["reference_sha256"]
for name, digest in refs.items():
    if name.endswith(".tex"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
print("PASS five generated table hashes")
PY
if [[ "$mode" == --quick ]]; then
    echo "PASS arithmetic, exact witnesses and tables"
    exit 0
fi

cp "$paper/paper.pdf" "$paper/build/main.pdf"
pdftotext -layout "$paper/build/main.pdf" "$paper/build/main.txt"
pdftotext -raw "$paper/build/main.pdf" "$paper/build/raw.txt"
python3 -B "$paper/audit.py"

mkdir rank2/figures
python3 -B -m rank2.fig_expansion
python3 -B -m rank2.fig_design rank2/figures
python3 -B -m rank2.fig_information
python3 -B - <<'PY'
import hashlib
import json
from pathlib import Path
import matplotlib
import numpy
print("Matplotlib", matplotlib.__version__, "NumPy", numpy.__version__)
refs = json.loads(Path("PROVENANCE.json").read_bytes())["reference_sha256"]
for name, digest in refs.items():
    if name.endswith(".pdf"):
        p = Path(name)
        data = p.read_bytes()
        assert data.startswith(b"%PDF-") and p.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
        match = hashlib.sha256(data).hexdigest() == digest
        print(name, "byte match" if match else "renderer bytes differ, inspect if needed")
PY

if [[ "$mode" == --latex ]]; then
    mv "$paper/paper.pdf" "$paper/reference.pdf"
    mkdir reference-check
    mv "$paper/build/main.pdf" "$paper/build/main.txt" "$paper/build/raw.txt" reference-check/
    bash "$paper/make.sh"
    if cmp -s "$paper/reference.pdf" "$paper/paper.pdf"; then
        echo "PDF byte match"
    else
        echo "Rebuilt PDF passed manuscript checks. Renderer bytes differ."
    fi
fi
echo "PASS v3 $mode"
