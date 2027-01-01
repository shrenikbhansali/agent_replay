#!/usr/bin/env bash
# Verify the included results offline. Optional argument is the local PPE directory.
set -euo pipefail
if [[ $# -gt 1 ]]; then echo "usage: bash rank2/verify_disclosure.sh [PPE_DIRECTORY]" >&2; exit 2; fi
if [[ $# -eq 1 ]]; then store=$(realpath "$1"); fi
cd "$(dirname "$0")/.."
if [[ -f SHA256SUMS ]]; then sha256sum -c --quiet SHA256SUMS; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest rank2.test_verify_joint rank2.test_rubric5 rank2.test_table_audit rank2.test_shape
python3 -B -m rank2.check_printed
python3 -B paper/ranking-disclosure-fixed/patterns.py
python3 -B paper/ranking-disclosure-fixed/spacing.py
python3 -B paper/ranking-disclosure-fixed/sharp.py
for check in test_joint_audit coverage decisions losses histogram_check census sensitivity pointcheck; do
    python3 -B "paper/ranking-disclosure-fixed/$check.py"
done
python3 -B -m rank2.check_gaps
python3 -B rank2/rubric3.py
python3 -B rank2/rubric5.py
python3 -B -m rank2.release_check
echo 'PASS. Included checks complete. Prompt bands are archived estimates.'
if [[ $# -eq 1 ]]; then
    python3 -B rank2/verify_gpqa.py "$store"
    python3 -B rank2/verify_joint.py "$store" --within-generator
    python3 -B rank2/verify_sixteen.py "$store"
    python3 -B rank2/verify_three.py "$store"
    python3 -B paper/ranking-disclosure-fixed/fixed.py "$store"
    echo 'PASS. Four GPQA checks and fixed IFEval on the supplied pinned archives.'
else
    echo 'GPQA source data were not supplied. See README.md for the pinned files.'
fi
