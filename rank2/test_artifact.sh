#!/bin/bash
set -euo pipefail
base="$PWD"
dest="$RANK_PRIVATE"
python3 -B -m rank2.artifact "$dest/evidence.zip"
python3 -B -m zipfile -e "$dest/evidence.zip" "$dest/review"
cd "$dest/review"
unset PYTHONPATH
sha256sum --quiet -c SHA256SUMS
python3 -B -m rank2.release_check
python3 -B -m unittest rank2.test_rubric5 rank2.test_table_audit rank2.test_shape
python3 -B rank2/rubric3.py
python3 -B rank2/rubric5.py
python3 -B rank2/table_audit.py verify rank2/examples/table.json rank2/examples/certificate.json > "$dest/try.md"
cmp "$dest/try.md" rank2/examples/report.md
PYTHONPATH="$base/../research/.parquet" python3 -B -m rank2.source_gsm "$base/.bench/rank2/inputs/quant"
