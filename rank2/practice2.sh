#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
path="$RANK_PRIVATE"
input="rank2/practice2.json"
cert="$path/certificate.json"
python3 -B rank2/table_audit.py audit "$input" "$cert" --markdown "$path/report.md"
python3 -B rank2/table_audit.py verify "$input" "$cert" --markdown "$path/replay.md"
cmp "$path/report.md" "$path/replay.md"
gzip -n "$cert"
wc -c "$path/certificate.json.gz"
sha256sum "$path/report.md" "$path/certificate.json.gz" "$input"
