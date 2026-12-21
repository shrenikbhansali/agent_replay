#!/usr/bin/env bash
set -euo pipefail
rule="$1"; prep="$2";shift 2
ids="logs/insert_proof_$rule"_ids.txt
test ! -f "$ids"
a=1
for b in "$@"; do
    sbatch --parsable --job-name=ed-int-"$rule"-"$a" --time=00:25:00 --dependency=afterok:"$prep" jobs/cpu.sh src/insert_certificate.py "$rule" block "$a" "$b"|tee -a "$ids"
    a=$((b+1))
done
test "$a" = 50001
sbatch --parsable --job-name=ed-join-"$rule" --dependency=afterok:$(paste -sd: "$ids") jobs/cpu.sh src/insert_certificate.py "$rule" join|tee -a "$ids"
