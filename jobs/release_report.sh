#!/usr/bin/env bash
set -euo pipefail
tag=$1
dep=$2
ids=logs/release_report_"$tag"_ids.txt
test ! -f "$ids"
for slot in 0 1 2 3 4 5 6
do sbatch --parsable --job-name=ed-rel-law-$slot --dependency=afterok:"$dep" jobs/cpu.sh src/release_report.py "$slot" |tee -a "$ids"
done
sbatch --parsable --job-name=ed-rel-oracle --dependency=afterok:"$dep" jobs/cone.sh src/release_report.py oracle |tee -a "$ids"
sbatch --parsable --job-name=ed-rel-law-7 --dependency=afterok:$(tail -1 "$ids") jobs/cpu.sh src/release_report.py 7 |tee -a "$ids"
sbatch --parsable --job-name=ed-rel-summary --dependency=afterok:$(paste -sd: "$ids") jobs/cpu.sh src/release_report.py report |tee -a "$ids"
