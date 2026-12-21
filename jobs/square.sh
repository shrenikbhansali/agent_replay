#!/usr/bin/env bash
set -euo pipefail
for spec in 'qa 1' 'qa 7' 'wmt 0' 'judgment 0' 'rubric 0'; do
  set -- $spec
  sbatch --parsable --job-name="ed-square-$1-$2" jobs/cpu.sh src/square_risk.py "$1" "$2" --reps 65536
done
