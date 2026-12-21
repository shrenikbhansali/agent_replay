#!/usr/bin/env bash
set -euo pipefail
for a in reg all; do
  for p in 2 10 5 25; do
    sbatch --parsable --job-name="ed-sq-$a-$p" jobs/cone.sh src/square_grid.py "$a" "$p"
  done
done
