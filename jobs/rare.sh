#!/bin/bash
set -eu
for d in wmt rubric judgment; do
    sbatch --parsable --job-name="ed-bin-$d" jobs/cpu.sh src/rare_risk.py "$d"
done
