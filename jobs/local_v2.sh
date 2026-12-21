#!/bin/bash
set -eu
for task in "wmt olmo1 11" "wmt olmo1 23" "wmt olmo1 47" "wmt olmo7 11" judgment utility rubric; do
    sbatch --parsable --job-name="ed-l2-$(echo "$task"| tr ' ' '-')" jobs/cone.sh src/local_real.py $task
done
