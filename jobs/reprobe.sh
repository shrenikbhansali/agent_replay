#!/usr/bin/env bash
set -euo pipefail
for path in runs/depth_olmo1_*; do
    test -e "$path/complete.txt"
    type=h200
    if [[ "$path" == *"_47_"* ]]; then type=h100; fi
    sbatch --parsable --gres="gpu:$type:1" --time=00:12:00 --job-name=ed-check jobs/run.sh src/binding_probe.py "$path" |tee -a logs/probe2_ids.txt
done
