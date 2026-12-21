#!/usr/bin/env bash
# Launch after the two OLMo wiring matrices show nontrivial performance.
set -euo pipefail
for seed in 23 47; do
    for target in all qk; do
        type=h200
        if [[ $seed == 47 ]]; then type=h100; fi
        sbatch --parsable --gres="gpu:$type:1" --job-name="ed-d-olmo-$target-s$seed" jobs/run.sh src/depth_matrix.py olmo1 "$seed" --target "$target" |tee -a logs/depth_ids.txt
    done
done
