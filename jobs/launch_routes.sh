#!/usr/bin/env bash
set -euo pipefail
model=$1; domain=$2; seed=$3
shift 3
for arm in "$@"; do
  gpu=h100
  if [[ $arm == ipw || $arm == paired || $arm == mixed ]]; then gpu=h200; fi
  sbatch --parsable --gres="gpu:$gpu:1" --exclude=atl1-1-03-014-16-0,atl1-1-03-014-9-0,atl1-1-03-011-23-0 --job-name="ed-$domain-$arm-$seed" --time=00:35:00 jobs/run.sh src/route_train.py "$model" "$domain" "$seed" "$arm"
done
