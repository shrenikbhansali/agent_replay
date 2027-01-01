#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
for w in B A; do
  if [[ "$w" == B ]]; then gpu=h100; teacher=8175119; else gpu=h200; teacher=8175118; fi
  for arm in base keep redraw; do
    for seed in 381001 381002; do
      if [[ "$arm" == base && "$seed" == 381002 ]]; then continue; fi
      t="ep-pilot-$w-$arm-$seed"
      if grep -q "$t" logs/v4/submitted.jsonl; then continue; fi
      python3 jobs/v4_submit.py --gpu "$gpu" --after "$teacher" "$t" 45 python3 research/forecast/student.py "$w" "$arm" "$seed" "$teacher"
    done
  done
done
