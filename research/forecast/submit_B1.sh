#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
commit=$(git log -1 --format=%H -- research/forecast/protocols/B1.json)
test -n "$commit"
for seed in 382001 382002 382003 382004 382005;do
 for arm in keep redraw remove gate audit;do
  tag="ep-B1-$arm-$seed"
  if grep -q "$tag" logs/v4/submitted.jsonl;then continue;fi
  # Pair the device within each seed. No score-dependent placement.
  gpu=h100
  if [[ $seed == 382002 || $seed == 382004 ]];then gpu=h200;fi
  python3 jobs/v4_submit.py --gpu "$gpu" --cpus 4 --mem 36 --exclude atl1-1-03-011-13-0 "$tag" 20 python3 research/forecast/confirm.py "$arm" "$seed" "$commit"
 done
done
