#!/usr/bin/env bash
# One job per matched table, both arms and three checkpoints in a job.
set -euo pipefail
[[ -e external/xnli-v1/validated.json && -e external/xnli-v1/length/launch.json ]]
[[ ! -f logs/xnli_length_ids.txt ]]
signature=$(sha256sum external/xnli-v1/length/launch.json |cut -d' ' -f1)
for sid in 4 5 2 3 0 1; do
    if ((sid%2)); then card=h200;else card=h100;fi
    case "$sid" in
        4|5) minutes=41 ;;
        2|3) minutes=28 ;;
        *) minutes=15 ;;
    esac
    sbatch --parsable --job-name=ed-xl"$sid" --exclude=atl1-1-03-015-9-0,atl1-1-03-014-16-0,atl1-1-03-010-10-0 --gres=gpu:"$card":1 --time=00:"$minutes":00 jobs/run.sh src/length_worker.py "$sid" "$signature" | tee -a logs/xnli_length_ids.txt
done
