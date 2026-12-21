#!/usr/bin/env bash
# Eight independent chains bound the number of concurrently running jobs.
set -euo pipefail
signature=$(sha256sum external/xnli-v1/launch.json |cut -d' ' -f1)
[[ "$signature" = dd43023b103524a552f81a96f642cd646b99a5068811257b10f6b68e62c64fb4 ]]
log=logs/xnli_paid_ids.txt
[[ ! -e "$log" ]]
declare -a previous
for stage in 0 1 2; do
    for part in 0 1 2 3; do
        for d in 0 1; do
            k=$((2*part+d))
            if ((d==0)); then card=h100;else card=h200;fi
            case "$stage" in
             0) sizes=(2 2 1 0) ;;
             1) sizes=(1 0 2 2) ;;
             2) sizes=(0 1 0 1) ;;
            esac
            sid=$((2*sizes[part]+d))
            case "$sid" in
             0|1) time_limit=00:14:00 ;;
             2|3) time_limit=00:25:00 ;;
             4|5) time_limit=00:36:00 ;;
            esac
            deps=()
            if ((stage>0)); then deps=(--dependency="afterok:${previous[k]}"); fi
            id=$(sbatch --parsable --job-name="ed-xp$sid-$part" --gres="gpu:$card:1" --time="$time_limit" "${deps[@]}" jobs/run.sh src/xn_worker.py paid "$sid" "$part" "$signature")
            echo "$id"|tee -a "$log"
            previous[k]="$id"
        done
    done
done
