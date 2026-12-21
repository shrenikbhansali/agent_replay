#!/bin/bash
set -eu
submit_after() {
    local name="$1" parents="$2"
    shift 2
    sbatch --parsable --dependency="afterok:$parents" --kill-on-invalid-dep=yes --job-name="ed-$name" jobs/cpu.sh "$@"
}
submit_after wmt-price 7758959:7758961:7758962:7758960 src/price_runs.py wmt --models olmo1 olmo7 --full
submit_after wmt-cap 7758959:7758961:7758962 src/capped_runs.py wmt --reps 512 --budget .02 .10
submit_after wmt-cap7 7758960 src/capped_runs.py wmt --reps 512 --budget .02 .10 --models olmo7 --suffix 7
submit_after ut-price 7758908:7758909:7758910 src/price_runs.py utility --full --hold
submit_after ut-cap 7758908:7758909:7758910 src/capped_runs.py utility --reps 384
submit_after ut-cap7 7758931 src/capped_runs.py utility --reps 384 --models olmo7 --suffix 7
submit_after jud-cap7 7758825 src/capped_runs.py judgment --reps 384 --models olmo7 --suffix 7
submit_after rub-cap7 7758821 src/capped_runs.py rubric --reps 384 --models olmo7 --suffix 7
submit_after ut-price7 7758931 src/price_runs.py utility --full --hold --models olmo7 --suffix 7
submit_after jud-price7 7758825 src/price_runs.py judgment --full --hold --models olmo7 --suffix 7
submit_after rub-price7 7758821 src/price_runs.py rubric --full --hold --models olmo7 --suffix 7
submit_after rank-cap 7758999 src/capped_runs.py routes --reps 384 --tasks rank threshold95 --suffix _rank
