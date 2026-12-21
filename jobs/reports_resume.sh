#!/bin/bash
set -eu
while read -r marker name parent script args; do
    if [ "$parent" = 7758931 ]; then
        sbatch --parsable --dependency="afterok:$parent" --kill-on-invalid-dep=yes --job-name="ed-$name" jobs/cpu.sh "$script" $args
    else
        state=$(sacct -X -P -n -j "$parent" -o State)
        test "$state" = COMPLETED
        sbatch --parsable --job-name="ed-$name" jobs/cpu.sh "$script" $args
    fi
done < <(tail -n6 jobs/more_reports.sh)
