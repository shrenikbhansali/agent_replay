#!/bin/bash
# Same H100 configuration; avoid node of two pre-run accelerator failures.
set -eu
for job in 7759423 7759430 7759431 7759438 7759439; do
    state=$(squeue -h -j "$job" -o "%T")
    if [ "$state" = PENDING ]; then
        scontrol update JobId="$job" ExcNodeList=atl1-1-03-014-16-0,atl1-1-03-014-9-0,atl1-1-03-011-23-0,atl1-1-03-010-25-0,atl1-1-03-010-10-0
        echo "updated $job"
    fi
done
