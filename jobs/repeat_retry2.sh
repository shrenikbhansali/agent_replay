#!/bin/bash
set -eu
sbatch --parsable --gres=gpu:h200:1 --exclude=atl1-1-03-014-16-0,atl1-1-03-014-9-0,atl1-1-03-011-23-0,atl1-1-03-010-25-0 --job-name=ed-pr-clinc-rename-23r --time=00:25:00 --dependency=afterany:7759442 jobs/run.sh src/repeated_train.py olmo1 clinc 23 rename
