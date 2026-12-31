#!/usr/bin/env bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/src:$PWD/demo/matching:$PWD/paper/extensions:$PWD/../research/.parquet"
export MPLCONFIGDIR="$PWD/.bench/rank2/plots"
export RANK_PRIVATE="$PWD/.bench/rank2/$SLURM_JOB_ID"
mkdir "$RANK_PRIVATE"
date -u
printf 'Running %s\n' "$*"
"$@"
date -u
echo "COMPLETE $SLURM_JOB_ID"
