#!/usr/bin/env bash
#SBATCH --job-name=ed-slb
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=18G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
source env/activate.sh
local_env=$(mktemp -d "${TMPDIR:-/tmp}/retail.${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$local_env"' EXIT
tar xf .cache/runtime.tar -C "$local_env"
date -u
hostname
printf '%q ' python3 "$@"
echo
sha256sum "$1"
env -i PATH="$local_env/bin:/usr/bin:/bin" HOME="$local_env" TMPDIR="$local_env" LANG=C.UTF-8 \
    PYTHONPATH="$PWD/.bench/py312:$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    SLURM_JOB_ID="$SLURM_JOB_ID" PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python3 -u "$@"
date -u
