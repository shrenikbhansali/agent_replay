#!/usr/bin/env bash
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
source env/activate.sh
D=$(mktemp -d "${TMPDIR:-/tmp}/skill.$SLURM_JOB_ID.XXXXXX")
trap 'rm -rf -- "$D"' EXIT
export TMPDIR="$D" PYTHONPATH="$D/runtime:$PYTHONPATH" ALFWORLD_DATA="$D/data" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
sha256sum -c env/skills7791188.sha256
mkdir "$D/runtime"
tar xf .bench/skills7791188.tar -C "$D/runtime"
date -u
hostname
printf '%q ' python3 "$@"
echo
sha256sum "$1"
python3 "$@"
date -u
