#!/usr/bin/env bash
#SBATCH --job-name=ed-cone
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.cone:$PWD/src:$PWD/.typeset"
date -u; hostname
printf '%q ' python3 "$@"
echo
sha256sum "$1"
python3 "$@"
date -u
