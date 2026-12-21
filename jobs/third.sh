#!/usr/bin/env bash
#SBATCH --partition=ice-cpu
#SBATCH --account=ece
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
date -u
hostname
printf '%q ' "$@"
echo
sha256sum src/"$1".cpp .bin/"$1"
time ".bin/$1" "${@:2}"
date -u
