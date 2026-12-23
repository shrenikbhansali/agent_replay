#!/usr/bin/env bash
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
geo="$PWD/.cache/cx_mapserver/env"
export LD_LIBRARY_PATH="$geo/lib"
export PATH="$geo/bin:/usr/bin:/bin" PROJ_NETWORK=OFF
export PROJ_DATA="$geo/share/proj" GDAL_DATA="$geo/share/gdal"
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
date -u
hostname
printf '%q ' python3 "$@"
echo
sha256sum "$1"
python3 -B "$@"
date -u
